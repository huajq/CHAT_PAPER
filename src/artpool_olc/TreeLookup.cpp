// Production lookup, closed-range scan and the checkPrefix* family over the
// inline child-slot representation. The OLC optimistic-read protocol is
// unchanged; representation notes:
//   * a leaf is recognized from the slot (SlotKind::InlineLeaf), never from a
//     tagged pointer;
//   * key verification compares the materialized slot key with the query key
//     directly — no external key source exists and caller payload is never
//     dereferenced;
//   * range() has no continuation contract: emission stops at capacity;
//   * lookup starts through selectLookupStart: published two-byte anchor at
//     level 2 with locked-retry/obsolete-repair handling, root fallback
//     otherwise.

#include <algorithm>
#include <cstring>

#include "artpool_olc/N.h"
#include "artpool_olc/Tree.h"
#include "artpool_olc/TestHooks.h"
#include "TreeInternal.h"
#include "SmallNodeScan.h"

namespace ARTPOOL_OLC {

    // Consults the direct-node table for the key's two-byte prefix, retries
    // (never clears) on a locked anchor, repairs (clears) an obsolete anchor,
    // and falls back to the root otherwise. Key8 is always 8 bytes, so the
    // key-length guard of the byte-key era is constant-true. The table has
    // 32768 slots covering first bytes 0..127 (the non-negative key domain);
    // the k[0] < 128 guard keeps an out-of-domain key (bit63 set, possible
    // only when the debug domain assert is compiled out) on the root
    // path instead of indexing past the table.
    Tree::LookupStart Tree::selectLookupStart(const Key8 &k) const {
        if (flatAnchorBase_ != nullptr && k[0] < 128) {
            // Pool skeleton: anchor resolution is arithmetic (no table load,
            // no lock/obsolete states because pool anchors are never
            // replaced).
            const N256 *anchor = flatAnchorBase_ + k[0];
            bool needRestart = false;
            const uint64_t version =
                const_cast<N256 *>(anchor)->readLockOrRestart(needRestart);
            if (!needRestart) {
                return {const_cast<N256 *>(anchor), version, 1, false};
            }
        }
        if (directNodes_ != nullptr && k[0] < 128) {
            const uint16_t slotIndex =
                (static_cast<uint16_t>(k[0]) << 8) | k[1];
            std::atomic<N *> &slot = directNodes_[slotIndex];
            int lockedRetryCount = 0;
            for (;;) {
                N *directNode = slot.load(std::memory_order_acquire);
                if (directNode == nullptr) {
                    break;
                }

                bool needRestart = false;
                const uint64_t version = directNode->readLockOrRestart(needRestart);
                if (!needRestart) {
                    return {directNode, version, 2, false};
                }

                if (N::isObsolete(version)) {
                    N *expected = directNode;
                    if (slot.compare_exchange_strong(
                            expected, nullptr, std::memory_order_acq_rel,
                            std::memory_order_acquire)) {
                        break;
                    }
                    continue;
                }

                // A locked direct node is still the authoritative slot.
                // Clearing it here permanently degraded future reads to the
                // root path.
                detail::retryBackoff(++lockedRetryCount);
            }
        }

        bool needRestart = false;
        const uint64_t version = root_->readLockOrRestart(needRestart);
        return {root_, version, 0, needRestart};
    }


    bool Tree::lookupValueStep(LookupStepper &s) const noexcept {
        // Store the computed Key8 once; later stages memcpy the 8 bytes.
        if (s.stage == LookupStepper::kStart && s.restartCount == 0) {
            const Key8 initial = Key8::fromInt(s.key);
            static_assert(sizeof(initial) == sizeof(s.keyStorage));
            std::memcpy(s.keyStorage, &initial, sizeof(initial));
        }
        Key8 k = Key8::fromInt(0);
        std::memcpy(&k, s.keyStorage, sizeof(k));
        bool needRestart = false;
        switch (s.stage) {
            case LookupStepper::kStart: {
                if (s.restartCount++)
                    detail::retryBackoff(s.restartCount);
                const LookupStart start = selectLookupStart(k);
                if (start.needRestart) return false;
                s.node = start.node;
                s.parentNode = nullptr;
                s.version = start.version;
                s.level = start.level;
                s.optimisticPrefixMatch = false;
                s.stage = LookupStepper::kPrefix;
                return false;
            }
            case LookupStepper::kPrefix: {
                switch (checkPrefix(s.node, k, s.level)) {  // increases level
                    case CheckPrefixResult::NoMatch:
                        s.node->readUnlockOrRestart(s.version, needRestart);
                        if (needRestart) {
                            s.stage = LookupStepper::kStart;
                            return false;
                        }
                        s.result = std::nullopt;
                        s.stage = LookupStepper::kDone;
                        return true;
                    case CheckPrefixResult::OptimisticMatch:
                        s.optimisticPrefixMatch = true;
                        [[fallthrough]];
                    case CheckPrefixResult::Match:
                        if (Key8::length <= s.level) {
                            s.node->readUnlockOrRestart(s.version, needRestart);
                            if (needRestart) {
                                s.stage = LookupStepper::kStart;
                                return false;
                            }
                            s.result = std::nullopt;
                            s.stage = LookupStepper::kDone;
                            return true;
                        }
                        s.parentNode = s.node;
                        {
                            // Merged-world slot read: same three-way dispatch
                            // as lookupValue (lock-free skeleton tier, small
                            // node helper, generic path), with the version
                            // validation order preserved.
                            InlineChildSlot slot = InlineChildSlot::null();
                            const InlineChildSlot *slotAddr = nullptr;
                            const NTypes parentType = s.parentNode->getType();
                            if (parentType == NTypes::N256 &&
                                s.parentNode->getPrefixLength() == 0) {
                                slotAddr = &static_cast<const N256 *>(
                                                s.parentNode)
                                                ->children[k[s.level]];
#ifdef CHAT_ACTIVE_GENERIC
                                slot = N::getChildSlot(k[s.level],
                                                       s.parentNode);
#elif defined(CHAT_ABL_PLAIN_TREE)
                                slot = loadSlotAtomic(*slotAddr);
#else
                                slot = loadSlotLight(*slotAddr);
#endif
                            } else if (parentType == NTypes::N4 ||
                                       parentType == NTypes::N16) {
                                const detail::SmallNodeSlot resolved =
                                    detail::lookupSlotSmallNodeAddr(
                                        s.parentNode, k[s.level], s.key);
                                slot = resolved.slot;
                                slotAddr = resolved.addr;
                            } else {
                                slot = N::getChildSlot(k[s.level],
                                                       s.parentNode);
                            }
                            s.parentNode->checkOrRestart(s.version, needRestart);
                            if (needRestart) {
                                s.stage = LookupStepper::kStart;
                                return false;
                            }
                            if (slot.kind() == SlotKind::Null) {
                                s.result = std::nullopt;
                                s.stage = LookupStepper::kDone;
                                return true;
                            }
                            if (slot.kind() == SlotKind::InlineLeaf) {
                                s.parentNode->readUnlockOrRestart(
                                    s.version, needRestart);
                                if (needRestart) {
                                    s.stage = LookupStepper::kStart;
                                    return false;
                                }
                                const InlineLeaf leaf = slot.decodeInlineLeaf();
                                if (s.level < Key8::length - 1 ||
                                    s.optimisticPrefixMatch) {
                                    s.result = (leaf.key == s.key)
                                                   ? std::optional<Value>{leaf.value}
                                                   : std::nullopt;
                                } else {
                                    s.result = std::optional<Value>{leaf.value};
                                }
                                s.stage = LookupStepper::kDone;
                                return true;
                            }
                            s.node =
                                static_cast<const N *>(slot.decodeInternal());
                            // Same incoming-edge guard as lookupValue, in its
                            // cheap form: the descent already resolved this
                            // slot once, so one atomic first-word compare at
                            // that same address detects any re-parenting or
                            // republication. N48/prefixed parents keep the
                            // re-resolution form.
                            if (slotAddr != nullptr) {
                                const std::uint64_t currentFirst =
                                    std::atomic_ref<const std::uint64_t>(
                                        slotAddr->first)
                                        .load(std::memory_order_acquire);
                                if (currentFirst != slot.first) {
                                    s.stage = LookupStepper::kStart;
                                    return false;
                                }
                            } else {
                                const InlineChildSlot edge =
                                    N::getChildSlot(k[s.level], s.parentNode);
                                if (edge.kind() != SlotKind::Internal ||
                                    static_cast<const N *>(
                                        edge.decodeInternal()) != s.node) {
                                    s.stage = LookupStepper::kStart;
                                    return false;
                                }
                            }
                        }
                        ++s.level;
                        s.stage = LookupStepper::kDescend;
                        return false;
                }
            }
            case LookupStepper::kDescend: {
                const std::uint64_t nv = s.node->readLockOrRestart(needRestart);
                if (needRestart) {
                    s.stage = LookupStepper::kStart;
                    return false;
                }
                s.parentNode->readUnlockOrRestart(s.version, needRestart);
                if (needRestart) {
                    s.stage = LookupStepper::kStart;
                    return false;
                }
                s.version = nv;
                s.stage = LookupStepper::kPrefix;
                return false;
            }
            case LookupStepper::kDone:
                return true;
        }
        return true;  // unreachable
    }
    std::optional<Value> Tree::lookupValue(std::uint64_t key) const {
        // This epoch-free hot path relies on a stable heap root, arena-backed
        // non-root nodes, and arena reclamation only after global quiescence.
        const Key8 k = Key8::fromInt(key);
        int restartCount = 0;
    restart:
        if (restartCount++)
           detail::retryBackoff(restartCount);
#ifdef CHAT_ARTPOOL_TESTING
        testing::lookupStopTrace.hopCount = 0;
#endif
        bool needRestart = false;
        const N *parentNode = nullptr;
        const LookupStart start = selectLookupStart(k);
        const N *node = start.node;
        uint32_t level = start.level;
        uint64_t v = start.version;
        if (start.needRestart) goto restart;

        bool optimisticPrefixMatch = false;

        // Cheap NotFound re-verification (replaces the hole-2 blind
        // re-descent net): the incoming edges this descent used are recorded
        // per hop, and an absence conclusion is re-validated by re-reading
        // every recorded edge once (~7 loads) instead of up to 16 fresh
        // descents. A flipped edge means the descent raced a re-parent and
        // forces a genuine restart; all-stable edges make the absence
        // authoritative: it was valid at each guard read, and the re-check
        // pins the conclusion to a current point.
        const InlineChildSlot *edgeAddr[Key8::length];
        std::uint64_t edgeFirst[Key8::length];
        uint32_t edgeCount = 0;
        auto edgesStillCurrent = [&]() -> bool {
            for (uint32_t i = 0; i < edgeCount; ++i) {
                const std::uint64_t cur =
                    std::atomic_ref<const std::uint64_t>(edgeAddr[i]->first)
                        .load(std::memory_order_acquire);
                if (cur != edgeFirst[i]) return false;
            }
            return true;
        };

        while (true) {
#ifdef CHAT_ARTPOOL_TESTING
            if (testing::lookupStopTrace.hopCount <
                testing::LookupStopTrace::kMaxHops) {
                auto &hh = testing::lookupStopTrace.hops
                    [testing::lookupStopTrace.hopCount++];
                hh.level = level;
                hh.nodePtr = reinterpret_cast<std::uint64_t>(node);
                hh.slotKind = 0xFF;
                hh.nodeType = static_cast<std::uint8_t>(node->getType());
                hh.prefixLen = static_cast<std::uint8_t>(node->getPrefixLength());
            }
#endif
            switch (checkPrefix(node, k, level)) { // increases level
                case CheckPrefixResult::NoMatch:
                    node->readUnlockOrRestart(v, needRestart);
                    if (needRestart) goto restart;
                    if (!edgesStillCurrent()) goto restart;
                    return std::nullopt;
                case CheckPrefixResult::OptimisticMatch:
                    optimisticPrefixMatch = true;
                    // fallthrough
                case CheckPrefixResult::Match:
                    if (Key8::length <= level) {
                        node->readUnlockOrRestart(v, needRestart);
                        if (needRestart) goto restart;
                        if (!edgesStillCurrent()) goto restart;
                        return std::nullopt;
                    }
                    parentNode = node;
                    {
                        // Snapshot both slot words with the relaxed atomic
                        // helpers, then validate the node version before
                        // classifying the snapshot: a torn 16-byte read
                        // always fails the version check and restarts.
                        InlineChildSlot slot = InlineChildSlot::null();
                        const InlineChildSlot *slotAddr = nullptr;
                        const NTypes parentType = parentNode->getType();
                        if (parentType == NTypes::N256 &&
                            parentNode->getPrefixLength() == 0) {
                            // Lock-free skeleton tier: slots are republished
                            // by whole-slot CAS and the node version never
                            // changes, so a tear-free snapshot replaces the
                            // version validation.
                            slotAddr = &static_cast<const N256 *>(parentNode)
                                            ->children[k[level]];
#ifdef CHAT_ACTIVE_GENERIC
                            slot = N::getChildSlot(k[level], parentNode);
#elif defined(CHAT_ABL_PLAIN_TREE)
                            slot = loadSlotAtomic(*slotAddr);
#else
                            slot = loadSlotLight(*slotAddr);
#endif
                            ARTPOOL_TEST_HOOK(
                                testing::HookPoint::kLookupTierSlotRead);
                        } else if (parentType == NTypes::N4 ||
                                   parentType == NTypes::N16) {
                            const detail::SmallNodeSlot resolved =
                                detail::lookupSlotSmallNodeAddr(
                                    parentNode, k[level], key);
                            slot = resolved.slot;
                            slotAddr = resolved.addr;
                        } else {
                            slot = N::getChildSlot(k[level], parentNode);
                        }
                        parentNode->checkOrRestart(v, needRestart);
                        if (needRestart) goto restart;
#ifdef CHAT_ARTPOOL_TESTING
                        if (testing::lookupStopTrace.hopCount > 0) {
                            testing::lookupStopTrace.hops
                                [testing::lookupStopTrace.hopCount - 1]
                                .slotKind = static_cast<std::uint8_t>(slot.kind());
                        }
#endif
                        if (slot.kind() == SlotKind::Null) {
                            if (!edgesStillCurrent()) goto restart;
                            return std::nullopt;
                        }
                        if (slot.kind() == SlotKind::InlineLeaf) {
                            parentNode->readUnlockOrRestart(v, needRestart);
                            if (needRestart) goto restart;
                            const InlineLeaf leaf = slot.decodeInlineLeaf();
                            if (level < Key8::length - 1 || optimisticPrefixMatch) {
                                if (leaf.key != key && !edgesStillCurrent()) {
                                    goto restart;
                                }
                                return leaf.key == key
                                       ? std::optional<Value>{leaf.value}
                                       : std::optional<Value>{};
                            }
                            return std::optional<Value>{leaf.value};
                        }
                        if (slotAddr != nullptr && edgeCount < Key8::length) {
                            edgeAddr[edgeCount] = slotAddr;
                            edgeFirst[edgeCount] = slot.first;
                            ++edgeCount;
                        }
                        node = static_cast<const N *>(slot.decodeInternal());
                        // Incoming-edge guard for every descent: a prefix
                        // split or grow can re-parent this child deeper by
                        // whole-slot CAS without bumping the child version,
                        // so the level carried from the slot read can be
                        // stale even when the child shows a fresh valid
                        // version. The descent already resolved this slot
                        // once, so the guard degenerates to one atomic
                        // first-word compare at that same address: any
                        // republication (re-parent, reclassify, upsert of a
                        // different key) flips the word (the write path
                        // applies the same rule: activeIncomingEdgeStale).
                        // N48/prefixed parents carry no captured address and
                        // keep the re-resolution form.
                        if (slotAddr != nullptr) {
                            const std::uint64_t currentFirst =
                                std::atomic_ref<const std::uint64_t>(
                                    slotAddr->first)
                                    .load(std::memory_order_acquire);
                            if (currentFirst != slot.first) {
#ifdef CHAT_ARTPOOL_TESTING
                                testing::edgeGuardFires.fetch_add(1, std::memory_order_relaxed);
#endif
                                goto restart;
                            }
                        } else {
                            const InlineChildSlot edge =
                                N::getChildSlot(k[level], parentNode);
                            if (edge.kind() != SlotKind::Internal ||
                                static_cast<const N *>(edge.decodeInternal()) !=
                                    node) {
#ifdef CHAT_ARTPOOL_TESTING
                                testing::edgeGuardFires.fetch_add(1, std::memory_order_relaxed);
#endif
                                goto restart;
                            }
                        }
                    }
                    level++;
            }
            uint64_t nv = node->readLockOrRestart(needRestart);
            if (needRestart) goto restart;

            parentNode->readUnlockOrRestart(v, needRestart);
            if (needRestart) goto restart;
            v = nv;
        }
    }

    Value Tree::lookup(std::uint64_t key) const {
        return lookupValue(key).value_or(Value{0});
    }

#ifdef CHAT_ARTPOOL_TESTING
    void Tree::debugPrintPath(std::uint64_t key) const {
        const Key8 k = Key8::fromInt(key);
        const N *node = root_;
        std::uint32_t level = 0;
        while (node != nullptr) {
            const std::uint32_t plen = node->getPrefixLength();
            const std::uint32_t fanout = level + plen;
            std::fprintf(stderr,
                "  [PATH] lv=%u node=%p type=%d plen=%u fanoutByte=%02x\n",
                level, (const void *)node, static_cast<int>(node->getType()),
                plen, fanout < 8 ? k[fanout] : 0xFF);
            if (fanout >= 8) return;
            const InlineChildSlot slot = N::getChildSlot(k[fanout], node);
            if (slot.kind() == SlotKind::InlineLeaf) {
                std::fprintf(stderr, "  [PATH] leaf key=%016llx\n",
                             (unsigned long long)slot.decodeInlineLeaf().key);
                return;
            }
            if (slot.kind() != SlotKind::Internal) {
                std::fprintf(stderr, "  [PATH] NULL\n");
                return;
            }
            node = static_cast<const N *>(slot.decodeInternal());
            level = fanout + 1;
        }
    }
#endif

namespace {

    // Explicit retry helper for the findStart/findEnd readAgain/
    // readParentAgain OLC protocol (Task 6B-1). Optimistically reads `node`,
    // validates the parent afterwards, and on parent-version failure re-reads
    // the parent and re-fetches the child (clearing needRestart before every
    // re-lock attempt). Returns Stop when the child vanished or turned out to
    // be a leaf (reported through `handleLeaf`); on Proceed, `node`, `level`,
    // and `prefixResult` are updated and no lock is held.
    enum class RangeNodeReadResult : uint8_t {
        Proceed,
        Stop
    };

    template <typename LeafHandler>
    RangeNodeReadResult optimisticRangeNodeRead(
            const N *&node, uint8_t nodeK, uint32_t &level, const N *parentNode,
            uint64_t &parentVersion, PCCompareResults &prefixResult,
            const Key8 &bound, uint8_t fillKey, LeafHandler &&handleLeaf) {
        bool needRestart = false;
        uint64_t v;
        // Depth of `node` as the nodeK-child of parentNode. Every retry must
        // re-evaluate the (possibly re-fetched) node's prefix from this entry
        // level; carrying an already-advanced level into the next pass could
        // misclassify the prefix comparison.
        const uint32_t entryLevel = level;
        for (;;) {
            // readAgain: (re-)read the node optimistically.
            needRestart = false;
            level = entryLevel;
            v = node->readLockOrRestart(needRestart);
            if (needRestart) continue;

            prefixResult = checkPrefixCompare(node, bound, fillKey, level, needRestart);
            if (needRestart) continue;

            parentNode->readUnlockOrRestart(parentVersion, needRestart);
            if (needRestart) {
                // readParentAgain: the parent changed while the child was
                // read; re-read the parent and re-fetch the child.
                // needRestart must be cleared before every re-lock attempt.
                for (;;) {
                    needRestart = false;
                    parentVersion = parentNode->readLockOrRestart(needRestart);
                    if (needRestart) continue;
                    const InlineChildSlot slot = N::getChildSlot(nodeK, parentNode);
                    parentNode->readUnlockOrRestart(parentVersion, needRestart);
                    if (needRestart) continue;
                    if (slot.kind() == SlotKind::Null) {
                        return RangeNodeReadResult::Stop;
                    }
                    if (slot.kind() == SlotKind::InlineLeaf) {
                        handleLeaf(slot);
                        return RangeNodeReadResult::Stop;
                    }
                    node = static_cast<const N *>(slot.decodeInternal());
                    break;
                }
                continue;
            }
            node->readUnlockOrRestart(v, needRestart);
            if (needRestart) continue;
            return RangeNodeReadResult::Proceed;
        }
    }

}  // namespace

    std::size_t Tree::range(std::uint64_t startKey, std::uint64_t endKey,
                            Value out[], std::size_t capacity) const {
        if (endKey < startKey || out == nullptr || capacity == 0) {
            return 0;
        }
        const Key8 start = Key8::fromInt(startKey);
        const Key8 end = Key8::fromInt(endKey);
        std::size_t resultsFound = 0;
        // There is no continuation contract: `full` stops emission once the
        // output buffer is at capacity.
        bool full = false;

        // C++20 generic recursive lambdas (self passed explicitly): direct
        // calls with no std::function type erasure. Version checks and
        // emission order are unchanged from the std::function form.
        auto copy = [&](auto &&self, const InlineChildSlot &slot) -> void {
            if (slot.kind() == SlotKind::InlineLeaf) {
                if (resultsFound == capacity) {
                    full = true;
                    return;
                }
                out[resultsFound] = slot.inlineLeafValue();
                resultsFound++;
            } else if (slot.kind() == SlotKind::Internal) {
                const N *node = static_cast<const N *>(slot.decodeInternal());
                std::tuple<uint8_t, InlineChildSlot> children[256];
                uint32_t childrenCount = 0;
                N::getChildren(node, 0u, 255u, children, childrenCount);
                for (uint32_t i = 0; i < childrenCount; ++i) {
                    self(self, std::get<1>(children[i]));
                    if (full) {
                        break;
                    }
                }
            }
        };
        // For non-negative 63-bit keys, numeric comparison equals the
        // big-endian lexicographical comparison.
        auto leafAtOrAboveStart = [startKey](const InlineChildSlot &slot) {
            return slot.inlineLeafKey() >= startKey;
        };
        auto leafAtOrBelowEnd = [endKey](const InlineChildSlot &slot) {
            return slot.inlineLeafKey() <= endKey;
        };
        auto findStart = [&](auto &&self, InlineChildSlot slot, uint8_t nodeK,
                             uint32_t level, const N *parentNode, uint64_t vp) -> void {
            if (slot.kind() == SlotKind::InlineLeaf) {
                if (leafAtOrAboveStart(slot)) {
                    copy(copy, slot);
                }
                return;
            }
            const N *node = static_cast<const N *>(slot.decodeInternal());
            PCCompareResults prefixResult;
            auto handleLeaf = [&copy, &leafAtOrAboveStart](const InlineChildSlot &leaf) {
                if (leafAtOrAboveStart(leaf)) {
                    copy(copy, leaf);
                }
            };
            if (optimisticRangeNodeRead(node, nodeK, level, parentNode, vp, prefixResult,
                                        start, 0, handleLeaf) == RangeNodeReadResult::Stop) {
                return;
            }

            switch (prefixResult) {
                case PCCompareResults::Bigger:
                    copy(copy, InlineChildSlot::encodeInternal(node));
                    break;
                case PCCompareResults::Equal: {
                    uint8_t startLevel = (Key8::length > level) ? start[level] : 0;
                    std::tuple<uint8_t, InlineChildSlot> children[256];
                    uint32_t childrenCount = 0;
                    uint64_t v = N::getChildren(node, startLevel, 255, children, childrenCount);
                    for (uint32_t i = 0; i < childrenCount; ++i) {
                        const uint8_t k = std::get<0>(children[i]);
                        const InlineChildSlot &child = std::get<1>(children[i]);
                        if (k == startLevel) {
                            self(self, child, k, level + 1, node, v);
                        } else if (k > startLevel) {
                            copy(copy, child);
                        }
                        if (full) {
                            break;
                        }
                    }
                    break;
                }
                case PCCompareResults::Smaller:
                    break;
            }
        };
        auto findEnd = [&](auto &&self, InlineChildSlot slot, uint8_t nodeK,
                           uint32_t level, const N *parentNode, uint64_t vp) -> void {
            if (slot.kind() == SlotKind::InlineLeaf) {
                if (leafAtOrBelowEnd(slot)) {
                    copy(copy, slot);
                }
                return;
            }
            const N *node = static_cast<const N *>(slot.decodeInternal());
            PCCompareResults prefixResult;
            auto handleLeaf = [&copy, &leafAtOrBelowEnd](const InlineChildSlot &leaf) {
                if (leafAtOrBelowEnd(leaf)) {
                    copy(copy, leaf);
                }
            };
            if (optimisticRangeNodeRead(node, nodeK, level, parentNode, vp, prefixResult,
                                        end, 255, handleLeaf) == RangeNodeReadResult::Stop) {
                return;
            }
            switch (prefixResult) {
                case PCCompareResults::Smaller:
                    copy(copy, InlineChildSlot::encodeInternal(node));
                    break;
                case PCCompareResults::Equal: {
                    uint8_t endLevel = (Key8::length > level) ? end[level] : 255;
                    std::tuple<uint8_t, InlineChildSlot> children[256];
                    uint32_t childrenCount = 0;
                    uint64_t v = N::getChildren(node, 0, endLevel, children, childrenCount);
                    for (uint32_t i = 0; i < childrenCount; ++i) {
                        const uint8_t k = std::get<0>(children[i]);
                        const InlineChildSlot &child = std::get<1>(children[i]);
                        if (k == endLevel) {
                            self(self, child, k, level + 1, node, v);
                        } else if (k < endLevel) {
                            copy(copy, child);
                        }
                        if (full) {
                            break;
                        }
                    }
                    break;
                }
                case PCCompareResults::Bigger:
                    break;
            }
        };

        int restartCount = 0;
    restart:
        if (restartCount++)
           detail::retryBackoff(restartCount);
        bool needRestart = false;

        resultsFound = 0;
        full = false;

        uint32_t level = 0;
        const N *node = nullptr;
        const N *nextNode = root_;
        const N *parentNode;
        uint64_t v = 0;
        uint64_t vp;

        while (true) {
            parentNode = node;
            vp = v;
            node = nextNode;
            PCEqualsResults prefixResult;
            v = node->readLockOrRestart(needRestart);
            if (needRestart) goto restart;
            prefixResult = checkPrefixEquals(node, level, start, end, needRestart);
            if (needRestart) goto restart;
            if (parentNode != nullptr) {
                parentNode->readUnlockOrRestart(vp, needRestart);
                if (needRestart) goto restart;
            }
            node->readUnlockOrRestart(v, needRestart);
            if (needRestart) goto restart;

            switch (prefixResult) {
                case PCEqualsResults::NoMatch: {
                    return resultsFound;
                }
                case PCEqualsResults::Contained: {
                    copy(copy, InlineChildSlot::encodeInternal(node));
                    break;
                }
                case PCEqualsResults::BothMatch: {
                    uint8_t startLevel = (Key8::length > level) ? start[level] : 0;
                    uint8_t endLevel = (Key8::length > level) ? end[level] : 255;
                    if (startLevel != endLevel) {
                        std::tuple<uint8_t, InlineChildSlot> children[256];
                        uint32_t childrenCount = 0;
                        v = N::getChildren(node, startLevel, endLevel, children, childrenCount);
                        for (uint32_t i = 0; i < childrenCount; ++i) {
                            const uint8_t k = std::get<0>(children[i]);
                            const InlineChildSlot &child = std::get<1>(children[i]);
                            if (k == startLevel) {
                                findStart(findStart, child, k, level + 1, node, v);
                            } else if (k > startLevel && k < endLevel) {
                                copy(copy, child);
                            } else if (k == endLevel) {
                                findEnd(findEnd, child, k, level + 1, node, v);
                            }
                            if (full) {
                                break;
                            }
                        }
                    } else {
                        v = node->readLockOrRestart(needRestart);
                        if (needRestart) goto restart;
                        const InlineChildSlot childSlot = N::getChildSlot(startLevel, node);
                        node->readUnlockOrRestart(v, needRestart);
                        if (needRestart) goto restart;
                        if (childSlot.kind() == SlotKind::Null) {
                            break;
                        }
                        if (childSlot.kind() == SlotKind::InlineLeaf) {
                            if (leafAtOrAboveStart(childSlot) && leafAtOrBelowEnd(childSlot)) {
                                copy(copy, childSlot);
                            }
                            break;
                        }
                        nextNode = static_cast<const N *>(childSlot.decodeInternal());
                        level++;
                        continue;
                    }
                    break;
                }
            }
            break;
        }
        return resultsFound;
    }

    CheckPrefixResult checkPrefix(const N *n,
                                                         const Key8 &k,
                                                         uint32_t &level) {
        if (n->hasPrefix()) {
            // Optimistic prefix[] read window; the caller re-validates the
            // node version after this returns (readUnlockOrRestart /
            // checkOrRestart) and restarts on a raced snapshot.
            if (Key8::length <= level + n->getPrefixLength()) {
                return CheckPrefixResult::NoMatch;
            }
            for (uint32_t i = 0; i < std::min(n->getPrefixLength(), maxStoredPrefixLength); ++i) {
                if (n->getPrefix()[i] != k[level]) {
                    return CheckPrefixResult::NoMatch;
                }
                ++level;
            }
            if (n->getPrefixLength() > maxStoredPrefixLength) {
                level = level + (n->getPrefixLength() - maxStoredPrefixLength);
                return CheckPrefixResult::OptimisticMatch;
            }
        }
        return CheckPrefixResult::Match;
    }

    CheckPrefixPessimisticResult checkPrefixPessimistic(
            N *n, const Key8 &k, uint32_t &level, uint8_t &nonMatchingKey,
            Prefix &nonMatchingPrefix, bool &needRestart) {
        if (n->hasPrefix()) {
            // Optimistic prefix[]/childIndex[] read window; the caller
            // re-validates the node version (upgradeToWriteLockOrRestart /
            // readUnlockOrRestart) after this returns and restarts on a raced
            // snapshot. getAnyChildKey performs its own version-validated walk.
            // The window snapshots the prefix length and bytes ONCE and uses
            // the snapshot for the loop, the branch, and the copy: a
            // concurrent split can rewrite them under the node write lock,
            // and re-reading them per iteration can disagree with itself
            // (observed as a uint32 underflow in the copy length and a
            // stack-smashing memcpy). A raced snapshot is harmless because
            // the caller's version re-validation restarts the operation.
            const uint32_t prefixLen = n->getPrefixLength();
            Prefix prefixSnapshot;
            memcpy(prefixSnapshot, n->getPrefix(), maxStoredPrefixLength);
            uint32_t prevLevel = level;
            Key8 kt{};
            for (uint32_t i = 0; i < prefixLen; ++i) {
                if (i == maxStoredPrefixLength) {
                    // The stored prefix is truncated; consult the
                    // materialized inline-leaf key of any descendant.
                    const std::int64_t anyKey = N::getAnyChildKey(n, needRestart);
                    if (needRestart) return CheckPrefixPessimisticResult::Match;
                    kt = Key8::fromInt(anyKey);
                }
                uint8_t curKey = i >= maxStoredPrefixLength ? kt[level] : prefixSnapshot[i];
                if (curKey != k[level]) {
                    nonMatchingKey = curKey;
                    if (prefixLen > maxStoredPrefixLength) {
                        if (i < maxStoredPrefixLength) {
                            const std::int64_t anyKey = N::getAnyChildKey(n, needRestart);
                            if (needRestart) return CheckPrefixPessimisticResult::Match;
                            kt = Key8::fromInt(anyKey);
                        }
                        memcpy(nonMatchingPrefix, kt.data + level + 1, std::min((prefixLen - (level - prevLevel) - 1),
                                                                           maxStoredPrefixLength));
                    } else {
                        const uint32_t copyLen =
                            prefixLen > i + 1
                                ? std::min(prefixLen - i - 1, maxStoredPrefixLength)
                                : 0;
                        memcpy(nonMatchingPrefix, prefixSnapshot + i + 1, copyLen);
                    }
                    return CheckPrefixPessimisticResult::NoMatch;
                }
                ++level;
            }
        }
        return CheckPrefixPessimisticResult::Match;
    }

    PCCompareResults checkPrefixCompare(
        const N *n, const Key8 &k, uint8_t fillKey, uint32_t &level,
        bool &needRestart) {
        if (n->hasPrefix()) {
            // Optimistic prefix[]/childIndex[] read window (see
            // checkPrefixPessimistic).
            Key8 kt{};
            for (uint32_t i = 0; i < n->getPrefixLength(); ++i) {
                if (i == maxStoredPrefixLength) {
                    const std::int64_t anyKey = N::getAnyChildKey(n, needRestart);
                    if (needRestart) return PCCompareResults::Equal;
                    kt = Key8::fromInt(anyKey);
                }
                uint8_t kLevel = (Key8::length > level) ? k[level] : fillKey;

                uint8_t curKey = i >= maxStoredPrefixLength ? kt[level] : n->getPrefix()[i];
                if (curKey < kLevel) {
                    return PCCompareResults::Smaller;
                } else if (curKey > kLevel) {
                    return PCCompareResults::Bigger;
                }
                ++level;
            }
        }
        return PCCompareResults::Equal;
    }

    PCEqualsResults checkPrefixEquals(
        const N *n, uint32_t &level, const Key8 &start, const Key8 &end,
        bool &needRestart) {
        if (n->hasPrefix()) {
            // Optimistic prefix[]/childIndex[] read window (see
            // checkPrefixPessimistic).
            Key8 kt{};
            for (uint32_t i = 0; i < n->getPrefixLength(); ++i) {
                if (i == maxStoredPrefixLength) {
                    const std::int64_t anyKey = N::getAnyChildKey(n, needRestart);
                    if (needRestart) return PCEqualsResults::BothMatch;
                    kt = Key8::fromInt(anyKey);
                }
                uint8_t startLevel = (Key8::length > level) ? start[level] : 0;
                uint8_t endLevel = (Key8::length > level) ? end[level] : 255;

                uint8_t curKey = i >= maxStoredPrefixLength ? kt[level] : n->getPrefix()[i];
                if (curKey > startLevel && curKey < endLevel) {
                    return PCEqualsResults::Contained;
                } else if (curKey < startLevel || curKey > endLevel) {
                    return PCEqualsResults::NoMatch;
                }
                ++level;
            }
        }
        return PCEqualsResults::BothMatch;
    }

}  // namespace ARTPOOL_OLC
