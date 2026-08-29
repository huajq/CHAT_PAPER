#include "artpool_olc/ScanReader.h"

#include <atomic>
#include <chrono>
#include <cstring>

namespace ARTPOOL_OLC {

namespace {

constexpr std::size_t kMaxDepth = 16;
constexpr std::uint32_t kLightRetry = 8;
constexpr std::size_t kMaxDeferred = 16;
constexpr std::uint32_t kPrefixCap = 11;  // maxStoredPrefixLength (N.h)

struct ConflictSignal {};
struct RetryExhaustedSignal {};

inline std::uint8_t keyByte(std::uint64_t key, std::uint32_t level) {
    // Callers guarantee level < 8 via prefix-aware level accounting.
    return static_cast<std::uint8_t>(key >> ((7 - level) * 8));
}

inline bool isFrontierN256(const N *node) {
    return node->getType() == NTypes::N256 && node->getPrefixLength() == 0;
}

struct ChildItem {
    std::uint8_t byte;
    InlineChildSlot slot;
};

// An inline leaf that coexists with an internal child at the same routing
// byte of a small (N4/N16) node. Its position within the subtree's key
// stream is unknown, so it is merged by full key at emission time.
struct DeferredLeaf {
    std::uint8_t byte;
    std::uint64_t key;
    std::uint64_t value;
};

enum class ReadOutcome { Ok, Conflict };

struct NodeSnapshot {
    ChildItem items[256];
    unsigned itemCount = 0;
    DeferredLeaf deferred[kMaxDeferred];
    unsigned deferredCount = 0;
    std::uint32_t prefixLen = 0;
    uint8_t prefix[kPrefixCap];
    // The OLC version the snapshot was taken under (versioned tiers); 0
    // for frontier tiers, which carry no version and are never cached.
    std::uint64_t version = 0;
};


// Appends one run of equal-byte small-node entries to the snapshot.
// A run with an internal child yields exactly one item (the first
// internal; a second internal is a transient structural anomaly and is
// reported as a conflict); the run's leaves become deferred entries
// because their order against the subtree is by full key. A leaves-only
// run is emitted as leaf items ordered by full key.
ReadOutcome finishSmallRun(NodeSnapshot &snap, uint8_t byte,
                           const InlineChildSlot *leafSlots,
                           const uint64_t *leafKeys, unsigned leafCount,
                           const InlineChildSlot *firstInternal,
                           int internalCount) {
    if (internalCount > 1) return ReadOutcome::Conflict;
    if (internalCount == 1) {
        for (unsigned l = 0; l < leafCount; ++l) {
            if (snap.deferredCount == kMaxDeferred) return ReadOutcome::Conflict;
            snap.deferred[snap.deferredCount++] = DeferredLeaf{
                byte, leafKeys[l], leafSlots[l].decodeInlineLeaf().value};
        }
        snap.items[snap.itemCount++] = ChildItem{byte, *firstInternal};
        return ReadOutcome::Ok;
    }
    // leaves-only run: sort by full key (runs are tiny).
    unsigned order[16];
    if (leafCount > 16) return ReadOutcome::Conflict;
    for (unsigned l = 0; l < leafCount; ++l) order[l] = l;
    for (unsigned a = 1; a < leafCount; ++a) {
        const unsigned v = order[a];
        const uint64_t kv = leafKeys[v];
        int b = static_cast<int>(a) - 1;
        while (b >= 0 && leafKeys[order[b]] > kv) {
            order[b + 1] = order[b];
            --b;
        }
        order[b + 1] = v;
    }
    for (unsigned l = 0; l < leafCount; ++l) {
        snap.items[snap.itemCount++] = ChildItem{byte, leafSlots[order[l]]};
    }
    return ReadOutcome::Ok;
}

ReadOutcome snapshotChildren(const N *node, NodeSnapshot &snap,
                             bool needPrefix, std::uint8_t fromByte,
                             std::uint8_t endByte,
                             std::uint64_t seekTarget, std::uint32_t seekLevel,
                             bool seekActive, std::uint64_t endExclusive) {
    snap.itemCount = 0;
    snap.deferredCount = 0;
    snap.prefixLen = 0;
    const NTypes type = node->getType();

    if (isFrontierN256(node)) {
        // Frontier tiers carry no prefix: the byte window is computable
        // without any version window.
        if (seekActive) {
            fromByte = keyByte(seekTarget, seekLevel);
            endByte = endExclusive == ~std::uint64_t{0}
                          ? 255
                          : keyByte(endExclusive, seekLevel);
        }
        const N256 *n256 = static_cast<const N256 *>(node);
        for (unsigned b = fromByte; b <= endByte; ++b) {
            InlineChildSlot slot;
            bool ok = false;
            for (std::uint32_t retry = 0; retry < kLightRetry; ++retry) {
                slot = loadSlotLight(n256->children[b]);
                if (slot.kind() != SlotKind::Malformed) {
                    ok = true;
                    break;
                }
            }
            if (!ok) return ReadOutcome::Conflict;
            if (slot.kind() == SlotKind::Null) continue;
            snap.items[snap.itemCount++] =
                ChildItem{static_cast<std::uint8_t>(b), slot};
        }
        return ReadOutcome::Ok;
    }

    bool needRestart = false;
    const std::uint64_t v = node->readLockOrRestart(needRestart);
    if (needRestart) return ReadOutcome::Conflict;
    snap.version = v;

    ReadOutcome outcome = ReadOutcome::Ok;
    // The prefix bytes are only needed by the seek; the in-order walk
    // never compares them, so it skips the copy entirely.
    if (needPrefix) {
        snap.prefixLen = node->getPrefixLength();
        if (snap.prefixLen > 0) {
            const uint32_t n =
                snap.prefixLen > kPrefixCap ? kPrefixCap : snap.prefixLen;
            std::memcpy(snap.prefix, node->getPrefix(), n);
        }
    }
    {
        // Both window bounds come from the prefix length read INSIDE this
        // version window; an outside read could pair a stale length with
        // a newer snapshot and skip in-range items.
        const std::uint32_t bl = seekLevel + snap.prefixLen;
        if (seekActive) {
            fromByte = bl < 8 ? keyByte(seekTarget, bl) : 0;
        }
        endByte = endExclusive == ~std::uint64_t{0} || bl >= 8
                      ? 255
                      : keyByte(endExclusive, bl);
    }

    switch (type) {
        case NTypes::N4:
        case NTypes::N16: {
            const bool isN4 = (type == NTypes::N4);
            const unsigned cap = isN4 ? 4 : 16;
            const unsigned rawC =
                isN4 ? static_cast<const N4 *>(node)->countLoadRelaxed()
                     : static_cast<const N16 *>(node)->countLoadRelaxed();
            const unsigned c = rawC > cap ? cap : rawC;
            // Positional arrays are NOT byte-sorted (insertion order): the
            // previous 256-bucket scan was load-bearing for item order.
            // Collect the entries first, stable-sort the (at most 16) of
            // them by byte, then group equal-byte runs.
            struct SmallEntry {
                std::uint8_t byte;
                InlineChildSlot slot;
            };
            SmallEntry entries[16];
            unsigned entryCount = 0;
            for (unsigned i = 0; i < c && outcome == ReadOutcome::Ok; ++i) {
                const std::uint8_t b =
                    isN4 ? static_cast<const N4 *>(node)->keys[i]
                         : N16::flipSign(
                               static_cast<const N16 *>(node)->keys[i]);
                InlineChildSlot slot;
                bool ok = false;
                for (std::uint32_t retry = 0; retry < kLightRetry; ++retry) {
                    slot = isN4
                               ? loadSlotLight(
                                     static_cast<const N4 *>(node)->children[i])
                               : loadSlotLight(
                                     static_cast<const N16 *>(node)->children[i]);
                    if (slot.kind() != SlotKind::Malformed) {
                        ok = true;
                        break;
                    }
                }
                if (!ok) {
                    outcome = ReadOutcome::Conflict;
                    break;
                }
                entries[entryCount++] = SmallEntry{b, slot};
            }
            if (outcome != ReadOutcome::Ok) break;
            for (unsigned a = 1; a < entryCount; ++a) {
                const SmallEntry v = entries[a];
                int b = static_cast<int>(a) - 1;
                while (b >= 0 && entries[b].byte > v.byte) {
                    entries[b + 1] = entries[b];
                    --b;
                }
                entries[b + 1] = v;
            }
            {
                InlineChildSlot leafSlots[16];
                uint64_t leafKeys[16];
                unsigned leafCount = 0;
                InlineChildSlot firstInternal = InlineChildSlot::null();
                int internalCount = 0;
                std::uint8_t runByte = 0;
                bool runOpen = false;
                auto flushRun = [&]() -> bool {
                    if (!runOpen) return true;
                    const ReadOutcome r = finishSmallRun(
                        snap, runByte, leafSlots, leafKeys, leafCount,
                        &firstInternal, internalCount);
                    runOpen = false;
                    leafCount = 0;
                    internalCount = 0;
                    return r == ReadOutcome::Ok;
                };
                for (unsigned i = 0;
                     i < entryCount && outcome == ReadOutcome::Ok; ++i) {
                    const std::uint8_t b = entries[i].byte;
                    if (b < fromByte || b > endByte) continue;
                    const InlineChildSlot slot = entries[i].slot;
                    if (runOpen && b != runByte && !flushRun()) {
                        outcome = ReadOutcome::Conflict;
                        break;
                    }
                    if (!runOpen) {
                        runOpen = true;
                        runByte = b;
                    }
                    if (slot.kind() == SlotKind::InlineLeaf) {
                        if (leafCount == 16) {
                            outcome = ReadOutcome::Conflict;
                            break;
                        }
                        leafSlots[leafCount] = slot;
                        leafKeys[leafCount] = slot.decodeInlineLeaf().key;
                        ++leafCount;
                    } else if (slot.kind() == SlotKind::Internal) {
                        if (internalCount == 0) firstInternal = slot;
                        ++internalCount;
                    }
                    // Null slots carry no key and are skipped.
                }
                if (outcome == ReadOutcome::Ok && !flushRun()) {
                    outcome = ReadOutcome::Conflict;
                }
            }
            break;
        }
        case NTypes::N48: {
            const N48 *n48 = static_cast<const N48 *>(node);
            for (unsigned b = fromByte; b <= endByte; ++b) {
                const std::uint8_t idx = n48->childIndex[b];
                if (idx >= N48::emptyMarker) continue;  // empty and sentinel: never children[49]
                InlineChildSlot slot;
                bool ok = false;
                for (std::uint32_t retry = 0; retry < kLightRetry; ++retry) {
                    slot = loadSlotLight(n48->children[idx]);
                    if (slot.kind() != SlotKind::Malformed) {
                        ok = true;
                        break;
                    }
                }
                if (!ok) {
                    outcome = ReadOutcome::Conflict;
                    break;
                }
                snap.items[snap.itemCount++] =
                    ChildItem{static_cast<std::uint8_t>(b), slot};
            }
            break;
        }
        case NTypes::N256: {
            const N256 *n256 = static_cast<const N256 *>(node);
            for (unsigned b = fromByte; b <= endByte; ++b) {
                InlineChildSlot slot;
                bool ok = false;
                for (std::uint32_t retry = 0; retry < kLightRetry; ++retry) {
                    slot = loadSlotLight(n256->children[b]);
                    if (slot.kind() != SlotKind::Malformed) {
                        ok = true;
                        break;
                    }
                }
                if (!ok) {
                    outcome = ReadOutcome::Conflict;
                    break;
                }
                if (slot.kind() == SlotKind::Null) continue;
                snap.items[snap.itemCount++] =
                    ChildItem{static_cast<std::uint8_t>(b), slot};
            }
            break;
        }
    }

    node->readUnlockOrRestart(v, needRestart);
    if (needRestart) return ReadOutcome::Conflict;
    return outcome;
}

void fillStats(ScanStats *stats, long long seekNs, long long tCall0,
               std::uint64_t nodesVisited, std::uint64_t seeksUsed,
               long long tEnd) {
    stats->seekNs = static_cast<std::uint64_t>(seekNs);
    const long long total = tEnd - tCall0;
    stats->walkNs = static_cast<std::uint64_t>(
        total > seekNs ? total - seekNs : 0);
    stats->nodesVisited = nodesVisited;
    stats->seeksUsed = seeksUsed;
}

}  // namespace

// Resumable scan cursor engine: the same kernel as scanRange, with the
// scan state externalized into ScanCursor so a scheduler can advance
// several scans cooperatively within a work budget.
namespace {

using ARTPOOL_OLC::ScanCursor;
using ARTPOOL_OLC::ScanHeapLeaf;
using ARTPOOL_OLC::ScanStepStatus;

inline long long cursorNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline bool cursorAbort(const ScanCursor &cur) {
    return cur.abortFlag != nullptr &&
           cur.abortFlag->load(std::memory_order_relaxed);
}

void cursorFlushPending(ScanCursor &cur, LeafEntry *out,
                        std::size_t &stepOut, std::size_t outCapacity,
                        bool &limitHit) {
    if (!cur.hasPending) return;
    if (stepOut >= outCapacity) {
        limitHit = true;
        return;
    }
    out[stepOut++] = LeafEntry{cur.pKey, cur.pValue};
    cur.lastFinalKey = cur.pKey;
    cur.hasFinal = true;
    cur.hasPending = false;
}

void cursorEmitRaw(ScanCursor &cur, LeafEntry *out, std::size_t &stepOut,
                   std::size_t outCapacity, bool &limitHit,
                   std::uint64_t key, std::uint64_t value,
                   std::uint16_t leafDepth) {
    if (limitHit) return;
    if (cur.hasPending && key == cur.pKey) {
        // CSP-L authority per key: the shallower copy wins, then later mint.
        if (leafDepth <= cur.pDepth) {
            cur.pValue = value;
            cur.pDepth = leafDepth;
        }
        return;
    }
    cursorFlushPending(cur, out, stepOut, outCapacity, limitHit);
    if (limitHit) return;
    cur.hasPending = true;
    cur.pKey = key;
    cur.pValue = value;
    cur.pDepth = leafDepth;
}

void cursorHeapInsert(ScanCursor &cur, std::uint64_t key,
                      std::uint64_t value, std::uint16_t leafDepth) {
    if (cur.heapCount == ScanCursor::kMaxDeferred) throw ConflictSignal{};
    std::size_t i = cur.heapCount++;
    while (i > 0 && cur.heap[i - 1].key > key) {
        cur.heap[i] = cur.heap[i - 1];
        --i;
    }
    cur.heap[i] = ScanHeapLeaf{key, value, leafDepth};
}

void cursorHeapPopMin(ScanCursor &cur) {
    for (std::size_t i = 1; i < cur.heapCount; ++i) {
        cur.heap[i - 1] = cur.heap[i];
    }
    --cur.heapCount;
}

// Drains deferred keys in ascending order up to  (exclusive of the
// cap). The capHit flag never blocks this drain: deferred keys below
// endExclusive are owed to the range even after the cap fired; only
// deferred keys at or above it stop the drain.
void cursorFlushHeapLE(ScanCursor &cur, LeafEntry *out,
                       std::size_t &stepOut, std::size_t outCapacity,
                       bool &limitHit, bool &capHit, std::uint64_t key) {
    while (!limitHit && cur.heapCount != 0 && cur.heap[0].key <= key) {
        if (cur.heap[0].key >= cur.endExclusive) {
            capHit = true;
            break;
        }
        const ScanHeapLeaf d = cur.heap[0];
        cursorHeapPopMin(cur);
        cursorEmitRaw(cur, out, stepOut, outCapacity, limitHit, d.key,
                      d.value, d.depth);
    }
}

void cursorEmitTreeLeaf(ScanCursor &cur, LeafEntry *out,
                        std::size_t &stepOut, std::size_t outCapacity,
                        bool &limitHit, bool &capHit, std::uint64_t key,
                        std::uint64_t value, std::uint16_t leafDepth) {
    if (key >= cur.endExclusive) {
        capHit = true;
        return;
    }
    cursorFlushHeapLE(cur, out, stepOut, outCapacity, limitHit, capHit,
                      key);
    if (capHit) return;
    cursorEmitRaw(cur, out, stepOut, outCapacity, limitHit, key, value,
                  leafDepth);
}

void cursorDropHeapForReseek(ScanCursor &cur, LeafEntry *out,
                             std::size_t &stepOut, std::size_t outCapacity,
                             bool &limitHit, bool &capHit,
                             std::uint64_t t) {
    // Deferred keys below the resume point are due now; the rest are
    // dropped here and re-collected by the fresh descent.
    if (t > 0) {
        cursorFlushHeapLE(cur, out, stepOut, outCapacity, limitHit, capHit,
                          t - 1);
    }
    cur.heapCount = 0;
}

struct SeekTimer {
    ScanCursor &cur;
    const bool on;
    const long long t0;
    explicit SeekTimer(ScanCursor &c) : cur(c), on(c.stats != nullptr),
                                        t0(on ? cursorNowNs() : 0) {}
    ~SeekTimer() {
        if (on) {
            cur.stats->seekNs +=
                static_cast<std::uint64_t>(cursorNowNs() - t0);
        }
    }
};

void scanDescendTo(ScanCursor &cur, const Tree &tree, LeafEntry *out,
                   std::size_t &stepOut, std::size_t outCapacity,
                   bool &limitHit, bool &capHit, bool &aborted,
                   std::uint64_t target) {
    const SeekTimer seekTimer(cur);
    cur.depth = -1;
    std::uint32_t level = 0;
    const N *node = tree.rootNode();
    while (node != nullptr) {
        if (cursorAbort(cur)) {
            aborted = true;
            return;
        }
        NodeSnapshot snap;
        // The seek only consumes items at or above the branch byte, and
        // subtrees entirely beyond the cap are pruned before descending:
        // both window bounds are derived inside the version window from
        // the windowed prefix.
        if (snapshotChildren(node, snap, /*needPrefix=*/true,
                             /*fromByte=*/0, /*endByte=*/255, target, level,
                             /*seekActive=*/true, cur.endExclusive) ==
            ReadOutcome::Conflict) {
            throw ConflictSignal{};
        }
        ++cur.nodesVisited;
        if (snap.prefixLen > 0) {
            // The node's compressed prefix covers key bytes
            // [level, level + prefixLen); children branch at
            // level + prefixLen (never the stack depth).
            if (level + snap.prefixLen > 8) throw ConflictSignal{};
            bool mismatch = false;
            uint8_t pb = 0, tb = 0;
            for (std::uint32_t i = 0; i < snap.prefixLen; ++i) {
                pb = snap.prefix[i];
                tb = keyByte(target, level + i);
                if (pb != tb) {
                    mismatch = true;
                    break;
                }
            }
            if (mismatch) {
                if (pb < tb) {
                    // Every key in this subtree is below target: the
                    // parent frame already resumes past the branch byte
                    // that led here, so nothing here is owed to the scan.
                    return;
                }
                // Every key in this subtree is above target: the scan
                // resumes at the subtree's first key.
                if (cur.depth + 1 >= static_cast<int>(ScanCursor::kMaxDepth)) {
                    throw ConflictSignal{};
                }
                cur.stack[++cur.depth] = ScanFrame{node, 0, level};
                return;
            }
        }
        const std::uint32_t branchLevel = level + snap.prefixLen;
        if (branchLevel >= 8) {
            // The path consumes the whole key: only key == target can
            // live below. Emit it if present.
            for (unsigned i = 0; i < snap.itemCount; ++i) {
                if (snap.items[i].slot.kind() == SlotKind::InlineLeaf) {
                    const InlineLeaf lf =
                        snap.items[i].slot.decodeInlineLeaf();
                    if (lf.key == target) {
                        cursorHeapInsert(cur, lf.key, lf.value,
                                         static_cast<std::uint16_t>(
                                             cur.depth + 2));
                    }
                }
            }
            return;
        }
        const std::uint8_t kb = keyByte(target, branchLevel);
        unsigned i = 0;
        while (i < snap.itemCount && snap.items[i].byte < kb) ++i;
        bool descendInto = false;
        for (; i < snap.itemCount; ++i) {
            const uint8_t b = snap.items[i].byte;
            if (b > kb) {
                // The target's path is dead: everything from this item
                // on belongs to keys strictly above target, so the walk
                // owns it. Descending further with the target's branch
                // bytes would skip same-subtree keys that are still
                // above target (their bytes differ from the target's).
                cur.stack[++cur.depth] =
                    ScanFrame{node, static_cast<std::uint16_t>(b), level};
                return;
            }
            if (snap.items[i].slot.kind() == SlotKind::InlineLeaf) {
                const InlineLeaf lf =
                    snap.items[i].slot.decodeInlineLeaf();
                if (lf.key < target) continue;
                cursorHeapInsert(cur, lf.key, lf.value,
                                 static_cast<std::uint16_t>(cur.depth + 2));
                continue;
            }
            // Internal child at the target's own branch byte: the path
            // stays live. Activate same-byte deferred leaves whose key
            // is still relevant, then descend.
            for (unsigned dd = 0; dd < snap.deferredCount; ++dd) {
                if (snap.deferred[dd].byte == b &&
                    snap.deferred[dd].key >= target) {
                    cursorHeapInsert(cur, snap.deferred[dd].key,
                                     snap.deferred[dd].value,
                                     static_cast<std::uint16_t>(
                                         cur.depth + 2));
                }
            }
            if (cur.depth + 1 >= static_cast<int>(ScanCursor::kMaxDepth)) {
                throw ConflictSignal{};
            }
            cur.stack[++cur.depth] = ScanFrame{
                node, static_cast<std::uint16_t>(b + 1), level};
            node = static_cast<const N *>(
                snap.items[i].slot.decodeInternal());
            // Hide the next level's cache misses behind the loop
            // bookkeeping (prefix check, item scan): node header plus the
            // first slot lines (N4/N16 whole, N48 index, N256 head).
            const char *pfNode = reinterpret_cast<const char *>(node);
            __builtin_prefetch(pfNode, 0, 3);
            __builtin_prefetch(pfNode + 64, 0, 3);
            __builtin_prefetch(pfNode + 128, 0, 3);
            __builtin_prefetch(pfNode + 192, 0, 3);
            level = branchLevel + 1;
            descendInto = true;
            break;
        }
        if (descendInto) continue;
        // This node's items are exhausted; the parent frame already
        // resumes past the branch byte that led here.
        return;
    }
}

void scanReseek(ScanCursor &cur, const Tree &tree, LeafEntry *out,
                std::size_t &stepOut, std::size_t outCapacity,
                bool &limitHit, bool &capHit, bool &aborted) {
    for (;;) {
        if (cur.seeksLeft == 0) throw RetryExhaustedSignal{};
        --cur.seeksLeft;
        const std::uint64_t t = cur.hasPending
                                    ? cur.pKey
                                    : (cur.hasFinal ? cur.lastFinalKey + 1
                                                    : cur.seekStart);
        cur.hasPending = false;
        cursorDropHeapForReseek(cur, out, stepOut, outCapacity, limitHit,
                                capHit, t);
        try {
            scanDescendTo(cur, tree, out, stepOut, outCapacity, limitHit,
                          capHit, aborted, t);
            return;
        } catch (const ConflictSignal &) {
            // keep retrying within the seek budget
        }
    }
}

// Tentative output/emit state of one fused node visit. On any version
// conflict the visit is rolled back wholesale so no phantom output from
// the aborted visit survives; the reseek rebuilds heap and pending state
// from the resume key.
struct VisitState {
    std::size_t stepOut;
    std::size_t heapCount;
    bool hasPending;
    std::uint64_t pKey;
    std::uint64_t pValue;
    std::uint16_t pDepth;
    bool hasFinal;
    std::uint64_t lastFinalKey;
};

VisitState visitSave(const ScanCursor &cur, std::size_t stepOut) {
    return {stepOut, cur.heapCount, cur.hasPending, cur.pKey, cur.pValue,
            cur.pDepth, cur.hasFinal, cur.lastFinalKey};
}
void visitRollback(ScanCursor &cur, const VisitState &s,
                   std::size_t &stepOut) {
    stepOut = s.stepOut;
    cur.heapCount = s.heapCount;
    cur.hasPending = s.hasPending;
    cur.pKey = s.pKey;
    cur.pValue = s.pValue;
    cur.pDepth = s.pDepth;
    cur.hasFinal = s.hasFinal;
    cur.lastFinalKey = s.lastFinalKey;
}

InlineChildSlot lightSlot(const InlineChildSlot &slot, bool &ok) {
    for (std::uint32_t retry = 0; retry < kLightRetry; ++retry) {
        const InlineChildSlot s = loadSlotLight(slot);
        if (s.kind() != SlotKind::Malformed) {
            ok = true;
            return s;
        }
    }
    ok = false;
    return InlineChildSlot::null();
}

// One walk iteration: consume the top node's raw slots directly from the
// resume byte under a single per-visit version window (no snapshot
// materialization, no parent re-enumeration). Returns true when the walk
// is finished (depth < 0).
bool scanWalkOnce(ScanCursor &cur, const Tree &tree, LeafEntry *out,
                  std::size_t &stepOut, std::size_t outCapacity,
                  bool &limitHit, bool &capHit, bool &aborted) {
    if (cur.depth < 0) {
        cursorFlushHeapLE(cur, out, stepOut, outCapacity, limitHit, capHit,
                          ~std::uint64_t{0});
        return true;
    }
    ScanFrame &top = cur.stack[cur.depth];
    const N *node = top.node;
    const bool frontier = isFrontierN256(node);

    // Return-from-child validation: the frame version recorded when we
    // descended must still hold; a changed layout forces a reseek.
    bool needRestart = false;
    std::uint64_t v = 0;
    if (!frontier) {
        v = node->readLockOrRestart(needRestart);
        if (needRestart || (top.version != 0 && v != top.version)) {
            scanReseek(cur, tree, out, stepOut, outCapacity, limitHit,
                       capHit, aborted);
            return cur.depth < 0;
        }
    }
    ++cur.nodesVisited;
    const VisitState saved = visitSave(cur, stepOut);
    // Identical window math to snapshotChildren (walk prefixLen == 0).
    const std::uint8_t endByte =
        cur.endExclusive == ~std::uint64_t{0} || top.level >= 8
            ? 255
            : keyByte(cur.endExclusive, top.level);
    bool conflict = false;
    bool descended = false;

    // Consumes one internal child at byte b after closing the parent
    // window; sets conflict when the walk must be restarted instead.
    auto descendInto = [&](const N *child, std::uint8_t b) {
        if (!frontier) {
            node->readUnlockOrRestart(v, needRestart);
            if (needRestart) {
                conflict = true;
                return;
            }
        }
        if (cur.depth + 1 >= static_cast<int>(ScanCursor::kMaxDepth)) {
            conflict = true;
            return;
        }
        top.version = v;
        top.nextByte = static_cast<std::uint16_t>(b + 1);
        cur.stack[cur.depth + 1] =
            ScanFrame{child, 0, top.level + 1, /*version=*/0};
        ++cur.depth;
        descended = true;
        const char *pf = reinterpret_cast<const char *>(child);
        __builtin_prefetch(pf, 0, 3);
        __builtin_prefetch(pf + 64, 0, 3);
        __builtin_prefetch(pf + 128, 0, 3);
        __builtin_prefetch(pf + 192, 0, 3);
    };
    auto emitLeaf = [&](const InlineLeaf &lf, std::uint8_t b) {
        cursorEmitTreeLeaf(cur, out, stepOut, outCapacity, limitHit, capHit,
                           lf.key, lf.value,
                           static_cast<std::uint16_t>(cur.depth + 2));
        top.nextByte = static_cast<std::uint16_t>(b + 1);
    };

    // nextByte stays a uint16: 256 is the exhausted sentinel. Truncating
    // it to 255 would re-consume the last byte (and re-descend forever).
    const unsigned fromByte = top.nextByte;
    const NTypes ntype = node->getType();
    if (ntype == NTypes::N256) {
        const N256 *n256 = static_cast<const N256 *>(node);
        for (unsigned b = fromByte; b <= endByte && !limitHit; ++b) {
            bool ok = false;
            const InlineChildSlot slot = lightSlot(n256->children[b], ok);
            if (!ok) {
                conflict = true;
                break;
            }
            if (slot.kind() == SlotKind::Null) continue;
            if (slot.kind() == SlotKind::InlineLeaf) {
                emitLeaf(slot.decodeInlineLeaf(), static_cast<std::uint8_t>(b));
                continue;
            }
            top.nextByte = static_cast<std::uint16_t>(b + 1);
            descendInto(static_cast<const N *>(slot.decodeInternal()),
                        static_cast<std::uint8_t>(b));
            break;
        }
    } else if (ntype == NTypes::N48) {
        const N48 *n48 = static_cast<const N48 *>(node);
        for (unsigned b = fromByte; b <= endByte && !limitHit; ++b) {
            const std::uint8_t idx = n48->childIndex[b];
            if (idx >= N48::emptyMarker) continue;
            bool ok = false;
            const InlineChildSlot slot = lightSlot(n48->children[idx], ok);
            if (!ok) {
                conflict = true;
                break;
            }
            if (slot.kind() == SlotKind::Null) continue;
            if (slot.kind() == SlotKind::InlineLeaf) {
                emitLeaf(slot.decodeInlineLeaf(), static_cast<std::uint8_t>(b));
                continue;
            }
            top.nextByte = static_cast<std::uint16_t>(b + 1);
            descendInto(static_cast<const N *>(slot.decodeInternal()),
                        static_cast<std::uint8_t>(b));
            break;
        }
    } else {
        // N4/N16: the first visit collects the positional (insertion-
        // order) entries and stable-sorts them by byte into the frame;
        // return visits re-validate and continue from smallPos, so the
        // collect+sort is paid once per node per scan, not per visit.
        if (top.smallCount == 0) {
            const unsigned count = node->getCount();
            unsigned ec = 0;
            for (unsigned q = 0; q < count && ec < 16; ++q) {
                const std::uint8_t bq =
                    ntype == NTypes::N4
                        ? static_cast<const N4 *>(node)->keys[q]
                        : N16::flipSign(
                              static_cast<const N16 *>(node)->keys[q]);
                bool ok = false;
                const InlineChildSlot slot =
                    lightSlot(ntype == NTypes::N4
                                  ? static_cast<const N4 *>(node)->children[q]
                                  : static_cast<const N16 *>(node)->children[q],
                              ok);
                if (!ok) {
                    conflict = true;
                    break;
                }
                if (slot.kind() == SlotKind::Null) continue;
                top.smallBytes[ec] = bq;
                top.smallSlots[ec] = slot;
                ++ec;
            }
            for (unsigned a = 1; a < ec && !conflict; ++a) {
                const std::uint8_t vb = top.smallBytes[a];
                const InlineChildSlot vs = top.smallSlots[a];
                int bb = static_cast<int>(a) - 1;
                while (bb >= 0 && top.smallBytes[bb] > vb) {
                    top.smallBytes[bb + 1] = top.smallBytes[bb];
                    top.smallSlots[bb + 1] = top.smallSlots[bb];
                    --bb;
                }
                top.smallBytes[bb + 1] = vb;
                top.smallSlots[bb + 1] = vs;
            }
            top.smallCount = static_cast<std::uint8_t>(ec);
            unsigned sp = 0;
            while (sp < ec && top.smallBytes[sp] < fromByte) ++sp;
            top.smallPos = static_cast<std::uint8_t>(sp);
        }
        while (top.smallPos < top.smallCount && !limitHit && !conflict) {
            const std::uint8_t b = top.smallBytes[top.smallPos];
            if (b > endByte) break;
            InlineChildSlot leafSlots[16];
            std::uint64_t leafKeys[16];
            unsigned leafCount = 0;
            InlineChildSlot internalSlot = InlineChildSlot::null();
            bool hasInternal = false;
            unsigned r = top.smallPos;
            for (; r < top.smallCount && top.smallBytes[r] == b; ++r) {
                if (top.smallSlots[r].kind() == SlotKind::InlineLeaf) {
                    if (leafCount >= 16) {
                        conflict = true;
                        break;
                    }
                    leafSlots[leafCount] = top.smallSlots[r];
                    leafKeys[leafCount] =
                        top.smallSlots[r].decodeInlineLeaf().key;
                    ++leafCount;
                } else if (top.smallSlots[r].kind() == SlotKind::Internal) {
                    if (hasInternal) {
                        conflict = true;
                        break;
                    }
                    hasInternal = true;
                    internalSlot = top.smallSlots[r];
                }
            }
            if (conflict) break;
            top.smallPos = static_cast<std::uint8_t>(r);
            if (hasInternal) {
                for (unsigned l = 0; l < leafCount; ++l) {
                    if (cur.heapCount >= ScanCursor::kMaxDeferred) {
                        conflict = true;
                        break;
                    }
                    cursorHeapInsert(
                        cur, leafKeys[l],
                        leafSlots[l].decodeInlineLeaf().value,
                        static_cast<std::uint16_t>(cur.depth + 2));
                }
                if (conflict) break;
                top.nextByte = static_cast<std::uint16_t>(b + 1);
                descendInto(
                    static_cast<const N *>(internalSlot.decodeInternal()),
                    b);
                break;
            }
            unsigned order[16];
            for (unsigned l = 0; l < leafCount; ++l) order[l] = l;
            for (unsigned a = 1; a < leafCount; ++a) {
                const unsigned ov = order[a];
                const std::uint64_t kv = leafKeys[ov];
                int bb = static_cast<int>(a) - 1;
                while (bb >= 0 && leafKeys[order[bb]] > kv) {
                    order[bb + 1] = order[bb];
                    --bb;
                }
                order[bb + 1] = ov;
            }
            for (unsigned l = 0; l < leafCount && !limitHit; ++l) {
                emitLeaf(leafSlots[order[l]].decodeInlineLeaf(), b);
            }
        }
    }

    if (conflict) {
        visitRollback(cur, saved, stepOut);
        scanReseek(cur, tree, out, stepOut, outCapacity, limitHit, capHit,
                   aborted);
        return cur.depth < 0;
    }
    if (descended) return cur.depth < 0;
    // Node exhausted: close the window, then pop the frame.
    if (!frontier) {
        node->readUnlockOrRestart(v, needRestart);
        if (needRestart) {
            scanReseek(cur, tree, out, stepOut, outCapacity, limitHit,
                       capHit, aborted);
            return cur.depth < 0;
        }
    }
    --cur.depth;
    return cur.depth < 0;
}

}  // namespace

void beginScan(ScanCursor &cursor, const Tree &tree,
               std::uint64_t startInclusive, std::uint64_t endExclusive,
               const std::atomic<bool> *abortFlag,
               std::uint32_t seekBudget, ScanStats *stats) {
    cursor = ScanCursor{};
    cursor.seekStart = startInclusive;
    cursor.endExclusive = endExclusive;
    cursor.abortFlag = abortFlag;
    cursor.seeksLeft = seekBudget;
    cursor.stats = stats;
}

ScanStepStatus stepScan(ScanCursor &cursor, const Tree &tree,
                        LeafEntry *out, std::size_t outCapacity,
                        std::size_t workBudget) {
    std::size_t stepOut = 0;
    bool limitHit = false;
    bool capHit = false;
    bool aborted = false;
    const std::size_t budget = workBudget == 0 ? 1 : workBudget;
    const std::uint64_t nodesAtStart = cursor.nodesVisited;

    try {
        if (!cursor.started) {
            cursor.started = true;
            for (;;) {
                try {
                    scanDescendTo(cursor, tree, out, stepOut, outCapacity,
                                  limitHit, capHit, aborted,
                                  cursor.seekStart);
                    break;
                } catch (const ConflictSignal &) {
                    if (cursor.seeksLeft == 0) throw RetryExhaustedSignal{};
                    --cursor.seeksLeft;
                }
            }
        }
        while (!limitHit && !capHit && !aborted &&
               cursor.nodesVisited - nodesAtStart < budget) {
            if (scanWalkOnce(cursor, tree, out, stepOut, outCapacity,
                             limitHit, capHit, aborted)) {
                break;
            }
        }
    } catch (const RetryExhaustedSignal &) {
        cursor.emitted += stepOut;
        cursor.resumeKey = cursor.hasPending
                               ? cursor.pKey
                               : (cursor.hasFinal ? cursor.lastFinalKey + 1
                                                  : cursor.seekStart);
        return ScanStepStatus::RetryExhausted;
    }

    if (aborted) {
        if (stepOut < outCapacity) {
            cursorFlushPending(cursor, out, stepOut, outCapacity, limitHit);
        }
        cursor.emitted += stepOut;
        cursor.resumeKey = cursor.hasPending
                               ? cursor.pKey
                               : (cursor.hasFinal ? cursor.lastFinalKey + 1
                                                  : cursor.seekStart);
        return ScanStepStatus::Aborted;
    }
    if (capHit) {
        // The pending key is always below endExclusive here: emit it when
        // there is room; otherwise it becomes the resume point.
        if (stepOut < outCapacity) {
            cursorFlushPending(cursor, out, stepOut, outCapacity, limitHit);
        }
        cursor.emitted += stepOut;
        cursor.resumeKey = cursor.hasPending ? cursor.pKey
                                             : cursor.endExclusive;
        return ScanStepStatus::RangeEnd;
    }
    if (cursor.depth < 0) {
        // The tree ran out: flush any pending key if there is room;
        // hitting the capacity boundary here is PageFull at pKey, not
        // TreeEnd.
        cursorFlushPending(cursor, out, stepOut, outCapacity, limitHit);
        cursor.emitted += stepOut;
        if (limitHit) {
            cursor.resumeKey = cursor.pKey;
            return ScanStepStatus::PageFull;
        }
        cursor.resumeKey = 0;
        return ScanStepStatus::TreeEnd;
    }
    if (limitHit) {
        cursor.emitted += stepOut;
        cursor.resumeKey = cursor.pKey;
        return ScanStepStatus::PageFull;
    }
    cursor.emitted += stepOut;
    return ScanStepStatus::Yielded;
}

ScanResult scanRange(const Tree &tree, std::uint64_t startInclusive,
                     LeafEntry *out, std::size_t capacity,
                     std::uint32_t maxSeeks, ScanStats *stats,
                     std::uint64_t endExclusive,
                     const std::atomic<bool> *abortFlag) {
    ScanResult result;
    if (out == nullptr || capacity == 0) {
        result.status = ScanStatus::Complete;
        return result;
    }

    ScanCursor cursor;
    beginScan(cursor, tree, startInclusive, endExclusive, abortFlag,
              maxSeeks, stats);

    const bool kTimed = (stats != nullptr);
    const long long tCall0 = kTimed ? cursorNowNs() : 0;

    ScanStepStatus status;
    for (;;) {
        status = stepScan(cursor, tree, out + cursor.emitted,
                          capacity - cursor.emitted, ~std::size_t{0});
        if (status != ScanStepStatus::Yielded) break;
    }

    result.count = cursor.emitted;
    switch (status) {
        case ScanStepStatus::TreeEnd:
            result.status = ScanStatus::Complete;
            result.resumeKey = 0;
            break;
        case ScanStepStatus::PageFull:
        case ScanStepStatus::RangeEnd:
            result.status = ScanStatus::LimitReached;
            result.resumeKey = cursor.resumeKey;
            break;
        case ScanStepStatus::RetryExhausted:
            result.status = ScanStatus::RetryExhausted;
            result.resumeKey = cursor.resumeKey;
            break;
        case ScanStepStatus::Aborted:
            result.status = ScanStatus::LimitReached;
            result.resumeKey = cursor.resumeKey;
            break;
        case ScanStepStatus::Yielded:
            break;  // unreachable: the driver never yields
    }
    if (kTimed) {
        fillStats(stats, stats->seekNs, tCall0, cursor.nodesVisited,
                  maxSeeks - cursor.seeksLeft, cursorNowNs());
    }
    return result;
}

}  // namespace ARTPOOL_OLC
