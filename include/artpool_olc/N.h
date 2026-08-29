// Production ART node layouts. Every child array carries 16-byte
// InlineChildSlot values (include/artpool_olc/InlineChildSlot.h): the OLC
// lock/version word, prefix handling, node type dispatch, and grow/shrink
// structural transformations are unchanged from the 8-byte tagged-pointer
// era; only the child-slot representation differs.
//
// Slot usage contract (enforced by InlineChildSlot.h):
//   * internal child  -> InlineChildSlot::encodeInternal(node): first is the
//     canonical untagged N* and second == 0.
//   * inline leaf     -> InlineChildSlot::encodeInlineLeaf(key, value):
//     first is kLeafKeyTag | key (key < kLeafKeyTag), second is the complete
//     std::uint64_t value, stored verbatim.
//   * empty/removed   -> InlineChildSlot::null(): both words are written.
//
// Concurrency contract (the same OLC protocol the tree has always used):
//   * Writers may only store slot words while holding the node's WRITE lock,
//     via storeSlotRelaxed (two relaxed atomic 8-byte stores). x86-64 has no
//     single-instruction 16-byte store (short of cmpxchg16b) and the tree
//     never relies on one.
//   * Readers load both slot words via loadSlotRelaxed (two relaxed atomic
//     8-byte loads) and MUST validate the containing node's version
//     (checkOrRestart/readUnlockOrRestart) before classifying or decoding
//     the snapshot. If validation passes, no writer held the lock between
//     the version reads, so the two words are a consistent snapshot; if a
//     writer raced the reads, the version comparison fails and the reader
//     restarts. A torn slot snapshot is therefore never acted upon. The
//     per-word atomics remove the C++ data race; the version validation
//     supplies whole-snapshot consistency.

#ifndef ARTPOOL_OPTIMISTIC_LOCK_COUPLING_N_H
#define ARTPOOL_OPTIMISTIC_LOCK_COUPLING_N_H

#include <assert.h>
#include <stdint.h>
#include <string.h>

#include <atomic>
#include <tuple>

#include "artpool_olc/InlineChildSlot.h"

namespace ARTPOOL_OLC {

    enum class NTypes : uint8_t {
        N4 = 0,
        N16 = 1,
        N48 = 2,
        N256 = 3
    };

    static constexpr uint32_t maxStoredPrefixLength = 11;

    using Prefix = uint8_t[maxStoredPrefixLength];

    // Context-aware allocator view used by the node mutation dispatch. It is
    // passed by value and does not add state to any ART node.
    struct PoolAllocator {
        void *context = nullptr;
        void *(*allocate)(void *, size_t, size_t alignment) = nullptr;

        void *operator()(size_t size, size_t alignment) const {
            return allocate(context, size, alignment);
        }
    };

    class N {
    protected:
        N(NTypes type, const uint8_t *prefix, uint32_t prefixLength) {
            setType(type);
            setPrefix(prefix, prefixLength);
        }

        N(const N &) = delete;

        N(N &&) = delete;

        static constexpr uint64_t obsoleteBit = uint64_t{1};
        static constexpr uint64_t lockBit = uint64_t{1} << 1;
        static constexpr uint64_t initialVersion = uint64_t{1} << 2;
        static constexpr uint64_t typeShift = 62;
        // 2b type, 60b version, 1b lock, 1b obsolete.
        std::atomic<uint64_t> typeVersionLockObsolete{initialVersion};
        // version 1, unlocked, not obsolete
        // CSP-L D4 packed metadata word (one 32-bit atomic domain):
        //   bits 0..4   prefix length (8-byte keys bound it to ~8)
        //   bits 5..12  child count (N48 position over-bump is bounded by
        //               capacity plus the claimant thread count)
        //   bits 13..20 in-flight mutation registrations (upsert and
        //               lock-free leaf split; bounded by the thread count)
        //   bit  21     frozen (set by a grow SMO before it drains/copies)
        // All fields share one atomic word so an SMO freeze is totally
        // ordered with every admission; every update uses CAS or bit-op
        // semantics that cannot clobber a concurrent field. Packing also
        // restores the 24-byte base header (and with it the N4 child
        // cache-line layout) that a separate 32-bit admission word had
        // widened to 32.
        std::atomic<uint32_t> metaAdmission{0};

        static constexpr uint32_t metaPrefixLenMask = 0x1Fu;
        static constexpr uint32_t admissionCountShift = 5;
        static constexpr uint32_t admissionCountMask = 0xFFu << admissionCountShift;
        static constexpr uint32_t admissionCountUnit = 1u << admissionCountShift;
        static constexpr uint32_t admissionInflightShift = 13;
        static constexpr uint32_t admissionInflightUnit = 1u << admissionInflightShift;
        static constexpr uint32_t admissionInflightMask = 0xFFu << admissionInflightShift;
        static constexpr uint32_t admissionFrozenBit = 1u << 21;

    public:
        // Occupancy reads for the active write path and lookups. Relaxed by
        // contract - callers pair it with the slot publication order (see
        // insertActive). Returns only the count bits.
        uint32_t countLoadRelaxed() const noexcept {
            return (metaAdmission.load(std::memory_order_relaxed) &
                    admissionCountMask) >> admissionCountShift;
        }
        // N48 slot-position allocation (not an admission): losers abandon
        // positions, so callers clamp to capacity. Returns the count bits
        // of the pre-increment word.
        uint32_t countFetchAddRelaxed(uint32_t d) noexcept {
            return (metaAdmission.fetch_add(d << admissionCountShift,
                                            std::memory_order_relaxed) &
                    admissionCountMask) >> admissionCountShift;
        }
        // Single-writer count bump preserving the control bits WITHOUT any
        // LOCK'd RMW: the caller guarantees exclusivity (private/unpublished
        // node, or the node write lock held), so load+store suffices and
        // readers clamp. Returns the pre-increment count (the position).
        uint32_t countBumpSingleWriter() noexcept {
            const uint32_t old = metaAdmission.load(std::memory_order_relaxed);
            const uint32_t cnt = (old & admissionCountMask) + admissionCountUnit;
            metaAdmission.store((old & ~admissionCountMask) |
                                (cnt & admissionCountMask),
                                std::memory_order_relaxed);
            return (old & admissionCountMask) >> admissionCountShift;
        }
        // Plain single-writer count store (structural merge): the writer is
        // exclusive, so no arbitration RMW is required; readers clamp.
        void countStoreRelaxed(uint8_t v) noexcept {
            const uint32_t old = metaAdmission.load(std::memory_order_relaxed);
            metaAdmission.store(
                (old & ~admissionCountMask) |
                    (static_cast<uint32_t>(v) << admissionCountShift),
                std::memory_order_release);
        }
        // Active append admission (D4): claim a unique index unless frozen.
        // The frozen check and the increment are one atomic RMW, so a grow
        // freeze is totally ordered with every claim.
        bool claimAppendAdmission(uint32_t &idxOut) noexcept {
#ifdef CHAT_CSP_DISABLE
            // P3 unsafe performance upper bound: plain claim, no freeze gate.
            idxOut = (metaAdmission.fetch_add(admissionCountUnit,
                                              std::memory_order_relaxed) &
                      admissionCountMask) >> admissionCountShift;
            return true;
#else
            uint32_t w = metaAdmission.load(std::memory_order_relaxed);
            for (;;) {
                if (w & admissionFrozenBit) return false;
                if (metaAdmission.compare_exchange_weak(
                        w, w + admissionCountUnit, std::memory_order_relaxed,
                        std::memory_order_relaxed)) {
                    idxOut = (w & admissionCountMask) >> admissionCountShift;
                    return true;
                }
            }
#endif
        }
        // Upsert / lock-free leaf-split admission (D4): a grow SMO waits
        // for every registered mutation before copying.
        bool registerMutationAdmission() noexcept {
#ifdef CHAT_CSP_DISABLE
            return true;
#else
            uint32_t w = metaAdmission.load(std::memory_order_relaxed);
            for (;;) {
                if (w & admissionFrozenBit) return false;
                if (metaAdmission.compare_exchange_weak(
                        w, w + admissionInflightUnit,
                        std::memory_order_relaxed,
                        std::memory_order_relaxed)) {
                    return true;
                }
            }
#endif
        }
        void deregisterMutationAdmission() noexcept {
#ifndef CHAT_CSP_DISABLE
            // Release: the mutation publication is ordered before the
            // deregistration, so a grower observing inflight==0 with
            // acquire sees every published mutation.
            metaAdmission.fetch_sub(admissionInflightUnit,
                                    std::memory_order_release);
#endif
        }
        // Grow SMO (under the node write lock): freeze new admissions, then
        // the caller drains claimed slots / live sentinels / registrations.
        void freezeAdmissions() noexcept {
#ifndef CHAT_CSP_DISABLE
            metaAdmission.fetch_or(admissionFrozenBit,
                                   std::memory_order_relaxed);
#endif
        }
        // Defensive: a grow abort (parent CAS lost) must not leave the
        // live node frozen. Unreachable by analysis; kept as hygiene.
        void unfreezeAdmissions() noexcept {
            metaAdmission.fetch_and(~admissionFrozenBit,
                                    std::memory_order_relaxed);
        }
        bool admissionsInflightZero() const noexcept {
#ifdef CHAT_CSP_DISABLE
            return true;
#else
            return (metaAdmission.load(std::memory_order_relaxed) &
                    admissionInflightMask) == 0;
#endif
        }
        // Prefix-length access: plain masked loads for readers; CAS loop
        // for the SMO writer so a concurrent admission RMW is never
        // clobbered (and vice versa).
        uint32_t prefixLengthLoad() const noexcept {
            return metaAdmission.load(std::memory_order_relaxed) &
                   metaPrefixLenMask;
        }
        void setPrefixLength(uint32_t len) noexcept {
            uint32_t w = metaAdmission.load(std::memory_order_relaxed);
            while (!metaAdmission.compare_exchange_weak(
                    w, (w & ~metaPrefixLenMask) | (len & metaPrefixLenMask),
                    std::memory_order_relaxed, std::memory_order_relaxed)) {
            }
        }

    protected:
        Prefix prefix;

        void setType(NTypes type);

        static uint64_t convertTypeToVersion(NTypes type);

    public:
        NTypes getType() const;

        uint32_t getCount() const;

        static bool isLocked(uint64_t version);

#if CHAT_ARTPOOL_TESTING
        bool mutationLockedForTesting() const noexcept {
            return isLocked(typeVersionLockObsolete.load(std::memory_order_acquire));
        }
        bool mutationObsoleteForTesting() const noexcept {
            return isObsolete(typeVersionLockObsolete.load(std::memory_order_acquire));
        }
        void setMutationLockForTesting(bool locked) noexcept {
            uint64_t version = typeVersionLockObsolete.load(std::memory_order_relaxed);
            if (locked) {
                version |= lockBit;
            } else {
                version &= ~lockBit;
            }
            typeVersionLockObsolete.store(version, std::memory_order_release);
        }
#endif

        // Plain single-writer lock/unlock for the structural merge: the
        // subtree is writer-exclusive, so the CAS arbitration of
        // writeLockOrRestart is unnecessary; the version discipline seen by
        // readers (odd during mutation, even+2 after) is unchanged.
        void writeLockPlain() noexcept {
            typeVersionLockObsolete.store(
                typeVersionLockObsolete.load(std::memory_order_relaxed) + lockBit,
                std::memory_order_release);
        }
        void writeUnlockPlain() noexcept {
            typeVersionLockObsolete.store(
                typeVersionLockObsolete.load(std::memory_order_relaxed) + lockBit,
                std::memory_order_release);
        }

        void writeLockOrRestart(bool &needRestart);

        void upgradeToWriteLockOrRestart(uint64_t &version, bool &needRestart);

        void writeUnlock();

        uint64_t readLockOrRestart(bool &needRestart) const;

        /**
         * returns true if node hasn't been changed in between
         */
        void checkOrRestart(uint64_t startRead, bool &needRestart) const;
        void readUnlockOrRestart(uint64_t startRead, bool &needRestart) const;

        static bool isObsolete(uint64_t version);

        /**
         * can only be called when node is locked
         */
        void writeUnlockObsolete() {
            const uint64_t lockedVersion =
                typeVersionLockObsolete.load(std::memory_order_relaxed);
            assert(isLocked(lockedVersion));
            typeVersionLockObsolete.store(
                (lockedVersion + lockBit) | obsoleteBit,
                std::memory_order_release);
        }

        // Slot-aware child dispatch. getChildSlot snapshots both slot words
        // with the relaxed atomic word helpers; callers must validate the
        // node's version before using the snapshot (see the concurrency
        // contract above).
        static InlineChildSlot getChildSlot(const uint8_t k, const N *node);

        static void insertAndUnlock(N *node, uint64_t v, N *parentNode,
                                    uint64_t parentVersion, uint8_t keyParent,
                                    uint8_t key, InlineChildSlot val,
                                    bool &needRestart,
                                    const PoolAllocator &poolAllocator);

        static bool change(N *node, uint8_t key, InlineChildSlot val);

        static void removeChild(N *node, uint8_t key);

        static void removeAndUnlock(N *node, uint64_t v, uint8_t key, N *parentNode,
                                    uint64_t parentVersion, uint8_t keyParent,
                                    bool &needRestart,
                                    const PoolAllocator &poolAllocator);

        bool hasPrefix() const;

        const uint8_t *getPrefix() const;

        void setPrefix(const uint8_t *prefix, uint32_t length);

        void addPrefixBefore(N *node, uint8_t key);

        uint32_t getPrefixLength() const;

        static InlineChildSlot getAnyChildSlot(const N *n);

        // Walks down to any inline leaf and returns its materialized key; the
        // OLC read protocol (lock/validate per level) matches the rest of the
        // tree. Used by the prefix-check family when a stored prefix is
        // truncated and the full key must be consulted.
        static std::int64_t getAnyChildKey(const N *n, bool &needRestart);

        static void deleteNode(N *node);

        static std::tuple<InlineChildSlot, uint8_t> getSecondChild(N *node,
                                                                   uint8_t k);

        template <typename curN, typename biggerN>
        static void insertGrow(curN *n, uint64_t v, N *parentNode,
                               uint64_t parentVersion, uint8_t keyParent,
                               uint8_t key, InlineChildSlot val,
                               bool &needRestart,
                               const PoolAllocator &poolAllocator);

        template<typename curN, typename smallerN>
        static void removeAndShrink(curN *n, uint64_t v, N *parentNode,
                                    uint64_t parentVersion, uint8_t keyParent,
                                    uint8_t key, bool &needRestart,
                                    const PoolAllocator &poolAllocator);

        static uint64_t getChildren(const N *node, uint8_t start, uint8_t end,
                                    std::tuple<uint8_t, InlineChildSlot> children[],
                                    uint32_t &childrenCount);
    };

    class alignas(64) N4 : public N {
    public:
        uint8_t keys[4];
        InlineChildSlot children[4]{};

    public:
        N4(const uint8_t *prefix, uint32_t prefixLength) : N(NTypes::N4, prefix,
                                                                             prefixLength) { }

        void insert(uint8_t key, InlineChildSlot slot);

        template<class NODE>
        void copyTo(NODE *n) const;

        bool change(uint8_t key, InlineChildSlot val);

        InlineChildSlot getChild(const uint8_t k) const;

        void remove(uint8_t k);

        InlineChildSlot getAnyChild() const;

        bool isFull() const;

        bool isUnderfull() const;

        std::tuple<InlineChildSlot, uint8_t> getSecondChild(const uint8_t key) const;

        uint64_t getChildren(uint8_t start, uint8_t end,
                             std::tuple<uint8_t, InlineChildSlot> *&children,
                             uint32_t &childrenCount) const;
    };

    class alignas(64) N16 : public N {
    public:
        uint8_t keys[16];
        InlineChildSlot children[16];

        static uint8_t flipSign(uint8_t keyByte) {
            // Flip the sign bit, enables signed SSE comparison of unsigned values, used by Node16
            return keyByte ^ 128;
        }

        static inline unsigned ctz(uint16_t x) {
            // Count trailing zeros, only defined for x>0
#ifdef __GNUC__
            return __builtin_ctz(x);
#else
            // Adapted from Hacker's Delight
   unsigned n=1;
   if ((x&0xFF)==0) {n+=8; x=x>>8;}
   if ((x&0x0F)==0) {n+=4; x=x>>4;}
   if ((x&0x03)==0) {n+=2; x=x>>2;}
   return n-(x&1);
#endif
        }

        const InlineChildSlot *getChildPos(const uint8_t k) const;

    public:
        N16(const uint8_t *prefix, uint32_t prefixLength) : N(NTypes::N16, prefix,
                                                                              prefixLength) {
            memset(keys, 0, sizeof(keys));
            for (auto &child : children) {
                child = InlineChildSlot::null();
            }
        }

        void insert(uint8_t key, InlineChildSlot slot);

        template<class NODE>
        void copyTo(NODE *n) const;

        bool change(uint8_t key, InlineChildSlot val);

        InlineChildSlot getChild(const uint8_t k) const;

        void remove(uint8_t k);

        InlineChildSlot getAnyChild() const;

        bool isFull() const;

        bool isUnderfull() const;

        uint64_t getChildren(uint8_t start, uint8_t end,
                             std::tuple<uint8_t, InlineChildSlot> *&children,
                             uint32_t &childrenCount) const;
    };

    class alignas(64) N48 : public N {
    public:
        uint8_t childIndex[256];
        InlineChildSlot children[48];
    public:
        static const uint8_t emptyMarker = 48;

        N48(const uint8_t *prefix, uint32_t prefixLength) : N(NTypes::N48, prefix,
                                                                              prefixLength) {
            memset(childIndex, emptyMarker, sizeof(childIndex));
            for (auto &child : children) {
                child = InlineChildSlot::null();
            }
        }

        void insert(uint8_t key, InlineChildSlot slot);

        template<class NODE>
        void copyTo(NODE *n) const;

        bool change(uint8_t key, InlineChildSlot val);

        InlineChildSlot getChild(const uint8_t k) const;

        void remove(uint8_t k);

        InlineChildSlot getAnyChild() const;

        bool isFull() const;

        bool isUnderfull() const;

        uint64_t getChildren(uint8_t start, uint8_t end,
                             std::tuple<uint8_t, InlineChildSlot> *&children,
                             uint32_t &childrenCount) const;
    };

    class alignas(64) N256 : public N {
    public:
        InlineChildSlot children[256];
        // Exact child count, kept outside the shared 8-bit base count (Task
        // 6B-3): the 8-bit count would wrap at 256 children. The base class
        // 8-bit count is not maintained for N256.
        std::atomic<uint16_t> exactCount{0};

    public:
        N256(const uint8_t *prefix, uint32_t prefixLength) : N(NTypes::N256, prefix,
                                                                               prefixLength) {
            for (auto &child : children) {
                child = InlineChildSlot::null();
            }
        }

        void insert(uint8_t key, InlineChildSlot val);

        template<class NODE>
        void copyTo(NODE *n) const;

        bool change(uint8_t key, InlineChildSlot n);

        InlineChildSlot getChild(const uint8_t k) const;

        void remove(uint8_t k);

        InlineChildSlot getAnyChild() const;

        bool isFull() const;

        bool isUnderfull() const;

        uint16_t getCountN256() const {
            return exactCount.load(std::memory_order_relaxed);
        }

        uint64_t getChildren(uint8_t start, uint8_t end,
                             std::tuple<uint8_t, InlineChildSlot> *&children,
                             uint32_t &childrenCount) const;
    };

    // Hot node dispatch must be visible at each call site: an out-of-line
    // dispatcher would add one call per tree level. Defined in the header to
    // keep `inline` ODR-correct.
    inline InlineChildSlot N::getChildSlot(const uint8_t k, const N *node) {
        switch (node->getType()) {
            case NTypes::N4:
                return static_cast<const N4 *>(node)->getChild(k);
            case NTypes::N16:
                return static_cast<const N16 *>(node)->getChild(k);
            case NTypes::N48:
                return static_cast<const N48 *>(node)->getChild(k);
            case NTypes::N256:
                return static_cast<const N256 *>(node)->getChild(k);
        }
        assert(false);
        __builtin_unreachable();
    }
}

namespace ARTPOOL_OLC::detail {
    // Internal RAII guard for a write-locked node (Task 6B-2). Destruction
    // releases the write lock unless dismiss() was called. Guards are created
    // parent-first so stack unwinding on an allocation failure unlocks the
    // child before the parent. Not part of the public API.
    class WriteUnlockGuard {
    public:
        explicit WriteUnlockGuard(N *node) : node(node) {}
        WriteUnlockGuard(const WriteUnlockGuard &) = delete;
        WriteUnlockGuard &operator=(const WriteUnlockGuard &) = delete;
        ~WriteUnlockGuard() {
            if (node != nullptr) {
                node->writeUnlock();
            }
        }
        void dismiss() { node = nullptr; }
    private:
        N *node;
    };
}

namespace ARTPOOL_OLC {
    // Snapshot layout locks. The base N keeps the 24-byte lock/prefix/meta
    // header (the D4 fields are packed into the single 32-bit meta word);
    // every children array is 16-byte InlineChildSlot, so all node types
    // grow relative to the 8-byte-slot layouts (64/192/704/2112).
    static_assert(sizeof(N) == 24 && alignof(N) == 8, "N layout changed");
    static_assert(sizeof(N4) == 128 && alignof(N4) == 64, "N4 layout changed");
    static_assert(sizeof(N16) == 320 && alignof(N16) == 64, "N16 layout changed");
    static_assert(sizeof(N48) == 1088 && alignof(N48) == 64, "N48 layout changed");
    static_assert(sizeof(N256) == 4160 && alignof(N256) == 64, "N256 layout changed");
}
#endif //ARTPOOL_OPTIMISTIC_LOCK_COUPLING_N_H
