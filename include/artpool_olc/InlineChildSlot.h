// Production ART child slot: the 16-byte InlineChildSlot representation.
// Every child slot in the production nodes is one InlineChildSlot that is
// either null, an internal child pointer, or an inline leaf materializing
// {key, value} directly in the slot. The value is a complete
// std::uint64_t: it is never a TID, never a pointer, never a payload
// address, and no slot operation masks, tags, or validates it. A leaf slot
// never points at a per-entry record, never requires a second per-entry
// allocation, and never converts a value to a pointer; slot storage is
// released in bulk with the node arena.
//
// Encoding contract:
//   null:          first == 0 && second == 0
//   internal:      first == canonical untagged node pointer, second == 0
//   inline leaf:   first == kLeafKeyTag | key  (key < kLeafKeyTag, the
//                  non-negative 63-bit domain),
//                  second == value (any 64-bit pattern, including zero,
//                  bit63-set values, and UINT64_MAX)
// Every other bit pattern is malformed: kind() classifies it as Malformed,
// isValid() rejects it, and the encode/decode entry points assert the
// contract in debug builds. Validation predicates are provided separately so
// rejection is testable without tripping asserts.

#ifndef ARTPOOL_OLC_INLINE_CHILD_SLOT_H
#define ARTPOOL_OLC_INLINE_CHILD_SLOT_H

#include <atomic>
#include "MergeBreakdown.h"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ARTPOOL_OLC {

    // The complete 64-bit leaf payload stored in the second slot word. A
    // Value is opaque to the tree: it is not a TID, pointer, or payload
    // address, and no tree operation interprets, masks, or tags it.
    using Value = std::uint64_t;

    // Inline-leaf marker in `first`: bit63 tags the key word. Keeping the
    // tag out of `second` leaves the value its full 64-bit range; the key
    // domain is therefore the non-negative 63-bit integers
    // (key < kLeafKeyTag).
    inline constexpr std::uint64_t kLeafKeyTag = std::uint64_t{1} << 63;

    // The node types are alignas(64) and the node arenas are 64-byte aligned,
    // so a valid internal child pointer is always 64-byte aligned.
    inline constexpr std::uintptr_t kNodeAlignment = 64;

    // x86-64 user-space pointers under 4-level paging are canonical below
    // 2^47 (bits 63..47 clear). This deliberately rejects the kernel half and
    // any sign-extension garbage, and implies the "no leaf tag on internal
    // pointer" contract (bit63 clear). LA57 5-level user addresses above
    // 2^47 are outside this contract; the build gate already restricts the
    // project to x86-64 Linux.
    inline constexpr std::uintptr_t kMaxCanonicalUserAddress =
        (std::uintptr_t{1} << 47) - 1;

    enum class SlotKind : std::uint8_t {
        Null,
        Internal,
        InlineLeaf,
        Malformed,
    };

    // An inline leaf decoded from a slot: the caller key (below the leaf
    // tag) and the complete caller value, both returned verbatim as integers
    // (never as pointers).
    struct InlineLeaf {
        std::uint64_t key;
        Value value;
    };

    struct alignas(16) InlineChildSlot {
        std::uint64_t first;
        std::uint64_t second;

        static InlineChildSlot null() noexcept { return {}; }

        // Argument validation for the encoders, exposed so callers and tests
        // can reject malformed values without tripping the debug asserts.
        static bool isValidInternalPointer(const void *node) noexcept {
            const auto address = reinterpret_cast<std::uintptr_t>(node);
            return address != 0 && address % kNodeAlignment == 0 &&
                   address <= kMaxCanonicalUserAddress;
        }

        // The key must stay below the leaf tag (bit63 clear). The value is a
        // complete uint64_t and needs no validation: every bit pattern,
        // including zero and bit63-set values, is legal.
        static bool isValidInlineLeaf(std::uint64_t key, Value) noexcept {
            return key < kLeafKeyTag;
        }

        // `node` must be a canonical, 64-aligned, untagged internal node
        // pointer.
        static InlineChildSlot encodeInternal(const void *node) noexcept {
            assert(isValidInternalPointer(node));
            return {static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(node)),
                    std::uint64_t{0}};
        }

        // `key` must be below kLeafKeyTag (bit63 clear). The value is stored
        // verbatim in the second word and is never masked, tagged, or
        // reinterpreted as an address.
        static InlineChildSlot encodeInlineLeaf(std::uint64_t key,
                                                Value value) noexcept {
            assert(isValidInlineLeaf(key, value));
            return {kLeafKeyTag | key, value};
        }

        // Structural classification of the raw bit pattern. Any bit63-set
        // first word is an inline leaf regardless of second, because the
        // value domain is unrestricted: {kLeafKeyTag, 0} is the valid leaf
        // storing key 0 / value 0, distinct from the all-zero null. A
        // bit63-clear first paired with a nonzero second is malformed: an
        // untagged pointer/key word paired with junk.
        SlotKind kind() const noexcept {
            if ((first & kLeafKeyTag) != 0) {
                return SlotKind::InlineLeaf;
            }
            if (second == 0) {
                return first == 0 ? SlotKind::Null : SlotKind::Internal;
            }
            return SlotKind::Malformed;
        }

        // Full contract check on the raw bit pattern: kind plus canonical /
        // alignment rules for internal pointers, without any assert side
        // effects. Every inline leaf bit pattern is valid: kind() already
        // guarantees the stored key is below the tag, and the value word
        // accepts all 2^64 patterns.
        bool isValid() const noexcept {
            switch (kind()) {
                case SlotKind::Null:
                    return true;
                case SlotKind::Internal:
                    return first != 0 && first % kNodeAlignment == 0 &&
                           first <= kMaxCanonicalUserAddress;
                case SlotKind::InlineLeaf:
                    return true;
                case SlotKind::Malformed:
                    return false;
            }
            return false;
        }

        // Decoders assert the kind and the full contract in debug builds.
        void *decodeInternal() const noexcept {
            assert(kind() == SlotKind::Internal && isValid());
            return reinterpret_cast<void *>(static_cast<std::uintptr_t>(first));
        }

        InlineLeaf decodeInlineLeaf() const noexcept {
            assert(kind() == SlotKind::InlineLeaf && isValid());
            return InlineLeaf{first & ~kLeafKeyTag, second};
        }

        std::uint64_t inlineLeafKey() const noexcept {
            return decodeInlineLeaf().key;
        }

        Value inlineLeafValue() const noexcept {
            return decodeInlineLeaf().value;
        }

        bool operator==(const InlineChildSlot &) const = default;
    };

    static_assert(sizeof(InlineChildSlot) == 16,
                  "child slots are exactly 16 bytes");
    static_assert(alignof(InlineChildSlot) == 16,
                  "child slots are 16-byte aligned");

    // Shared-slot word access (b1-kv Task 2). A child slot stored in a live
    // node is shared mutable state: writers replace it while holding the
    // containing node's OLC write lock; readers snapshot it optimistically
    // and validate the node version before decoding. Every shared access
    // goes through these two helpers, which implement each 64-bit word with
    // a lock-free atomic (std::atomic_ref, relaxed): the per-word atomics
    // remove the C++ data race, while the OLC version validation around the
    // pair supplies whole-snapshot consistency. No std::atomic<__int128> /
    // CMPXCHG16B is used or needed. Readers must load the node version, load
    // both words, re-validate the version, and only then classify or decode;
    // writers store both words under the node write lock before publishing
    // the new version. Local, unpublished slot values stay trivially
    // copyable aggregates — these helpers are only for slots stored in
    // (possibly shared) nodes.
    inline InlineChildSlot loadSlotRelaxed(
        const InlineChildSlot &slot) noexcept {
        return InlineChildSlot{
            std::atomic_ref<const std::uint64_t>(slot.first)
                .load(std::memory_order_relaxed),
            std::atomic_ref<const std::uint64_t>(slot.second)
                .load(std::memory_order_relaxed)};
    }

    inline void storeSlotRelaxed(InlineChildSlot &slot,
                                 InlineChildSlot value) noexcept {
        std::atomic_ref<std::uint64_t>(slot.first)
            .store(value.first, std::memory_order_relaxed);
        std::atomic_ref<std::uint64_t>(slot.second)
            .store(value.second, std::memory_order_relaxed);
    }

    // Tear-free 16-byte snapshot for slots that are republished by
    // whole-slot CAS (the lock-free skeleton tiers of the active write
    // path) and are therefore read WITHOUT any node-version validation.
    // Two ordered 64-bit loads can tear against a concurrent cmpxchg16b
    // (a Null->InlineLeaf publish observed as {0, value}, which kind()
    // reports as Malformed and which a descent would misroute into
    // decodeInternal). NOTE: a 16-byte MOVDQA is NOT a substitute - the
    // compiler may scalarize it, and the ISA does not guarantee its
    // atomicity. Instead: take two ordered 64-bit snapshots; when both
    // agree and are well-formed, the slot provably passed through that
    // state (any intervening CAS would have changed one of the words).
    // On disagreement or a malformed snapshot, fall back to a
    // cmpxchg16b read (expected == desired == 0: an atomic whole-slot
    // read, a no-op write when the slot is already {0,0}), which also
    // guarantees forward progress.
    inline InlineChildSlot loadSlotAtomic(
        const InlineChildSlot &slot) noexcept {
        const InlineChildSlot a = loadSlotRelaxed(slot);
        if (a.isValid()) {
            const InlineChildSlot b = loadSlotRelaxed(slot);
            if (a.first == b.first && a.second == b.second) {
                return a;
            }
        }
        using u128 = unsigned __int128;
        const u128 cur = __sync_val_compare_and_swap(
            reinterpret_cast<u128 *>(
                const_cast<InlineChildSlot *>(&slot)),
            u128{0}, u128{0});
        InlineChildSlot out;
        std::memcpy(&out, &cur, 16);
        return out;
    }

    // Lightweight tear-safe read for slots published by whole-slot CAS on
    // the lock-free skeleton tiers (read hot path). Internal and Null
    // slots carry all their information in the first word (encodeInternal
    // keeps second == 0), so one aligned 64-bit load is inherently
    // tear-free. Leaf slots need both words: re-read the first word to
    // detect a concurrent republication; a changed first word is handed
    // back reclassified so the caller restarts like a version failure.
    // This avoids loadSlotAtomic's double snapshot (4 loads) and its LOCK
    // cmpxchg16b slow path on every frontier hop. Frontier slots are only
    // ever published by whole-slot CAS, so they are always well-formed.
    inline InlineChildSlot loadSlotLight(
        const InlineChildSlot &slot) noexcept {
        // kind()/isValid() read second for any non-leaf first word, so the
        // slot must start fully initialized (previously second was read
        // uninitialized here and in the retry loop: UB, flagged by review).
        InlineChildSlot out = InlineChildSlot::null();
        out.first = std::atomic_ref<const std::uint64_t>(slot.first)
                        .load(std::memory_order_relaxed);
        if (!out.isValid() || out.kind() != SlotKind::InlineLeaf) {
            out.second = 0;
            return out;
        }
        for (;;) {
            const std::uint64_t second =
                std::atomic_ref<const std::uint64_t>(slot.second)
                    .load(std::memory_order_relaxed);
            const std::uint64_t first2 =
                std::atomic_ref<const std::uint64_t>(slot.first)
                    .load(std::memory_order_relaxed);
            if (first2 == out.first) {
                out.second = second;
                return out;
            }
            out.first = first2;
            if (!out.isValid() || out.kind() != SlotKind::InlineLeaf) {
                out.second = 0;
                return out;
            }
        }
    }

    // Whole-slot cmpxchg16b. On failure the expected snapshot is refreshed with the
    // current value for the retry (the __sync_val builtin returns the
    // current value; the bool variant would not write it back).
    inline bool slotCas(InlineChildSlot &slot, InlineChildSlot &expected,
                        const InlineChildSlot &desired) noexcept {
        mbdLocked();
        mbdLockSlotCas();
        static_assert(sizeof(InlineChildSlot) == 16);
        using u128 = unsigned __int128;
        u128 exp128;
        std::memcpy(&exp128, &expected, 16);
        u128 des128;
        std::memcpy(&des128, &desired, 16);
        const u128 cur = __sync_val_compare_and_swap(
            reinterpret_cast<u128 *>(&slot), exp128, des128);
        const bool ok = (cur == exp128);
        if (!ok) mbdCasRetry();
        std::memcpy(&expected, ok ? &exp128 : &cur, 16);
        return ok;
    }

    // The helpers require lock-free 64-bit word atomics (guaranteed on the
    // supported x86-64 Linux target) and naturally aligned words: the slot
    // is 16-byte aligned with `second` at offset 8, so both words satisfy
    // the atomic word alignment.
    static_assert(std::atomic_ref<std::uint64_t>::is_always_lock_free,
                  "shared slot words require lock-free 64-bit atomics");
    static_assert(
        alignof(InlineChildSlot) %
                std::atomic_ref<std::uint64_t>::required_alignment ==
            0,
        "the first slot word must satisfy the atomic word alignment");
    static_assert(
        offsetof(InlineChildSlot, second) %
                std::atomic_ref<std::uint64_t>::required_alignment ==
            0,
        "the second slot word must satisfy the atomic word alignment");

}  // namespace ARTPOOL_OLC

#endif  // ARTPOOL_OLC_INLINE_CHILD_SLOT_H
