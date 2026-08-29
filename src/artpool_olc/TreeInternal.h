// Internal helpers shared by the tree translation units. Key8 is the fixed
// 8-byte big-endian key view the tree uses internally (the public API takes
// int64_t keys directly); the prefix-check functions operate on Key8 and
// resolve overlong stored prefixes through the materialized inline-leaf keys.
// Not part of the public API.

#ifndef ARTPOOL_OLC_TREE_INTERNAL_H
#define ARTPOOL_OLC_TREE_INTERNAL_H

#include <assert.h>
#include <emmintrin.h>
#include <sched.h>
#include <stdint.h>
#include <string.h>

#include "artpool_olc/N.h"

namespace ARTPOOL_OLC {

    // Fixed-length 8-byte big-endian encoding of a non-negative int64 key.
    // For keys in [0, INT64_MAX] the big-endian byte order equals the numeric
    // order, so byte-wise ART traversal matches int64 ordering exactly.
    struct Key8 {
        static constexpr uint32_t length = 8;
        uint8_t data[length];

        static Key8 fromInt(std::int64_t key) {
            assert(key >= 0);
            const uint64_t bigEndian = __builtin_bswap64(static_cast<uint64_t>(key));
            Key8 k;
            memcpy(k.data, &bigEndian, sizeof(bigEndian));
            return k;
        }

        std::int64_t toInt() const {
            uint64_t bigEndian;
            memcpy(&bigEndian, data, sizeof(bigEndian));
            return static_cast<std::int64_t>(__builtin_bswap64(bigEndian));
        }

        uint8_t operator[](std::size_t i) const {
            assert(i < length);
            return data[i];
        }

        bool operator==(const Key8 &other) const {
            return memcmp(data, other.data, length) == 0;
        }
    };

    enum class CheckPrefixResult : uint8_t {
        Match,
        NoMatch,
        OptimisticMatch
    };

    enum class CheckPrefixPessimisticResult : uint8_t {
        Match,
        NoMatch,
    };

    enum class PCCompareResults : uint8_t {
        Smaller,
        Equal,
        Bigger,
    };

    enum class PCEqualsResults : uint8_t {
        BothMatch,
        Contained,
        NoMatch
    };

    // The checkPrefix* family. The long-prefix fallback consults the
    // materialized inline-leaf key via N::getAnyChildKey(n) when prefix bytes
    // past maxStoredPrefixLength are needed. Defined in TreeLookup.cpp.
    CheckPrefixResult checkPrefix(const N *n, const Key8 &k, uint32_t &level);

    CheckPrefixPessimisticResult checkPrefixPessimistic(
        N *n, const Key8 &k, uint32_t &level, uint8_t &nonMatchingKey,
        Prefix &nonMatchingPrefix, bool &needRestart);

    PCCompareResults checkPrefixCompare(const N *n, const Key8 &k,
                                        uint8_t fillKey, uint32_t &level,
                                        bool &needRestart);

    PCEqualsResults checkPrefixEquals(const N *n, uint32_t &level,
                                      const Key8 &start, const Key8 &end,
                                      bool &needRestart);

}  // namespace ARTPOOL_OLC

namespace ARTPOOL_OLC::detail {

    inline void retryBackoff(int count) {
        if (count > 3) {
            sched_yield();
        } else {
            _mm_pause();
        }
    }

}  // namespace ARTPOOL_OLC::detail

#endif  // ARTPOOL_OLC_TREE_INTERNAL_H
