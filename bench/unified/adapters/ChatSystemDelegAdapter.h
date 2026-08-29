// chat-sys-deleg: ChatSystemAdapter plus the delegated (coroutine) Base
// read path, mirroring the paired driver READ phase (Task 1.8 shape):
// one DelegatedReader per WN, 3 coroutines x 32-key mailbox per worker,
// CN-side interleave 8 (code constant in cooperative_node.cpp), the same
// 288 persistent CN consumers serving installs, merges and read mailboxes.
// The engine detects readBatch() at compile time and consumes each
// claimed op chunk through it; load-phase chunks carry no reads and
// degenerate to the plain write path.
#pragma once

#include "../Driver.h"
#include "ChatSystemAdapter.h"

#include <cstdint>
#include <string>

namespace unified_bench {

class ChatSystemDelegAdapter : public ChatSystemAdapter {
public:
    static constexpr const char* kName = "chat-sys-deleg";

    ChatSystemDelegAdapter(std::string variant, ChatSystemConfig config);

    // Consumes one claimed op chunk: Read ops are batched through the
    // DelegatedReader (96-key waves = coroutinesPerWorker x batchCapacity);
    // non-read ops take the plain write path. When hist is non-null, every
    // 16th wave is timed and its wall time recorded once per key in the
    // wave (single-key completion = the mailbox wave the key rode in).
    std::uint64_t readBatch(const Op* ops, std::uint64_t count, ThreadCtx& ctx,
                            LatencyHistogram* hist, bool owned = false);
    std::uint64_t executeOwnedBatch(const Op* ops, std::uint64_t count,
                                    ThreadCtx& ctx, LatencyHistogram* hist);
    std::uint64_t readOwnedKeys(const std::int64_t* keys, std::uint64_t count,
                                ThreadCtx& ctx, LatencyHistogram* hist);

};

}  // namespace unified_bench
