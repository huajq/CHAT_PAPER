#ifndef CHAT_INSTALL_TASK_HPP
#define CHAT_INSTALL_TASK_HPP

// Task 7D-1: the WN -> CN install handoff unit.
//
// An InstallTask is the ONLY thing a working node hands to a cooperative
// node through the bounded SPSC ring: an immutable FlushBatch handle (kept
// alive by the shared_ptr for exactly as long as any consumer holds the
// task), the index of the Stable to install, and strongly-typed
// routing/ordering metadata. It deliberately carries NO entry vectors, no
// raw ART node pointers, no payload pointers, no owner tokens and no TID
// transport; there is no per-entry allocation anywhere in the handoff.
//
// The transport never validates, corrects or enriches these fields. The CN
// side detects a wrong-generation (or wrong-shard/CN/anchor, or stale
// stable_index) task by plain caller-side value comparison against
// batch->generation() and batch->stables()[stable_index] before installing;
// a task whose metadata disagrees with its batch must be rejected by the
// consumer, never repaired.
//
// `sequence` orders the tasks of one producer; `epoch` distinguishes
// handoff windows (e.g. successive rotations) that reuse sequence numbers.

#include "chat/stable.hpp"

#include <cstdint>
#include <memory>

namespace chat {

struct InstallTask {
    std::shared_ptr<const FlushBatch> batch;
    std::uint32_t stable_index{};
    GenerationId generation{};
    ShardId shard{};
    CooperativeNodeId cooperative_node{};
    ArtAnchor anchor{};
    std::uint64_t sequence{};
    std::uint64_t epoch{};
};

}  // namespace chat

#endif  // CHAT_INSTALL_TASK_HPP
