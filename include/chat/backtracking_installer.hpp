#ifndef CHAT_BACKTRACKING_INSTALLER_HPP
#define CHAT_BACKTRACKING_INSTALLER_HPP

// Task 7D-3: the BacktrackingInstaller — the paper-baseline installer seam
// for the 7D CN install path.
//
// Paper-baseline semantics (bounded backtracking / skeleton jump): every
// install input is an ordered {key, value} Stable span — the A/B transport
// formats, the caller-TID branch and the loadKey indirection are gone; Base
// leaves hold only the inline pair. Each entry is installed through the
// prebuilt two-byte skeleton: the merge re-enters BELOW the two-level N256
// skeleton at the entry's two-byte anchor (the skeleton jump;
// InsertStartMode::PrebuiltTwoByteSkeleton in the production B1
// Tree::merge), and the below-anchor descent — leaf collisions and prefix
// splits included — is bounded by the remaining six key bytes (bounded
// backtracking). There is deliberately NO full previous-key LCP merge: each
// entry re-enters at its own anchor instead of resuming from the previous
// entry's descent path. This matches the CHAT_OLD reference semantics
// (CHAT_OLD/rtree/lib/ARTOLC/Tree.cpp Tree::merge restarts at level 2 for
// every key and keeps no cross-key LCP state).
//
// install() delegates to BaseLane::install, so the Task-2 two-phase contract
// (full InstallTask metadata/content validation BEFORE any tree mutation)
// and the exact InstallCounters provenance (include/chat/base_lane.hpp)
// apply verbatim. No ART mutation logic is duplicated here.

#include "chat/base_lane.hpp"
#include "chat/install_task.hpp"

namespace chat {

class BacktrackingInstaller {
public:
    BacktrackingInstaller() = default;

    // Installs the task's Stable span into the lane through the prebuilt
    // two-byte skeleton (see the file-level comment). Exactly the
    // BaseLane::install contract: same validation, same publication, same
    // counters.
    InstallCounters install(BaseLane& lane, const InstallTask& task,
                            std::uint32_t worker);
    InstallCounters install(BaseLane& lane, const InstallTask& task) {
        return install(lane, task, 0);
    }
};

}  // namespace chat

#endif  // CHAT_BACKTRACKING_INSTALLER_HPP
