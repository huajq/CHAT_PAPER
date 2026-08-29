// Task 7D-3: BacktrackingInstaller — see include/chat/backtracking_installer.hpp
// for the paper-baseline contract (skeleton jump + bounded backtracking, no
// full previous-key LCP).

#include "chat/backtracking_installer.hpp"

namespace chat {

InstallCounters BacktrackingInstaller::install(BaseLane& lane,
                                               const InstallTask& task,
                                               std::uint32_t worker) {
    // The paper-baseline skeleton jump / bounded backtracking install IS the
    // production B1 Tree::merge contract (InsertStartMode::
    // PrebuiltTwoByteSkeleton), and BaseLane::install supplies the Task-2
    // two-phase validation and the exact InstallCounters. Delegating keeps a
    // single ART mutation path.
    return lane.install(task, worker);
}

}  // namespace chat
