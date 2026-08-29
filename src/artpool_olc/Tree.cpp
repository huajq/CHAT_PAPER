// Production tree construction, destruction and arena allocation. The
// callback surface carries no key callback (slots materialize their keys);
// the owned-storage pair backs the direct-node table.

#include <new>
#include <stdexcept>

#include "artpool_olc/N.h"
#include "artpool_olc/Tree.h"

namespace ARTPOOL_OLC {

    Tree::Tree(TreeCallbacks callbacks)
        : callbacks_(callbacks), root_(new N256(nullptr, 0)) {
        if (callbacks_.allocate == nullptr) {
            N::deleteNode(root_);
            throw std::invalid_argument("TreeCallbacks.allocate must not be null");
        }
        if ((callbacks_.allocateOwned == nullptr) !=
            (callbacks_.deallocateOwned == nullptr)) {
            N::deleteNode(root_);
            throw std::invalid_argument(
                "TreeCallbacks owned allocation callbacks must be supplied together");
        }
    }

    Tree::~Tree() {
        releaseDirectNodes(directNodes_, directNodesOwnership_);
        directNodes_ = nullptr;
        directNodesOwnership_ = DirectNodesOwnership::None;
        // Non-root nodes belong to the external arena and are reclaimed in
        // bulk after global quiescence; only the heap root is deleted here.
        // A borrowed skeleton root belongs to its pool and is never deleted.
        if (root_ != nullptr && !rootBorrowed_) {
            N::deleteNode(root_);
        }
    }

    void Tree::adoptSkeleton(N *root, std::atomic<N *> *table,
                             const N256 *flatAnchors) {
        releaseDirectNodes(directNodes_, directNodesOwnership_);
        directNodes_ = table;
        directNodesOwnership_ = DirectNodesOwnership::None;
        if (root_ != nullptr && !rootBorrowed_) {
            N::deleteNode(root_);
        }
        root_ = root;
        rootBorrowed_ = true;
        flatAnchorBase_ = flatAnchors;
    }

    void Tree::detachSkeleton() noexcept {
        root_ = nullptr;
        rootBorrowed_ = false;
        directNodes_ = nullptr;
        directNodesOwnership_ = DirectNodesOwnership::None;
        flatAnchorBase_ = nullptr;
    }

    void Tree::releaseDirectNodes(std::atomic<N *> *nodes,
                                  DirectNodesOwnership ownership) noexcept {
        if (nodes == nullptr) {
            return;
        }
        if (ownership == DirectNodesOwnership::CallbackOwned) {
            callbacks_.deallocateOwned(callbacks_.context, nodes, directNodeBytes,
                                       alignof(std::atomic<N *>));
        }
    }

    void *Tree::allocateNode(std::size_t size, std::size_t alignment) const {
        void *result = callbacks_.allocate(callbacks_.context, size, alignment);
        if (result == nullptr) {
            throw std::bad_alloc();
        }
        return result;
    }

}  // namespace ARTPOOL_OLC
