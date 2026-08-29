#ifndef CHAT_NODE_ALLOCATOR_HPP
#define CHAT_NODE_ALLOCATOR_HPP

#include "chat/numa_arena.hpp"

#include <cstddef>
#include <memory>
#include <cstdint>

namespace chat {

class NodeAllocator {
public:
    using Binding = NumaArena::Binding;

    explicit NodeAllocator(NumaArenaConfig config)
        : owned_(std::make_unique<NumaArena>(config)) {}
    // Non-owning mode: references an externally owned arena (the WN arena
    // pool); owned_ stays null and frees nothing. Every method dispatches
    // to the effective arena.
    explicit NodeAllocator(NumaArena* external) noexcept
        : external_(external) {}

    NumaArena& effective() noexcept { return external_ != nullptr ? *external_ : *owned_; }
    const NumaArena& effective() const noexcept {
        return external_ != nullptr ? *external_ : *owned_;
    }
    NumaArena* externalArena() noexcept { return external_; }

    Binding bindPrebuild(std::uint32_t partition = 0) {
        return effective().bindPrebuild(partition);
    }
    Binding bindWorker(std::uint32_t worker) { return effective().bindWorker(worker); }
    bool isBoundWorker(std::uint32_t worker) const noexcept {
        return effective().isBoundWorker(worker);
    }
    using SavedBinding = NumaArena::SavedBinding;
    static SavedBinding saveCurrentBinding() noexcept {
        return NumaArena::saveCurrentBinding();
    }
    static void restoreCurrentBinding(SavedBinding saved) noexcept {
        NumaArena::restoreCurrentBinding(saved);
    }
    static void unbindCurrent() noexcept { NumaArena::unbindCurrent(); }
    void bindWorkerPersistent(std::uint32_t worker) { effective().bindWorkerPersistent(worker); }

    void* allocateNode(std::size_t size, std::size_t alignment) {
        return effective().allocate(size, alignment);
    }
    void* allocateOwned(std::size_t size, std::size_t alignment);
    void releaseOwned(void* address, std::size_t size,
                      std::size_t alignment) noexcept;

    ArenaStats stats() const { return effective().stats(); }
    int numaNode() const noexcept { return effective().numaNode(); }
    const std::byte* baseAddress() const noexcept { return effective().baseAddress(); }

private:
    std::unique_ptr<NumaArena> owned_;
    NumaArena* external_ = nullptr;
};

}  // namespace chat

#endif  // CHAT_NODE_ALLOCATOR_HPP
