#include "ChatAdapter.h"

#include "chat/node_allocator.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace unified_bench {
namespace {

// Same balanced-prebuild budget as bench/artpool_benchmark_driver.hpp:
// 128 x 256 third-level N256 nodes, plus a 1 MiB headroom that covers the
// 128 second-level nodes.
constexpr std::uint64_t kPrebuildPoolBytes =
    128ull * 256ull * ((sizeof(ARTPOOL_OLC::N256) + 63) & ~std::uint64_t{63});
constexpr std::uint64_t kPrebuildHeadroom = 1ull << 20;

}  // namespace

void* ChatAdapter::allocateCb(void* context, std::size_t size,
                              std::size_t alignment) {
    ChatAdapter* self = static_cast<ChatAdapter*>(context);
    if (self == nullptr || self->allocator_ == nullptr) {
        throw std::runtime_error("chat arena callback has no active allocator");
    }
    return self->allocator_->allocateNode(size, alignment);
}

void* ChatAdapter::allocateOwnedCb(void* context, std::size_t size,
                                   std::size_t alignment) {
    ChatAdapter* self = static_cast<ChatAdapter*>(context);
    if (self == nullptr || self->allocator_ == nullptr) {
        throw std::runtime_error("chat owned callback has no active allocator");
    }
    return self->allocator_->allocateOwned(size, alignment);
}

void ChatAdapter::deallocateOwnedCb(void* context, void* address,
                                    std::size_t size, std::size_t alignment) {
    ChatAdapter* self = static_cast<ChatAdapter*>(context);
    if (self != nullptr && self->allocator_ != nullptr) {
        self->allocator_->releaseOwned(address, size, alignment);
    }
}

ChatAdapter::ChatAdapter(std::string variant, std::uint64_t poolBytes,
                         int numaNode, std::uint32_t threads)
    : variant_(std::move(variant)) {
    const std::uint64_t prebuildBytes = kPrebuildPoolBytes + kPrebuildHeadroom;
    const std::uint64_t capacity =
        std::max<std::uint64_t>(poolBytes, prebuildBytes + (256ull << 20));
    allocator_ = std::make_unique<chat::NodeAllocator>(chat::NumaArenaConfig{
        numaNode, static_cast<std::size_t>(capacity),
        static_cast<std::size_t>(prebuildBytes), threads});
    tree_ = std::make_unique<ARTPOOL_OLC::Tree>(ARTPOOL_OLC::TreeCallbacks{
        this, &ChatAdapter::allocateCb, &ChatAdapter::allocateOwnedCb,
        &ChatAdapter::deallocateOwnedCb});
    tree_->initDirectNodes();
    {
        auto prebuildBinding = allocator_->bindPrebuild();
        tree_->buildBalancedTree();
    }
}

ChatAdapter::~ChatAdapter() = default;

void ChatAdapter::threadInit(ThreadCtx& ctx) {
    auto* binding = new chat::NumaArena::Binding(
        allocator_->bindWorker(static_cast<std::uint32_t>(ctx.threadId)));
    ctx.opaque = binding;
}

void ChatAdapter::threadExit(ThreadCtx& ctx) {
    delete static_cast<chat::NumaArena::Binding*>(ctx.opaque);
    ctx.opaque = nullptr;
}

std::uint64_t ChatAdapter::memoryFootprint() const {
    return static_cast<std::uint64_t>(allocator_->stats().used);
}

}  // namespace unified_bench
