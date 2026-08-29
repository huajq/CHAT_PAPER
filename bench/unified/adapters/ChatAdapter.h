// CHAT (ARTPOOL_OLC production tree) typed adapter, raw level: the data
// plane talks to Tree::insertActive / Tree::lookupValue directly on the
// prebuilt two-byte skeleton. The variant is a constructor parameter (only
// "cspl" exists today). Memory footprint comes from the arena statistics.
#pragma once

#include "../IndexAdapter.h"
#include "artpool_olc/Tree.h"

#include <cstdint>
#include <memory>
#include <string>

namespace chat {
class NodeAllocator;
}

namespace unified_bench {

class ChatAdapter {
public:
    static constexpr const char* kName = "chat";
    static constexpr bool kSupportsScan = false;
    static constexpr bool kSupportsDelegatedRead = false;
    static constexpr bool kSupportsUpsert = true;

    ChatAdapter(std::string variant, std::uint64_t poolBytes, int numaNode,
                std::uint32_t threads);
    ~ChatAdapter();
    ChatAdapter(const ChatAdapter&) = delete;
    ChatAdapter& operator=(const ChatAdapter&) = delete;

    void threadInit(ThreadCtx& ctx);
    void threadExit(ThreadCtx& ctx);

    bool insert(std::uint64_t key, std::uint64_t value, ThreadCtx&) {
        tree_->insertActive(key, value);
        return true;
    }
    bool read(std::uint64_t key, std::uint64_t& valueOut, ThreadCtx&) {
        const auto result = tree_->lookupValue(key);
        if (!result.has_value()) return false;
        valueOut = *result;
        return true;
    }
    bool upsert(std::uint64_t key, std::uint64_t value, ThreadCtx& ctx) {
        return insert(key, value, ctx);
    }

    std::uint64_t memoryFootprint() const;
    std::string pipelineStatsJson() const { return "{}"; }
    std::string variantStatsJson() const { return "{}"; }
    const std::string& variant() const { return variant_; }

private:
    static void* allocateCb(void* context, std::size_t size,
                            std::size_t alignment);
    static void* allocateOwnedCb(void* context, std::size_t size,
                                 std::size_t alignment);
    static void deallocateOwnedCb(void* context, void* address,
                                  std::size_t size, std::size_t alignment);

    std::string variant_;
    // Declared before tree_ so the tree is destroyed before its arena.
    std::unique_ptr<chat::NodeAllocator> allocator_;
    std::unique_ptr<ARTPOOL_OLC::Tree> tree_;
};

}  // namespace unified_bench
