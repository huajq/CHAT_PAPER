#ifndef CHAT_FLUSH_SLAB_POOL_HPP
#define CHAT_FLUSH_SLAB_POOL_HPP

// Per-WorkingNode slab pool for generational reuse: a slab that is released
// when its FlushBatch is fully consumed (every InstallTask dropped) goes back
// to the pool instead of numa_free, so the next generation's producer skips
// both the mmap and the first-touch page faults on an already-warm region.
// Thread-safe: acquisition happens on the flush owner thread, release can
// happen on any thread that drops the batch's last reference.

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace chat {

class FlushSlabPool {
public:
    struct SlabBlock {
        std::byte* base = nullptr;
        std::size_t bytes = 0;
    };

    explicit FlushSlabPool(std::size_t maxBlocks = 4) : maxBlocks_(maxBlocks) {}
    ~FlushSlabPool() { drain(); }
    FlushSlabPool(const FlushSlabPool&) = delete;
    FlushSlabPool& operator=(const FlushSlabPool&) = delete;

    SlabBlock acquire(std::size_t bytes, int numaNode);
    void release(SlabBlock block);
    void drain() noexcept;
    std::uint64_t hits() const noexcept { return hits_; }
    std::uint64_t misses() const noexcept { return misses_; }

private:
    std::mutex mutex_;
    std::vector<SlabBlock> free_;
    std::size_t maxBlocks_;
    std::uint64_t hits_ = 0;
    std::uint64_t misses_ = 0;
};

}  // namespace chat

#endif  // CHAT_FLUSH_SLAB_POOL_HPP
