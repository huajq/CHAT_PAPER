#include "chat/numa_arena.hpp"

#include <bit>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#include <numa.h>
#include <sys/mman.h>

namespace chat {
namespace {

std::size_t alignUp(std::size_t value, std::size_t alignment) {
    if (value > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        throw std::invalid_argument("NUMA arena size alignment overflow");
    }
    return (value + alignment - 1) & ~(alignment - 1);
}

std::size_t alignDown(std::size_t value, std::size_t alignment) noexcept {
    return value & ~(alignment - 1);
}

}  // namespace

thread_local NumaArena::ThreadBinding NumaArena::threadBinding_{};

NumaArena::SavedBinding NumaArena::saveCurrentBinding() noexcept {
    return {threadBinding_.arena, threadBinding_.slice};
}

void NumaArena::restoreCurrentBinding(SavedBinding saved) noexcept {
    threadBinding_.arena = static_cast<NumaArena*>(saved.arena);
    threadBinding_.slice = static_cast<Slice*>(saved.slice);
}

NumaArena::Binding::Binding(Binding&& other) noexcept
    : arena_(std::exchange(other.arena_, nullptr)) {}

NumaArena::Binding& NumaArena::Binding::operator=(Binding&& other) noexcept {
    if (this != &other) {
        reset();
        arena_ = std::exchange(other.arena_, nullptr);
    }
    return *this;
}

NumaArena::Binding::~Binding() {
    reset();
}

void NumaArena::Binding::reset() noexcept {
    if (arena_ != nullptr) {
        arena_->unbind();
        arena_ = nullptr;
    }
}

NumaArena::NumaArena(NumaArenaConfig config)
    : numaNode_(config.numaNode), capacity_(config.capacity) {
    if (numa_available() < 0) {
        throw std::runtime_error("libnuma reports that NUMA is unavailable");
    }
    if (config.numaNode < 0 || config.numaNode > numa_max_node()) {
        throw std::invalid_argument("NUMA arena node is outside the available topology");
    }
    if (config.capacity == 0 || config.workerCount == 0 ||
        config.prebuildPartitions == 0) {
        throw std::invalid_argument("NUMA arena requires non-zero capacity and worker count");
    }

    const std::size_t prebuildCapacity = alignUp(config.prebuildBytes, kSliceAlignment);
    if (prebuildCapacity >= config.capacity) {
        throw std::invalid_argument("NUMA arena prebuild slice leaves no worker capacity");
    }
    const std::size_t workerRegion = config.capacity - prebuildCapacity;
    const std::size_t workerCapacity =
        alignDown(workerRegion / config.workerCount, kSliceAlignment);
    if (workerCapacity < kSliceAlignment) {
        throw std::invalid_argument("NUMA arena worker slices are too small");
    }

    base_ = static_cast<std::byte*>(numa_alloc_onnode(config.capacity, config.numaNode));
    if (base_ == nullptr) {
        throw std::bad_alloc();
    }
    (void)madvise(base_, capacity_, MADV_HUGEPAGE);

    prebuildSlices_.reserve(config.prebuildPartitions);
    constexpr std::size_t kPrebuildPartitionAlignment = 64;
    const std::size_t partitionCapacity =
        alignDown(prebuildCapacity / config.prebuildPartitions,
                  kPrebuildPartitionAlignment);
    if (partitionCapacity < kSliceAlignment) {
        numa_free(base_, capacity_);
        base_ = nullptr;
        throw std::invalid_argument("NUMA arena prebuild partitions are too small");
    }
    std::byte* prebuildBase = base_;
    for (std::uint32_t partition = 0; partition < config.prebuildPartitions;
         ++partition) {
        const std::size_t capacity =
            partition + 1 == config.prebuildPartitions
                ? prebuildCapacity - partitionCapacity * partition
                : partitionCapacity;
        prebuildSlices_.push_back(
            {prebuildBase + partitionCapacity * partition, capacity, 0});
    }
    workerSliceCount_ = config.workerCount;
    std::byte* workerBase = base_ + prebuildCapacity;
    if (config.padWorkerSlicesToCacheLine) {
        workerSlicesPadded_ =
            std::make_unique<PaddedSlice[]>(config.workerCount);
        for (std::uint32_t worker = 0; worker < config.workerCount; ++worker) {
            workerSlicesPadded_[worker].slice =
                {workerBase + worker * workerCapacity, workerCapacity, 0};
        }
    } else {
        workerSlicesUnpadded_.reserve(config.workerCount);
        for (std::uint32_t worker = 0; worker < config.workerCount; ++worker) {
            workerSlicesUnpadded_.push_back(
                {workerBase + worker * workerCapacity, workerCapacity, 0});
        }
    }
    usableCapacity_ = prebuildCapacity + workerCapacity * config.workerCount;
}

NumaArena::~NumaArena() {
    if (base_ != nullptr) {
        numa_free(base_, capacity_);
    }
}

NumaArena::Binding NumaArena::bind(Slice& slice) {
    if (threadBinding_.arena != nullptr) {
        throw std::logic_error("a NUMA arena slice is already bound to this thread");
    }
    threadBinding_ = {this, &slice};
    return Binding(this);
}

NumaArena::Binding NumaArena::bindPrebuild(std::uint32_t partition) {
    if (partition >= prebuildSlices_.size()) {
        throw std::out_of_range("NUMA arena prebuild partition is out of range");
    }
    return bind(prebuildSlices_[partition]);
}

NumaArena::Binding NumaArena::bindWorker(std::uint32_t worker) {
    if (worker >= workerSliceCount()) {
        throw std::out_of_range("NUMA arena worker index is out of range");
    }
    return bind(workerSliceRef(worker));
}

void NumaArena::unbind() noexcept {
    if (threadBinding_.arena == this) {
        threadBinding_ = {};
    }
}

void NumaArena::resetForReuse() noexcept {
    for (Slice& slice : prebuildSlices_) {
        slice.cursor = 0;
    }
    for (std::uint32_t worker = 0; worker < workerSliceCount(); ++worker) {
        workerSliceRef(worker).cursor = 0;
    }
}

void* NumaArena::allocate(std::size_t size, std::size_t alignment) {
    if (threadBinding_.arena != this || threadBinding_.slice == nullptr) {
        throw std::logic_error("NUMA arena allocation requires a binding on this thread");
    }
    if (size == 0 || !std::has_single_bit(alignment) || alignment > kSliceAlignment) {
        throw std::invalid_argument(
            "NUMA arena allocation requires non-zero size and power-of-two alignment <= 128");
    }

    Slice& slice = *threadBinding_.slice;
    if (slice.cursor > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        throw std::bad_alloc();
    }
    const std::size_t alignedCursor = (slice.cursor + alignment - 1) & ~(alignment - 1);
    if (alignedCursor > slice.capacity || size > slice.capacity - alignedCursor) {
        throw std::bad_alloc();
    }
    void* result = slice.base + alignedCursor;
    slice.cursor = alignedCursor + size;
    return result;
}

ArenaStats NumaArena::stats() const {
    ArenaStats result;
    result.capacity = capacity_;
    result.usableCapacity = usableCapacity_;
    result.prebuildPartitionOffsets.reserve(prebuildSlices_.size());
    result.prebuildPartitionUsed.reserve(prebuildSlices_.size());
    {
        std::size_t partitionOffset = 0;
        for (const Slice& slice : prebuildSlices_) {
            result.prebuildCapacity += slice.capacity;
            result.prebuildUsed += slice.cursor;
            result.prebuildPartitionOffsets.push_back(partitionOffset);
            result.prebuildPartitionUsed.push_back(slice.cursor);
            partitionOffset += slice.capacity;
        }
    }
    result.workerSliceCapacity =
        workerSliceCount() == 0 ? 0 : workerSliceRef(0).capacity;
    result.workerUsed.reserve(workerSliceCount());
    result.used = result.prebuildUsed;
    for (std::uint32_t worker = 0; worker < workerSliceCount(); ++worker) {
        result.workerUsed.push_back(workerSliceRef(worker).cursor);
        result.used += workerSliceRef(worker).cursor;
    }
    return result;
}

}  // namespace chat
