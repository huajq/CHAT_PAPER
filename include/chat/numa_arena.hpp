#ifndef CHAT_NUMA_ARENA_HPP
#define CHAT_NUMA_ARENA_HPP

#include <cstddef>
#include <memory>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace chat {

struct NumaArenaConfig {
    int numaNode = -1;
    std::size_t capacity = 0;
    std::size_t prebuildBytes = 0;
    std::uint32_t workerCount = 0;
    std::uint32_t prebuildPartitions = 1;
    // B1 ablation: pad each worker slice to its own cache line (only the
    // CN/Base allocator sets this; WN keeps packed 24 B slices).
    bool padWorkerSlicesToCacheLine = false;
};

struct ArenaStats {
    std::size_t capacity = 0;
    std::size_t usableCapacity = 0;
    std::size_t used = 0;
    std::size_t prebuildCapacity = 0;
    std::size_t prebuildUsed = 0;
    // Per-partition layout of the prebuild region: one partition per owned
    // high byte, each with an independent bump cursor. The used bytes are NOT
    // one contiguous prefix, so region copies must go partition by partition.
    std::vector<std::size_t> prebuildPartitionOffsets;
    std::vector<std::size_t> prebuildPartitionUsed;
    std::size_t workerSliceCapacity = 0;
    std::vector<std::size_t> workerUsed;
};

class NumaArena {
private:
    struct Slice;

public:
    class Binding {
    public:
        Binding() noexcept = default;
        Binding(const Binding&) = delete;
        Binding& operator=(const Binding&) = delete;
        Binding(Binding&& other) noexcept;
        Binding& operator=(Binding&& other) noexcept;
        ~Binding();

    private:
        friend class NumaArena;
        explicit Binding(NumaArena* arena) noexcept : arena_(arena) {}
        void reset() noexcept;
        NumaArena* arena_ = nullptr;
    };

    explicit NumaArena(NumaArenaConfig config);
    NumaArena(const NumaArena&) = delete;
    NumaArena& operator=(const NumaArena&) = delete;
    ~NumaArena();

    Binding bindPrebuild(std::uint32_t partition = 0);
    // Resets every bump cursor for reuse without freeing the mapping:
    // recycled-arena reset is O(1) and keeps every page faulted, replacing
    // the munmap/fresh-mmap cycle (~10.3 ms per generation retire).
    void resetForReuse() noexcept;
    Binding bindWorker(std::uint32_t worker);
    void* allocate(std::size_t size, std::size_t alignment);
    ArenaStats stats() const;

    // True when this thread's current binding is exactly this arena's slice
    // for `worker`. Used by the lazy-rebind fast path in CacheTable.
    bool isBoundWorker(std::uint32_t worker) const noexcept {
        return threadBinding_.arena == this && worker < workerSliceCount() &&
               threadBinding_.slice == &workerSliceRef(worker);
    }
    // Clears this thread's binding regardless of which arena it points to.
    // Safe: bindings carry no per-arena accounting, and a stale binding is
    // only ever a pointer value that allocate() rejects (arena == this
    // check) until a rebind replaces it.
    static void unbindCurrent() noexcept { threadBinding_ = {}; }
    // Rotation prebuild temporarily borrows the current thread for an
    // unpublished generation. Save/restore preserves a WN writer's cached
    // binding across that slow-path work without adding a hot-path probe.
    struct SavedBinding {
        void* arena = nullptr;
        void* slice = nullptr;
    };
    static SavedBinding saveCurrentBinding() noexcept;
    static void restoreCurrentBinding(SavedBinding saved) noexcept;
    // Binds without an RAII handle: the binding persists until unbindCurrent()
    // or a later rebind. Same contract checks as bindWorker(); callers must
    // clear any stale binding first (unbindCurrent) because a live binding
    // remains an error here, exactly like bindWorker().
    void bindWorkerPersistent(std::uint32_t worker) {
        if (worker >= workerSliceCount()) {
            throw std::out_of_range("NUMA arena worker index is out of range");
        }
        if (threadBinding_.arena != nullptr) {
            throw std::logic_error("a NUMA arena slice is already bound to this thread");
        }
        threadBinding_ = {this, &workerSliceRef(worker)};
    }

    int numaNode() const noexcept { return numaNode_; }
    // Diagnostics for NUMA placement verification; the arena is one
    // contiguous numa_alloc_onnode range.
    const std::byte* baseAddress() const noexcept { return base_; }

private:
    struct Slice {
        std::byte* base = nullptr;
        std::size_t capacity = 0;
        std::size_t cursor = 0;
    };
    struct ThreadBinding {
        NumaArena* arena = nullptr;
        Slice* slice = nullptr;
    };

    Binding bind(Slice& slice);
    void unbind() noexcept;

    static constexpr std::size_t kSliceAlignment = 128;
    static thread_local ThreadBinding threadBinding_;

    int numaNode_ = -1;
    std::byte* base_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t usableCapacity_ = 0;
    std::vector<Slice> prebuildSlices_;
    struct alignas(64) PaddedSlice {
        Slice slice;
    };
    std::vector<Slice> workerSlicesUnpadded_;
    std::unique_ptr<PaddedSlice[]> workerSlicesPadded_;
    std::size_t workerSliceCount_ = 0;
    Slice& workerSliceRef(std::uint32_t worker) {
        return workerSlicesPadded_ != nullptr
                   ? workerSlicesPadded_[worker].slice
                   : workerSlicesUnpadded_[worker];
    }
    const Slice& workerSliceRef(std::uint32_t worker) const {
        return workerSlicesPadded_ != nullptr
                   ? workerSlicesPadded_[worker].slice
                   : workerSlicesUnpadded_[worker];
    }
    std::size_t workerSliceCount() const noexcept { return workerSliceCount_; }
};

}  // namespace chat

#endif  // CHAT_NUMA_ARENA_HPP
