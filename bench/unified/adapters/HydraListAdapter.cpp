#include "HydraListAdapter.h"

#include <stdexcept>

#if CHAT_UNIFIED_HAVE_HYDRALIST

#include "HydraList.h"

#include <numa.h>

#include <new>
#include <vector>
#include <cstring>

// Basetable/memtable bump-allocator globals consumed by the vendored
// memory_alloc.h (CHAT_OLD/workload.cpp used to define them).
__thread char* mt_start_addr = nullptr;
__thread char* mt_curr_addr = nullptr;
uint64_t BT_SPACE_PER_THREAD = 0;
__thread char* bt_start_addr = nullptr;
__thread char* bt_curr_addr = nullptr;

namespace unified_bench {

namespace {

constexpr std::uint64_t kSliceBytes = 512ull << 20;  // per worker thread

HydraList* listOf(void* p) {
    return static_cast<HydraList*>(p);
}

}  // namespace

struct HydraListAdapter::Impl {
    HydraList* hl = nullptr;
    char* pool = nullptr;              // NUMA node 0, like CHAT_OLD
    std::uint64_t poolBytes = 0;
    std::uint32_t threads = 0;
    std::vector<char*> sliceCursor;    // persistent bump cursor per thread
    int numaNodes = 8;
};

HydraListAdapter::HydraListAdapter(std::uint32_t threads, int numaNodes)
    : impl_(new Impl()) {
    impl_->threads = threads;
    impl_->numaNodes = numaNodes;
    impl_->poolBytes = kSliceBytes * threads;
    if (numa_available() < 0) {
        throw std::runtime_error("hydralist adapter requires NUMA");
    }
    impl_->pool = static_cast<char*>(
        numa_alloc_onnode(impl_->poolBytes, 0));
    if (impl_->pool == nullptr) {
        throw std::bad_alloc();
    }
    BT_SPACE_PER_THREAD = kSliceBytes;
    impl_->hl = new HydraList(numaNodes);
    impl_->sliceCursor.assign(threads, nullptr);
    for (std::uint32_t t = 0; t < threads; ++t) {
        impl_->sliceCursor[t] = impl_->pool + kSliceBytes * t;
    }
    // One-time data-layer head allocation, taken from the thread-0 slice
    // exactly like CHAT_OLD does on its thread 0.
    bt_start_addr = impl_->pool;
    bt_curr_addr = impl_->pool;
    impl_->hl->hl->dl.initialize();  // wrapper -> HydraListImpl -> DataLayer
    impl_->sliceCursor[0] = bt_curr_addr;
    bt_start_addr = nullptr;
    bt_curr_addr = nullptr;
}

HydraListAdapter::~HydraListAdapter() {
    if (impl_ == nullptr) return;
    delete listOf(impl_->hl);
    if (impl_->pool != nullptr) {
        numa_free(impl_->pool, impl_->poolBytes);
    }
    delete impl_;
    impl_ = nullptr;
}

void HydraListAdapter::threadInit(ThreadCtx& ctx) {
    const std::uint32_t t = static_cast<std::uint32_t>(ctx.threadId);
    bt_start_addr = impl_->pool + kSliceBytes * t;
    bt_curr_addr = impl_->sliceCursor[t];
    listOf(impl_->hl)->registerThread();
}

void HydraListAdapter::threadExit(ThreadCtx& ctx) {
    const std::uint32_t t = static_cast<std::uint32_t>(ctx.threadId);
    impl_->sliceCursor[t] = bt_curr_addr;  // resume point for the next phase
    bt_start_addr = nullptr;
    bt_curr_addr = nullptr;
    listOf(impl_->hl)->unregisterThread();
}

bool HydraListAdapter::insert(std::uint64_t key, std::uint64_t value,
                              ThreadCtx&) {
    Key_t k = key;
    return listOf(impl_->hl)->insert(k, value);
}

bool HydraListAdapter::read(std::uint64_t key, std::uint64_t& valueOut,
                            ThreadCtx&) {
    Key_t k = key;
    const Val_t result = listOf(impl_->hl)->lookup(k);
    if (result == 0) {
        return false;
    }
    valueOut = result;
    return true;
}

bool HydraListAdapter::upsert(std::uint64_t key, std::uint64_t value,
                              ThreadCtx&) {
    Key_t k = key;
    return listOf(impl_->hl)->update(k, value);
}

std::uint64_t HydraListAdapter::scan(std::uint64_t lowKey, int count,
                                     std::uint64_t* out, ThreadCtx&) {
    if (count <= 0 || out == nullptr) return 0;
    thread_local std::vector<Val_t> buf;
    buf.clear();
    Key_t k = lowKey;
    listOf(impl_->hl)->scan(k, count, buf);
    const std::uint64_t n = static_cast<std::uint64_t>(buf.size());
    if (n != 0) {
        std::memcpy(out, buf.data(), n * sizeof(std::uint64_t));
    }
    return n;
}

std::uint64_t HydraListAdapter::memoryFootprint() const {
    std::uint64_t used = 0;
    for (std::uint32_t t = 0; t < impl_->threads; ++t) {
        used += static_cast<std::uint64_t>(
            impl_->sliceCursor[t] - (impl_->pool + kSliceBytes * t));
    }
    return used;
}

std::string HydraListAdapter::variantStatsJson() const {
    return "{\"numa_nodes\":" + std::to_string(impl_->numaNodes) +
           ",\"bt_slice_bytes\":" + std::to_string(kSliceBytes) + "}";
}

}  // namespace unified_bench

#else  // CHAT_UNIFIED_HAVE_HYDRALIST

namespace unified_bench {

struct HydraListAdapter::Impl {};

HydraListAdapter::HydraListAdapter(std::uint32_t, int) {
    throw std::runtime_error(
        "hydralist adapter unavailable: TBB was not found at configure time");
}

HydraListAdapter::~HydraListAdapter() = default;

void HydraListAdapter::threadInit(ThreadCtx&) {}
void HydraListAdapter::threadExit(ThreadCtx&) {}

bool HydraListAdapter::insert(std::uint64_t, std::uint64_t, ThreadCtx&) {
    return false;
}

bool HydraListAdapter::read(std::uint64_t, std::uint64_t&, ThreadCtx&) {
    return false;
}

bool HydraListAdapter::upsert(std::uint64_t, std::uint64_t, ThreadCtx&) {
    return false;
}

std::uint64_t HydraListAdapter::scan(std::uint64_t, int, std::uint64_t*,
                                     ThreadCtx&) {
    return 0;
}

std::uint64_t HydraListAdapter::memoryFootprint() const {
    return 0;
}

std::string HydraListAdapter::variantStatsJson() const {
    return "{}";
}

}  // namespace unified_bench

#endif  // CHAT_UNIFIED_HAVE_HYDRALIST
