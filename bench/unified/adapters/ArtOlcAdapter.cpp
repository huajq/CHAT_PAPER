#include "ArtOlcAdapter.h"

#include <stdexcept>

#include <pthread.h>
#include <sched.h>

#if CHAT_UNIFIED_HAVE_TBB

#include "Epoche.h"
#include "Tree.h"

namespace unified_bench {

namespace {

ART::ThreadInfo* threadInfoOf(ThreadCtx& ctx) {
    return static_cast<ART::ThreadInfo*>(ctx.opaque);
}

ART_OLC::Tree* treeOf(void* p) {
    return static_cast<ART_OLC::Tree*>(p);
}

}  // namespace

ArtOlcAdapter::ArtOlcAdapter()
    : tree_(new ART_OLC::Tree(
          [](TID tid, Key& key) { key.setInt(static_cast<std::uint64_t>(tid)); })) {}

ArtOlcAdapter::~ArtOlcAdapter() {
    delete treeOf(tree_);
}

void ArtOlcAdapter::pinWorker(int threadId) {
    static constexpr int kNodes[4] = {0, 1, 4, 5};
    const std::uint32_t t = static_cast<std::uint32_t>(threadId);
    // 0..191: physical cores across nodes {0,1,4,5}, 48 per node.
    // 192..383: the SMT siblings (+384) of the same layout. (The previous
    // formula read kNodes[team] out of bounds for t >= 192.)
    const std::uint32_t base = t % 192;
    const std::uint32_t smt = t / 192;
    const std::uint32_t team = (base * 4) / 192;
    const std::uint32_t index = base - (team * 192) / 4;
    const int cpu = kNodes[team] * 48 + static_cast<int>(index) +
                    (smt != 0 ? 384 : 0);
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

void ArtOlcAdapter::threadInit(ThreadCtx& ctx) {
    ctx.opaque = new ART::ThreadInfo(treeOf(tree_)->getThreadInfo());
}

void ArtOlcAdapter::threadExit(ThreadCtx& ctx) {
    delete static_cast<ART::ThreadInfo*>(ctx.opaque);
    ctx.opaque = nullptr;
}

bool ArtOlcAdapter::insert(std::uint64_t key, std::uint64_t, ThreadCtx& ctx) {
    Key k(key);
    treeOf(tree_)->insert(k, static_cast<TID>(key), *threadInfoOf(ctx));
    return true;
}

bool ArtOlcAdapter::read(std::uint64_t key, std::uint64_t& valueOut,
                         ThreadCtx& ctx) {
    Key k(key);
    const TID result = treeOf(tree_)->lookup(k, *threadInfoOf(ctx));
    if (result == 0) {
        return false;
    }
    valueOut = static_cast<std::uint64_t>(result);
    return true;
}

bool ArtOlcAdapter::upsert(std::uint64_t key, std::uint64_t value,
                           ThreadCtx& ctx) {
    // ARTOLC insert replaces the leaf TID for an existing key.
    return insert(key, value, ctx);
}

std::uint64_t ArtOlcAdapter::scan(std::uint64_t lowKey, int count,
                                  std::uint64_t* out, ThreadCtx& ctx) {
    if (count <= 0 || out == nullptr) return 0;
    Key start(lowKey), end;
    end.setInt(~std::uint64_t{0});
    std::uint64_t total = 0;
    ART::ThreadInfo* ti = static_cast<ART::ThreadInfo*>(ctx.opaque);
    while (total < static_cast<std::uint64_t>(count)) {
        Key cont;
        std::size_t found = 0;
        const bool more = treeOf(tree_)->lookupRange(
            start, end, cont, reinterpret_cast<TID*>(out) + total,
            static_cast<std::size_t>(count) - total, found, *ti);
        total += found;
        if (!more) break;
        // Key copy assignment is deleted (the class declares a move
        // constructor): rebuild the resume key from the continuation
        // bytes instead. continueKey is the first un-copied leaf
        // (inclusive resume, no duplicates).
        start.set(reinterpret_cast<const char*>(&cont[0]), cont.getKeyLen());
    }
    return total;
}

std::uint64_t ArtOlcAdapter::memoryFootprint() const {
    return static_cast<std::uint64_t>(treeOf(tree_)->getMemoryUsage());
}

}  // namespace unified_bench

#else  // CHAT_UNIFIED_HAVE_TBB

namespace unified_bench {

ArtOlcAdapter::ArtOlcAdapter() {
    throw std::runtime_error(
        "artolc adapter unavailable: TBB was not found at configure time");
}

ArtOlcAdapter::~ArtOlcAdapter() = default;

void ArtOlcAdapter::threadInit(ThreadCtx&) {}
void ArtOlcAdapter::threadExit(ThreadCtx&) {}

bool ArtOlcAdapter::insert(std::uint64_t, std::uint64_t, ThreadCtx&) {
    return false;
}

bool ArtOlcAdapter::read(std::uint64_t, std::uint64_t&, ThreadCtx&) {
    return false;
}

bool ArtOlcAdapter::upsert(std::uint64_t, std::uint64_t, ThreadCtx&) {
    return false;
}

std::uint64_t ArtOlcAdapter::memoryFootprint() const {
    return 0;
}

}  // namespace unified_bench

#endif  // CHAT_UNIFIED_HAVE_TBB
