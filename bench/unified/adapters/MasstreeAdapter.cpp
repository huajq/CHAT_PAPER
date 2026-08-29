#include "MasstreeAdapter.h"

#include <byteswap.h>

#include <stdexcept>

#include "masstree/mtIndexAPI.hh"

namespace unified_bench {

namespace {
using Map = mt_index<Masstree::default_table>;
Map* mapOf(void* p) { return static_cast<Map*>(p); }
threadinfo* tiOf(ThreadCtx& ctx) {
    return static_cast<threadinfo*>(ctx.opaque);
}
inline void be64(std::uint64_t& v) { v = __bswap_64(v); }
}  // namespace

MasstreeAdapter::MasstreeAdapter() {
    Map* m = new Map();
    threadinfo* mainTi = threadinfo::make(threadinfo::TI_MAIN, -1);
    m->setup(mainTi);
    idx_ = m;
    mainTi_ = mainTi;
}

MasstreeAdapter::~MasstreeAdapter() {
    delete mapOf(idx_);
}

void MasstreeAdapter::threadInit(ThreadCtx& ctx) {
    ctx.opaque = threadinfo::make(threadinfo::TI_PROCESS,
                                  static_cast<int>(ctx.threadId));
}

void MasstreeAdapter::threadExit(ThreadCtx&) {
    // Mirrors index-microbench: worker threadinfos are pooled for reuse;
    // there is no explicit unregister on this API.
}

bool MasstreeAdapter::insert(std::uint64_t key, std::uint64_t value,
                             ThreadCtx& ctx) {
    be64(key);
    mapOf(idx_)->put(reinterpret_cast<const char*>(&key), sizeof(key),
                     reinterpret_cast<const char*>(&value), 8, tiOf(ctx));
    return true;
}

bool MasstreeAdapter::read(std::uint64_t key, std::uint64_t& valueOut,
                           ThreadCtx& ctx) {
    be64(key);
    Str val;
    mapOf(idx_)->get(reinterpret_cast<const char*>(&key), sizeof(key), val,
                     tiOf(ctx));
    if (val.s == nullptr) {
        return false;
    }
    valueOut = *reinterpret_cast<const std::uint64_t*>(val.s);
    return true;
}

bool MasstreeAdapter::upsert(std::uint64_t key, std::uint64_t value,
                             ThreadCtx& ctx) {
    return insert(key, value, ctx);
}

}  // namespace unified_bench
