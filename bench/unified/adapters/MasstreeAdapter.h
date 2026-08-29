// Vendored masstree-beta (github.com/wangziqi2016/index-microbench masstree,
// Kohler et al.) typed adapter. u64 keys are byte-swapped to masstree
// big-endian order (same convention as the index-microbench wrapper).
// Thread registration is per-thread threadinfo::make(TI_PROCESS, id);
// teardown mirrors index-microbench (no explicit unregister).
#pragma once

#include "../IndexAdapter.h"

#include <cstdint>
#include <string>

namespace unified_bench {

class MasstreeAdapter {
public:
    static constexpr const char* kName = "masstree";
    static constexpr bool kSupportsScan = false;
    static constexpr bool kSupportsDelegatedRead = false;
    static constexpr bool kSupportsUpsert = true;

    MasstreeAdapter();
    ~MasstreeAdapter();
    MasstreeAdapter(const MasstreeAdapter&) = delete;
    MasstreeAdapter& operator=(const MasstreeAdapter&) = delete;

    void threadInit(ThreadCtx& ctx);
    void threadExit(ThreadCtx& ctx);

    bool insert(std::uint64_t key, std::uint64_t value, ThreadCtx& ctx);
    bool read(std::uint64_t key, std::uint64_t& valueOut, ThreadCtx& ctx);
    bool upsert(std::uint64_t key, std::uint64_t value, ThreadCtx& ctx);

    std::uint64_t memoryFootprint() const { return 0; }  // no counter API
    std::string pipelineStatsJson() const { return "{}"; }
    std::string variantStatsJson() const { return "{\"key\":\"u64-be\",\"src\":\"index-microbench-masstree-beta\"}"; }
    std::string variant() const { return "beta"; }

private:
    void* idx_ = nullptr;     // mt_index<Masstree::default_table>
    void* mainTi_ = nullptr;  // main threadinfo
};

}  // namespace unified_bench
