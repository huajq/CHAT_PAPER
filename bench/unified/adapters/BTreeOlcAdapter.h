// Vendored BTreeOLC (github.com/wangziqi2016/index-microbench, single
// header BTreeOLC/BTreeOLC_child_layout.h) typed adapter. Plain optimistic-lock-coupled
// B+tree over u64 keys; no epoch registration (nodes are never reclaimed
// without deletes, and this harness never deletes).
#pragma once

#include "../IndexAdapter.h"

#include <cstdint>
#include <string>

namespace unified_bench {

class BTreeOlcAdapter {
public:
    static constexpr const char* kName = "btreeolc";
    static constexpr bool kSupportsScan = true;
    static constexpr bool kSupportsDelegatedRead = false;
    static constexpr bool kSupportsUpsert = true;

    BTreeOlcAdapter();
    ~BTreeOlcAdapter();
    BTreeOlcAdapter(const BTreeOlcAdapter&) = delete;
    BTreeOlcAdapter& operator=(const BTreeOlcAdapter&) = delete;

    void threadInit(ThreadCtx&) {}
    void threadExit(ThreadCtx&) {}

    bool insert(std::uint64_t key, std::uint64_t value, ThreadCtx&);
    bool read(std::uint64_t key, std::uint64_t& valueOut, ThreadCtx&);
    bool upsert(std::uint64_t key, std::uint64_t value, ThreadCtx&);

    std::uint64_t scan(std::uint64_t lowKey, int count,
                       std::uint64_t* out, ThreadCtx&);

    std::uint64_t memoryFootprint() const;
    std::string pipelineStatsJson() const { return "{}"; }
    std::string variantStatsJson() const { return "{\"key\":\"u64\",\"layout\":\"kv-pair\"}"; }
    std::string variant() const { return "olc"; }

private:
    void* tree_ = nullptr;  // btreeolc::BTree<uint64_t,uint64_t>, owned at cpp
};

}  // namespace unified_bench
