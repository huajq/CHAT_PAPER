// Vendored ARTOLC (CHAT_OLD/ARTOLC) typed adapter. Per-worker epoch
// registration happens in threadInit (an ART::ThreadInfo heap object kept
// in ThreadCtx::opaque). The header names no vendored types, so one binary
// can mix this adapter with the CHAT one despite the global Key/TID names
// inside the vendored tree. Keys double as TIDs (identity loadKey), which
// keeps key resolution stateless and thread-safe.
#pragma once

#include "../IndexAdapter.h"

#include <cstdint>
#include <string>

namespace unified_bench {

class ArtOlcAdapter {
public:
    static constexpr const char* kName = "artolc";
    static constexpr bool kSupportsScan = true;
    static constexpr bool kSupportsDelegatedRead = false;
    static constexpr bool kSupportsUpsert = true;

    ArtOlcAdapter();
    ~ArtOlcAdapter();
    ArtOlcAdapter(const ArtOlcAdapter&) = delete;
    ArtOlcAdapter& operator=(const ArtOlcAdapter&) = delete;

    void threadInit(ThreadCtx& ctx);
    void threadExit(ThreadCtx& ctx);

    bool insert(std::uint64_t key, std::uint64_t value, ThreadCtx& ctx);
    bool read(std::uint64_t key, std::uint64_t& valueOut, ThreadCtx& ctx);
    bool upsert(std::uint64_t key, std::uint64_t value, ThreadCtx& ctx);

    std::uint64_t scan(std::uint64_t lowKey, int count,
                       std::uint64_t* out, ThreadCtx& ctx);

    std::uint64_t memoryFootprint() const;
    std::string pipelineStatsJson() const { return "{}"; }
    std::string variantStatsJson() const { return "{}"; }
    std::string variant() const { return "olc"; }

private:
    void* tree_ = nullptr;  // ART_OLC::Tree, owned
};

}  // namespace unified_bench
