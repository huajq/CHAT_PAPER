// Vendored Wormhole (github.com/wuxb45/wormhole, QSBR whsafe API) typed
// adapter. Keys are u64 refilled big-endian by kv_refill_u64, and the
// wormhole kref carries the precomputed hash32, so point operations never
// rehash on the hot path. threadInit takes a whsafe_ref (QSBR register,
// then parked); every op resumes and parks around the unsafe call via the
// whsafe_* wrappers; threadExit unrefs (QSBR unregister).
#pragma once

#include "../IndexAdapter.h"

#include <cstdint>
#include <string>

namespace unified_bench {

class WormholeAdapter {
public:
    static constexpr const char* kName = "wormhole";
    static constexpr bool kSupportsScan = true;
    static constexpr bool kSupportsDelegatedRead = false;
    static constexpr bool kSupportsUpsert = true;

    WormholeAdapter();
    ~WormholeAdapter();
    WormholeAdapter(const WormholeAdapter&) = delete;
    WormholeAdapter& operator=(const WormholeAdapter&) = delete;

    void threadInit(ThreadCtx& ctx);
    void threadExit(ThreadCtx& ctx);

    bool insert(std::uint64_t key, std::uint64_t value, ThreadCtx& ctx);
    bool read(std::uint64_t key, std::uint64_t& valueOut, ThreadCtx& ctx);
    bool upsert(std::uint64_t key, std::uint64_t value, ThreadCtx& ctx);

    std::uint64_t scan(std::uint64_t lowKey, int count,
                       std::uint64_t* out, ThreadCtx& ctx);

    std::uint64_t memoryFootprint() const;
    std::string pipelineStatsJson() const { return "{}"; }
    std::string variantStatsJson() const { return "{\"mm\":\"dup\",\"key\":\"u64-be\",\"hash\":\"prefilled\"}"; }
    std::string variant() const { return "whsafe"; }

private:
    void* wh_ = nullptr;  // struct wormhole, owned
};

}  // namespace unified_bench
