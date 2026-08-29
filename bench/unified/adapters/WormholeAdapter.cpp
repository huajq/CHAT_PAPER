#include "WormholeAdapter.h"

#include <cstring>
#include <stdexcept>

extern "C" {
// ctypes.h is C11-only (C11 atomic typedefs plus <stdatomic.h>), and the
// author marks it off-limits to C++. kv.h/wh.h use no atomic types, so the
// plain scalar typedefs below (identical x86-64 layout) are sufficient;
// wh.c/kv.c/lib.c keep real atomics on their side of the ABI.
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef signed char s8;
typedef signed short s16;
typedef signed int s32;
typedef signed long long s64;
#include "kv.h"
#include "wh.h"
}

namespace unified_bench {

namespace {

// 16-byte kv header + 16 bytes payload (8B key + 8B value).
struct KvBuf {
    struct kv hdr;
    std::uint8_t payload[16];
};
static_assert(sizeof(KvBuf) == 32);

struct WhThread {
    struct wormref* ref;
    KvBuf keybuf;
    KvBuf outbuf;
};

WhThread* threadOf(ThreadCtx& ctx) {
    return static_cast<WhThread*>(ctx.opaque);
}

}  // namespace

WormholeAdapter::WormholeAdapter() {
    wh_ = wormhole_create(nullptr);
    if (wh_ == nullptr) {
        throw std::runtime_error("wormhole_create failed");
    }
}

WormholeAdapter::~WormholeAdapter() {
    if (wh_ != nullptr) {
        wormhole_destroy(static_cast<struct wormhole*>(wh_));
    }
}

void WormholeAdapter::threadInit(ThreadCtx& ctx) {
    auto* state = new WhThread();
    state->ref = whsafe_ref(static_cast<struct wormhole*>(wh_));
    if (state->ref == nullptr) {
        delete state;
        throw std::runtime_error("whsafe_ref failed");
    }
    ctx.opaque = state;
}

void WormholeAdapter::threadExit(ThreadCtx& ctx) {
    auto* state = threadOf(ctx);
    if (state != nullptr) {
        if (state->ref != nullptr) {
            wormhole_unref(state->ref);
        }
        delete state;
        ctx.opaque = nullptr;
    }
}

bool WormholeAdapter::insert(std::uint64_t key, std::uint64_t value,
                             ThreadCtx& ctx) {
    WhThread* t = threadOf(ctx);
    kv_refill_u64(&t->keybuf.hdr, key, &value, sizeof(value));
    return whsafe_put(t->ref, &t->keybuf.hdr);
}

bool WormholeAdapter::read(std::uint64_t key, std::uint64_t& valueOut,
                           ThreadCtx& ctx) {
    WhThread* t = threadOf(ctx);
    kv_refill_u64(&t->keybuf.hdr, key, nullptr, 0);
    const struct kref kr = kv_kref(&t->keybuf.hdr);
    struct kv* const out = whsafe_get(t->ref, &kr, &t->outbuf.hdr);
    if (out == nullptr) {
        return false;
    }
    if (out->vlen == sizeof(valueOut)) {
        std::memcpy(&valueOut, out->kv + out->klen, sizeof(valueOut));
    }
    return true;
}

bool WormholeAdapter::upsert(std::uint64_t key, std::uint64_t value,
                             ThreadCtx& ctx) {
    // whsafe_put replaces the stored kv for an existing key.
    return insert(key, value, ctx);
}

std::uint64_t WormholeAdapter::scan(std::uint64_t lowKey, int count,
                                    std::uint64_t* out, ThreadCtx& ctx) {
    if (count <= 0 || out == nullptr) return 0;
    WhThread* t = threadOf(ctx);
    auto* iter = wormhole_iter_create(t->ref);
    if (iter == nullptr) {
        throw std::runtime_error("wormhole_iter_create failed");
    }
    kv_refill_u64(&t->keybuf.hdr, lowKey, nullptr, 0);
    const struct kref kr = kv_kref(&t->keybuf.hdr);
    whsafe_iter_seek(iter, &kr);
    std::uint64_t total = 0;
    while (total < static_cast<std::uint64_t>(count)) {
        const struct kv* entry = wormhole_iter_next(iter, &t->outbuf.hdr);
        if (entry == nullptr) break;
        if (entry->vlen == sizeof(std::uint64_t)) {
            std::memcpy(out + total, entry->kv + entry->klen,
                        sizeof(std::uint64_t));
        }
        ++total;
    }
    whsafe_iter_destroy(iter);
    return total;
}

std::uint64_t WormholeAdapter::memoryFootprint() const {
    return static_cast<std::uint64_t>(
        wormhole_memory_usage(static_cast<struct wormhole*>(wh_)));
}

}  // namespace unified_bench
