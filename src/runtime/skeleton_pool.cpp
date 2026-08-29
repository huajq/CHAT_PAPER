#include "chat/skeleton_pool.hpp"

#include <bit>

#include <new>
#include <stdexcept>

#include <numa.h>

namespace chat {

namespace {

constexpr std::size_t kL1Count = 128;

}  // namespace

SkeletonPool::SkeletonPool(int numaNode, std::size_t copies) {
    const std::uint64_t allOwned[2] = {~std::uint64_t{0}, ~std::uint64_t{0}};
    buildCopies(numaNode, copies, allOwned);
}

void SkeletonPool::buildCopies(int numaNode, std::size_t copies,
                               const std::uint64_t ownedBranches[2]) {
    if (copies_ != nullptr) {
        throw std::logic_error("SkeletonPool::buildCopies called twice");
    }
    if (copies == 0) {
        throw std::invalid_argument("SkeletonPool requires at least one copy");
    }
    copyCount_ = copies;
    copies_ = new Copy[copyCount_];
    const std::uint32_t ownedCount =
        static_cast<std::uint32_t>(std::popcount(ownedBranches[0]) +
                                   std::popcount(ownedBranches[1]));
    const std::size_t nodesBytes =
        (1 + kL1Count) * sizeof(ARTPOOL_OLC::N256);
    for (std::size_t c = 0; c < copyCount_; ++c) {
        Copy &copy = copies_[c];
        copy.bytes = nodesBytes;
        copy.region = numa_alloc_onnode(copy.bytes, numaNode);
        if (copy.region == nullptr) {
            throw std::bad_alloc();
        }
        auto *nodes = static_cast<ARTPOOL_OLC::N256 *>(copy.region);
        copy.root = new (nodes) ARTPOOL_OLC::N256(nullptr, 0);
        copy.l1 = nodes + 1;
        for (std::size_t i = 0; i < kL1Count; ++i) {
            new (copy.l1 + i) ARTPOOL_OLC::N256(nullptr, 0);
            copy.root->children[i].first = 0;
            copy.root->children[i].second = 0;
            storeSlotRelaxed(
                copy.root->children[i],
                ARTPOOL_OLC::InlineChildSlot::encodeInternal(copy.l1 + i));
        }
        // Deepening arena sized by OWNED branches only: a WN writes just
        // to its routed branches (32 of 128 in the 4-WN config), so the
        // eager byte-2 level of the other 96 branches was unreachable
        // waste (~102 MB per copy). deepAlloc never exceeds capacity and
        // returns nullptr on exhaustion, so an unexpected branch simply
        // stays organic.
        copy.deepBytes =
            static_cast<std::size_t>(ownedCount) * 256 *
            sizeof(ARTPOOL_OLC::N256);
        copy.deepRegion = numa_alloc_onnode(copy.deepBytes, numaNode);
        if (copy.deepRegion == nullptr) {
            throw std::bad_alloc();
        }
        copy.deepChunks = new ARTPOOL_OLC::N256 *[ownedCount * 256];
        copy.deepCapacity = ownedCount * 256;
        copy.deepFree = 0;
        copy.deepBump = 0;
        copy.branchCounts = new std::uint32_t[kL1Count]();
        // Start owned branches fully deepened: generation 1 inserts
        // directly into the skel1deep shape instead of paying the organic
        // byte-1 SMO storm. Non-owned branches are never written (routing
        // guarantees it), so they are left organic.
        for (std::uint32_t b = 0; b < kL1Count; ++b) {
            if ((ownedBranches[b / 64] >> (b % 64)) & 1ull) {
                deepenBranch(&copy, b);
            }
        }
        copy.state.store(Copy::State::Clean, std::memory_order_release);
    }
}

SkeletonPool::~SkeletonPool() {
    for (std::size_t c = 0; c < copyCount_; ++c) {
        if (copies_[c].region != nullptr) {
            numa_free(copies_[c].region, copies_[c].bytes);
        }
        if (copies_[c].deepRegion != nullptr) {
            numa_free(copies_[c].deepRegion, copies_[c].deepBytes);
        }
        delete[] copies_[c].deepChunks;
        delete[] copies_[c].branchCounts;
    }
    delete[] copies_;
}

SkeletonPool::Copy *SkeletonPool::tryAcquire() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    for (std::size_t c = 0; c < copyCount_; ++c) {
        Copy &copy = copies_[c];
        Copy::State expected = Copy::State::Clean;
        if (copy.state.compare_exchange_strong(expected, Copy::State::InUse,
                                               std::memory_order_acq_rel)) {
            return &copy;
        }
    }
    return nullptr;
}

void SkeletonPool::releaseForClearing(Copy *copy) noexcept {
    copy->state.store(Copy::State::Dirty, std::memory_order_release);
}

void SkeletonPool::clear(Copy *copy) noexcept {
    copy->state.store(Copy::State::Clearing, std::memory_order_release);
    using ARTPOOL_OLC::InlineChildSlot;
    using ARTPOOL_OLC::N256;
    for (std::size_t i = 0; i < kL1Count; ++i) {
        N256 *node = copy->l1 + i;
        if (node->exactCount.load(std::memory_order_relaxed) == 0) {
            continue;  // untouched this generation
        }
        for (auto &slot : node->children) {
            if (loadSlotRelaxed(slot).kind() != ARTPOOL_OLC::SlotKind::Null) {
                storeSlotRelaxed(slot, InlineChildSlot::null());
            }
        }
        node->exactCount.store(0, std::memory_order_relaxed);
    }
    copy->state.store(Copy::State::Clean, std::memory_order_release);
}

ARTPOOL_OLC::N256 *SkeletonPool::deepAlloc(Copy *copy) noexcept {
    if (copy->deepFree > 0) {
        return copy->deepChunks[--copy->deepFree];
    }
    if (copy->deepBump >= copy->deepCapacity) {
        return nullptr;
    }
    return static_cast<ARTPOOL_OLC::N256 *>(copy->deepRegion) +
           copy->deepBump++;
}

void SkeletonPool::deepFree(Copy *copy, ARTPOOL_OLC::N256 *node) noexcept {
    copy->deepChunks[copy->deepFree++] = node;
}

void SkeletonPool::deepenBranch(Copy *copy, std::uint32_t branch) noexcept {
    ARTPOOL_OLC::N256 *node = copy->l1 + branch;
    for (std::size_t j = 0; j < 256; ++j) {
        if (ARTPOOL_OLC::loadSlotRelaxed(node->children[j]).kind() ==
            ARTPOOL_OLC::SlotKind::Null) {
            ARTPOOL_OLC::N256 *child = deepAlloc(copy);
            if (child == nullptr) {
                return;  // arena exhausted: leave the rest organic
            }
            new (child) ARTPOOL_OLC::N256(nullptr, 0);
            storeSlotRelaxed(node->children[j],
                             ARTPOOL_OLC::InlineChildSlot::encodeInternal(child));
        }
    }
}

void SkeletonPool::retireBranch(Copy *copy, std::uint32_t branch) noexcept {
    ARTPOOL_OLC::N256 *node = copy->l1 + branch;
    for (std::size_t j = 0; j < 256; ++j) {
        const ARTPOOL_OLC::InlineChildSlot slot =
            ARTPOOL_OLC::loadSlotRelaxed(node->children[j]);
        if (slot.kind() == ARTPOOL_OLC::SlotKind::Internal) {
            auto *child = static_cast<ARTPOOL_OLC::N256 *>(slot.decodeInternal());
            storeSlotRelaxed(node->children[j],
                             ARTPOOL_OLC::InlineChildSlot::null());
            deepFree(copy, child);
        } else if (slot.kind() != ARTPOOL_OLC::SlotKind::Null) {
            storeSlotRelaxed(node->children[j],
                             ARTPOOL_OLC::InlineChildSlot::null());
        }
    }
    node->exactCount.store(0, std::memory_order_relaxed);
}

}  // namespace chat
