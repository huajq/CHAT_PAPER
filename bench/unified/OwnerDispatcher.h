#pragma once

#include "Workload.h"

#include <numa.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

namespace unified_bench {

enum class OwnerPayloadMode { Keys, Ops };

struct OwnerDispatchConfig {
    std::uint32_t teamCount = 1;
    std::uint32_t workerCount = 1;
    std::uint64_t sourceChunkSize = 8192;
    std::uint32_t sectionSize = 2048;
    std::uint32_t queueCapacity = 1024;
    std::uint32_t slotsPerTarget = 2;
    OwnerPayloadMode mode = OwnerPayloadMode::Keys;
};

struct OwnedTaskView {
    const Op* ops;
    const std::int64_t* keys;
    std::uint32_t count;
};

class OwnerDispatcher {
public:
    OwnerDispatcher(const Op* ops, std::uint64_t count,
                    OwnerDispatchConfig config,
                    std::vector<int> targetNumaNodes)
        : ops_(ops), count_(count), cfg_(config) {
        if (count_ != 0 && ops_ == nullptr) {
            throw std::invalid_argument("owner dispatcher requires input ops");
        }
        if (cfg_.teamCount == 0 || cfg_.teamCount > kMaxTeams ||
            cfg_.workerCount == 0 || cfg_.sourceChunkSize == 0 ||
            cfg_.sectionSize == 0 ||
            cfg_.sectionSize > kMaxSection || cfg_.queueCapacity < 2 ||
            (cfg_.queueCapacity & (cfg_.queueCapacity - 1)) != 0 ||
            cfg_.slotsPerTarget == 0 ||
            targetNumaNodes.size() != cfg_.teamCount) {
            throw std::invalid_argument("invalid owner dispatcher configuration");
        }
        queues_.reserve(cfg_.teamCount);
        for (std::uint32_t team = 0; team < cfg_.teamCount; ++team) {
            queues_.push_back(std::make_unique<Queue>(cfg_.queueCapacity));
        }
        const std::size_t totalSlots = static_cast<std::size_t>(cfg_.workerCount) *
            cfg_.teamCount * cfg_.slotsPerTarget;
        slots_.reserve(totalSlots);
        try {
            for (std::uint32_t worker = 0; worker < cfg_.workerCount; ++worker) {
                for (std::uint32_t target = 0; target < cfg_.teamCount; ++target) {
                    for (std::uint32_t i = 0; i < cfg_.slotsPerTarget; ++i) {
                        const int node = targetNumaNodes[target];
                        void* memory = nullptr;
                        if (numa_available() >= 0) {
                            if (node < 0 || node > numa_max_node()) {
                                throw std::invalid_argument("owner target NUMA node is invalid");
                            }
                            memory = numa_alloc_onnode(sizeof(PayloadSlot), node);
                        } else {
                            memory = ::operator new(sizeof(PayloadSlot));
                        }
                        if (memory == nullptr) throw std::bad_alloc();
                        PayloadSlot* slot = new (memory) PayloadSlot();
                        slots_.push_back(slot);
                    }
                }
            }
        } catch (...) {
            releaseSlots();
            throw;
        }
    }

    ~OwnerDispatcher() { releaseSlots(); }

    OwnerDispatcher(const OwnerDispatcher&) = delete;
    OwnerDispatcher& operator=(const OwnerDispatcher&) = delete;

    template <typename Route, typename Execute>
    void run(std::uint32_t worker, std::uint32_t team,
             Route&& route, Execute&& execute) {
        if (worker >= cfg_.workerCount || team >= cfg_.teamCount) {
            throw std::invalid_argument("owner dispatcher worker/team out of range");
        }
        bool producing = true;
        try {
            for (;;) {
                if (aborted()) return;
                bool worked = false;
                if (producing) {
                    if (produceOne(worker, team, route, execute)) {
                        worked = true;
                    } else {
                        producing = false;
                        producersDone_.fetch_add(1, std::memory_order_release);
                    }
                }
                worked = consumeOne(team, execute) || worked;
                if (finished()) return;
                if (!worked) _mm_pause();
            }
        } catch (...) {
            abort();
            throw;
        }
    }

    void abort() noexcept { aborted_.store(true, std::memory_order_release); }

    bool aborted() const noexcept {
        return aborted_.load(std::memory_order_acquire);
    }

    bool finished() const noexcept {
        return aborted() ||
               (producersDone_.load(std::memory_order_acquire) == cfg_.workerCount &&
                producedTasks_.load(std::memory_order_acquire) ==
                    completedTasks_.load(std::memory_order_acquire));
    }

    std::uint64_t producedTasks() const noexcept {
        return producedTasks_.load(std::memory_order_acquire);
    }

    std::uint64_t completedTasks() const noexcept {
        return completedTasks_.load(std::memory_order_acquire);
    }

private:
    static constexpr std::uint32_t kMaxTeams = 8;
    static constexpr std::uint32_t kMaxSection = 4096;

    struct PayloadSlot {
        union Payload {
            std::int64_t keys[kMaxSection];
            Op ops[kMaxSection];
        };

        alignas(64) std::atomic<std::uint8_t> state{0};
        std::uint32_t count = 0;
        Payload payload{};
    };

    class Queue {
    public:
        explicit Queue(std::uint32_t capacity)
            : capacity_(capacity), mask_(capacity - 1),
              slots_(new QueueSlot[capacity]) {
            for (std::uint32_t i = 0; i < capacity_; ++i) {
                slots_[i].sequence.store(i, std::memory_order_relaxed);
            }
        }

        bool enqueue(PayloadSlot* payload) noexcept {
            std::uint64_t pos = head_.load(std::memory_order_relaxed);
            for (;;) {
                QueueSlot& slot = slots_[pos & mask_];
                const std::uint64_t sequence =
                    slot.sequence.load(std::memory_order_acquire);
                const auto diff = static_cast<std::int64_t>(sequence) -
                                  static_cast<std::int64_t>(pos);
                if (diff == 0) {
                    if (head_.compare_exchange_weak(pos, pos + 1,
                                                    std::memory_order_acq_rel)) {
                        slot.payload = payload;
                        slot.sequence.store(pos + 1, std::memory_order_release);
                        return true;
                    }
                } else if (diff < 0) {
                    return false;
                } else {
                    pos = head_.load(std::memory_order_relaxed);
                }
            }
        }

        bool dequeue(PayloadSlot*& payload) noexcept {
            std::uint64_t pos = tail_.load(std::memory_order_relaxed);
            for (;;) {
                QueueSlot& slot = slots_[pos & mask_];
                const std::uint64_t sequence =
                    slot.sequence.load(std::memory_order_acquire);
                const auto diff = static_cast<std::int64_t>(sequence) -
                                  static_cast<std::int64_t>(pos + 1);
                if (diff == 0) {
                    if (tail_.compare_exchange_weak(pos, pos + 1,
                                                    std::memory_order_acq_rel)) {
                        payload = slot.payload;
                        slot.sequence.store(pos + capacity_,
                                            std::memory_order_release);
                        return true;
                    }
                } else if (diff < 0) {
                    return false;
                } else {
                    pos = tail_.load(std::memory_order_relaxed);
                }
            }
        }

    private:
        struct QueueSlot {
            std::atomic<std::uint64_t> sequence{0};
            PayloadSlot* payload = nullptr;
        };

        const std::uint32_t capacity_;
        const std::uint32_t mask_;
        std::unique_ptr<QueueSlot[]> slots_;
        alignas(64) std::atomic<std::uint64_t> head_{0};
        alignas(64) std::atomic<std::uint64_t> tail_{0};
    };

    void releaseSlots() noexcept {
        for (PayloadSlot* slot : slots_) {
            if (slot == nullptr) continue;
            slot->~PayloadSlot();
            if (numa_available() >= 0) {
                numa_free(slot, sizeof(PayloadSlot));
            } else {
                ::operator delete(slot);
            }
        }
        slots_.clear();
    }

    PayloadSlot* slotAt(std::uint32_t worker, std::uint32_t target,
                        std::uint32_t index) noexcept {
        const std::size_t position =
            (static_cast<std::size_t>(worker) * cfg_.teamCount + target) *
                cfg_.slotsPerTarget + index;
        return slots_[position];
    }

    PayloadSlot* acquireSlot(std::uint32_t worker,
                             std::uint32_t target) noexcept {
        for (std::uint32_t i = 0; i < cfg_.slotsPerTarget; ++i) {
            PayloadSlot* slot = slotAt(worker, target, i);
            if (slot->state.load(std::memory_order_acquire) != 0) continue;
            slot->state.store(1, std::memory_order_relaxed);
            slot->count = 0;
            return slot;
        }
        return nullptr;
    }

    template <typename Execute>
    bool consumeOne(std::uint32_t team, Execute&& execute) {
        PayloadSlot* slot = nullptr;
        if (!queues_[team]->dequeue(slot)) return false;
        const OwnedTaskView view{
            cfg_.mode == OwnerPayloadMode::Ops ? slot->payload.ops : nullptr,
            cfg_.mode == OwnerPayloadMode::Keys ? slot->payload.keys : nullptr,
            slot->count};
        execute(view);
        slot->state.store(0, std::memory_order_release);
        completedTasks_.fetch_add(1, std::memory_order_release);
        return true;
    }

    template <typename Execute>
    void publish(std::uint32_t team, std::uint32_t target,
                 PayloadSlot* slot, Execute&& execute) {
        while (!queues_[target]->enqueue(slot)) {
            if (aborted()) return;
            if (!consumeOne(team, execute)) _mm_pause();
        }
        producedTasks_.fetch_add(1, std::memory_order_release);
    }

    template <typename Route, typename Execute>
    bool produceOne(std::uint32_t worker, std::uint32_t team,
                    Route&& route, Execute&& execute) {
        const std::uint64_t begin = inputCursor_.fetch_add(
            cfg_.sourceChunkSize, std::memory_order_relaxed);
        if (begin >= count_) return false;
        const std::uint64_t end =
            begin + cfg_.sourceChunkSize < count_
                ? begin + cfg_.sourceChunkSize : count_;
        const Op* chunk = ops_ + begin;
        std::array<PayloadSlot*, kMaxTeams> active{};
        for (std::uint64_t i = 0; i < end - begin; ++i) {
            if (cfg_.mode == OwnerPayloadMode::Keys &&
                chunk[i].kind != OpKind::Read) {
                throw std::invalid_argument("owner key dispatcher requires read ops");
            }
            const std::uint32_t target = route(chunk[i].key);
            if (target >= cfg_.teamCount) {
                throw std::invalid_argument("owner route returned invalid team");
            }
            PayloadSlot*& slot = active[target];
            while (slot == nullptr) {
                if (aborted()) return false;
                slot = acquireSlot(worker, target);
                if (slot == nullptr && !consumeOne(team, execute)) _mm_pause();
            }
            if (cfg_.mode == OwnerPayloadMode::Keys) {
                slot->payload.keys[slot->count] =
                    static_cast<std::int64_t>(chunk[i].key);
            } else {
                slot->payload.ops[slot->count] = chunk[i];
            }
            ++slot->count;
            if (slot->count == cfg_.sectionSize) {
                publish(team, target, slot, execute);
                active[target] = nullptr;
            }
        }
        for (std::uint32_t target = 0; target < cfg_.teamCount; ++target) {
            if (active[target] != nullptr) {
                publish(team, target, active[target], execute);
            }
        }
        return true;
    }

    const Op* ops_;
    const std::uint64_t count_;
    const OwnerDispatchConfig cfg_;
    std::atomic<std::uint64_t> inputCursor_{0};
    std::atomic<std::uint64_t> producedTasks_{0};
    std::atomic<std::uint64_t> completedTasks_{0};
    std::atomic<std::uint32_t> producersDone_{0};
    std::atomic<bool> aborted_{false};
    std::vector<std::unique_ptr<Queue>> queues_;
    std::vector<PayloadSlot*> slots_;
};

}  // namespace unified_bench
