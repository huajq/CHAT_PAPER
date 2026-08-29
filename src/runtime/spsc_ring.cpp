// Task 7D-1: bounded SPSC ring implementation. See include/chat/spsc_ring.hpp
// for the contract. Monotonic 64-bit cursors index the fixed slot array
// through mask_; head_ and tail_ each have a single writer, so the writer
// reads its own cursor relaxed and publishes with a release store, while the
// other side reads with acquire.

#include "chat/spsc_ring.hpp"

#include <stdexcept>

namespace chat {

namespace {

std::size_t checkedCapacity(std::size_t capacity) {
    if (capacity == 0 || (capacity & (capacity - 1)) != 0) {
        throw std::invalid_argument(
            "SpscRing capacity must be a non-zero power of two");
    }
    return capacity;
}

}  // namespace

SpscRing::SpscRing(std::size_t capacity)
    : capacity_(checkedCapacity(capacity)),
      mask_(capacity_ - 1),
      slots_(std::make_unique<InstallTask[]>(capacity_)) {}

bool SpscRing::tryEnqueue(InstallTask&& task) noexcept {
    if (admissionClosed_.load(std::memory_order_acquire)) {
        return false;
    }
    const std::uint64_t head = head_.load(std::memory_order_relaxed);  // sole writer
    const std::uint64_t tail = tail_.load(std::memory_order_acquire);
    if (head - tail >= capacity_) {
        return false;  // full: reject; the caller keeps its un-moved task
    }
    slots_[head & mask_] = std::move(task);
    head_.store(head + 1, std::memory_order_release);  // publish the slot
    accepted_.fetch_add(1, std::memory_order_release);  // only after publication
    return true;
}

bool SpscRing::tryDequeue(InstallTask& task) noexcept {
    const std::uint64_t tail = tail_.load(std::memory_order_relaxed);  // sole writer
    const std::uint64_t head = head_.load(std::memory_order_acquire);
    if (head == tail) {
        return false;  // empty
    }
    task = std::move(slots_[tail & mask_]);  // slot batch ref drops to null
    tail_.store(tail + 1, std::memory_order_release);
    return true;
}

void SpscRing::closeForShutdown() noexcept {
    admissionClosed_.store(true, std::memory_order_release);
}

std::uint64_t SpscRing::accepted() const noexcept {
    return accepted_.load(std::memory_order_acquire);
}

std::uint64_t SpscRing::completed() const noexcept {
    return completed_.load(std::memory_order_acquire);
}

void SpscRing::markCompleted() noexcept {
    completed_.fetch_add(1, std::memory_order_release);
}

}  // namespace chat
