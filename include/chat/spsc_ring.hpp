#ifndef CHAT_SPSC_RING_HPP
#define CHAT_SPSC_RING_HPP

// Task 7D-1: bounded single-producer/single-consumer ring for the WN -> CN
// InstallTask handoff.
//
// Contract:
//   - Fixed capacity, a non-zero power of two chosen at construction; the
//     slot array is allocated ONCE by the constructor. tryEnqueue/tryDequeue
//     never allocate, never spin, never overwrite a live slot, never copy
//     entry vectors (there are none — InstallTask is metadata + one handle)
//     and never query owners.
//   - Threading: exactly one producer thread calls tryEnqueue/
//     closeForShutdown; exactly one consumer thread calls tryDequeue/
//     markCompleted. accepted()/completed() may be read from any thread
//     (they are single-writer atomics published with release ordering).
//   - tryEnqueue returns false when the ring is full or admission is
//     closed; on false the argument is NOT moved from, so the caller keeps
//     its batch and may retry or drop it — the ring never loses a batch on
//     its own. On true the task is moved into its slot, the slot is
//     published (release store of the producer cursor) and only then is
//     accepted() incremented, so accepted() never exceeds the number of
//     consumer-visible tasks.
//   - tryDequeue returns false when the ring is empty; on true it moves
//     the oldest published task out (strict FIFO).
//   - closeForShutdown() is one-way and idempotent: after it, tryEnqueue
//     always fails, while already-accepted tasks remain dequeueable (drain
//     semantics). It does not touch accepted()/completed(). It is called
//     exactly once per ring, at FRAMEWORK SHUTDOWN (Task 7E-2): the ring is
//     a framework-lifetime object reused across generations, so a
//     generation close is never a ring close — the generation admission
//     gate lives at the CooperativeNode level.
//   - completed() changes ONLY through markCompleted(), which the consumer
//     calls once per dequeued task after the install commits; dequeueing or
//     closing never completes anything. accepted()/completed() are
//     cumulative for the framework lifetime and are never cleared;
//     per-generation deltas are derived by unsigned subtraction of
//     snapshots. The completion condition is accepted == completed (+
//     failed at the CN level), not ring emptiness.
//   - The caller must join both threads before destruction; the ring does
//     not synchronize its own teardown.

#include "chat/install_task.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace chat {

class SpscRing {
public:
    // Storage is allocated here exactly once. Throws std::invalid_argument
    // when capacity is 0 or not a power of two, std::bad_alloc on
    // allocation failure; a failed construction publishes nothing.
    explicit SpscRing(std::size_t capacity);
    SpscRing(const SpscRing&) = delete;
    SpscRing& operator=(const SpscRing&) = delete;
    ~SpscRing() = default;

    bool tryEnqueue(InstallTask&& task) noexcept;
    bool tryDequeue(InstallTask& task) noexcept;
    // One-way producer-side admission close, called exactly once per ring
    // at framework shutdown (never per generation); idempotent.
    void closeForShutdown() noexcept;
    // Cumulative producer-published / consumer-completed counts; never
    // cleared for the ring's framework lifetime.
    std::uint64_t accepted() const noexcept;
    std::uint64_t completed() const noexcept;
    void markCompleted() noexcept;

private:
    const std::size_t capacity_;  // non-zero power of two
    const std::size_t mask_;      // capacity_ - 1
    std::unique_ptr<InstallTask[]> slots_;

    // Producer and consumer cursors (and the admission flag) live on
    // separate cache lines: the two threads never share a line falsely.
    alignas(64) std::atomic<std::uint64_t> head_{0};       // producer: next publish slot
    alignas(64) std::atomic<std::uint64_t> tail_{0};       // consumer: next dequeue slot
    alignas(64) std::atomic<bool> admissionClosed_{false}; // producer-written, one-way
    alignas(64) std::atomic<std::uint64_t> accepted_{0};   // producer-published count
    alignas(64) std::atomic<std::uint64_t> completed_{0};  // consumer-completed count
};

}  // namespace chat

#endif  // CHAT_SPSC_RING_HPP
