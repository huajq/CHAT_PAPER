// Scan-dedicated bounded reader (does NOT share Tree::range's contract).
// Emits every key at most once, in ascending order, with the CSP-L
// authoritative value, under concurrent writes, without taking any write
// lock and without ever making the writer wait on the scan.
//
// Concurrency contract:
//  - versioned tiers (N4/N16/N48, and prefix-carrying N256) use the node's
//    OLC version window (readLockOrRestart -> private snapshot ->
//    readUnlockOrRestart); any version failure re-seeks from the root at
//    the conflict key instead of discarding emitted output.
//  - frontier tiers (prefixLength == 0 N256, published by whole-slot CAS
//    with an unchanged node version) read every slot through loadSlotLight
//    (tear-safe by construction); a persistently malformed/reclassified
//    slot is treated as a version conflict.
//  - N48 skips both empty and sentinel (unpublished) childIndex entries,
//    so it never reads children[49].
//  - obsolete nodes are never followed: readLockOrRestart's needRestart
//    path becomes a bounded local re-seek (at most maxSeeks per call), so
//    the reader can never livelock on an obsolete marker.
//  - emission coalesces per key on the fly with the CSP-L authority rule
//    (shallower copy wins, then later mint), so no post-pass and no large
//    scratch are needed; duplicates minted by racing appends or splits
//    resolve to exactly one value per key.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "artpool_olc/Tree.h"

namespace ARTPOOL_OLC {

enum class ScanStatus : std::uint8_t {
    Complete,        // reached the end of the key space
    LimitReached,    // out[] filled; resume at resumeKey
    RetryExhausted,  // seek budget blown under write pressure; resume at resumeKey
};

struct ScanResult {
    std::size_t count = 0;
    ScanStatus status = ScanStatus::Complete;
    // Strictly greater than the last emitted key; 0 when status == Complete.
    std::uint64_t resumeKey = 0;
};

// Optional per-call instrumentation (nullptr by default; populated only
// when non-null is passed, for scan micro-benchmarks).
struct ScanStats {
    std::uint64_t seekNs = 0;       // all descendTo time (initial + re-seeks)
    std::uint64_t walkNs = 0;       // mainLoop time excluding re-seeks
    std::uint64_t nodesVisited = 0; // snapshotChildren calls
    std::uint64_t seeksUsed = 0;    // seek budget consumed
};

// Bounded in-order scan of one tree. Writes up to capacity finalized
// {key, value} pairs into out (ascending, unique, CSP-L-resolved).
// resumeKey is always (last emitted key + 1), or startInclusive if nothing
// was emitted; a following call with startInclusive = resumeKey continues
// with no gap and no duplicate.
//
// ScanCursor below is the same engine with its state externalized so a
// scheduler (CN scan service, WN-side multi-op interleave) can advance
// several scans cooperatively within a work budget instead of draining
// each one synchronously. scanRange is implemented as a thin driver over
// beginScan/stepScan, so both forms share one kernel.

// One frame of the walk: the node, the resume byte within its snapshot,
// and the key position where its compressed prefix starts (the endByte
// window for its children derives from level + prefixLen, computed inside
// the node version window).
struct ScanFrame {
    const N *node = nullptr;
    std::uint16_t nextByte = 0;
    std::uint32_t level = 0;
    // The OLC version this frame was left at when the walk descended into
    // a child (0 while not yet validated). A return re-reads and compares
    // instead of re-snapshotting: unchanged means the raw layout is still
    // authoritative and consumption resumes from nextByte directly.
    std::uint64_t version = 0;
    // Held sorted entries for small (N4/N16) nodes: positional arrays are
    // insertion order, so the first visit collects and stable-sorts them
    // by byte once; return visits re-validate the frame version and keep
    // consuming from smallPos without re-collecting. smallCount == 0 both
    // means "not yet collected" and selects the raw path (N48/N256).
    std::uint8_t smallBytes[16];
    InlineChildSlot smallSlots[16];
    std::uint8_t smallCount = 0;
    std::uint8_t smallPos = 0;
};

struct ScanHeapLeaf {
    std::uint64_t key;
    std::uint64_t value;
    std::uint16_t depth;
};

enum class ScanStepStatus : std::uint8_t {
    Yielded,         // work budget spent; resume with the same cursor
    PageFull,        // output capacity filled (resumeKey in cursor)
    RangeEnd,        // reached the endExclusive cap (resumeKey in cursor)
    TreeEnd,         // key space exhausted; resumeKey == 0
    RetryExhausted,  // seek budget blown under write pressure
    Aborted,         // the external abort flag fired
};

// The complete resumable state of one bounded scan. Small by design
// (~1 KiB): snapshots are transient and re-taken on resume, so no
// per-level item arrays live here. Pending and deferred keys stay inside
// the cursor across yields; they are never flushed early to make a later
// retry repair them.
struct ScanCursor {
    static constexpr std::size_t kMaxDepth = 16;
    static constexpr std::size_t kMaxDeferred = 16;

    ScanFrame stack[kMaxDepth];
    int depth = -1;
    std::uint32_t seeksLeft = 0;

    std::size_t emitted = 0;
    std::uint64_t lastFinalKey = 0;
    bool hasFinal = false;

    bool hasPending = false;
    std::uint64_t pKey = 0;
    std::uint64_t pValue = 0;
    std::uint16_t pDepth = 0;

    ScanHeapLeaf heap[kMaxDeferred];
    std::size_t heapCount = 0;

    std::uint64_t seekStart = 0;
    std::uint64_t endExclusive = ~std::uint64_t{0};
    const std::atomic<bool> *abortFlag = nullptr;
    bool started = false;

    std::uint64_t resumeKey = 0;

    // Plain counters and the optional timing sink: when non-null, seek
    // time is accumulated inside descents (the driver computes walkNs).
    std::uint64_t nodesVisited = 0;
    ScanStats *stats = nullptr;
};

// Initializes the cursor for a fresh bounded scan. seeksLeft is the
// re-seek budget for the whole scan (16 matches the scanRange default).
void beginScan(ScanCursor &cursor, const Tree &tree,
               std::uint64_t startInclusive, std::uint64_t endExclusive,
               const std::atomic<bool> *abortFlag,
               std::uint32_t seekBudget = 16, ScanStats *stats = nullptr);

// Advances the scan by at most workBudget node snapshots, writing newly
// finalized entries (ascending) into out until outCapacity. Yielded means
// the budget ran out mid-scan with state intact; the terminal statuses
// carry cursor.resumeKey per the scan contract (strictly greater than the
// last emitted key, 0 on TreeEnd).
ScanStepStatus stepScan(ScanCursor &cursor, const Tree &tree,
                        LeafEntry *out, std::size_t outCapacity,
                        std::size_t workBudget);

// endExclusive (default unbounded): candidates at or above it are never
// emitted; the scan stops with LimitReached and resumeKey == endExclusive
// (or the pending key when the page is also full), so a merge caller can
// bound a scan to another source's page end and resume seamlessly.
// abortFlag (default none): between node visits the walk polls it and, on
// abort, stops with LimitReached and a natural resumeKey, so a capped
// catch-up scan can continue seamlessly (delegated-scan overlap).
ScanResult scanRange(const Tree &tree,
                     std::uint64_t startInclusive,
                     LeafEntry *out,
                     std::size_t capacity,
                     std::uint32_t maxSeeks = 16,
                     ScanStats *stats = nullptr,
                     std::uint64_t endExclusive = ~std::uint64_t{0},
                     const std::atomic<bool> *abortFlag = nullptr);

}  // namespace ARTPOOL_OLC
