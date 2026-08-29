#include "artpool_olc/Tree.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <chrono>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr std::size_t kArenaAlignment = 64;
constexpr std::size_t kArenaBytes = 4 * 1024 * 1024;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Test keys are plain non-negative int64 values (the tree's key domain).
constexpr std::int64_t fixedKey(std::uint64_t value) {
    return static_cast<std::int64_t>(value);
}

class AlignedArena {
public:
    void* allocate(std::size_t size) {
        std::lock_guard<std::mutex> lock(mutex_);
        const std::size_t alignedCursor =
            (cursor_ + kArenaAlignment - 1) & ~(kArenaAlignment - 1);
        if (alignedCursor > storage_.size() || size > storage_.size() - alignedCursor) {
            throw std::runtime_error("ARTPOOL test arena exhausted");
        }
        void* result = storage_.data() + alignedCursor;
        require(reinterpret_cast<std::uintptr_t>(result) % kArenaAlignment == 0,
                "ARTPOOL pool callback returned an unaligned address");
        cursor_ = alignedCursor + size;
        ++allocationCount_;
        return result;
    }

    std::size_t allocationCount() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return allocationCount_;
    }

private:
    alignas(kArenaAlignment) std::array<std::byte, kArenaBytes> storage_{};
    std::size_t cursor_ = 0;
    std::size_t allocationCount_ = 0;
    mutable std::mutex mutex_;
};

class TreeFixture {
public:
    explicit TreeFixture(bool initializeDirectNodes = true)
        : arena_(std::make_unique<AlignedArena>()),
          tree_(std::make_unique<ARTPOOL_OLC::Tree>(ARTPOOL_OLC::TreeCallbacks{
              this, &TreeFixture::allocate, &TreeFixture::allocateOwned,
              &TreeFixture::deallocateOwned})) {
        if (initializeDirectNodes) {
            tree_->initDirectNodes();
        }
    }

    TreeFixture(const TreeFixture&) = delete;
    TreeFixture& operator=(const TreeFixture&) = delete;

    std::uint64_t insert(std::int64_t key, std::uint64_t tid) {
        tree_->insert(key, tid);
        return tree_->lookup(key);
    }

    std::uint64_t lookup(std::int64_t key) {
        return tree_->lookup(key);
    }

    std::optional<std::uint64_t> lookupValue(std::int64_t key) {
        return tree_->lookupValue(static_cast<std::uint64_t>(key));
    }

    void remove(std::int64_t key, std::uint64_t tid) {
        tree_->remove(key, tid);
    }

    ARTPOOL_OLC::Tree& tree() { return *tree_; }
    std::size_t poolAllocationCount() const { return arena_->allocationCount(); }

private:
    static void* allocate(void* context, std::size_t size, std::size_t alignment) {
        auto* fixture = static_cast<TreeFixture*>(context);
        void* result = fixture->arena_->allocate(size);
        require(reinterpret_cast<std::uintptr_t>(result) % alignment == 0,
                "TreeFixture arena returned insufficient alignment");
        return result;
    }

    static void* allocateOwned(void*, std::size_t size, std::size_t alignment) {
        return ::operator new(size, std::align_val_t(alignment));
    }

    static void deallocateOwned(void*, void* address, std::size_t,
                                std::size_t alignment) {
        ::operator delete(address, std::align_val_t(alignment));
    }

    std::unique_ptr<AlignedArena> arena_;
    std::unique_ptr<ARTPOOL_OLC::Tree> tree_;
};

struct ContextFixture {
    AlignedArena arena;
    std::atomic<std::size_t> maximumRequestedAlignment{0};

    static void* allocate(void* context, std::size_t size, std::size_t alignment) {
        auto& fixture = *static_cast<ContextFixture*>(context);
        require(alignment != 0 && (alignment & (alignment - 1)) == 0,
                "Tree requested a non-power-of-two alignment");
        std::size_t observed = fixture.maximumRequestedAlignment.load(std::memory_order_relaxed);
        while (observed < alignment &&
               !fixture.maximumRequestedAlignment.compare_exchange_weak(
                   observed, alignment, std::memory_order_relaxed)) {
        }
        void* result = fixture.arena.allocate(size);
        require(reinterpret_cast<std::uintptr_t>(result) % alignment == 0,
                "context allocator result does not satisfy requested alignment");
        return result;
    }

    static void* allocateOwned(void*, std::size_t size, std::size_t alignment) {
        return ::operator new(size, std::align_val_t(alignment));
    }

    static void deallocateOwned(void*, void* address, std::size_t,
                                std::size_t alignment) {
        ::operator delete(address, std::align_val_t(alignment));
    }

    ARTPOOL_OLC::TreeCallbacks callbacks() {
        return {this, &ContextFixture::allocate, &ContextFixture::allocateOwned,
                &ContextFixture::deallocateOwned};
    }
};

void testContextCallbacks() {
    auto firstContext = std::make_unique<ContextFixture>();
    auto secondContext = std::make_unique<ContextFixture>();
    ARTPOOL_OLC::Tree first(firstContext->callbacks());
    ARTPOOL_OLC::Tree second(secondContext->callbacks());
    first.initDirectNodes();
    second.initDirectNodes();

    const std::int64_t firstA = fixedKey(0x1100000000000001ULL);
    const std::int64_t firstB = fixedKey(0x1100000000000002ULL);
    const std::int64_t secondA = fixedKey(0x2200000000000001ULL);
    const std::int64_t secondB = fixedKey(0x2200000000000002ULL);

    std::thread firstWorker([&] {
        first.insert(firstA, 1);
        first.insert(firstB, 2);
    });
    std::thread secondWorker([&] {
        second.insert(secondA, 1);
        second.insert(secondB, 2);
    });
    firstWorker.join();
    secondWorker.join();

    require(first.lookup(firstA) == 1 && first.lookup(firstB) == 2,
            "first Tree used another Tree's callback context");
    require(second.lookup(secondA) == 1 && second.lookup(secondB) == 2,
            "second Tree used another Tree's callback context");
    require(firstContext->maximumRequestedAlignment.load(std::memory_order_relaxed) >= alignof(ARTPOOL_OLC::N4),
            "context allocator did not receive node alignment");
    require(secondContext->maximumRequestedAlignment.load(std::memory_order_relaxed) >= alignof(ARTPOOL_OLC::N4),
            "second context allocator did not receive node alignment");

}

void testLockedDirectNodeRetained() {
    TreeFixture fixture;
    fixture.tree().buildBalancedTree(0x23);
    const std::int64_t key = fixedKey(0x2334000000000001ULL);
    fixture.insert(key, 9301);
    constexpr uint16_t slot = 0x2334;
    ARTPOOL_OLC::N *direct = fixture.tree().directNodeForTesting(slot);
    require(direct != nullptr, "locked-direct test has no direct node");
    // A control key under a different, unlocked anchor proves the reader
    // thread is live and able to complete lookups before it enters the
    // locked-anchor lookup.
    const std::int64_t controlKey = fixedKey(0x2335000000000001ULL);
    fixture.insert(controlKey, 9302);
    require(fixture.tree().directNodeForTesting(0x2335) != nullptr,
            "locked-direct test has no control anchor");

    bool needRestart = false;
    direct->writeLockOrRestart(needRestart);
    require(!needRestart, "could not lock direct node for test");

    // Behavior-based locked-retry coverage (b1-kv Task 6; replaces the
    // removed diagnostic counters): while the anchor stays write-locked the
    // locked-key lookup must not complete — its only blocking point is the
    // anchor's version lock, so a completed lookup would mean the slot was
    // cleared or bypassed — and the published slot must survive the
    // transient lock so the lookup returns the stored value after unlock.
    std::atomic<bool> controlDone{false};
    std::atomic<bool> lookupDone{false};
    std::optional<std::uint64_t> lookupResult;
    std::thread reader([&] {
        if (fixture.tree().lookupValue(controlKey) ==
            std::optional<std::uint64_t>{9302}) {
            controlDone.store(true, std::memory_order_release);
        }
        lookupResult = fixture.tree().lookupValue(key);
        lookupDone.store(true, std::memory_order_release);
    });

    // Violations are recorded, not thrown, so the failure path still unlocks
    // and joins before asserting (a mid-window throw would orphan the
    // spinning reader and terminate instead of reporting [FAIL]).
    const auto livenessDeadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!controlDone.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < livenessDeadline) {
        std::this_thread::yield();
    }
    const bool controlCompleted = controlDone.load(std::memory_order_acquire);
    const auto windowEnd =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    bool completedWhileLocked = false;
    while (std::chrono::steady_clock::now() < windowEnd) {
        if (lookupDone.load(std::memory_order_acquire)) {
            completedWhileLocked = true;
            break;
        }
        std::this_thread::yield();
    }
    const bool retained = fixture.tree().directNodeForTesting(slot) == direct;
    direct->writeUnlock();
    reader.join();

    require(controlCompleted,
            "reader could not complete an unlocked control lookup");
    require(!completedWhileLocked, "lookup passed a write-locked direct node");
    require(retained, "transient direct-node lock cleared the slot");
    require(lookupResult == std::optional<std::uint64_t>{9301},
            "lookup failed after direct node unlock");
    require(fixture.tree().directNodeForTesting(slot) == direct,
            "locked direct-node retry took the wrong recovery path");
}

void testObsoleteDirectNodeRepair() {
    TreeFixture fixture;
    fixture.tree().buildBalancedTree(0x42);
    constexpr uint16_t slot = 0x4235;
    std::vector<std::int64_t> keys;
    keys.reserve(256);
    for (std::uint32_t byte = 0; byte < 256; ++byte) {
        const std::int64_t key =
            fixedKey(0x4235000000000001ULL | (static_cast<std::uint64_t>(byte) << 40));
        keys.push_back(key);
        fixture.insert(key, 9400 + byte);
    }
    ARTPOOL_OLC::N *obsolete = fixture.tree().directNodeForTesting(slot);
    require(obsolete != nullptr && obsolete->getType() == ARTPOOL_OLC::NTypes::N256,
            "obsolete-repair test did not start from N256");

    for (std::uint32_t byte = 0; byte < 220; ++byte) {
        fixture.remove(keys[byte], 9400 + byte);
    }
    bool needRestart = false;
    const uint64_t obsoleteVersion = obsolete->readLockOrRestart(needRestart);
    require(needRestart && ARTPOOL_OLC::N::isObsolete(obsoleteVersion),
            "shrunken direct node was not marked obsolete");

    // Recreate the narrow stale-publication window deterministically.
    fixture.tree().setDirectNodeForTesting(slot, obsolete);
    // Behavior-based repair coverage (b1-kv Task 6; replaces the removed
    // diagnostic counters): the lookup through the stale anchor must observe
    // the obsolete version, clear the slot, and fall back to the live root
    // path — surviving keys still resolve, removed keys still miss, and the
    // slot ends cleared.
    require(fixture.lookupValue(keys[255]) ==
                std::optional<std::uint64_t>{9400 + 255},
            "obsolete direct slot did not fall back to the live root path");
    require(fixture.tree().directNodeForTesting(slot) == nullptr,
            "obsolete direct-node repair did not clear the stale slot");
    require(fixture.lookupValue(keys[220]) ==
                std::optional<std::uint64_t>{9400 + 220},
            "root fallback lost a surviving key after the repair");
    require(!fixture.lookupValue(keys[0]),
            "root fallback resurrected a removed key after the repair");
}

void testHotDirectNodeReadUpdate() {
    TreeFixture fixture;
    fixture.tree().buildBalancedTree(0x2A);
    constexpr uint16_t slot = 0x2A55;
    constexpr std::size_t keyCount = 64;
    std::vector<std::int64_t> keys;
    keys.reserve(keyCount);
    for (std::size_t i = 0; i < keyCount; ++i) {
        const std::int64_t key =
            fixedKey(0x2A55000000000001ULL | (static_cast<std::uint64_t>(i) << 40));
        keys.push_back(key);
        fixture.insert(key, 9600 + i);
    }
    ARTPOOL_OLC::N *anchor = fixture.tree().directNodeForTesting(slot);
    require(anchor != nullptr, "hot direct-node test has no direct node");

    std::atomic<bool> start{false};
    std::atomic<bool> writerDone{false};
    std::atomic<bool> failed{false};
    std::atomic<uint64_t> reads{0};
    std::vector<std::thread> readers;
    for (std::size_t reader = 0; reader < 4; ++reader) {
        readers.emplace_back([&, reader] {
            std::size_t index = reader;
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            while (!writerDone.load(std::memory_order_acquire)) {
                const std::optional<std::uint64_t> found =
                    fixture.tree().lookupValue(keys[index % keyCount]);
                if (found != std::optional<std::uint64_t>{9600 + (index % keyCount)}) {
                    failed.store(true, std::memory_order_release);
                    break;
                }
                ++index;
                reads.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    std::thread writer([&] {
        while (!start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        for (std::size_t i = 0; i < 50000; ++i) {
            const std::size_t index = i % keyCount;
            fixture.tree().insert(keys[index], 9600 + index);
        }
        writerDone.store(true, std::memory_order_release);
    });

    start.store(true, std::memory_order_release);
    writer.join();
    for (auto& reader : readers) {
        reader.join();
    }

    require(!failed.load(std::memory_order_acquire),
            "hot direct-node reader observed an invalid value");
    require(reads.load(std::memory_order_relaxed) > 0,
            "hot direct-node mixed test performed no reads");
    // Behavior-based slot-integrity coverage (b1-kv Task 6; replaces the
    // removed diagnostic counters): 50000 concurrent upserts of existing
    // keys must never clear, replace, or obsolete the published anchor, and
    // the final state must be exactly the upserted values.
    require(fixture.tree().directNodeForTesting(slot) == anchor,
            "hot direct-node upsert cleared or replaced its slot");
    for (std::size_t i = 0; i < keyCount; ++i) {
        require(fixture.lookupValue(keys[i]) ==
                    std::optional<std::uint64_t>{9600 + i},
                "hot direct-node final state mismatch");
    }
}

void testCrudUpsertAndWrongTidRemove() {
    TreeFixture fixture;
    const std::int64_t key = fixedKey(0x2202030405060708ULL);

    require(fixture.lookup(key) == 0, "empty lookup must return zero");
    require(fixture.insert(key, 201) == 201, "inserted value must be returned");
    require(fixture.insert(key, 202) == 202, "upsert must replace the existing value");
    fixture.remove(key, 201);
    require(fixture.lookup(key) == 202, "wrong-value remove must leave the entry intact");
    fixture.remove(key, 202);
    require(fixture.lookup(key) == 0, "correct-value remove must erase the entry");
}

void testLookupValuePresenceAndFullWidth() {
    TreeFixture fixture;
    constexpr std::uint64_t zeroKey = 0x0102000000000001ull;
    constexpr std::uint64_t highKey = 0x0102000000000002ull;
    constexpr std::uint64_t maxKey  = 0x0102000000000003ull;
    fixture.tree().insert(zeroKey, 0);
    fixture.tree().insert(highKey, std::uint64_t{1} << 63);
    fixture.tree().insert(maxKey, UINT64_MAX);
    require(fixture.tree().lookupValue(zeroKey) == std::optional<std::uint64_t>{0},
            "stored zero lost presence");
    require(fixture.tree().lookupValue(highKey) ==
                std::optional<std::uint64_t>{std::uint64_t{1} << 63},
            "bit-63 value changed");
    require(fixture.tree().lookupValue(maxKey) ==
                std::optional<std::uint64_t>{UINT64_MAX},
            "UINT64_MAX changed");
    require(!fixture.tree().lookupValue(maxKey + 1), "miss was engaged");

    fixture.tree().insert(zeroKey, 7);
    require(fixture.tree().lookupValue(zeroKey) == std::optional<std::uint64_t>{7},
            "zero-to-seven upsert failed");
    fixture.tree().insert(zeroKey, 0);
    require(fixture.tree().lookupValue(zeroKey) == std::optional<std::uint64_t>{0},
            "seven-to-zero upsert failed");
    require(fixture.tree().lookup(zeroKey) == 0, "legacy adapter contract changed");
}

void testEmbeddedZeroByteIsData() {
    TreeFixture fixture;
    // 0x00 remains ordinary key data; the second byte of these keys is zero.
    const std::int64_t zeroKey = fixedKey(0x3300102030405060ULL);
    const std::int64_t sibling = fixedKey(0x3300102030405061ULL);

    require(fixture.insert(zeroKey, 301) == 301, "embedded-zero key insert failed");
    require(fixture.insert(sibling, 302) == 302, "embedded-zero sibling insert failed");
    require(fixture.lookup(zeroKey) == 301, "embedded-zero byte key lookup failed");
    require(fixture.lookup(sibling) == 302, "embedded-zero sibling lookup failed");
}

std::int64_t growthKey(std::uint8_t suffix) {
    return fixedKey(0x4410203040506000ULL | suffix);
}

void testNodeGrowthAndPoolShrink() {
    TreeFixture fixture;
    constexpr std::uint16_t kInserted = 64;
    constexpr std::uint16_t kRemoved = 28;

    for (std::uint16_t suffix = 1; suffix <= kInserted; ++suffix) {
        const std::uint64_t tid = 1000 + suffix;
        const std::int64_t key = growthKey(static_cast<std::uint8_t>(suffix));
        fixture.insert(key, tid);
        require(fixture.lookupValue(key) == std::optional<std::uint64_t>{tid},
                "lookup failed while crossing N4/N16/N48/N256 growth");
    }

    const std::size_t allocationsBeforeShrink = fixture.poolAllocationCount();
    for (std::uint16_t suffix = 1; suffix <= kRemoved; ++suffix) {
        const std::uint64_t tid = 1000 + suffix;
        const std::int64_t key = growthKey(static_cast<std::uint8_t>(suffix));
        fixture.remove(key, tid);
        require(!fixture.lookupValue(key),
                "removed key remained visible during shrink");
    }
    require(fixture.poolAllocationCount() > allocationsBeforeShrink,
            "shrink must allocate its replacement node from the pool callback");

    for (std::uint16_t suffix = kRemoved + 1; suffix <= kInserted; ++suffix) {
        const std::uint64_t tid = 1000 + suffix;
        require(fixture.lookupValue(growthKey(static_cast<std::uint8_t>(suffix))) ==
                    std::optional<std::uint64_t>{tid},
                "surviving key was lost during N256 shrink");
    }
}

// The closed-interval range API caps emission at the output capacity and has
// no continuation contract.
void testClosedRangeCapacityAndInvalidOrder() {
    TreeFixture fixture;
    std::vector<std::int64_t> keys;
    for (std::uint64_t value = 1; value <= 6; ++value) {
        keys.push_back(fixedKey(0x5500000000000000ULL + value));
        fixture.insert(keys.back(), 3000 + value);
    }

    std::array<std::uint64_t, 8> fullResults{};
    const std::size_t fullCount =
        fixture.tree().range(keys[1], keys[4], fullResults.data(), fullResults.size());
    require(fullCount == 4, "closed range must include both endpoints");
    for (std::size_t i = 0; i < fullCount; ++i) {
        require(fullResults[i] == 3002 + i, "closed range results are not sorted by key");
    }

    std::array<std::uint64_t, 2> partialResults{};
    const std::size_t partialCount =
        fixture.tree().range(keys[1], keys[4], partialResults.data(), partialResults.size());
    require(partialCount == partialResults.size(),
            "short result buffer must be filled to capacity");
    require(partialResults[0] == 3002 && partialResults[1] == 3003,
            "capacity-capped range must return the lowest values in key order");

    std::size_t exactCount =
        fixture.tree().range(keys[3], keys[3], fullResults.data(), fullResults.size());
    require(exactCount == 1 && fullResults[0] == 3004,
            "start == end must return the matching leaf exactly once");

    const std::size_t zeroCapacityCount =
        fixture.tree().range(keys[3], keys[3], fullResults.data(), 0);
    require(zeroCapacityCount == 0, "zero-capacity range must return no results");

    const std::int64_t exactMiss = fixedKey(0x5500000000000007ULL);
    require(fixture.tree().range(exactMiss, exactMiss, fullResults.data(),
                                 fullResults.size()) == 0,
            "start == end miss must return an empty result");

    const std::int64_t missingBranch = fixedKey(0x1900000000000001ULL);
    require(fixture.tree().range(missingBranch, missingBranch, fullResults.data(),
                                 fullResults.size()) == 0,
            "range on a missing common branch must return empty");

    require(fixture.tree().range(keys[4], keys[1], fullResults.data(),
                                 fullResults.size()) == 0,
            "start > end must return an empty range");
}

// b1-kv Task 3: N16::getChildren must clamp absent boundaries to the sorted
// child keys — first key >= start, last key <= end — instead of falling back
// to the whole-node endpoints (which returned out-of-range children). The
// child bytes are {10,20,30,40,50}; the slots are inline leaves so the
// returned payloads are checked too.
void testN16RangeAbsentBoundaries() {
    ARTPOOL_OLC::N16 node(nullptr, 0);
    const std::array<std::uint8_t, 5> childBytes{10, 20, 30, 40, 50};
    for (const std::uint8_t byte : childBytes) {
        node.insert(byte, ARTPOOL_OLC::InlineChildSlot::encodeInlineLeaf(
                              static_cast<std::uint64_t>(1000 + byte),
                              static_cast<std::uint64_t>(2000 + byte)));
    }

    struct BoundaryCase {
        std::uint8_t start;
        std::uint8_t end;
        std::vector<std::uint8_t> expected;
    };
    const std::vector<BoundaryCase> cases{
        {21, 39, {30}},           // both boundaries absent: only 30 is inside
        {0, 9, {}},               // the whole interval lies below every child
        {51, 255, {}},            // the whole interval lies above every child
        {20, 40, {20, 30, 40}},   // present boundaries stay inclusive
    };
    for (const BoundaryCase& boundaryCase : cases) {
        std::array<std::tuple<std::uint8_t, ARTPOOL_OLC::InlineChildSlot>, 16>
            storage{};
        auto* children = storage.data();
        std::uint32_t childrenCount = 0;
        node.getChildren(boundaryCase.start, boundaryCase.end, children,
                         childrenCount);
        const std::string label = "range [" +
                                  std::to_string(boundaryCase.start) + "," +
                                  std::to_string(boundaryCase.end) + "]";
        require(childrenCount == boundaryCase.expected.size(),
                label + ": wrong child count");
        for (std::size_t i = 0; i < boundaryCase.expected.size(); ++i) {
            require(std::get<0>(storage[i]) == boundaryCase.expected[i],
                    label + ": wrong child byte at rank " + std::to_string(i));
            const ARTPOOL_OLC::InlineChildSlot slot = std::get<1>(storage[i]);
            require(slot.kind() == ARTPOOL_OLC::SlotKind::InlineLeaf &&
                        slot.inlineLeafKey() ==
                            static_cast<std::uint64_t>(1000 +
                                                       boundaryCase.expected[i]) &&
                        slot.inlineLeafValue() ==
                            static_cast<std::uint64_t>(2000 +
                                                       boundaryCase.expected[i]),
                    label + ": wrong leaf slot at rank " + std::to_string(i));
        }
    }
}

void testReaderWriterOverlapSmoke() {
    TreeFixture fixture;
    constexpr std::size_t kKeyCount = 48;
    constexpr std::size_t kRemoved = 12;
    std::vector<std::int64_t> keys;
    keys.reserve(kKeyCount);
    for (std::size_t i = 0; i < kKeyCount; ++i) {
        keys.push_back(fixedKey(0x0800000000000000ULL + i));
    }

    std::atomic<bool> start{false};
    std::atomic<unsigned> readersCompletedInitialLookup{0};
    std::atomic<bool> writerMutationWindow{false};
    std::atomic<bool> mutationPermission{false};
    std::atomic<unsigned> readersInLookup{0};
    std::atomic<unsigned> permissionAcknowledged{0};
    std::atomic<unsigned> readerLookupStarted{0};
    std::atomic<std::size_t> mutationsInReaderActiveWindow{0};
    std::atomic<bool> writerDone{false};
    std::atomic<bool> failed{false};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);

    auto deadlineExpired = [&] {
        if (std::chrono::steady_clock::now() >= deadline) {
            failed.store(true, std::memory_order_release);
            return true;
        }
        return false;
    };

    auto readerBody = [&] {
        try {
            while (!start.load(std::memory_order_acquire)) {
                if (deadlineExpired()) return;
                std::this_thread::yield();
            }
            fixture.tree().lookup(keys.front());
            readersCompletedInitialLookup.fetch_add(1, std::memory_order_release);
            while (!writerMutationWindow.load(std::memory_order_acquire) &&
                   !failed.load(std::memory_order_acquire)) {
                if (deadlineExpired()) return;
                std::this_thread::yield();
            }

            std::size_t index = 0;
            while (!writerDone.load(std::memory_order_acquire) &&
                   !failed.load(std::memory_order_acquire)) {
                const std::int64_t key = keys[index % kKeyCount];
                readersInLookup.fetch_add(1, std::memory_order_acq_rel);
                while (!mutationPermission.load(std::memory_order_acquire) &&
                       !writerDone.load(std::memory_order_acquire) &&
                       !failed.load(std::memory_order_acquire)) {
                    if (deadlineExpired()) break;
                    std::this_thread::yield();
                }
                if (failed.load(std::memory_order_acquire) ||
                    writerDone.load(std::memory_order_acquire)) {
                    readersInLookup.fetch_sub(1, std::memory_order_acq_rel);
                    break;
                }
                permissionAcknowledged.fetch_add(1, std::memory_order_release);
                readerLookupStarted.fetch_add(1, std::memory_order_acq_rel);
                const std::optional<std::uint64_t> result =
                    fixture.tree().lookupValue(key);
                readerLookupStarted.fetch_sub(1, std::memory_order_acq_rel);
                readersInLookup.fetch_sub(1, std::memory_order_acq_rel);
                if (result.has_value() && *result != 5001 + (index % kKeyCount)) {
                    failed.store(true, std::memory_order_release);
                }
                ++index;
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    std::thread readerOne(readerBody);
    std::thread readerTwo(readerBody);
    std::thread writer([&] {
        try {
            while ((!start.load(std::memory_order_acquire) ||
                    readersCompletedInitialLookup.load(std::memory_order_acquire) != 2) &&
                   !failed.load(std::memory_order_acquire)) {
                if (deadlineExpired()) break;
                std::this_thread::yield();
            }
            writerMutationWindow.store(true, std::memory_order_release);
            while (readersInLookup.load(std::memory_order_acquire) == 0 &&
                   !failed.load(std::memory_order_acquire)) {
                if (deadlineExpired()) break;
                std::this_thread::yield();
            }
            mutationPermission.store(true, std::memory_order_release);
            while ((permissionAcknowledged.load(std::memory_order_acquire) == 0 ||
                    readerLookupStarted.load(std::memory_order_acquire) == 0) &&
                   !failed.load(std::memory_order_acquire)) {
                if (deadlineExpired()) break;
                std::this_thread::yield();
            }

            for (std::size_t i = 0; i < kKeyCount && !failed.load(std::memory_order_acquire); ++i) {
                while (readerLookupStarted.load(std::memory_order_acquire) == 0 &&
                       !failed.load(std::memory_order_acquire)) {
                    if (deadlineExpired()) break;
                    std::this_thread::yield();
                }
                if (readerLookupStarted.load(std::memory_order_acquire) > 0) {
                    mutationsInReaderActiveWindow.fetch_add(1, std::memory_order_relaxed);
                }
                fixture.tree().insert(keys[i], 5001 + i);
            }
            for (std::size_t i = 0; i < kRemoved && !failed.load(std::memory_order_acquire); ++i) {
                while (readerLookupStarted.load(std::memory_order_acquire) == 0 &&
                       !failed.load(std::memory_order_acquire)) {
                    if (deadlineExpired()) break;
                    std::this_thread::yield();
                }
                if (readerLookupStarted.load(std::memory_order_acquire) > 0) {
                    mutationsInReaderActiveWindow.fetch_add(1, std::memory_order_relaxed);
                }
                fixture.tree().remove(keys[i], 5001 + i);
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
        mutationPermission.store(false, std::memory_order_release);
        writerMutationWindow.store(false, std::memory_order_release);
        writerDone.store(true, std::memory_order_release);
    });

    start.store(true, std::memory_order_release);
    writer.join();
    readerOne.join();
    readerTwo.join();

    require(!failed.load(std::memory_order_relaxed),
            "reader/writer thread reported a failure");
    require(mutationsInReaderActiveWindow.load(std::memory_order_relaxed) > 0,
            "writer did not mutate during the reader-active permission window");
    for (std::size_t i = 0; i < kKeyCount; ++i) {
        if (i < kRemoved) {
            require(!fixture.lookupValue(keys[i]),
                    "final contents mismatch after reader/writer smoke test");
        } else {
            require(fixture.lookupValue(keys[i]) ==
                        std::optional<std::uint64_t>{5001 + i},
                    "final contents mismatch after reader/writer smoke test");
        }
    }
}

using TestFunction = void (*)();

void runTest(const char* name, TestFunction test) {
    test();
    std::cout << "[PASS] " << name << '\n';
}

}  // namespace

int main() {
    try {
        runTest("context callbacks", &testContextCallbacks);
        runTest("CRUD, upsert, and wrong-TID remove", &testCrudUpsertAndWrongTidRemove);
        runTest("lookupValue presence and full width", &testLookupValuePresenceAndFullWidth);
        runTest("embedded 0x00 byte", &testEmbeddedZeroByteIsData);
        runTest("N4/N16/N48/N256 growth and pool shrink", &testNodeGrowthAndPoolShrink);
        runTest("closed range and capacity", &testClosedRangeCapacityAndInvalidOrder);
        runTest("N16 range absent boundaries", &testN16RangeAbsentBoundaries);
        runTest("locked direct node retained", &testLockedDirectNodeRetained);
        runTest("obsolete direct node repair", &testObsoleteDirectNodeRepair);
        runTest("hot direct-node read/update", &testHotDirectNodeReadUpdate);
        runTest("reader/writer overlap smoke", &testReaderWriterOverlapSmoke);
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return 1;
    }
    return 0;
}
