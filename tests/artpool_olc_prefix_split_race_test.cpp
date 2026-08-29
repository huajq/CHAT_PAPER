// Deterministic interleaving tests: prefix split racing in-flight lock-free
// writers (append claim / upsert registration) on the same node. The grow
// SMO closes these windows with freeze+drain; the prefix split paths must
// provide the same guarantee or prove the window closed structurally.
// Each scenario parks a worker at an exact protocol point via TestHooks,
// drives a prefix split of the node to completion from the main thread,
// then releases the worker and asserts every key and value.
#include "artpool_olc/Tree.h"
#include "artpool_olc/N.h"
#include "artpool_olc/TestHooks.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>

using namespace ARTPOOL_OLC;
using ARTPOOL_OLC::testing::HookPoint;
using ARTPOOL_OLC::testing::armHook;
using ARTPOOL_OLC::testing::releaseHook;
using ARTPOOL_OLC::testing::disarmHook;
using ARTPOOL_OLC::testing::hookEntered;

static void *testAlloc(void *ctx, size_t size, size_t align) {
    (void)ctx;
    void *p = nullptr;
    if (posix_memalign(&p, align < 16 ? 16 : align, size) != 0) return nullptr;
    return p;
}
static void testFree(void *, void *, size_t, size_t) {}

static int failures = 0;
#define CHECK(cond, msg)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__,          \
                         __LINE__, msg);                                  \
            ++failures;                                                   \
        } else {                                                          \
            std::fprintf(stderr, "[PASS] %s\n", msg);                     \
        }                                                                 \
    } while (0)

// k[0]=0 k[1]=0 k[2]=0x42: collide into the same anchor slot, then bytes
// b3 b4 form a two-byte node prefix and b5 is the fanout byte below it.
static std::uint64_t mkKey(std::uint8_t b3, std::uint8_t b4, std::uint8_t b5) {
    return (std::uint64_t{0x42} << 40) | (std::uint64_t{b3} << 32) |
           (std::uint64_t{b4} << 24) | (std::uint64_t{b5} << 16);
}

static Tree *makeTree(TreeCallbacks &cb) {
    Tree *t = new Tree(cb);
    t->initDirectNodes();
    t->buildBalancedTree(0);
    return t;
}

static std::uint64_t valueOf(Tree &t, std::uint64_t key) {
    const auto v = t.lookupValue(key);
    return v.has_value() ? *v : 0;
}

// Seed node N: prefix [b3,b4] = [0xAA,0xBB], leaves at b5 in {0x00,0x01}.
static void seedPrefixedNode(Tree &t) {
    t.insertActive(mkKey(0xAA, 0xBB, 0x00), 1001);
    t.insertActive(mkKey(0xAA, 0xBB, 0x01), 1002);
}

// Drive a prefix split of N from the calling thread: K_D diverges from the
// node prefix at k[4] (0xBB vs 0xCC), so N is re-parented under a fresh
// wrapper with an empty remaining prefix.
static void driveSplit(Tree &t) {
    t.insertActive(mkKey(0xAA, 0xCC, 0x00), 1004);
}

// S1: an append that claimed its slot index before the split must still
// land and stay reachable after the split (no freeze/drain handshake).
static void testAppendRacingPrefixSplit() {
    std::fprintf(stderr, "== append claim racing prefix split ==\n");
    TreeCallbacks cb{nullptr, &testAlloc, &testAlloc, &testFree};
    Tree &tree = *makeTree(cb);
    seedPrefixedNode(tree);

    const std::uint64_t kW = mkKey(0xAA, 0xBB, 0x02);
    armHook(HookPoint::kAppendAfterClaim);
    std::thread w([&] { tree.insertActive(kW, 1003); });
    while (!hookEntered(HookPoint::kAppendAfterClaim))
        std::this_thread::yield();
    disarmHook(HookPoint::kAppendAfterClaim);

    driveSplit(tree);  // prefix split of N, no drain of the parked claim
    CHECK(valueOf(tree, kW) == 0, "parked append has not published yet");

    releaseHook(HookPoint::kAppendAfterClaim);
    w.join();

    CHECK(valueOf(tree, kW) == 1003, "append survived the split");
    CHECK(valueOf(tree, mkKey(0xAA, 0xBB, 0x00)) == 1001, "seed A intact");
    CHECK(valueOf(tree, mkKey(0xAA, 0xBB, 0x01)) == 1002, "seed B intact");
    CHECK(valueOf(tree, mkKey(0xAA, 0xCC, 0x00)) == 1004, "split driver intact");
    delete &tree;
}

// S2: an upsert that registered before the split must have its value
// published and must never regress to the old value afterwards.
static void testUpsertRacingPrefixSplit() {
    std::fprintf(stderr, "== upsert registration racing prefix split ==\n");
    TreeCallbacks cb{nullptr, &testAlloc, &testAlloc, &testFree};
    Tree &tree = *makeTree(cb);
    seedPrefixedNode(tree);

    const std::uint64_t kU = mkKey(0xAA, 0xBB, 0x00);
    armHook(HookPoint::kUpsertBeforeCas);
    std::thread w([&] { tree.insertActive(kU, 2002); });
    while (!hookEntered(HookPoint::kUpsertBeforeCas))
        std::this_thread::yield();
    disarmHook(HookPoint::kUpsertBeforeCas);

    driveSplit(tree);
    CHECK(valueOf(tree, kU) == 1001, "parked upsert has not published yet");

    releaseHook(HookPoint::kUpsertBeforeCas);
    w.join();

    CHECK(valueOf(tree, kU) == 2002, "upsert V2 landed and survived");
    CHECK(valueOf(tree, mkKey(0xAA, 0xBB, 0x01)) == 1002, "seed B intact");
    CHECK(valueOf(tree, mkKey(0xAA, 0xCC, 0x00)) == 1004, "split driver intact");
    delete &tree;
}

// S3: two racing appends of the same fanout byte leave a duplicate-byte
// state [leaf K1, leaf K2]; a third key then splits the FIRST position
// into an internal. An insert of the duplicate leaf K2 must upsert the
// top-level copy (full-key wins, like lookupSlotSmallNode), never descend
// into the internal and mint a second, divergent copy of K2.
static void testDuplicateByteMisdescent() {
    std::fprintf(stderr, "== duplicate-byte insert mis-descent ==\n");
    TreeCallbacks cb{nullptr, &testAlloc, &testAlloc, &testFree};
    Tree &tree = *makeTree(cb);
    seedPrefixedNode(tree);  // bytes 0x00,0x01 occupied below [AA,BB]

    const std::uint64_t k1 = mkKey(0xAA, 0xBB, 0x07);       // byte 07, key K1
    const std::uint64_t k2 = mkKey(0xAA, 0xBB, 0x07) | 1;   // byte 07, key K2
    const std::uint64_t k3 = mkKey(0xAA, 0xBB, 0x07) | 2;   // byte 07, key K3

    // K1: park after claim (before any store); K2 then appends the same
    // byte at a later position; releasing K1 forms [leaf K1, leaf K2].
    armHook(HookPoint::kAppendAfterClaim);
    std::thread w1([&] { tree.insertActive(k1, 1007); });
    while (!hookEntered(HookPoint::kAppendAfterClaim))
        std::this_thread::yield();
    disarmHook(HookPoint::kAppendAfterClaim);
    tree.insertActive(k2, 2007);
    releaseHook(HookPoint::kAppendAfterClaim);
    w1.join();
    CHECK(valueOf(tree, k1) == 1007 && valueOf(tree, k2) == 2007,
          "duplicate-byte leaves both readable");

    // K3 splits the first byte-07 position into an internal {K1, K3}.
    tree.insertActive(k3, 3007);
    CHECK(valueOf(tree, k1) == 1007 && valueOf(tree, k2) == 2007 &&
              valueOf(tree, k3) == 3007,
          "post-split state consistent");

    // Insert of K2 with a fresh value must upsert the existing copy.
    tree.insertActive(k2, 9007);
    const std::uint64_t got = valueOf(tree, k2);
    CHECK(got == 9007, "duplicate-key insert upserts the visible copy");
    if (got != 9007) {
        std::fprintf(stderr, "[VREG] k2 read %lu after 9007 committed\n",
                     (unsigned long)got);
    }
    delete &tree;
}

// T-B: the grow-copy absorb path (A5) must keep every entry reachable at
// its correct key-byte path when the source node carries duplicate-byte
// state [internal, leaf]. Build the duplicate state exactly like the
// mis-descent reproducer, then force N4->N16->N48->N256 grows and assert
// every key after each grow.
static void fillNodeTo16(Tree &tree) {
    for (std::uint8_t b = 0x20; b < 0x20 + 13; ++b) {
        tree.insertActive(mkKey(0xAA, 0xBB, b), 4000 + b);
    }
}
static void fillNodeTo48(Tree &tree) {
    for (std::uint16_t b = 0x40; b < 0x40 + 32; ++b) {
        tree.insertActive(mkKey(0xAA, 0xBB, b), 4000 + b);
    }
}
static void fillNodeTo256(Tree &tree) {
    for (std::uint16_t b = 0x80; b < 0x80 + 112; ++b) {
        tree.insertActive(mkKey(0xAA, 0xBB, b), 4000 + b);
    }
}

static bool checkAll(Tree &tree, const char *tag, int stage) {
    bool ok = true;
    const std::uint64_t keys[] = {
        mkKey(0xAA, 0xBB, 0x00), mkKey(0xAA, 0xBB, 0x01),
        mkKey(0xAA, 0xBB, 0x07), mkKey(0xAA, 0xBB, 0x07) | 1,
        mkKey(0xAA, 0xBB, 0x07) | 2};
    const std::uint64_t vals[] = {1001, 1002, 1007, 2007, 3007};
    for (int i = 0; i < 5; ++i) {
        if (valueOf(tree, keys[i]) != vals[i]) {
            std::fprintf(stderr, "[FAIL] %s: key %016llx -> %llu (want %llu)\n",
                         tag, (unsigned long long)keys[i],
                         (unsigned long long)valueOf(tree, keys[i]),
                         (unsigned long long)vals[i]);
            ok = false;
        }
    }
    if (stage >= 1)
    for (std::uint16_t b = 0x20; b < 0x20 + 13; ++b) {
        if (valueOf(tree, mkKey(0xAA, 0xBB, b)) != 4000 + b) {
            std::fprintf(stderr, "[FAIL] %s: fill %02x -> %llu\n", tag, b,
                         (unsigned long long)valueOf(tree, mkKey(0xAA, 0xBB, b)));
            ok = false;
        }
    }
    if (stage >= 2)
    for (std::uint16_t b = 0x40; b < 0x40 + 32; ++b) {
        if (valueOf(tree, mkKey(0xAA, 0xBB, b)) != 4000 + b) {
            std::fprintf(stderr, "[FAIL] %s: fill %02x -> %llu\n", tag, b,
                         (unsigned long long)valueOf(tree, mkKey(0xAA, 0xBB, b)));
            ok = false;
        }
    }
    if (stage >= 3)
    for (std::uint16_t b = 0x80; b < 0x80 + 112; ++b) {
        if (valueOf(tree, mkKey(0xAA, 0xBB, b)) != 4000 + b) {
            std::fprintf(stderr, "[FAIL] %s: fill %02x -> %llu (want %llu)\n",
                         tag, b, (unsigned long long)valueOf(tree, mkKey(0xAA, 0xBB, b)),
                         (unsigned long long)(4000 + b));
            ok = false;
        }
    }
    if (ok) std::fprintf(stderr, "[PASS] %s\n", tag);
    return ok;
}

static void testGrowCopyAbsorb() {
    std::fprintf(stderr, "== grow-copy absorb with duplicate-byte state ==\n");
    TreeCallbacks cb{nullptr, &testAlloc, &testAlloc, &testFree};
    Tree &tree = *makeTree(cb);
    // seed two leaves at bytes 0x00/0x01 below [AA,BB]
    tree.insertActive(mkKey(0xAA, 0xBB, 0x00), 1001);
    tree.insertActive(mkKey(0xAA, 0xBB, 0x01), 1002);

    const std::uint64_t k1 = mkKey(0xAA, 0xBB, 0x07);
    const std::uint64_t k2 = mkKey(0xAA, 0xBB, 0x07) | 1;
    const std::uint64_t k3 = mkKey(0xAA, 0xBB, 0x07) | 2;
    // duplicate-byte leaves at byte 0x07: park K1 after claim, insert K2,
    // release K1 -> [leaf K1, leaf K2] duplicates; K3 splits the first
    // position into an internal {K1,K3}: [internal, leaf K2].
    armHook(HookPoint::kAppendAfterClaim);
    std::thread w1([&] { tree.insertActive(k1, 1007); });
    while (!hookEntered(HookPoint::kAppendAfterClaim))
        std::this_thread::yield();
    disarmHook(HookPoint::kAppendAfterClaim);
    tree.insertActive(k2, 2007);
    releaseHook(HookPoint::kAppendAfterClaim);
    w1.join();
    tree.insertActive(k3, 3007);
    CHECK(valueOf(tree, k1) == 1007 && valueOf(tree, k2) == 2007 &&
              valueOf(tree, k3) == 3007,
          "duplicate-byte state built");

    fillNodeTo16(tree);   // N4 -> N16 grow with the duplicate state aboard
    CHECK(checkAll(tree, "after N4->N16 grow", 1), "n16 absorb");
    fillNodeTo48(tree);   // N16 -> N48
    CHECK(checkAll(tree, "after N16->N48 grow", 2), "n48 absorb");
    fillNodeTo256(tree);  // N48 -> N256
    CHECK(checkAll(tree, "after N48->N256 grow", 3), "n256 absorb");
    delete &tree;
}

// Deterministic read-vs-transition probes (single writer): a reader
// probing a committed key while the writer is parked inside the
// transition critical section must either find the key or be forced into
// a restart; a returned miss here is the rwtest [MISS] mechanism.
static void probeWhileParked(Tree &tree, std::uint64_t probeKey,
                             std::uint64_t want,
                             std::atomic<std::uint64_t> &missesOut,
                             ARTPOOL_OLC::testing::HookPoint gate) {
    missesOut.store(0);
    std::atomic<bool> stop{false};
    std::thread r([&] {
        while (!stop.load(std::memory_order_acquire)) {
            if (!tree.lookupValue(probeKey).has_value()) {
                missesOut.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });
    for (int i = 0; i < 40000; ++i) _mm_pause();
    // Release the parked writer BEFORE stopping the reader: a reader
    // probing a node the writer holds locked can only restart-spin, so it
    // never exits while the lock is held.
    ARTPOOL_OLC::testing::releaseHook(gate);
    stop.store(true, std::memory_order_release);
    r.join();
    const auto v = tree.lookupValue(probeKey);
    if (!v.has_value() || *v != want) {
        missesOut.fetch_add(1);
    }
}

static void testLookupRacingGrow() {
    std::fprintf(stderr, "== lookup racing grow (parked at lock) ==\n");
    TreeCallbacks cb{nullptr, &testAlloc, &testAlloc, &testFree};
    Tree &tree = *makeTree(cb);
    const std::uint64_t k0 = mkKey(0xAA, 0xBB, 0x00);
    tree.insertActive(k0, 1001);
    tree.insertActive(mkKey(0xAA, 0xBB, 0x01), 1002);
    tree.insertActive(mkKey(0xAA, 0xBB, 0x02), 1003);
    tree.insertActive(mkKey(0xAA, 0xBB, 0x03), 1004);

    armHook(HookPoint::kGrowAfterLock);
    std::thread w([&] { tree.insertActive(mkKey(0xAA, 0xBB, 0x04), 1005); });
    while (!hookEntered(HookPoint::kGrowAfterLock))
        std::this_thread::yield();
    disarmHook(HookPoint::kGrowAfterLock);

    std::atomic<std::uint64_t> misses{0};
    probeWhileParked(tree, k0, 1001, misses, HookPoint::kGrowAfterLock);
    w.join();
    CHECK(misses.load() == 0, "no miss while grower parked mid-grow");
    CHECK(valueOf(tree, k0) == 1001, "key intact after grow");
    delete &tree;
}

static void testLookupRacingLeafSplit() {
    std::fprintf(stderr, "== lookup racing leaf split ==\n");
    TreeCallbacks cb{nullptr, &testAlloc, &testAlloc, &testFree};
    Tree &tree = *makeTree(cb);
    const std::uint64_t k0 = mkKey(0xAA, 0xBB, 0x00);
    tree.insertActive(k0, 1001);
    tree.insertActive(mkKey(0xAA, 0xBB, 0x01), 1002);

    armHook(HookPoint::kLeafSplitAfterLock);
    std::thread w([&] { tree.insertActive(mkKey(0xAA, 0xBB, 0x00) | 1, 2001); });
    while (!hookEntered(HookPoint::kLeafSplitAfterLock))
        std::this_thread::yield();
    disarmHook(HookPoint::kLeafSplitAfterLock);

    std::atomic<std::uint64_t> misses{0};
    probeWhileParked(tree, k0, 1001, misses, HookPoint::kLeafSplitAfterLock);
    w.join();
    CHECK(misses.load() == 0, "no miss while splitter parked mid-split");
    CHECK(valueOf(tree, k0) == 1001, "key intact after split");
    delete &tree;
}

static void testLookupRacingPrefixSplit() {
    std::fprintf(stderr, "== lookup racing prefix split ==\n");
    TreeCallbacks cb{nullptr, &testAlloc, &testAlloc, &testFree};
    Tree &tree = *makeTree(cb);
    const std::uint64_t k0 = mkKey(0xAA, 0xBB, 0x00);
    tree.insertActive(k0, 1001);
    tree.insertActive(mkKey(0xAA, 0xBB, 0x01), 1002);

    armHook(HookPoint::kPrefixSplitAfterLock);
    std::thread w([&] { tree.insertActive(mkKey(0xAA, 0xCC, 0x00), 1004); });
    while (!hookEntered(HookPoint::kPrefixSplitAfterLock))
        std::this_thread::yield();
    disarmHook(HookPoint::kPrefixSplitAfterLock);

    std::atomic<std::uint64_t> misses{0};
    probeWhileParked(tree, k0, 1001, misses, HookPoint::kPrefixSplitAfterLock);
    w.join();
    CHECK(misses.load() == 0, "no miss while splitter parked mid-split");
    CHECK(valueOf(tree, k0) == 1001, "key intact after prefix split");
    delete &tree;
}

// Deterministic replay of the hole-2 misroute: park the reader right after
// its lock-free tier slot snapshot, let a prefix split re-parent the child
// deeper (whole-slot CAS, no version bump), then release. Pre-fix the
// reader descends with a stale level and misses the committed key; with the
// incoming-edge guard it restarts and finds it.
static void testTierReparentStaleLevel() {
    std::fprintf(stderr, "== tier re-parenting stale level ==\n");
    TreeCallbacks cb{nullptr, &testAlloc, &testAlloc, &testFree};
    Tree &tree = *makeTree(cb);
    const std::uint64_t kP = mkKey(0xAA, 0xBB, 0x00);
    tree.insertActive(kP, 1001);
    tree.insertActive(mkKey(0xAA, 0xBB, 0x01), 1002);

    armHook(HookPoint::kLookupTierSlotRead);
    std::atomic<int> hits{-1};
    std::thread r([&] {
        hits.store(tree.lookupValue(kP).has_value() ? 1 : 0,
                   std::memory_order_release);
    });
    while (!hookEntered(HookPoint::kLookupTierSlotRead))
        std::this_thread::yield();
    disarmHook(HookPoint::kLookupTierSlotRead);

    // Drive the prefix split to completion: mkKey(AA,CC,00) diverges from
    // the node prefix [AA,BB] at k[4], so a wrapper takes over the anchor
    // slot and the node is re-parented deeper with an empty prefix.
    tree.insertActive(mkKey(0xAA, 0xCC, 0x00), 1004);

    releaseHook(HookPoint::kLookupTierSlotRead);
    r.join();
    CHECK(hits.load() == 1, "reader finds committed key across re-parenting");
    CHECK(valueOf(tree, kP) == 1001, "key intact after split");
    delete &tree;
}

// Quiesced structural invariant: every node must satisfy level+plen <= 8.
// (A node whose prefix spans past the key end makes its children
// unreachable; this was the third-class loss signature.)
static bool badStructure(const N *node, std::uint32_t level, int depth) {
    if (node == nullptr || depth > 12) return false;
    const uint32_t pl = node->getPrefixLength();
    if (level + pl > 8) {
        std::fprintf(stderr,
            "[BAD] node=%p type=%d level=%u plen=%u\n",
            (const void *)node, static_cast<int>(node->getType()), level, pl);
        return true;
    }
    std::tuple<uint8_t, InlineChildSlot> children[256];
    std::uint32_t count = 0;
    N::getChildren(node, 0, 255, children, count);
    const uint32_t childLevel = level + pl + 1;
    for (std::uint32_t i = 0; i < count; ++i) {
        InlineChildSlot slot = std::get<1>(children[i]);
        if (slot.kind() == SlotKind::Internal &&
            badStructure(static_cast<const N *>(slot.decodeInternal()),
                         childLevel, depth + 1)) {
            return true;
        }
    }
    return false;
}

// Deterministic replay of the third-class loss: X is an N48 at level 3
// with a three-byte prefix [00,00,00]. W descends into X and is parked
// right after the version read (stale parent slot, stale level 3); the
// main thread then prefix-splits X (wrapper [00,00], X re-parented to
// level 6 with empty prefix). Pre-fix (no N48 edge guard) W continues
// with the stale level and leaf-splits at lvl=4, publishing an n4 whose
// prefix [00,00] spans bytes 4,5 into X's byte-00 slot, where X's new
// fanout byte is 6: the subtree becomes navigation-unreachable. With the
// incoming-edge guard W restarts and files correctly.
static void testN48StaleLevelVsPrefixSplit() {
    std::fprintf(stderr, "== N48 stale level racing prefix split ==\n");
    TreeCallbacks cb{nullptr, &testAlloc, &testAlloc, &testFree};
    Tree &tree = *makeTree(cb);
    // Build X: all keys share bytes 0..5 = 0, diverge at byte 6 (4m).
    for (std::uint64_t m = 0; m < 48; ++m) {
        tree.insertActive(m * 1024, static_cast<std::uint64_t>(1000 + m));
    }
    CHECK(valueOf(tree, 0) == 1000, "seed key 0 present");

    armHook(HookPoint::kN48AfterVersionRead);
    // 0x1c00: shares bytes 0..5 with X, diverges at byte 6 (0x1c).
    std::thread w([&] { tree.insertActive(0x1c00, 2028); });
    while (!hookEntered(HookPoint::kN48AfterVersionRead))
        std::this_thread::yield();
    disarmHook(HookPoint::kN48AfterVersionRead);

    // Drive the prefix split of X: 0x10000 diverges from prefix [00,00,00]
    // at byte 5, so a wrapper [00,00] takes over and X is re-parented to
    // level 6 with an empty prefix.
    tree.insertActive(0x10000, 3064);

    releaseHook(HookPoint::kN48AfterVersionRead);
    w.join();

    CHECK(valueOf(tree, 0) == 1000, "key 0 reachable after re-parenting");
    CHECK(valueOf(tree, 0x1c00) == 2028, "racing insert filed correctly");
    CHECK(valueOf(tree, 0x10000) == 3064, "split key present");
    CHECK(!badStructure(tree.rootNode(), 0, 0),
          "no node with prefix spanning past the key end");
    delete &tree;
}

int main() {
    testN48StaleLevelVsPrefixSplit();
    testTierReparentStaleLevel();
    testAppendRacingPrefixSplit();
    testUpsertRacingPrefixSplit();
    testDuplicateByteMisdescent();
    testGrowCopyAbsorb();
    testLookupRacingGrow();
    testLookupRacingLeafSplit();
    testLookupRacingPrefixSplit();
    std::fprintf(stderr, "%s\n", failures == 0 ? "ALL PASS" : "FAILURES");
    return failures == 0 ? 0 : 1;
}
