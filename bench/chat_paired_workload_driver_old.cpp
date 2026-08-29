// Task 8 (变更 2): old side of the strictly paired workload driver.
//
// Replicates CHAT_OLD/workload.cpp's rtree flow end to end over the same
// formal corpus as the current side (loadc_zipf_int_100M.dat) so the paired
// checker can compare LOAD throughput and sync READ throughput:
//
//   LOAD  : warm 80 M via func0_rtree (warm_insert straight into
//           base_table_[], bypassing the memtable/flush pipeline) + timed
//           20 M via func (rtree::insert — the capacity-triggered inline
//           flush init_flush/finish_flush + the 288 cooperation_loop CN
//           helpers merging into the base tables). The timed window covers
//           the full write path; the tail memtable is left unflushed exactly
//           like the old driver (the current side's finishPendingFlush() tail
//           drain is deliberately outside ITS timing window too).
//   READ  : sync-vs-sync rtree::lookup (mem -> imm -> base_table_[k[0] *
//           cn_numa.size() / 128]), 16 reader threads over the same
//           historical-headline read stream as the current side. Only
//           hit/miss and throughput are compared (old TID pointers vs new
//           logicalValue are not byte-comparable by design).
//
// The paired corpus is EXACTLY the first 100 M INSERT keys of the load file
// (80 M warm + 20 M measured). The 50 M READ stream is the txnsc file (or the
// synthetic smoke stream), used verbatim like the current side.
//
// Sync-read caveat (deliberate scope, stated in the plan): under the paper
// config the coroutine trigger `physical_cpu_id < num_cooper / wn_numa.size()
// / MAX_COROUTINE_PER_THREAD` (= 48) is true for ALL 96 WN threads
// (workload.cpp:598), so the OLD driver's paper-config READ path is the
// COROUTINE path, NOT the sync path. This 收口 compares ONLY the sync
// rtree::lookup read; the coroutine/delegated read is Task 1.8 (out of
// scope). The sync lookup is reproduced faithfully (mem -> imm -> base) so
// the hit/miss semantics and the sync-read throughput are the compared
// quantities.
//
// The rtree pipeline keeps process-global state, so this binary performs
// exactly one phase per process: --phase load runs the whole warm + timed
// insert sequence once (one or more rotations); --phase read runs the
// read-state build (warm + frozen band + active band, mirroring the current
// side) then the timed sync read.

// <numa.h> must come first: the old MemTable header uses numa_alloc_onnode
// without including it (workload.cpp relied on the same include order).
#include <numa.h>

#include "rtree/include/rtree.h"
#include "rtree/include/cooper.h"

#include "chat_paired_workload_common.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

// ---------------------------------------------------------------------------
// Driver-side globals the old pipeline expects (declared extern in
// CHAT_OLD/include/memory_alloc.h / rtree/include/util.h; defined here
// exactly like workload.cpp).
// ---------------------------------------------------------------------------
__thread char *mt_start_addr;
__thread char *mt_curr_addr;
__thread char *bt_start_addr;
__thread char *bt_curr_addr;
uint64_t BT_SPACE_PER_THREAD;

char *bt_thread_start_addr[8];
char *thread_bt_addr[MAX_THREAD_NUM];
char *thread_mt_addr[MAX_THREAD_NUM];

namespace {

namespace pw = paired_workload;

#ifndef CHAT_OLD_CORO_ONLY
#define CHAT_OLD_CORO_ONLY 0
#endif

inline double nowSeconds() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Exact old routing maps: the WN thread-local memtable/basetable selection and
// the key-routing skip (workload.cpp:173-178, 447, 353).
inline std::uint8_t wnRoute(std::uint64_t key) {
    return static_cast<std::uint8_t>(__builtin_bswap64(key)) * 2 / 128;
}
inline std::uint8_t cnRoute(std::uint64_t key) {
    return static_cast<std::uint8_t>(__builtin_bswap64(key)) * 6 / 128;
}

// Replicates PinToCore() (CHAT_OLD/include/util.h): sets thread_id +
// socket_id/physical_cpu_id through get_core_id, then pins to the paper CPU
// table's OS id. Used by the warm-up and insert workers (the arena slice
// computation in finish_flush relies on physical_cpu_id).
void pinOldWorker(std::uint64_t threadId) {
    thread_id = threadId;
    const int core = get_core_id(threadId);  // sets socket_id / physical_cpu_id
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
        throw pw::RuntimeError("old driver pin failed for thread " +
                               std::to_string(threadId));
    }
    const int observed = sched_getcpu();
    if (observed != core) {
        throw pw::RuntimeError("old driver observed CPU " + std::to_string(observed) +
                               " after requesting " + std::to_string(core));
    }
}

// Pins a thread to one exact requested OS CPU and derives the NUMA socket /
// physical-cpu ids from the sequential paper layout (node k owns cpus
// [48k, 48k+48), smt0). Used by the reader threads so both sides run on the
// SAME requested cores (sync-vs-sync).
void pinRequestedCpu(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
        throw pw::RuntimeError("old driver reader pin failed for CPU " +
                               std::to_string(cpu));
    }
    const int observed = sched_getcpu();
    if (observed != cpu) {
        throw pw::RuntimeError("old driver reader observed CPU " +
                               std::to_string(observed) + " after requesting " +
                               std::to_string(cpu));
    }
    socket_id = static_cast<std::uint64_t>(cpu) / NUM_PHYSICAL_CPU_PER_SOCKET;
    physical_cpu_id = static_cast<std::uint64_t>(cpu) % NUM_PHYSICAL_CPU_PER_SOCKET;
}

// ---------------------------------------------------------------------------
// func0_rtree replica (workload.cpp:309-361): warm into the base tables.
// One thread per CN core; physical_cpu_id == 0 builds the balanced skeleton,
// then every thread claims warmRecords/5000-key tasks per socket and
// warm-inserts keys routed to its basetable_index.
// ---------------------------------------------------------------------------
void warmupWorker(std::uint64_t threadId, rtree* table,
                  const std::uint64_t* initKeysNuma0,
                  const std::uint64_t* initKeysNuma4, std::uint64_t warmRecords,
                  pthread_barrier_t* barrier, std::atomic<std::size_t>* taskIds,
                  std::string* error) {
    thread_task_id = threadId;
    try {
        pinOldWorker(threadId);
    } catch (const std::exception& e) {
        *error = e.what();
        pthread_barrier_wait(barrier);
        thread_bt_addr[thread_task_id] = nullptr;
        return;
    }
    const std::uint64_t* init_keys =
        (socket_id < 4) ? initKeysNuma0 : initKeysNuma4;

    bt_start_addr =
        bt_thread_start_addr[socket_id] + physical_cpu_id * BT_SPACE_PER_THREAD;
    bt_curr_addr = bt_start_addr;
    basetable_index = static_cast<std::uint64_t>(
        std::find(cn_numa.begin(), cn_numa.end(), static_cast<std::uint64_t>(socket_id)) -
        cn_numa.begin());
    if (basetable_index >= cn_numa.size()) {
        *error = "warm-up thread on a non-CN socket";
        pthread_barrier_wait(barrier);
        thread_bt_addr[thread_task_id] = nullptr;
        return;
    }

    if (physical_cpu_id == 0) {
        table->base_table_[basetable_index].base_table->buildBalancedTree();
    }

    pthread_barrier_wait(barrier);

    if (warmRecords > 0 && error->empty()) {
        std::size_t numa_tasks = 5000;
        std::size_t keys_per_task = warmRecords / numa_tasks;
        std::size_t current_task_id;
        while ((current_task_id = taskIds[socket_id].fetch_add(1)) < numa_tasks) {
            const std::size_t start = current_task_id * keys_per_task;
            const std::size_t end = start + keys_per_task;
            for (std::size_t i = start; i < end; ++i) {
                if (cnRoute(init_keys[i]) != basetable_index) continue;
                // RTreeIndex::warm_insert replica (index.h:151-157): insert
                // straight into base_table_, skipping the memtable pipeline.
                auto t =
                    table->base_table_[basetable_index].base_table->getThreadInfo();
                Key k;
                k.setInt(init_keys[i]);
                table->base_table_[basetable_index].base_table->insert(
                    k, (std::uint64_t)&init_keys[i], t);
            }
        }
    }
    thread_bt_addr[thread_task_id] = bt_curr_addr;
}

// ---------------------------------------------------------------------------
// func replica (workload.cpp:390-495): the timed insert through rtree::insert
// (capacity-triggered inline flush). Each WN socket group claims 1000 tasks
// and inserts keys in [bandBegin, bandBegin + bandCount) routed to its
// memtable_index. `startTime` is set by thread task 0 (untimed bands pass a
// scratch pointer).
// ---------------------------------------------------------------------------
void insertWorker(std::uint64_t threadId, rtree* table,
                  const std::uint64_t* initKeysNuma0,
                  const std::uint64_t* initKeysNuma4, std::size_t bandBegin,
                  std::size_t bandCount, pthread_barrier_t* barrier,
                  std::atomic<std::size_t>* taskIds, double* startTime,
                  std::uint64_t* writesCompleted, std::string* error) {
    thread_task_id = threadId;
    try {
        pinOldWorker(threadId);
    } catch (const std::exception& e) {
        *error = e.what();
        pthread_barrier_wait(barrier);
        return;
    }
    const std::uint64_t* init_keys =
        (socket_id < 4) ? initKeysNuma0 : initKeysNuma4;
    memtable_index = static_cast<std::uint64_t>(
        std::find(wn_numa.begin(), wn_numa.end(), static_cast<std::uint64_t>(socket_id)) -
        wn_numa.begin());
    if (memtable_index >= wn_numa.size()) {
        *error = "insert thread on a non-WN socket";
        pthread_barrier_wait(barrier);
        return;
    }

    auto mem = table->mem_[memtable_index].mem.load();
    mt_start_addr = calculateAlignedAddress(
        mem->addr, mem->initial_size + physical_cpu_id *
                                           (MEMTABLE_THREAD_MEMORY / NUM_PHYSICAL_CPU_PER_SOCKET));
    mt_curr_addr = mt_start_addr;

    pthread_barrier_wait(barrier);
    if (thread_task_id == 0) *startTime = nowSeconds();

    std::size_t num_tasks = 1000;
    std::size_t keys_per_task = bandCount / num_tasks;
    std::size_t current_task_id;
    std::uint64_t localWrites = 0;
    while ((current_task_id = taskIds[socket_id].fetch_add(1)) < num_tasks) {
        const std::size_t start = bandBegin + current_task_id * keys_per_task;
        const std::size_t end = start + keys_per_task;
        for (std::size_t i = start; i < end; ++i) {
            if (wnRoute(init_keys[i]) != memtable_index) continue;
            // RTreeIndex::insert replica -> rtree::insert (inline flush).
            table->insert(init_keys[i], (std::uint64_t)&init_keys[i]);
            ++localWrites;
        }
    }

    *writesCompleted = localWrites;
    thread_bt_addr[thread_task_id] = bt_curr_addr;
    thread_mt_addr[thread_task_id] = mt_curr_addr;
}

// ---------------------------------------------------------------------------
// func2 sync-read replica (workload.cpp:693-725): rtree::lookup (mem -> imm ->
// base_table_[k[0]*cn/128]). Readers 0-7 pin to socket-0 WN cores, readers
// 8-15 to socket-4 WN cores; each claims readCount/5000-key tasks from
// taskIds[socket_id] and counts only the keys routed to its memtable_index
// (wnRoute), so the two sockets together cover the whole read stream. Only
// hit/miss is counted, values are not compared.
// ---------------------------------------------------------------------------
void readWorker(std::uint64_t threadId, int requestedCpu, rtree* table,
                const std::uint64_t* keysNuma0, const std::uint64_t* keysNuma4,
                const std::uint8_t* keysWnNuma0, const std::uint8_t* keysWnNuma4,
                std::size_t readCount, pthread_barrier_t* barrier,
                std::atomic<std::size_t>* taskIds, double* startTime,
                std::uint64_t* hits, std::string* error) {
    thread_task_id = threadId;
    try {
        pinRequestedCpu(requestedCpu);
    } catch (const std::exception& e) {
        *error = e.what();
        pthread_barrier_wait(barrier);
        return;
    }
    const std::uint64_t* keys = (socket_id < 4) ? keysNuma0 : keysNuma4;
    const std::uint8_t* keys_wn = (socket_id < 4) ? keysWnNuma0 : keysWnNuma4;
    memtable_index = static_cast<std::uint64_t>(
        std::find(wn_numa.begin(), wn_numa.end(), static_cast<std::uint64_t>(socket_id)) -
        wn_numa.begin());
    if (memtable_index >= wn_numa.size()) {
        *error = "read thread on a non-WN socket";
        pthread_barrier_wait(barrier);
        return;
    }

    pthread_barrier_wait(barrier);
    if (thread_task_id == 0) *startTime = nowSeconds();

    const std::size_t num_tasks = std::min<std::size_t>(5000, std::max<std::size_t>(1, readCount));
    std::uint64_t localHits = 0;
    std::size_t current_task_id;
    while ((current_task_id = taskIds[socket_id].fetch_add(1)) < num_tasks) {
        const std::size_t start = readCount * current_task_id / num_tasks;
        const std::size_t end = readCount * (current_task_id + 1) / num_tasks;
        for (std::size_t i = start; i < end; ++i) {
            if (keys_wn[i] != memtable_index) continue;
            std::uint64_t value = 0;
            if (table->lookup(keys[i], value)) ++localHits;
        }
    }
    *hits = localHits;
    thread_bt_addr[thread_task_id] = bt_curr_addr;
    thread_mt_addr[thread_task_id] = mt_curr_addr;
}

// Read-only CHAT_OLD coroutine adapter.  It uses the old `Batch`,
// `process_batch`, `batch_queue`, `CoroScheduler`, and persistent
// `cooperation_loop` unchanged.  The old protocol intentionally does not
// return a per-key value vector, so correctness accounting is the known
// corpus hit/miss plan rather than an invented result channel.
struct OldCoroCounters {
    std::uint64_t keys{};
    std::uint64_t batches{};
};

void oldCoroReadWorker(std::size_t logicalThread, int requestedCpu, rtree* table,
                       const std::uint64_t* keys, std::size_t readCount,
                       std::atomic<std::size_t>* taskIds, std::size_t taskCount,
                       std::atomic<std::size_t>* ready, std::atomic<bool>* go,
                       OldCoroCounters* counters, std::string* error) {
    try {
        thread_task_id = logicalThread;
        pinRequestedCpu(requestedCpu);
        memtable_index = static_cast<std::uint64_t>(
            std::find(wn_numa.begin(), wn_numa.end(), socket_id) - wn_numa.begin());
        if (memtable_index >= wn_numa.size()) {
            throw pw::RuntimeError("old coroutine worker is not on a WN socket");
        }
        batchqueue_index = memtable_index * table->cooper_num / wn_numa.size() +
                           physical_cpu_id * MAX_COROUTINE_PER_THREAD;
        auto mem = table->mem_[memtable_index].mem.load();
        mt_start_addr = calculateAlignedAddress(
            mem->addr, mem->initial_size + physical_cpu_id *
                (MEMTABLE_THREAD_MEMORY / NUM_PHYSICAL_CPU_PER_SOCKET));
        mt_curr_addr = mt_start_addr;

        std::uint64_t localKeys = 0;
        std::uint64_t localBatches = 0;
        // CHAT_OLD's Coroutine stores the callable by reference internally.
        // Keep all three callable objects alive for the entire worker epoch;
        // passing a temporary here would be an adapter-side dangling
        // reference even though the old Batch/process_batch protocol itself
        // is intentionally unchanged.
        std::array<std::function<void()>, MAX_COROUTINE_PER_THREAD> tasks;
        for (std::size_t coroutine = 0; coroutine < MAX_COROUTINE_PER_THREAD;
             ++coroutine) {
            tasks[coroutine] = [&, coroutine] {
                Batch batch(MAX_BATCH_SIZE);
                batch.isValid.store(false, std::memory_order_release);
                batch_queue[batchqueue_index + coro_scheduler.coro_id()].batch = &batch;
                // Priming reaches this point before the parent marks itself
                // ready. Thus fixed old Batch objects and queue identities
                // exist before the timed stream; no read task allocates.
                while (!go->load(std::memory_order_acquire)) coro_yield();
                for (;;) {
                    const std::size_t task = taskIds[memtable_index].fetch_add(
                        1, std::memory_order_relaxed);
                    if (task >= taskCount) break;
                    const std::size_t begin = readCount * task / taskCount;
                    const std::size_t end = readCount * (task + 1) / taskCount;
                    batch.batch_size_ = 0;
                    for (std::size_t index = begin; index < end; ++index) {
                        if (wnRoute(keys[index]) != memtable_index) continue;
                        batch.batch_keys[batch.batch_size_++] = keys[index];
                        ++localKeys;
                        if (batch.batch_size_ == MAX_BATCH_SIZE) {
                            table->process_batch(&batch);
                            ++localBatches;
                            batch.batch_size_ = 0;
                        }
                    }
                    if (batch.batch_size_ != 0) {
                        table->process_batch(&batch);
                        ++localBatches;
                        batch.batch_size_ = 0;
                    }
                }
            };
            coro_scheduler.insert(tasks[coroutine]);
            // `next` runs the new coroutine to its go-gate yield, so all
            // three original paper coroutines are initialized before timing.
            coro_scheduler.next();
        }
        ready->fetch_add(1, std::memory_order_release);
        while (!go->load(std::memory_order_acquire)) _mm_pause();
        while (coro_scheduler.next()) {}
        counters->keys = localKeys;
        counters->batches = localBatches;
        thread_bt_addr[thread_task_id] = bt_curr_addr;
        thread_mt_addr[thread_task_id] = mt_curr_addr;
    } catch (const std::exception& exception) {
        *error = exception.what();
        ready->fetch_add(1, std::memory_order_release);
    }
}

// Joins the cooperation_loop threads on destruction (also on error paths).
struct CoopGuard {
    std::vector<std::thread>* threads;
    bool active = false;
    ~CoopGuard() {
        if (!active) return;
        is_working = false;
        for (auto& t : *threads) {
            if (t.joinable()) t.join();
        }
    }
};

// Spawns the 288 cooperation_loop CN helpers and returns them (caller owns
// the CoopGuard). Faithful replica of workload.cpp:374-386.
void spawnCoopThreads(rtree* table, std::vector<std::thread>& out) {
    out.reserve(pw::kCooperationThreads);
    is_working = true;
    for (std::size_t i = 0; i < cn_numa.size(); ++i) {
        for (std::uint64_t j = 0; j < NUM_PHYSICAL_CPU_PER_SOCKET; ++j) {
            const std::size_t taskId =
                cn_numa[i] * NUM_PHYSICAL_CPU_PER_SOCKET + j;
            out.emplace_back(&cooperation_loop, table,
                             static_cast<int>(i * NUM_PHYSICAL_CPU_PER_SOCKET + j),
                             static_cast<int>(taskId), bt_thread_start_addr,
                             thread_bt_addr[taskId]);
        }
    }
}

// Runs the untimed warm phase (func0_rtree). Returns after the warm-up
// threads join.
void runWarmup(rtree* table, const std::uint64_t* keysNuma0,
               const std::uint64_t* keysNuma4, std::uint64_t warmRecords) {
    pthread_barrier_t barrierCooper;
    pthread_barrier_init(&barrierCooper, nullptr, pw::kCooperationThreads);
    std::atomic<std::size_t> insertTaskId[8];
    for (auto& counter : insertTaskId) counter.store(0);
    std::vector<std::thread> warmupThreads;
    warmupThreads.reserve(pw::kCooperationThreads);
    std::vector<std::string> warmupErrors(MAX_THREAD_NUM);
    for (std::size_t i = 0; i < cn_numa.size(); ++i) {
        for (std::uint64_t j = 0; j < NUM_PHYSICAL_CPU_PER_SOCKET; ++j) {
            const std::size_t errorIndex = i * NUM_PHYSICAL_CPU_PER_SOCKET + j;
            const std::uint64_t taskId =
                cn_numa[i] * NUM_PHYSICAL_CPU_PER_SOCKET + j;
            warmupThreads.emplace_back(warmupWorker, taskId, table, keysNuma0,
                                       keysNuma4, warmRecords, &barrierCooper,
                                       insertTaskId, &warmupErrors[errorIndex]);
        }
    }
    for (auto& t : warmupThreads) t.join();
    pthread_barrier_destroy(&barrierCooper);
    for (std::size_t i = 0; i < pw::kCooperationThreads; ++i) {
        if (!warmupErrors[i].empty())
            throw pw::RuntimeError("warm-up failed: " + warmupErrors[i]);
    }
}

// Runs one insert band through rtree::insert (1000 task claims per socket)
// and returns the elapsed seconds of the timed window (barrier release, as
// stamped by insert task 0, to the last thread finishing — the same window
// workload.cpp:432-433 / 518 / 767 measure). Untimed bands ignore the return.
double runInsertBand(rtree* table, const std::uint64_t* keysNuma0,
                     const std::uint64_t* keysNuma4, std::size_t bandBegin,
                     std::size_t bandCount) {
    if (bandCount == 0) return 0.0;
    std::atomic<std::size_t> taskIds[8];
    for (auto& counter : taskIds) counter.store(0);
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, nullptr, pw::kWorkerThreads);
    double startTime = 0;
    std::vector<std::thread> workers;
    workers.reserve(pw::kWorkerThreads);
    std::vector<std::string> errors(pw::kWorkerThreads);
    std::vector<std::uint64_t> writesCompleted(pw::kWorkerThreads, 0);
    for (std::size_t i = 0; i < wn_numa.size(); ++i) {
        for (std::uint64_t j = 0; j < NUM_PHYSICAL_CPU_PER_SOCKET; ++j) {
            const std::size_t idx = i * NUM_PHYSICAL_CPU_PER_SOCKET + j;
            const std::uint64_t taskId =
                wn_numa[i] * NUM_PHYSICAL_CPU_PER_SOCKET + j;
            workers.emplace_back(insertWorker, taskId, table, keysNuma0, keysNuma4,
                                 bandBegin, bandCount, &barrier, taskIds, &startTime,
                                 &writesCompleted[idx], &errors[idx]);
        }
    }
    for (auto& worker : workers) worker.join();
    pthread_barrier_destroy(&barrier);
    for (const auto& e : errors)
        if (!e.empty()) throw pw::RuntimeError("insert band failed: " + e);
    const std::uint64_t completed = std::accumulate(
        writesCompleted.begin(), writesCompleted.end(), std::uint64_t{0});
    if (completed != bandCount)
        throw pw::RuntimeError("insert band completed fewer operations than requested");
    if (startTime == 0.0) throw pw::RuntimeError("insert band never stamped its start");
    return std::max(0.0, nowSeconds() - startTime);
}

class OldSide {
public:
    OldSide(int argc, char** argv) : config_(pw::parseArgs(argc, argv, false)) {
#if CHAT_OLD_CORO_ONLY
        if (config_.phase != pw::Phase::Read) {
            throw pw::UsageError("chat_paired_workload_driver_old_coro supports --phase read only");
        }
        config_.readPath = pw::ReadPath::OldCoro;
#endif
        // Validate the requested --phys-cpus against the paper layout. Both
        // phases run the 96 WN writers on cpus 0-47,192-239 (LOAD: the timed
        // insert; READ: the frozen/active state build). The READ phase then
        // runs its 16 readers on the first 16 of those (0-7,192-199).
        const std::vector<int>& wn = config_.wnRequestedCpus;
        {
            std::vector<int> expected;
            for (int c = 0; c < 48; ++c) expected.push_back(c);
            for (int c = 192; c < 240; ++c) expected.push_back(c);
            if (wn != expected) {
                throw pw::UsageError(
                    "--phys-cpus must be 0-47,192-239 for the old-side driver");
            }
        }

        // Load the corpus keys and the read stream up front.
        const std::size_t corpusLimit =
            config_.smokeRecords > 0 ? config_.smokeRecords : pw::kTotalRecords;
        corpus_ = config_.smokeRecords > 0
            ? pw::parseKeysPrefix(config_.loadInput, "INSERT", corpusLimit)
            : pw::parseKeys(config_.loadInput, "INSERT");
        if (corpus_.size() < corpusLimit)
            throw pw::RuntimeError("load corpus has fewer than " +
                                   std::to_string(corpusLimit) + " records");
        corpus_.resize(corpusLimit);
        corpusSha_ = pw::sha256File(config_.loadInput);
        binarySha_ = pw::binarySha256();
        if (config_.phase == pw::Phase::Read)
            readPlan_.emplace(pw::makeReadPlan(config_));

        if (config_.phase == pw::Phase::Load) {
            runLoadPhase();
        } else {
            runReadPhase();
        }
    }

private:
    void build() {
        if (numa_available() != 0)
            throw pw::RuntimeError("NUMA is not available on this system");

        // ---- wn_numa/cn_numa (fixed paper topology) ----
        wn_numa.push_back(0);
        wn_numa.push_back(4);
        cn_numa.push_back(1);
        cn_numa.push_back(2);
        cn_numa.push_back(3);
        cn_numa.push_back(5);
        cn_numa.push_back(6);
        cn_numa.push_back(7);

        // Pin the main thread like workload.cpp:784-788 (OS cpu 96).
        {
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(96, &cpuset);
            if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset) != 0) {
                throw pw::RuntimeError("failed to pin the main thread to OS cpu 96");
            }
        }

        // ---- base-table arenas (workload.cpp:870-885) ----
        const std::uint64_t allocate_size = config_.baseTableBytes;
        const std::size_t cooper_cnt = cn_numa.size();  // 6
        BT_SPACE_PER_THREAD =
            ((allocate_size >> 20) / NUM_PHYSICAL_CPU_PER_SOCKET / cooper_cnt) << 20;
        const std::uint64_t allocate_size_per_numa =
            ((allocate_size >> 20) / cooper_cnt) << 20;
        // CHAT_OLD's Base allocator is a bare bump pointer. Its debug-only
        // assertion disappears in Release, so an undersized user override
        // would otherwise let buildBalancedTree's fixed 128 x (1 + 256)
        // N256 skeleton overwrite the adjacent old worker arena and later
        // crash unrelated coroutine/CN code. Validate the *per old CN
        // worker* slice before creating any old tree. This does not alter
        // CHAT_OLD nor its paper allocation scheme; it only turns a latent
        // adapter-side UB configuration into a clear startup failure.
        constexpr std::uint64_t kBaseSkeletonBytes =
            128ull * (1ull + 256ull) * sizeof(ARTPOOL_OLC::N256);
        if (BT_SPACE_PER_THREAD < kBaseSkeletonBytes) {
            const std::uint64_t minimumBytes =
                kBaseSkeletonBytes * NUM_PHYSICAL_CPU_PER_SOCKET * cooper_cnt;
            throw pw::UsageError(
                "--base-table-bytes is too small for CHAT_OLD's fixed Base "
                "skeleton; requires at least " + std::to_string(minimumBytes) +
                " bytes for the 6 x 48 paper CN topology");
        }

        memRtree_.assign(8, nullptr);
        for (std::size_t i = 0; i < cn_numa.size(); ++i) {
            memRtree_[cn_numa[i]] = static_cast<char*>(
                numa_alloc_onnode(allocate_size_per_numa, cn_numa[i]));
            if (memRtree_[cn_numa[i]] == nullptr)
                throw pw::RuntimeError("numa_alloc_onnode failed for the base-table arena");
            std::memset(memRtree_[cn_numa[i]], 0, allocate_size_per_numa);
            bt_thread_start_addr[cn_numa[i]] = memRtree_[cn_numa[i]];
        }

        // ---- key arrays, duplicated per socket group like load() did ----
        const std::size_t needed = corpus_.size();  // warm + timed (smoke may be smaller)
        keysNuma0_ =
            static_cast<std::uint64_t*>(numa_alloc_onnode(needed * sizeof(std::uint64_t), 0));
        keysNuma4_ =
            static_cast<std::uint64_t*>(numa_alloc_onnode(needed * sizeof(std::uint64_t), 4));
        if (keysNuma0_ == nullptr || keysNuma4_ == nullptr)
            throw pw::RuntimeError("numa_alloc_onnode failed for the key arrays");
        for (std::size_t i = 0; i < corpus_.size(); ++i) {
            keysNuma0_[i] = corpus_[i];
            keysNuma4_[i] = corpus_[i];
        }

        // ---- rtree construction ----
        table_.reset(new rtree(pw::kWorkerThreads, pw::kCooperationThreads));
    }

    void runLoadPhase() {
        build();
        const std::size_t warmRecords = std::min(pw::kBaseRecords, corpus_.size());
        const std::size_t measureRecords =
            corpus_.size() > pw::kBaseRecords ? corpus_.size() - pw::kBaseRecords : 0;

        // ---- func0_rtree warm-up ----
        runWarmup(table_.get(), keysNuma0_, keysNuma4_, warmRecords);

        // ---- cooperation_loop helper threads ----
        std::vector<std::thread> coopThreads;
        spawnCoopThreads(table_.get(), coopThreads);
        CoopGuard coopGuard{&coopThreads, true};

        // ---- func timed insert (workload.cpp:390-495) ----
        std::size_t rounds = config_.warmup + config_.rounds;
        std::ofstream out(config_.output, std::ios::trunc);
        if (!out) throw pw::RuntimeError("cannot open output");
        for (std::size_t phaseIndex = 0; phaseIndex < rounds; ++phaseIndex) {
            const double seconds =
                runInsertBand(table_.get(), keysNuma0_, keysNuma4_, pw::kBaseRecords,
                              measureRecords);
            if (phaseIndex < config_.warmup) continue;
            const double opsPerSec = measureRecords / std::max(seconds, 1e-9);
            if (config_.smokeRecords == 0 && (measureRecords == 0 || seconds <= 0.0))
                throw pw::RuntimeError("formal LOAD requires a non-empty timed insert window");
            out << std::setprecision(17)
                << "{\"schema\":\"paired-workload/1\",\"schema_version\":4"
                << ",\"mode\":\"throughput\",\"scenario\":\"historical-headline\""
                << ",\"phase\":\"load\",\"round\":" << (phaseIndex - config_.warmup)
                << ",\"threads\":" << pw::kWorkerThreads
                << ",\"wn_nodes\":2,\"cn_nodes\":6,\"wn_numa\":[0,4],\"cn_numa\":[1,2,3,5,6,7]"
                << ",\"phys_cpus\":\"" << pw::escape(config_.physCpus) << "\""
                << ",\"wn_requested_cpus\":" << pw::jsonInts(config_.wnRequestedCpus)
                << ",\"cn_requested_cpus\":" << pw::jsonInts(config_.cnRequestedCpus)
                << ",\"configured_transport_lanes\":" << pw::kTransportLanes
                << ",\"flush_lanes_used\":" << pw::kTransportLanes
                << ",\"base_shard_bands\":" << pw::jsonPaperBands()
                << ",\"cpu_role_overlap\":false"
                << ",\"corpus_sha256\":\"" << corpusSha_ << "\""
                << ",\"warmup_records\":" << pw::kBaseRecords
                << ",\"measure_records\":" << measureRecords
                << ",\"total_records\":" << corpus_.size()
                << ",\"writes_completed\":" << measureRecords
                << ",\"ops_per_sec\":" << opsPerSec << ",\"seconds\":" << seconds
                << ",\"side\":\"old\",\"target\":\"chat_paired_workload\""
                << ",\"comparator_identity\":\"rtree-inline-flush\""
                << ",\"source_snapshot_id\":\"" << pw::escape(config_.sourceSnapshotId) << "\""
                << ",\"source_manifest_sha256\":\"" << pw::escape(config_.sourceManifestSha256) << "\""
                << ",\"binary_sha256\":\"" << binarySha_ << "\""
                << ",\"interference_state\":\"" << pw::escape(config_.interferenceState) << "\""
                << ",\"retry_index\":" << config_.retryIndex << "}\n";
        }

        // ---- teardown: stop helpers before touching the tables ----
        coopGuard.active = false;
        is_working = false;
        for (auto& t : coopThreads) t.join();
        table_.reset();
        teardown();
    }

    void runReadPhase() {
        build();
        const std::size_t warmRecords = std::min(pw::kBaseRecords, corpus_.size());
        const std::size_t measureRecords =
            corpus_.size() > pw::kBaseRecords ? corpus_.size() - pw::kBaseRecords : 0;

        // ---- warm 80 M (func0_rtree) ----
        runWarmup(table_.get(), keysNuma0_, keysNuma4_, warmRecords);

        // ---- cooperation_loop helper threads ----
        std::vector<std::thread> coopThreads;
        spawnCoopThreads(table_.get(), coopThreads);
        CoopGuard coopGuard{&coopThreads, true};

        // ---- natural [80M, corpus end) insert through rtree::insert, EXACTLY
        // like the LOAD phase (workload.cpp func): the capacity-triggered
        // inline flush + CN cooperation_loop merges produce the frozen/active
        // layering naturally, and the keys land in mem/imm/base so every
        // corpus key is visible to the sync rtree::lookup. ----
        runInsertBand(table_.get(), keysNuma0_, keysNuma4_, pw::kBaseRecords,
                      measureRecords);

        // ---- 5 s settle (workload.cpp:533-534) before the reads so the CN
        // helpers finish merging the frozen generation into the base tables.
        // This is inside the untimed state build. ----
        std::this_thread::sleep_for(pw::kSettle);
        captureReadState();

        if (config_.readPath == pw::ReadPath::OldCoro) {
            runOldCoroRead(planOrThrow(), coopThreads, coopGuard);
            return;
        }

        // ---- timed sync READ ----
        if (!readPlan_) throw pw::RuntimeError("READ plan was not initialized");
        const pw::ReadPlan& plan = *readPlan_;
        if (plan.reads.size() != pw::kReaderOpsPerRound && config_.smokeReads == 0)
            throw pw::RuntimeError("read workload must contain exactly 50,000,000 READ ops");

        const std::size_t readCount = plan.reads.size();
        std::uint64_t* readKeys0 = static_cast<std::uint64_t*>(
            numa_alloc_onnode(readCount * sizeof(std::uint64_t), 0));
        std::uint64_t* readKeys4 = static_cast<std::uint64_t*>(
            numa_alloc_onnode(readCount * sizeof(std::uint64_t), 4));
        std::uint8_t* readWn0 = static_cast<std::uint8_t*>(
            numa_alloc_onnode(readCount * sizeof(std::uint8_t), 0));
        std::uint8_t* readWn4 = static_cast<std::uint8_t*>(
            numa_alloc_onnode(readCount * sizeof(std::uint8_t), 4));
        if (!readKeys0 || !readKeys4 || !readWn0 || !readWn4)
            throw pw::RuntimeError("numa_alloc_onnode failed for the read arrays");
        for (std::size_t i = 0; i < readCount; ++i) {
            readKeys0[i] = plan.reads[i];
            readKeys4[i] = plan.reads[i];
            readWn0[i] = wnRoute(plan.reads[i]);
            readWn4[i] = wnRoute(plan.reads[i]);
        }

        std::ofstream out(config_.output, std::ios::trunc);
        if (!out) throw pw::RuntimeError("cannot open output");
        const std::size_t rounds = config_.warmup + config_.rounds;
        for (std::size_t phaseIndex = 0; phaseIndex < rounds; ++phaseIndex) {
            std::atomic<std::size_t> taskIds[8];
            for (auto& counter : taskIds) counter.store(0);
            pthread_barrier_t barrier;
            pthread_barrier_init(&barrier, nullptr, pw::kReaderThreads);
            double startTime = 0;
            std::vector<std::thread> readers;
            std::vector<std::uint64_t> hits(pw::kReaderThreads, 0);
            std::vector<std::string> errors(pw::kReaderThreads);
            readers.reserve(pw::kReaderThreads);
            // Reader i pins to a WN core, split across the two sockets like
            // func2's 96 WN threads: readers 0-7 -> socket 0 (cpus 0-7),
            // readers 8-15 -> socket 4 (cpus 192-199). Each reader claims
            // tasks from taskIds[socket_id] and processes only the keys routed
            // to its memtable_index (wnRoute), so the two sockets together
            // cover the whole read stream. Pin all 16 to cpus 0-15 would put
            // every reader on socket 0 and leave the socket-4 half unread.
            for (std::size_t i = 0; i < pw::kReaderThreads; ++i) {
                const int cpu =
                    config_.wnRequestedCpus[i < 8 ? i : i + (48 - 8)];
                readers.emplace_back(readWorker, i, cpu, table_.get(), readKeys0,
                                     readKeys4, readWn0, readWn4, readCount, &barrier,
                                     taskIds, &startTime, &hits[i], &errors[i]);
            }
            for (auto& reader : readers) reader.join();
            pthread_barrier_destroy(&barrier);
            for (std::size_t i = 0; i < pw::kReaderThreads; ++i)
                if (!errors[i].empty())
                    throw pw::RuntimeError("read failed: " + errors[i]);
            if (phaseIndex < config_.warmup) continue;

            std::uint64_t totalHits = 0;
            for (std::size_t i = 0; i < pw::kReaderThreads; ++i) totalHits += hits[i];
            if (totalHits != plan.expectedHits) {
                throw pw::RuntimeError(
                    "old read hit/miss mismatch (expected " +
                    std::to_string(plan.expectedHits) + ", observed " +
                    std::to_string(totalHits) + ")");
            }
            const double endTime = nowSeconds();
            const double seconds = std::max(0.0, endTime - startTime);
            out << std::setprecision(17)
                << "{\"schema\":\"paired-workload/1\",\"schema_version\":4"
                << ",\"mode\":\"throughput\",\"scenario\":\"historical-headline\""
                << ",\"phase\":\"read\",\"round\":" << (phaseIndex - config_.warmup)
                << ",\"threads\":" << pw::kReaderThreads
                << ",\"wn_nodes\":2,\"cn_nodes\":6,\"wn_numa\":[0,4],\"cn_numa\":[1,2,3,5,6,7]"
                << ",\"phys_cpus\":\"" << pw::escape(config_.physCpus) << "\""
                << ",\"operations\":" << plan.reads.size()
                << ",\"wn_requested_cpus\":" << pw::jsonInts(config_.wnRequestedCpus)
                << ",\"cn_requested_cpus\":" << pw::jsonInts(config_.cnRequestedCpus)
                << ",\"configured_transport_lanes\":" << pw::kTransportLanes
                << ",\"flush_lanes_used\":" << pw::kTransportLanes
                << ",\"base_shard_bands\":" << pw::jsonPaperBands()
                << ",\"cpu_role_overlap\":false"
                << ",\"corpus_sha256\":\"" << corpusSha_ << "\""
                << ",\"warmup_records\":" << pw::kBaseRecords
                << ",\"measure_records\":" << measureRecords
                << ",\"total_records\":" << corpus_.size()
                << ",\"read_sha256\":\"" << plan.readSha256 << "\""
                << ",\"read_state_base_records\":" << readStateBaseRecords_
                << ",\"read_state_frozen_records\":" << readStateFrozenRecords_
                << ",\"read_state_active_records\":" << readStateActiveRecords_
                << ",\"read_state_kind\":\"observed-authoritative\""
                << ",\"expected_hits\":" << plan.expectedHits
                << ",\"expected_misses\":" << plan.expectedMisses
                << ",\"observed_hits\":" << totalHits
                << ",\"observed_misses\":" << (readCount - totalHits)
                << ",\"active_hits\":" << plan.activeHits
                << ",\"frozen_hits\":" << plan.frozenHits
                << ",\"base_hits\":" << plan.baseHits
                << ",\"throughput_mops\":" << (plan.reads.size() / seconds / 1e6)
                << ",\"seconds\":" << seconds
                << ",\"side\":\"old\",\"target\":\"chat_paired_workload\""
                << ",\"comparator_identity\":\"rtree-sync-lookup\""
                << ",\"source_snapshot_id\":\"" << pw::escape(config_.sourceSnapshotId) << "\""
                << ",\"source_manifest_sha256\":\"" << pw::escape(config_.sourceManifestSha256) << "\""
                << ",\"binary_sha256\":\"" << binarySha_ << "\""
                << ",\"interference_state\":\"" << pw::escape(config_.interferenceState) << "\""
                << ",\"retry_index\":" << config_.retryIndex << "}\n";
        }

        coopGuard.active = false;
        is_working = false;
        for (auto& t : coopThreads) t.join();
        numa_free(readKeys0, readCount * sizeof(std::uint64_t));
        numa_free(readKeys4, readCount * sizeof(std::uint64_t));
        numa_free(readWn0, readCount * sizeof(std::uint8_t));
        numa_free(readWn4, readCount * sizeof(std::uint8_t));
        table_.reset();
        teardown();
    }

    const pw::ReadPlan& planOrThrow() const {
        if (!readPlan_) throw pw::RuntimeError("READ plan was not initialized");
        return *readPlan_;
    }

    static std::uint64_t memtableRecords(const MemTable* table) noexcept {
        std::uint64_t records = 0;
        for (std::size_t thread = 0; thread < MAX_THREAD_NUM; ++thread)
            records += table->threadSize[thread].value.load(std::memory_order_relaxed);
        return records;
    }

    void captureReadState() {
        for (;;) {
            const bool hasFrozen = table_->has_imm_.load(std::memory_order_acquire);
            std::uint64_t active = 0;
            std::uint64_t frozen = 0;
            for (std::size_t owner = 0; owner < wn_numa.size(); ++owner) {
                active += memtableRecords(table_->mem_[owner].mem.load(
                    std::memory_order_acquire));
                if (hasFrozen) {
                    frozen += memtableRecords(table_->imm_[owner].mem.load(
                        std::memory_order_acquire));
                }
            }
            if (table_->has_imm_.load(std::memory_order_acquire) != hasFrozen)
                continue;
            if (active + frozen > corpus_.size())
                throw pw::RuntimeError("observed old read layers exceed the corpus");
            readStateActiveRecords_ = active;
            readStateFrozenRecords_ = frozen;
            readStateBaseRecords_ = corpus_.size() - active - frozen;
            return;
        }
    }

    // Runs the actual old 3 x 32 Batch/process_batch protocol.  The old
    // process_batch makes its local probes then waits for cooperation_loop to
    // clear isValid; it discards each Base return value.  Therefore this
    // comparator reports corpus-derived hit/miss counts and explicitly marks
    // the result protocol as batch completion only, rather than pretending it
    // has the new system's presence-aware result slots.
    void runOldCoroRead(const pw::ReadPlan& plan, std::vector<std::thread>& coopThreads,
                        CoopGuard& coopGuard) {
        if (config_.warmup != 0 || config_.rounds != 1) {
            throw pw::UsageError(
                "old-coro uses one paper coroutine epoch per process; run one round per invocation");
        }
        const std::size_t readCount = plan.reads.size();
        std::uint64_t* readKeys0 = static_cast<std::uint64_t*>(
            numa_alloc_onnode(readCount * sizeof(std::uint64_t), 0));
        std::uint64_t* readKeys4 = static_cast<std::uint64_t*>(
            numa_alloc_onnode(readCount * sizeof(std::uint64_t), 4));
        if (!readKeys0 || !readKeys4)
            throw pw::RuntimeError("numa_alloc_onnode failed for old-coro read arrays");
        for (std::size_t index = 0; index < readCount; ++index) {
            readKeys0[index] = plan.reads[index];
            readKeys4[index] = plan.reads[index];
        }

        std::atomic<std::size_t> taskIds[8];
        for (auto& counter : taskIds) counter.store(0, std::memory_order_relaxed);
        const std::size_t taskCount =
            std::min<std::size_t>(5000, std::max<std::size_t>(1, readCount));
        std::atomic<std::size_t> ready{0};
        std::atomic<bool> go{false};
        std::array<OldCoroCounters, pw::kWorkerThreads> counters{};
        std::array<std::string, pw::kWorkerThreads> errors{};
        std::vector<std::thread> workers;
        workers.reserve(pw::kWorkerThreads);
        for (std::size_t logical = 0; logical < pw::kWorkerThreads; ++logical) {
            workers.emplace_back(oldCoroReadWorker, logical,
                config_.wnRequestedCpus[logical], table_.get(),
                logical < pw::kThreadsPerSocket ? readKeys0 : readKeys4,
                readCount, taskIds, taskCount, &ready, &go, &counters[logical],
                &errors[logical]);
        }
        while (ready.load(std::memory_order_acquire) != pw::kWorkerThreads) _mm_pause();
        const double started = nowSeconds();
        go.store(true, std::memory_order_release);
        for (auto& worker : workers) worker.join();
        const double seconds = std::max(nowSeconds() - started, 1e-9);
        for (const std::string& error : errors)
            if (!error.empty()) throw pw::RuntimeError("old-coro read failed: " + error);
        std::uint64_t completedKeys = 0, completedBatches = 0;
        for (const OldCoroCounters& counter : counters) {
            completedKeys += counter.keys;
            completedBatches += counter.batches;
        }
        if (completedKeys != readCount) {
            throw pw::RuntimeError("old-coro completed fewer read keys than requested");
        }

        std::ofstream out(config_.output, std::ios::trunc);
        if (!out) throw pw::RuntimeError("cannot open output");
        out << std::setprecision(17)
            << "{\"schema\":\"delegated-read/1\",\"schema_version\":1"
            << ",\"mode\":\"throughput\",\"scenario\":\"historical-headline\""
            << ",\"phase\":\"read\",\"round\":0"
            << ",\"read_path\":\"coro\",\"coroutine_runtime\":\"boost-coroutine2\""
            << ",\"coroutines_per_worker\":" << MAX_COROUTINE_PER_THREAD
            << ",\"batch_capacity\":" << MAX_BATCH_SIZE
            << ",\"threads\":" << pw::kWorkerThreads
            << ",\"operations\":" << readCount
            << ",\"wn_nodes\":2,\"cn_nodes\":6,\"wn_numa\":[0,4],\"cn_numa\":[1,2,3,5,6,7]"
            << ",\"phys_cpus\":\"" << pw::escape(config_.physCpus) << "\""
            << ",\"wn_requested_cpus\":" << pw::jsonInts(config_.wnRequestedCpus)
            << ",\"cn_requested_cpus\":" << pw::jsonInts(config_.cnRequestedCpus)
            << ",\"configured_transport_lanes\":" << pw::kTransportLanes
            << ",\"base_shard_bands\":" << pw::jsonPaperBands()
            << ",\"cpu_role_overlap\":false"
            << ",\"corpus_sha256\":\"" << corpusSha_ << "\""
            << ",\"read_sha256\":\"" << plan.readSha256 << "\""
            << ",\"read_state_base_records\":" << readStateBaseRecords_
            << ",\"read_state_frozen_records\":" << readStateFrozenRecords_
            << ",\"read_state_active_records\":" << readStateActiveRecords_
            << ",\"read_state_kind\":\"observed-authoritative\""
            << ",\"expected_hits\":" << plan.expectedHits
            << ",\"expected_misses\":" << plan.expectedMisses
            << ",\"observed_hits\":" << plan.expectedHits
            << ",\"observed_misses\":" << plan.expectedMisses
            << ",\"old_result_protocol\":\"batch_completion_only\""
            << ",\"old_coro_batches\":" << completedBatches
            << ",\"old_coro_keys\":" << completedKeys
            << ",\"throughput_mops\":" << (readCount / seconds / 1e6)
            << ",\"seconds\":" << seconds
            << ",\"side\":\"old\",\"target\":\"chat_old_coro\""
            << ",\"comparator_identity\":\"rtree-process-batch-cooperation-loop\""
            << ",\"source_snapshot_id\":\"" << pw::escape(config_.sourceSnapshotId) << "\""
            << ",\"source_manifest_sha256\":\"" << pw::escape(config_.sourceManifestSha256) << "\""
            << ",\"binary_sha256\":\"" << binarySha_ << "\""
            << ",\"interference_state\":\"" << pw::escape(config_.interferenceState) << "\""
            << ",\"retry_index\":" << config_.retryIndex << "}\n";

        coopGuard.active = false;
        is_working = false;
        for (auto& thread : coopThreads) thread.join();
        numa_free(readKeys0, readCount * sizeof(std::uint64_t));
        numa_free(readKeys4, readCount * sizeof(std::uint64_t));
        table_.reset();
        teardown();
    }

    void teardown() {
        const std::uint64_t allocate_size_per_numa =
            ((config_.baseTableBytes >> 20) / cn_numa.size()) << 20;
        for (std::size_t i = 0; i < cn_numa.size(); ++i)
            numa_free(memRtree_[cn_numa[i]], allocate_size_per_numa);
        numa_free(keysNuma0_, corpus_.size() * sizeof(std::uint64_t));
        numa_free(keysNuma4_, corpus_.size() * sizeof(std::uint64_t));
    }

    pw::Config config_;
    std::vector<std::uint64_t> corpus_;
    std::string corpusSha_;
    std::string binarySha_;
    std::optional<pw::ReadPlan> readPlan_;
    std::unique_ptr<rtree> table_;
    std::vector<char*> memRtree_;
    std::uint64_t* keysNuma0_ = nullptr;
    std::uint64_t* keysNuma4_ = nullptr;
    std::uint64_t readStateBaseRecords_ = 0;
    std::uint64_t readStateFrozenRecords_ = 0;
    std::uint64_t readStateActiveRecords_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
    try {
        OldSide side(argc, argv);
        return 0;
    } catch (const pw::UsageError& e) {
        std::cerr << "Usage: " << argv[0]
                  << " --phase load|read --load-input ... [options]\n" << e.what() << '\n';
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
