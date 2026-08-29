# CHAT Unified Benchmark Harness

Typed-adapter benchmark comparing CHAT against in-memory index baselines
under identical workloads, thread placement, and measurement discipline.
This document is the single source of truth for building, running, and
reproducing all benchmark and correctness results.

Last updated: 2026-08-29 (paper distribution with the adapters listed below).

## 1. Indexes

| index flag | system | notes |
|---|---|---|
| `chat` | raw active ART, single tree | contention reference |
| `chat-sys` | full CHAT, direct reads | 96T or 384T |
| `chat-sys-deleg` | full CHAT, delegated Base reads | primary config: 192+192 (see section 5) |
| `artolc` | ART optimistic lock coupling | CHAT_OLD lineage, cross-validated vs index-microbench |
| `hydralist` | HydraList (PVLDB 2020) | |
| `masstree` | Masstree (EuroSys 2012) | index-microbench vendor copy |
| `wormhole` | Wormhole (SOSP 2019) | whsafe QSBR API |
| `btreeolc` | BTreeOLC (SIGMOD 2018 artifact) | vendor header carries one-line upstream fix (uninitialized bool) |

## 2. Build roles (read this before measuring anything)

Two build roles, never interchangeable:

| dir | CHAT_BUILD_TESTS | role |
|---|---|---|
| `build-fresh`, `build-prod` | OFF (CHAT_RUNTIME_TESTING=0, no CHAT_ARTPOOL_TESTING) | ALL performance numbers |
| `build-sync` | ON | correctness only: the five focused CTest key-path gates |

The TESTING=1 build compiles diagnostic hooks (per-hop shared trace
writes, O(tree) verification walks) into hot paths. Do not use it for
performance numbers. For a formal run, keep the binary SHA-256, the
effective build macros, and the source-worktree diff alongside the result.

Configure examples:

    cmake -S . -B build-prod  -DCHAT_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
    cmake -S . -B build-sync  -DCHAT_BUILD_TESTS=ON  -DCMAKE_BUILD_TYPE=Release

Targets: `unified_workload`, `chat_paired_workload_driver_current`,
plus test binaries (build-sync).

## 3. Machine and topology

AMD EPYC 9965, 2 sockets x 4 NUMA nodes, 48 physical cores per node:

- NUMA 0-3 = socket 0: physical cpus 0-191, SMT siblings 384-575
- NUMA 4-7 = socket 1: physical cpus 192-383, SMT siblings 576-767
- Node distances: 10-12 intra-socket, 32 cross-socket (xGMI)

Thread rules: never place benchmark threads on SMT siblings (384-767);
384-thread runs bind physical 0-383 spread across all 8 nodes.

CHAT_SYS_TOPO selects CHAT placement:

| value | WN | CN | use |
|---|---|---|---|
| `paper` (default) | numa 0,4 | numa 1,2,3,5,6,7 | 96+288 (2 WN + 6 CN) |
| `socket44` | numa 0,1,4,5 | numa 2,3,6,7 | 192+192 (4 WN + 4 CN), shard i pairs with same-socket WN team i |

Historical note: the adapter caps wnNodes at the topology list size, so
any >96-reader paper config folds overflow threads onto SMT siblings and
collapses (this misdiagnosed two early scaling experiments). At 192+192,
coroutines-per-worker is capped at 4: CN binding capacity is
192 lanes x 4 slots/lane = 768 = 4 WN x 48 x 4; C6 would need 1152.

## 4. Corpus

`/home/huajq/ycsb-data/workloads/`: `load{a,c}_zipf_int_100M.dat`,
`txns{a,c,d}_zipf_int_100M.dat`, `txns{0.05,0.1,0.25}_zipf_int_100M.dat`.

- Op tags: INSERT (load phase; also maps to upsert for present keys),
  READ, UPDATE (maps to adapter upsert).
- Standard spans: warmup 80M (bulk install), insert 20M (timed writes),
  txn 50M (timed mixed ops). `hits` = reads that found the key; must be
  bit-identical across all adapters for the same corpus and spans.
- The unified runner derives the txn file from the load file
  automatically; one dat path on the command line covers both.

## 5. Standard configurations

CHAT primary (paper reporting point):

    CHAT_SYS_TOPO=socket44 ./unified_workload chat-sys-deleg \
      /home/huajq/ycsb-data/workloads/loadc_zipf_int_100M.dat 192 80 20 50 \
      --variant cspl-shadow-deleg --read-coroutines 4 --read-batch 32 \
      --wn-nodes 4 --cn-nodes 4 --output OUT.json

CHAT secondary (design description point):

    ./unified_workload chat-sys-deleg DAT 96 80 20 50 \
      --variant cspl-shadow-deleg --read-coroutines 6 --read-batch 32 \
      --wn-nodes 2 --cn-nodes 6 --output OUT.json

chat-sys direct: same binary, `chat-sys`, 96 threads (or 384T cell).

Baselines (all 384T physical):

    ./unified_workload artolc    DAT 384 80 20 50 --output OUT.json
    ./unified_workload hydralist DAT 384 80 20 50 --output OUT.json
    ./unified_workload masstree  DAT 384 80 20 50 --output OUT.json
    ./unified_workload wormhole  DAT 384 80 20 50 --output OUT.json
    ./unified_workload btreeolc  DAT 384 80 20 50 --output OUT.json

Workload matrix for the paper: load phase + YCSB A (txnsa), B
(txns0.05), C (pure read), D (txnsd). Reps >= 3, interleaved across
configs (all configs r1, then r2, ...) so the whole matrix sees the same
window mix.

## 6. Metrics and latency caveats

- Throughput: phases.insert.throughput_mops, phases.txn.throughput_mops.
- Baseline latency: phases.txn.latency_ns (driver histogram, valid for
  direct adapters).
- chat-sys-deleg latency: the driver histogram is a DEPRECATED
  dispatch-window metric for delegated reads. Use
  pipeline.merge.delegated_read.stream_lat_* (per-key availability) and
  mailbox_rt_* (batch round trip) instead.
- Footprint: phases.*.memory_footprint (0 means the adapter has no
  counter API, not zero memory).
- variant_stats records the config (topology, coroutines, batch,
  consumers); evidence.binary_sha256 ties the run to the binary.

## 7. Correctness gates (build-sync only)

The paper distribution deliberately keeps the default CTest surface small.
After configuring and building `build-sync`, run:

    ctest --test-dir build-sync --output-on-failure

The five registered gates are:

| test | key path covered |
|---|---|
| `artpool_olc_test` | ART callbacks, CRUD, node growth, and lookups |
| `artpool_olc_prefix_split_race_test` | Prefix split, stale-level, and reparent races |
| `chat_wn_flush_test` | WorkingNode freeze, flush, drain, and acknowledgement |
| `chat_direct_read_test` | Direct read registry, recency, handoff, and shutdown |
| `chat_delegated_reader_test` | Delegated coroutine/mailbox reads and CN lifecycle |

These tests exercise the production data paths while retaining the testing
hooks needed for deterministic validation. Those hooks compile only when
`CHAT_BUILD_TESTS=ON` and are absent from performance builds.

## 8. Legacy dedicated driver

`chat_paired_workload_driver_current` (96 WN + 288 CN system harness,
used for M3-era comparisons and write-path counters):

    WN=$(echo {0..47} | tr " " ","),$(echo {192..239} | tr " " ",")
    CN=$(echo {48..191} | tr " " ","),$(echo {240..383} | tr " " ",")
    ./chat_paired_workload_driver_current --phase load \
      --load-input DAT --rounds 3 --warmup 1 --output OUT.json \
      --phys-cpus "$WN" --cn-cpus "$CN" \
      --interference-state none --retry-index 0 \
      --source-snapshot-id manual --source-manifest-sha256 0 \
      --arena-bytes 25600000000 --prebuild-bytes 268435456 \
      --ring-capacity 1024 --base-worker-arena-bytes 134217728

Key output: foreground_mops (insert), plus flush/rotation counters.
`--phase read` requires --read-input. Historical reference: M3-era
(2026-08-21) load = 336-368 MOPS; current tree is faster same-window;
absolute values drift with machine load (see section 11).

## 9. Native-harness cross-validation (reproducibility anchors)

Built under /tmp as isolated copies (vendor trees stay read-only):

- `/tmp/im-native`: index-microbench own harness (15 compile patches,
  no runtime-logic changes). At 48T single-NUMA zipf read: artolc
  4.06/core, masstree 2.68, btreeolc 2.52, bwtree 1.45. Our adapters at
  the same point: 3.99 / 2.17 / 2.39 (ratios 0.98 / 0.81 / 0.95; the
  masstree delta decomposes to mixed-vs-pure-read workload shape).
- `/tmp/wh-native`: wormhole concbench (string-word keys, not
  comparable in absolute terms).

Conclusion on record: no adapter suppresses its baseline; the two
ARTOLC lineages (CHAT_OLD and index-microbench) cross-validate to
within 2 percent. Full evidence: results/2026-08-24/native-harness*/,
results/2026-08-24/lit-reconcile/reconcile.md.

## 10. Fairness notes

- Wormhole insert is structurally low (per-op QSBR park/resume plus
  key duplication); recorded, not a bug.

## 11. Measurement discipline (machine reality)

- The host runs third-party VM tenants; loadavg swings 6 to 258 within
  minutes and absolute throughput drifts up to 35 percent across hours.
- Therefore: (a) every A/B compares binaries in the SAME window,
  interleaved, >= 3 pairs, medians; (b) every run logs loadavg
  (evidence.machine.loadavg); (c) window quality labels: quiet /
  medium / heavy; artolc YCSB C below 600 marks a degraded window;
  (d) absolute numbers are only comparable inside one controlled
  campaign; across days compare ratios.
- Formal runs should go through scripts/run_paired_formal.sh which
  enforces the AGENTS.md evidence trio.
- Before any benchmark: check for leftover processes
  (`ps aux | grep -E "unified_workload|driver"`).

## 12. Results layout

`bench/unified/results/YYYY-MM-DD/<topic>/` per investigation, each
containing run json + log, binary.sha256, build-macros.txt, and a
summary/report markdown where applicable. Progress journals:
/tmp/hole2_progress.md (correctness work), per-topic report.md files.

## 13. Reference numbers (best-known, quiet-window, 2026-08)

| system | read MOPS | insert MOPS | latency |
|---|---|---|---|
| chat-sys-deleg 192+192 C4 | 1261-1298 | 385-406 | rt 11.7us, stream 9.8us |
| chat-sys-deleg 96+288 C6 | 1072.6 | 257-286 | rt 7.3us, stream 4.3us |
| chat-sys direct 96T | 386 | 338-348 | p50 295-385ns |
| artolc 384T | 658-766 | 42-54 | p50 405-525ns |
| btreeolc 384T | 514.9 | 15.4 | p50 1065ns |
| masstree 384T | 455.8 | 10.8 | p50 965ns |
| wormhole 384T | 411.5 | 7.6 | p50 865ns |
| hydralist 384T | 356.8 | 122.2 | - |

All CHAT numbers: hits exact 50M/50M, CSP-L build, TESTING=0.
Insert at 96+288 measured 336-368 in the best 2026-08-21 window
(M3-era binary); current tree is faster same-window.

## 14. Open items

- (RESOLVED 2026-08-26) Third-class write-side loss: root-caused to
  the missing incoming-edge guard in insertActiveN48; fixed, verified
  600/600. Removed from blockers.
- membarrier PRIVATE_EXPEDITED can fail under VM IPI pressure (1 in
  100 runs) and currently terminates; downgrade-to-retry hardening
  is recorded but not implemented.
- masstree and wormhole have no footprint counter; hydralist latency
  histogram needs verification before publication.
