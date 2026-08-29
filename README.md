# CHAT_PAPER

CHAT_PAPER is the paper-focused distribution of CHAT, an x86-64 Linux
concurrent ART and delegated-read runtime. It contains the implementation,
the unified benchmark harness, and the correctness tests needed to reproduce
the paper's code path.

This distribution intentionally omits research notes and generated material:
the protocol-redesign snapshots, benchmark result files, `docs/`, previous
build directories, and `AGENTS.md` are not part of this repository. The
unified benchmark also contains only the adapters shipped here; Arctic,
HOT, Partitioned ART, and WriteThrough integrations are not included.
Ablation-only drivers and factor-analysis scripts are omitted as well.

## Requirements

The supported platform is Linux on x86-64. A normal Ubuntu/Debian setup can
install the required toolchain with:

```sh
sudo apt-get update
sudo apt-get install -y build-essential cmake libnuma-dev libtbb-dev python3
```

The code requires:

- CMake 3.20 or newer.
- GCC or Clang with C++20 coroutine support (GCC 11+ is a practical choice).
- `libnuma` headers and library.
- Python 3 is useful for the benchmark and checking scripts, but the default
  correctness gate is entirely self-contained C++.
- Intel oneTBB (`libtbb-dev`) for the ARTOLC and HydraList benchmark
  adapters. The core CHAT tests do not depend on those adapters.
- GNU `make` and the usual C/C++ build tools for the vendored Masstree
  interface library used by `unified_workload`.

The core target uses SSE2 and `cmpxchg16b` (`-mcx16`). The unified Wormhole
adapter additionally uses SSSE3/SSE4.2, and the optional HydraList baseline
uses AVX-512. The latter two baselines therefore require a CPU with those
instruction sets even though the core CHAT runtime does not.

The default coroutine runtime is the C++20 implementation and does not need
Boost. `CHAT_COROUTINE_RUNTIME=boost` or `auto` additionally requires Boost
Context and Boost Coroutine development packages.

## Build And Test

All build directories below are generated locally and are intentionally kept
out of the paper distribution. Start from the repository root.

### 1. Build the Masstree interface library

`unified_workload` links the small `mtIndexAPI.a` interface from the vendored
index-microbench source. The archive is a generated file, so create it before
the first CMake build:

```sh
make -C bench/unified/vendor/index-microbench/masstree mtIndexAPI.a
```

If the Masstree source was cleaned, rerun the same command. Its generated
objects and archive remain under that vendor directory and are ignored by
Git.

### 2. Configure a correctness build

Use a separate tests-on build for correctness. Turning off native tuning keeps
the core compiler flags stable across x86-64 machines; it is not the build to
use for performance numbers. HydraList still has its AVX-512 requirement.

```sh
cmake -S . -B build-sync \
  -DCHAT_BUILD_TESTS=ON \
  -DCHAT_COROUTINE_RUNTIME=cpp20 \
  -DCHAT_ENABLE_NATIVE_OPTIMIZATIONS=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-sync --parallel
```

Run the minimal key-path correctness gate:

```sh
ctest --test-dir build-sync --output-on-failure
```

The gate contains five focused executables:

| Test | Covered path |
| --- | --- |
| `artpool_olc_test` | ART callbacks, CRUD, node growth, and lookup behavior |
| `artpool_olc_prefix_split_race_test` | Prefix split, stale-level, and reparent races |
| `chat_wn_flush_test` | WorkingNode freeze, flush, drain, and acknowledgement |
| `chat_direct_read_test` | Direct read registry, recency, handoff, and shutdown |
| `chat_delegated_reader_test` | Delegated coroutine/mailbox reads and CN lifecycle |

These are the only tests registered with CTest in the paper distribution. To
rerun only a subset, use a regular CTest expression, for example:

```sh
ctest --test-dir build-sync --output-on-failure -R 'chat_direct_read_test|chat_delegated_reader_test'
ctest --test-dir build-sync --output-on-failure -R 'artpool_olc_prefix_split_race_test'
```

### 3. Configure a production/performance build

Performance measurements must use a tests-off build. This removes testing
diagnostics from the hot paths and keeps the generated binary separate from
the correctness build.

```sh
cmake -S . -B build-prod \
  -DCHAT_BUILD_TESTS=OFF \
  -DCHAT_COROUTINE_RUNTIME=cpp20 \
  -DCHAT_ENABLE_NATIVE_OPTIMIZATIONS=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-prod --parallel
```

The main targets are:

- `build-prod/unified_workload`: typed-adapter workload runner.
- `build-prod/chat_paired_workload_driver_current`: the dedicated CHAT
  paired workload driver.
- `build-sync/*_test`: correctness executables produced by the tests-on
  build.

## Smoke Test

The workload parser accepts one operation per line. A load file starts with
`INSERT`; when a load file is used, the runner looks for a sibling file whose
basename starts with `txns` for the transaction phase. The following creates a
four-operation local workload and exercises the complete unified runner
without requiring the large YCSB corpus:

```sh
SMOKE_DIR=/tmp/chat-paper-smoke
mkdir -p "$SMOKE_DIR"
printf '%s\n' \
  'INSERT 1' 'INSERT 2' 'INSERT 3' 'INSERT 4' \
  > "$SMOKE_DIR/load-demo.dat"
printf '%s\n' \
  'READ 1' 'UPDATE 2' 'READ 3' 'READ 999' \
  > "$SMOKE_DIR/txns-demo.dat"

./build-prod/unified_workload btreeolc \
  "$SMOKE_DIR/load-demo.dat" 1 0 1 1 \
  --output "$SMOKE_DIR/result.json"
cat "$SMOKE_DIR/result.json"
```

The numeric span arguments are millions of operations (`warmup`, `insert`,
`txn`). The runner stops at end of file, so the small input remains small even
when a span is written as `1` (one million maximum). For a CHAT smoke run,
replace `btreeolc` with `chat` and add a pool budget such as
`--pool-bytes 536870912`.

## Running The Workload Harness

The standard corpus is not copied into this repository. Point the runner at a
local YCSB-style directory containing files such as
`loadc_zipf_int_100M.dat` and its sibling `txnsc_zipf_int_100M.dat`.

The command shape is:

```sh
./build-prod/unified_workload INDEX WORKLOAD.dat THREADS [WARMUP_M] [INSERT_M] [TXN_M] \
  [--variant VALUE] [--output RESULT.json] [--numa-node N] \
  [--pool-bytes BYTES] [--wn-nodes N] [--cn-nodes N] \
  [--cn-threads N] [--read-coroutines N] [--read-batch N]
```

The available `INDEX` values in this distribution are:

| Index | Implementation |
| --- | --- |
| `chat` | CHAT active ART adapter |
| `chat-sys` | CHAT system with direct reads |
| `chat-sys-deleg` | CHAT system with delegated Base reads |
| `artolc` | Vendored ART optimistic lock coupling |
| `hydralist` | Vendored HydraList |
| `masstree` | Vendored Masstree interface |
| `wormhole` | Vendored Wormhole (`whsafe`) |
| `btreeolc` | Vendored BTreeOLC |

For a paper-style delegated-read run (using the standard corpus and a
machine with the corresponding NUMA topology):

```sh
CHAT_SYS_TOPO=socket44 ./build-prod/unified_workload chat-sys-deleg \
  /path/to/ycsb-data/workloads/loadc_zipf_int_100M.dat \
  192 80 20 50 \
  --variant cspl-shadow-deleg \
  --read-coroutines 4 --read-batch 32 \
  --wn-nodes 4 --cn-nodes 4 \
  --output /tmp/chat-sys-deleg.json
```

Add `--scan-txn` to rewrite transaction READ operations into bounded
SCAN operations for the YCSB E main benchmark. For `chat-sys-deleg`, the
OwnerDispatcher routes each request to its owning WorkingNode whenever the
configuration has multiple WorkingNodes and at least two worker threads per
WorkingNode. Other configurations retain the original phase engine.

For a baseline comparison, use the same workload and spans, for example:

```sh
./build-prod/unified_workload artolc    /path/to/loadc_zipf_int_100M.dat 384 80 20 50 --output /tmp/artolc.json
./build-prod/unified_workload hydralist /path/to/loadc_zipf_int_100M.dat 384 80 20 50 --output /tmp/hydralist.json
./build-prod/unified_workload masstree  /path/to/loadc_zipf_int_100M.dat 384 80 20 50 --output /tmp/masstree.json
./build-prod/unified_workload wormhole  /path/to/loadc_zipf_int_100M.dat 384 80 20 50 --output /tmp/wormhole.json
./build-prod/unified_workload btreeolc  /path/to/loadc_zipf_int_100M.dat 384 80 20 50 --output /tmp/btreeolc.json
```

The JSON output records phase throughput, latency samples, memory-footprint
information where an adapter exposes it, the selected variant, and basic
machine/binary evidence. Keep result files outside the source tree unless you
explicitly want to archive a new experiment.

The detailed unified-harness reference is available in
[`bench/unified/README.md`](bench/unified/README.md). It documents workload
formats, CHAT topology variables, output fields, and measurement caveats for
the adapters that remain in this distribution.

## Configuration Notes

- `CHAT_BUILD_TESTS=ON` enables diagnostic hooks and is for correctness only.
  Use `CHAT_BUILD_TESTS=OFF` for all performance numbers.
- `CHAT_ENABLE_NATIVE_OPTIMIZATIONS=ON` enables `-march=native`, IPO where
  supported, and the release tuning flags. Set it to `OFF` for a stable core
  build on a different x86-64 host; the vendor instruction requirements above
  still apply.
- `CHAT_COROUTINE_RUNTIME=cpp20` is the portable default. Select `boost` only
  when the matching Boost libraries are installed and available to CMake.
- `CHAT_ENABLE_STAGED_BENCHMARKS=ON` adds the older staged benchmark targets;
  they are not needed for the unified runner or the normal correctness suite.
- `CHAT_SYS_TOPO=paper` (the default) and `CHAT_SYS_TOPO=socket44` select the
  two documented CHAT system placements. Override `--wn-nodes`, `--cn-nodes`,
  and the delegated-read options only when the host has the matching NUMA
  capacity.

If CMake reports missing `numa.h`, install `libnuma-dev`. If the final link
reports a missing `mtIndexAPI.a`, rerun the Masstree command from the first
build step. If ARTOLC or HydraList reports that TBB is unavailable, install
`libtbb-dev` and configure from a fresh build directory.

## Source Layout

`src/` and `include/` contain the CHAT runtime and ART implementation;
`tests/` contains the CTest suite; `bench/` contains the benchmark drivers and
vendored baselines, reduced to the components used by the shipped
adapters; and `scripts/` contains main-benchmark campaign/checking utilities. Build
outputs, benchmark results, research documents, and protocol-redesign
snapshots are deliberately not tracked in `CHAT_PAPER`.
