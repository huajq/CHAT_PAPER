cmake_minimum_required(VERSION 3.20)

project(CHAT_ARTPOOL LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Default ARTPOOL build type" FORCE)
endif()

option(CHAT_BUILD_TESTS "Build focused CHAT/ART correctness tests" OFF)
option(CHAT_BUILD_OLD_ARTPOOL_COMPARATOR
       "Build the read-only CHAT_OLD ARTOLC benchmark comparator" OFF)
option(CHAT_ENABLE_STAGED_BENCHMARKS
       "Build the staged benchmark targets (excluded from default ctest)" OFF)
option(CHAT_ENABLE_NATIVE_OPTIMIZATIONS
       "Match CHAT's native Release performance flags" ON)
option(CHAT_ENABLE_PUT_DIAGNOSTICS
       "Enable per-PUT timing and protocol counters (diagnostic builds only)" OFF)
option(CHAT_DEBUG_CONTEXT_CHECKS
       "Validate WorkingNode context ownership on every public operation" OFF)
option(CHAT_ASSUME_SANITIZED_BOOST_CONTEXT
       "Allow boost/auto coroutine runtime under ASan/TSan with an externally instrumented Boost.Context" OFF)
set(CHAT_COROUTINE_RUNTIME "cpp20" CACHE STRING
    "Delegated-read scheduler runtime: cpp20, boost, or auto")
set_property(CACHE CHAT_COROUTINE_RUNTIME PROPERTY STRINGS cpp20 boost auto)
if(NOT CHAT_COROUTINE_RUNTIME STREQUAL "cpp20" AND
   NOT CHAT_COROUTINE_RUNTIME STREQUAL "boost" AND
   NOT CHAT_COROUTINE_RUNTIME STREQUAL "auto")
    message(FATAL_ERROR
        "CHAT_COROUTINE_RUNTIME must be one of: cpp20, boost, auto")
endif()
set(CHAT_OLD_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../CHAT_OLD" CACHE PATH
    "Read-only CHAT_OLD checkout used by the old ARTOLC benchmark")

# 7D Task 3: the old side of the cn-installer stage benchmark is a separate
# executable (old/new ART symbols collide in one binary; 7C-5 precedent)
# built only under CHAT_BUILD_OLD_ARTPOOL_COMPARATOR. The CLI test receives
# it as an optional second argument (generator expressions resolve at
# generate time, after the target is defined below).
if(CHAT_BUILD_OLD_ARTPOOL_COMPARATOR)
    set(CHAT_CN_INSTALLER_OLD_BINARY_ARG $<TARGET_FILE:chat_old_cn_installer_benchmark>)
    # 7D Task 4: same separate-binary pattern for the CN lifecycle stage.
    set(CHAT_CN_LIFECYCLE_OLD_BINARY_ARG $<TARGET_FILE:chat_old_cn_lifecycle_benchmark>)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)
include(CheckIPOSupported)
find_path(NUMA_INCLUDE_DIR numa.h)
find_library(NUMA_LIBRARY numa)

set(CHAT_ARTPOOL_PLATFORM_SUPPORTED TRUE)
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    message(SEND_ERROR "ARTPOOL requires GCC or Clang; detected ${CMAKE_CXX_COMPILER_ID}")
    set(CHAT_ARTPOOL_PLATFORM_SUPPORTED FALSE)
endif()
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(SEND_ERROR "ARTPOOL requires Linux libnuma; detected ${CMAKE_SYSTEM_NAME}")
    set(CHAT_ARTPOOL_PLATFORM_SUPPORTED FALSE)
endif()
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    message(SEND_ERROR
        "ARTPOOL N16 currently requires x86-64 SSE2; detected ${CMAKE_SYSTEM_PROCESSOR}")
    set(CHAT_ARTPOOL_PLATFORM_SUPPORTED FALSE)
endif()
if(NOT NUMA_INCLUDE_DIR OR NOT NUMA_LIBRARY)
    message(SEND_ERROR "ARTPOOL requires Linux libnuma headers and library")
    set(CHAT_ARTPOOL_PLATFORM_SUPPORTED FALSE)
endif()

if(CHAT_ARTPOOL_PLATFORM_SUPPORTED)
    if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS)
        check_ipo_supported(RESULT CHAT_IPO_SUPPORTED OUTPUT CHAT_IPO_ERROR)
    endif()

    add_library(artpool_olc STATIC
        src/artpool_olc/N.cpp
        src/artpool_olc/N4.cpp
        src/artpool_olc/N16.cpp
        src/artpool_olc/N48.cpp
        src/artpool_olc/N256.cpp
        src/artpool_olc/Tree.cpp
        src/artpool_olc/TreeLookup.cpp
        src/artpool_olc/TreeMutation.cpp
        src/artpool_olc/TreeTraversal.cpp
        src/artpool_olc/ScanReader.cpp
            src/artpool_olc/TreeStructuralMerge.cpp
            src/artpool_olc/TestHooks.cpp
    )
    target_include_directories(artpool_olc
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        PRIVATE
            ${NUMA_INCLUDE_DIR}
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        # InlineChildSlot uses cmpxchg16b for its whole-slot CAS. Keep the
        # instruction enabled even when native optimizations are disabled.
        target_compile_options(artpool_olc PRIVATE -msse2 -mcx16)
        if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS)
            target_compile_options(artpool_olc PRIVATE
                $<$<CONFIG:Release>:-march=native>
                $<$<CONFIG:Release>:-ffast-math>
                $<$<CONFIG:Release>:-funroll-loops>
                $<$<CONFIG:Release>:-fcoroutines>
            )
        endif()
    endif()
    if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS AND CHAT_IPO_SUPPORTED)
        set_property(TARGET artpool_olc PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    endif()
    target_link_libraries(artpool_olc
        PUBLIC
            Threads::Threads
            ${NUMA_LIBRARY}
    )

    add_library(chat_runtime STATIC
        src/topology/shard_map.cpp
        src/runtime/numa_arena.cpp
        src/runtime/node_allocator.cpp
        src/runtime/cache_table.cpp
        src/runtime/skeleton_pool.cpp
        src/runtime/working_node.cpp
        src/runtime/spsc_ring.cpp
        src/cn/base_lane.cpp
        src/cn/backtracking_installer.cpp
        src/cn/cooperative_node.cpp
        src/read/delegated_reader.cpp
        src/flush/flush_storage.cpp
        src/flush/stable.cpp
    )
    target_include_directories(chat_runtime
        PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
        PRIVATE ${NUMA_INCLUDE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(chat_runtime PUBLIC artpool_olc Threads::Threads ${NUMA_LIBRARY})
    target_compile_definitions(chat_runtime PUBLIC
        CHAT_ENABLE_PUT_DIAGNOSTICS=$<BOOL:${CHAT_ENABLE_PUT_DIAGNOSTICS}>
        CHAT_DEBUG_CONTEXT_CHECKS=$<BOOL:${CHAT_DEBUG_CONTEXT_CHECKS}>
        CHAT_RUNTIME_TESTING=$<BOOL:${CHAT_BUILD_TESTS}>
        CHAT_COROUTINE_RUNTIME_NAME="${CHAT_COROUTINE_RUNTIME}")
    # A system Boost.Context fcontext library must itself be built with the
    # sanitizer's fiber-switch hooks. Merely defining a macro in CHAT cannot
    # instrument that external shared library: ASan reports unsafe alternate
    # stacks, and TSan can fault while switching the uninstrumented context.
    # Fail closed for Boost and the A/B-only auto build; use the C++20 adapter
    # for sanitizer coverage unless an instrumented Boost.Context toolchain is
    # supplied by the build environment.
    if(NOT CHAT_ASSUME_SANITIZED_BOOST_CONTEXT AND
       (CMAKE_CXX_FLAGS MATCHES "fsanitize=[^ ]*(address|thread)" OR
        CMAKE_EXE_LINKER_FLAGS MATCHES "fsanitize=[^ ]*(address|thread)") AND
       (CHAT_COROUTINE_RUNTIME STREQUAL "boost" OR
        CHAT_COROUTINE_RUNTIME STREQUAL "auto"))
        message(FATAL_ERROR
            "CHAT_COROUTINE_RUNTIME=${CHAT_COROUTINE_RUNTIME} requires an "
            "ASan/TSan-instrumented Boost.Context; "
            "use CHAT_COROUTINE_RUNTIME=cpp20 for sanitizer validation")
    endif()
    if(CHAT_COROUTINE_RUNTIME STREQUAL "cpp20")
        target_compile_definitions(chat_runtime PUBLIC
            CHAT_COROUTINE_RUNTIME_CPP20=1 CHAT_COROUTINE_RUNTIME_BOOST=0)
    elseif(CHAT_COROUTINE_RUNTIME STREQUAL "boost")
        target_compile_definitions(chat_runtime PUBLIC
            CHAT_COROUTINE_RUNTIME_CPP20=0 CHAT_COROUTINE_RUNTIME_BOOST=1)
    else()
        # `auto` is an A/B harness build: it deliberately carries both
        # adapters. A production target is configured explicitly as cpp20 or
        # boost after the benchmark chooses its winner.
        target_compile_definitions(chat_runtime PUBLIC
            CHAT_COROUTINE_RUNTIME_CPP20=1 CHAT_COROUTINE_RUNTIME_BOOST=1)
    endif()
    if(CHAT_COROUTINE_RUNTIME STREQUAL "boost" OR
       CHAT_COROUTINE_RUNTIME STREQUAL "auto")
        find_package(Boost REQUIRED COMPONENTS context coroutine)
        target_link_libraries(chat_runtime PUBLIC Boost::context Boost::coroutine)
    endif()
    if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS)
        target_compile_options(chat_runtime PRIVATE $<$<CONFIG:Release>:-march=native>)
    endif()
    if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS AND CHAT_IPO_SUPPORTED)
        set_property(TARGET chat_runtime PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    endif()

    if(CHAT_BUILD_TESTS)
        target_compile_definitions(artpool_olc PUBLIC CHAT_ARTPOOL_TESTING=1)
        include(CTest)

        # Keep the paper distribution's default correctness gate small and
        # focused on the production paths: ART CRUD/structure, the historical
        # prefix-split race, WN flush/ack, direct reads, and delegated reads.
        add_executable(artpool_olc_test tests/artpool_olc_test.cpp)
        target_link_libraries(artpool_olc_test PRIVATE artpool_olc)
        add_test(NAME artpool_olc_test COMMAND artpool_olc_test)
        set_tests_properties(artpool_olc_test PROPERTIES TIMEOUT 30 LABELS "key-path")

        add_executable(artpool_olc_prefix_split_race_test
            tests/artpool_olc_prefix_split_race_test.cpp)
        target_include_directories(artpool_olc_prefix_split_race_test
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(artpool_olc_prefix_split_race_test PRIVATE artpool_olc)
        add_test(NAME artpool_olc_prefix_split_race_test
            COMMAND artpool_olc_prefix_split_race_test)
        set_tests_properties(artpool_olc_prefix_split_race_test PROPERTIES
            TIMEOUT 90 LABELS "key-path")

        add_executable(chat_wn_flush_test tests/wn_flush_test.cpp)
        target_include_directories(chat_wn_flush_test
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(chat_wn_flush_test PRIVATE chat_runtime artpool_olc)
        add_test(NAME chat_wn_flush_test COMMAND chat_wn_flush_test)
        set_tests_properties(chat_wn_flush_test PROPERTIES TIMEOUT 300
            LABELS "key-path;tsan-focused"
            ENVIRONMENT
                "TSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/tests/tsan_suppressions.txt:halt_on_error=1")

        add_executable(chat_direct_read_test tests/direct_read_test.cpp)
        target_include_directories(chat_direct_read_test
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(chat_direct_read_test PRIVATE chat_runtime artpool_olc)
        add_test(NAME chat_direct_read_test COMMAND chat_direct_read_test)
        set_tests_properties(chat_direct_read_test PROPERTIES TIMEOUT 300
            LABELS "key-path;tsan-focused"
            ENVIRONMENT
                "TSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/tests/tsan_suppressions.txt:halt_on_error=1")

        add_executable(chat_delegated_reader_test tests/delegated_reader_test.cpp)
        target_include_directories(chat_delegated_reader_test
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(chat_delegated_reader_test PRIVATE chat_runtime artpool_olc)
        add_test(NAME chat_delegated_reader_test COMMAND chat_delegated_reader_test)
        set_tests_properties(chat_delegated_reader_test PROPERTIES TIMEOUT 300
            LABELS "key-path;tsan-focused")
    endif()

    # YCSB adapter (migration Tasks 4/5). Its --pool-bytes lower bound
    # Task 8 (变更 3): the staged benchmark targets are only built under
    # CHAT_ENABLE_STAGED_BENCHMARKS and are excluded from the default ctest
    # surface; the paired workload driver (chat_paired_workload_driver) is the
    # production regression entry. Correctness tests stay in default ctest.
    if(CHAT_ENABLE_STAGED_BENCHMARKS)
    # assumes the balanced prebuild allocates 128 second-level N256 nodes
    # plus 128 * 256 third-level N256 nodes from the pool; the CLI enforces
    # the third-level bytes plus a 1 MiB headroom that covers the 128
    # second-level nodes.
    add_executable(artpool_olc_benchmark bench/artpool_olc_benchmark.cpp)
    target_include_directories(artpool_olc_benchmark PRIVATE ${NUMA_INCLUDE_DIR})
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        target_compile_options(artpool_olc_benchmark PRIVATE -msse2)
        if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS)
            target_compile_options(artpool_olc_benchmark PRIVATE
                $<$<CONFIG:Release>:-march=native>
                $<$<CONFIG:Release>:-ffast-math>
                $<$<CONFIG:Release>:-funroll-loops>
                $<$<CONFIG:Release>:-fcoroutines>
            )
        endif()
    endif()
    if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS AND CHAT_IPO_SUPPORTED)
        set_property(TARGET artpool_olc_benchmark
                     PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    endif()
    target_link_libraries(artpool_olc_benchmark PRIVATE artpool_olc chat_runtime)

    # Task 7B: WN CacheTable rotation benchmark (admission, freeze,
    # publication). Shares the rotation driver header with the two old-system
    # comparators so parser, dataset hash, timing and JSON schema match.
    add_executable(chat_working_node_benchmark bench/chat_working_node_benchmark.cpp)
    target_include_directories(chat_working_node_benchmark PRIVATE ${NUMA_INCLUDE_DIR})
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        target_compile_options(chat_working_node_benchmark PRIVATE -msse2)
        if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS)
            target_compile_options(chat_working_node_benchmark PRIVATE
                $<$<CONFIG:Release>:-march=native>
                $<$<CONFIG:Release>:-ffast-math>
                $<$<CONFIG:Release>:-funroll-loops>
                $<$<CONFIG:Release>:-fcoroutines>
            )
        endif()
    endif()
    if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS AND CHAT_IPO_SUPPORTED)
        set_property(TARGET chat_working_node_benchmark
                     PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    endif()
    target_link_libraries(chat_working_node_benchmark PRIVATE chat_runtime artpool_olc)

    # Task 7C-5: stable serialization format gate benchmark (A/B/C formats +
    # raw-two-pass control) with the isolated replay sink. Emits the
    # stable-serialization/1 JSON Lines schema; shares the workload parser,
    # dataset hash and timing helpers with the 7B rotation benchmarks.
    endif()  # CHAT_ENABLE_STAGED_BENCHMARKS

    # Task 8 (变更 2): current paired workload driver is a production
    # regression entry and must be available with staged benchmarks disabled.
    add_executable(chat_paired_workload_driver_current
        bench/chat_paired_workload_driver_current.cpp)
    target_include_directories(chat_paired_workload_driver_current PRIVATE
        ${NUMA_INCLUDE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/src)
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        target_compile_options(chat_paired_workload_driver_current PRIVATE -msse2)
        if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS)
            target_compile_options(chat_paired_workload_driver_current PRIVATE
                $<$<CONFIG:Release>:-march=native>
                $<$<CONFIG:Release>:-ffast-math>
                $<$<CONFIG:Release>:-funroll-loops>
                $<$<CONFIG:Release>:-fcoroutines>
            )
        endif()
    endif()
    if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS AND CHAT_IPO_SUPPORTED)
        set_property(TARGET chat_paired_workload_driver_current
                     PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    endif()
    target_link_libraries(chat_paired_workload_driver_current
        PRIVATE chat_runtime artpool_olc)

    # bench/unified Phase 1: typed-adapter unified benchmark harness.
    # Template phase engine (bench/unified/IndexAdapter.h contract, no
    # per-op virtuals), vendored ARTOLC baseline, self-describing
    # result.json with run evidence. Always built (production entry, same
    # status as chat_paired_workload_driver_current).
    find_package(TBB CONFIG QUIET)
    add_executable(unified_workload
        bench/unified/unified_workload.cpp
        bench/unified/Workload.cpp
        bench/unified/Driver.cpp
        bench/unified/adapters/ChatAdapter.cpp
        bench/unified/adapters/ArtOlcAdapter.cpp
        bench/unified/adapters/ChatSystemAdapter.cpp
        bench/unified/adapters/HydraListAdapter.cpp
        bench/unified/adapters/WormholeAdapter.cpp
        bench/unified/adapters/BTreeOlcAdapter.cpp
        bench/unified/adapters/MasstreeAdapter.cpp
        bench/unified/vendor/wormhole/wh.c
        bench/unified/vendor/wormhole/kv.c
        bench/unified/vendor/wormhole/lib.c
    )
    target_include_directories(unified_workload PRIVATE
        ${NUMA_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/bench/unified
        ${CMAKE_CURRENT_SOURCE_DIR}/bench/unified/vendor/artolc
        ${CMAKE_CURRENT_SOURCE_DIR}/bench/unified/vendor/wormhole
        ${CMAKE_CURRENT_SOURCE_DIR}/bench/unified/vendor/index-microbench
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    set_source_files_properties(
        bench/unified/vendor/wormhole/wh.c
        bench/unified/vendor/wormhole/kv.c
        bench/unified/vendor/wormhole/lib.c
        PROPERTIES COMPILE_DEFINITIONS _GNU_SOURCE)
    set_source_files_properties(
        bench/unified/adapters/MasstreeAdapter.cpp
        PROPERTIES COMPILE_OPTIONS
        "-std=gnu++17;-include;${CMAKE_CURRENT_SOURCE_DIR}/bench/unified/vendor/index-microbench/masstree/config.h")
    target_compile_definitions(unified_workload PRIVATE
        CHAT_UNIFIED_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        CHAT_UNIFIED_HAVE_TBB=$<BOOL:${TBB_FOUND}>
        CHAT_UNIFIED_HAVE_HYDRALIST=$<BOOL:${TBB_FOUND}>)
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        # The Wormhole vendor C sources use SSSE3 byte shuffles and SSE4.2
        # CRC32; keep those requirements explicit instead of relying on
        # -march=native.
        target_compile_options(unified_workload PRIVATE -msse2 -mssse3 -msse4.2)
        if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS)
            target_compile_options(unified_workload PRIVATE
                $<$<CONFIG:Release>:-march=native>
                $<$<CONFIG:Release>:-ffast-math>
                $<$<CONFIG:Release>:-funroll-loops>
                $<$<CONFIG:Release>:-fcoroutines>
            )
        endif()
    endif()
    if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS AND CHAT_IPO_SUPPORTED)
        set_property(TARGET unified_workload
                     PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    endif()
    target_link_libraries(unified_workload PRIVATE
        chat_runtime artpool_olc Threads::Threads ${NUMA_LIBRARY}
        dl m
        ${CMAKE_CURRENT_SOURCE_DIR}/bench/unified/vendor/index-microbench/masstree/mtIndexAPI.a)
    if(TBB_FOUND)
        target_sources(unified_workload PRIVATE
            bench/unified/vendor/artolc/Tree.cpp)
        target_link_libraries(unified_workload PRIVATE TBB::tbb)
    endif()

    # Vendored HydraList baseline (C++14, isolated into its own static
    # library so its standard level and flags never touch other targets;
    # ARTROWEX inside shares the TBB dependency with vendored ARTOLC).
    if(TBB_FOUND)
        add_library(unified_vendor_hydralist STATIC
            bench/unified/vendor/hydralist/src/HydraList.cpp
            bench/unified/vendor/hydralist/src/Oplog.cpp
            bench/unified/vendor/hydralist/src/WorkerThread.cpp
            bench/unified/vendor/hydralist/src/linkedList.cpp
            bench/unified/vendor/hydralist/src/listNode.cpp
            bench/unified/vendor/hydralist/lib/ARTROWEX/Tree.cpp
        )
        set_target_properties(unified_vendor_hydralist PROPERTIES
            CXX_STANDARD 14 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
        target_include_directories(unified_vendor_hydralist PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/bench/unified/vendor/hydralist/include
            ${CMAKE_CURRENT_SOURCE_DIR}/bench/unified/vendor/hydralist/src
            ${CMAKE_CURRENT_SOURCE_DIR}/bench/unified/vendor/hydralist/lib/ARTROWEX
        )
        if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
            target_compile_options(unified_vendor_hydralist PRIVATE -msse2)
            # HydraList's fingerprint lookup uses AVX-512 byte operations.
            # Keep the requirement local to this optional vendor target so
            # the core CHAT libraries remain portable x86-64 code.
            target_compile_options(unified_vendor_hydralist PRIVATE
                -mavx512f -mavx512bw)
            if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS)
                target_compile_options(unified_vendor_hydralist PRIVATE
                    $<$<CONFIG:Release>:-march=native>)
            endif()
        endif()
        target_link_libraries(unified_vendor_hydralist PUBLIC
            TBB::tbb Threads::Threads ${NUMA_LIBRARY})
        target_link_libraries(unified_workload PRIVATE unified_vendor_hydralist)
    endif()

    if(CHAT_BUILD_OLD_ARTPOOL_COMPARATOR)
        find_package(TBB CONFIG REQUIRED)
        if(NOT EXISTS "${CHAT_OLD_ROOT}/rtree/lib/ARTOLC/Tree.cpp")
            message(SEND_ERROR
                "CHAT_OLD_ROOT must contain rtree/lib/ARTOLC/Tree.cpp: ${CHAT_OLD_ROOT}")
        endif()
        if(CHAT_ENABLE_STAGED_BENCHMARKS)
        endif()  # CHAT_ENABLE_STAGED_BENCHMARKS: staged old benchmarks above

        # Task 8 (变更 2): old side of the strictly paired workload driver
        # (paired-workload/1, comparator_identity rtree-inline-flush /
        # rtree-sync-lookup). Replicates workload.cpp's full rtree pipeline
        # (func0_rtree warm_insert + func rtree::insert inline flush + 288
        # cooperation_loop CN merges) so the LOAD / sync READ compare against
        # the REAL old flow. Same separate-executable rationale as the other
        # comparators: old/new ART symbols and globals never collide; links
        # CHAT_OLD interfaces only, never chat_runtime. Needs Boost
        # coroutine/context (coroutine.h) + jemalloc, exactly like
        # chat_old_rtree_rotation_benchmark.
        find_package(Boost REQUIRED COMPONENTS coroutine context)
        find_library(JEMALLOC_LIBRARY jemalloc REQUIRED)
        add_executable(chat_paired_workload_driver_old
            bench/chat_paired_workload_driver_old.cpp
            ${CHAT_OLD_ROOT}/rtree/lib/ARTOLC/Tree.cpp
        )
        target_include_directories(chat_paired_workload_driver_old PRIVATE
            ${CHAT_OLD_ROOT}
            ${CHAT_OLD_ROOT}/include
            ${CHAT_OLD_ROOT}/rtree/include
            ${CHAT_OLD_ROOT}/rtree/lib/ARTOLC
            ${NUMA_INCLUDE_DIR}
        )
        if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
            target_compile_options(chat_paired_workload_driver_old PRIVATE -msse2)
            if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS)
                target_compile_options(chat_paired_workload_driver_old PRIVATE
                    $<$<CONFIG:Release>:-march=native>
                    $<$<CONFIG:Release>:-ffast-math>
                    $<$<CONFIG:Release>:-funroll-loops>
                    $<$<CONFIG:Release>:-fcoroutines>
                )
            endif()
        endif()
        if(CHAT_ENABLE_NATIVE_OPTIMIZATIONS AND CHAT_IPO_SUPPORTED)
            set_property(TARGET chat_paired_workload_driver_old
                         PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
        endif()
        target_link_libraries(chat_paired_workload_driver_old PRIVATE
            TBB::tbb Boost::coroutine Boost::context ${JEMALLOC_LIBRARY}
            Threads::Threads ${NUMA_LIBRARY})

        if(CHAT_ENABLE_STAGED_BENCHMARKS)
        if(CHAT_BUILD_TESTS)
            if(CHAT_ENABLE_STAGED_BENCHMARKS)
            endif()
        endif()
        endif()  # CHAT_ENABLE_STAGED_BENCHMARKS: old direct-read CLI
    endif()
endif()
