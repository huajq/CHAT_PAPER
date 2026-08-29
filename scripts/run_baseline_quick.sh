#!/bin/bash
# CHAT Raw ART 性能瓶颈验证 - 快速启动脚本
# 用途：建立性能基线，为后续 novelty 优化提供数据支撑
# 执行时间：预计 2-3 小时

set -e  # 遇到错误立即退出

# ============================================================================
# 配置区
# ============================================================================

# 输出目录
TIMESTAMP=$(date +%Y%m%d-%H%M%S)
OUTPUT_DIR=~/chat-perf-results/baseline-${TIMESTAMP}
mkdir -p ${OUTPUT_DIR}

# 二进制路径（优先使用 release 构建）
if [ -f ~/CHAT/build-tc-orfi-release/artpool_olc_benchmark ]; then
    BENCHMARK_BIN=~/CHAT/build-tc-orfi-release/artpool_olc_benchmark
    echo "Using release build: ${BENCHMARK_BIN}"
elif [ -f ~/CHAT/build-tc-orfi/artpool_olc_benchmark ]; then
    BENCHMARK_BIN=~/CHAT/build-tc-orfi/artpool_olc_benchmark
    echo "Using default build: ${BENCHMARK_BIN}"
else
    echo "Error: Cannot find artpool_olc_benchmark binary"
    echo "Please build first with:"
    echo "  cd ~/CHAT && mkdir -p build-perf && cd build-perf"
    echo "  cmake .. -DCHAT_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release"
    echo "  make -j\$(nproc) artpool_olc_benchmark"
    exit 1
fi

# 工作负载路径
WORKLOAD_ZIPF=~/ycsb-data/workloads/loadc_zipf_int_100M.dat
if [ ! -f "${WORKLOAD_ZIPF}" ]; then
    echo "Error: Workload file not found: ${WORKLOAD_ZIPF}"
    echo "Please check your ycsb-data directory"
    exit 1
fi

# NUMA 配置
NUMA_NODE=0
POOL_SIZE=$((10 * 1024 * 1024 * 1024))  # 10 GB

# 测试配置
WARMUP_RECORDS=500000      # 50万 keys 预热
MEASURE_RECORDS=5000000    # 500万 keys 测量

# ============================================================================
# 辅助函数
# ============================================================================

log() {
    echo "[$(date +%H:%M:%S)] $*" | tee -a ${OUTPUT_DIR}/experiment.log
}

run_benchmark() {
    local threads=$1
    local output_file=$2

    log "Running benchmark with ${threads} threads..."

    numactl --cpunodebind=${NUMA_NODE} --membind=${NUMA_NODE} \
        ${BENCHMARK_BIN} \
        --mode load \
        --threads ${threads} \
        --input ${WORKLOAD_ZIPF} \
        --numa ${NUMA_NODE} \
        --pool-bytes ${POOL_SIZE} \
        --warmup-records ${WARMUP_RECORDS} \
        --measure-records ${MEASURE_RECORDS} \
        --output ${output_file} \
        2>&1 | tee ${output_file}.log

    if [ $? -eq 0 ]; then
        log "  SUCCESS: ${threads} threads completed"
    else
        log "  FAILED: ${threads} threads failed"
        return 1
    fi

    # 让系统冷却 5 秒
    sleep 5
}

# ============================================================================
# 主实验流程
# ============================================================================

log "=========================================="
log "CHAT Raw ART Performance Baseline"
log "=========================================="
log "Output directory: ${OUTPUT_DIR}"
log "Benchmark binary: ${BENCHMARK_BIN}"
log "Workload: ${WORKLOAD_ZIPF}"
log "NUMA node: ${NUMA_NODE}"
log "Pool size: $((POOL_SIZE / 1024 / 1024 / 1024)) GB"
log "Warmup: ${WARMUP_RECORDS} keys"
log "Measure: ${MEASURE_RECORDS} keys"
log ""

# 记录系统信息
log "Recording system information..."
{
    echo "=== System Info ==="
    uname -a
    echo ""
    echo "=== CPU Info ==="
    lscpu | grep -E "Model name|Socket|Core|Thread|NUMA"
    echo ""
    echo "=== Memory Info ==="
    numactl -H
    echo ""
    echo "=== Huge Pages ==="
    cat /sys/kernel/mm/transparent_hugepage/enabled
    grep Huge /proc/meminfo
} > ${OUTPUT_DIR}/system_info.txt

log "System info saved to ${OUTPUT_DIR}/system_info.txt"
log ""

# ============================================================================
# 实验 1：线程数扩展性测试
# ============================================================================

log "=========================================="
log "Experiment 1: Thread Scalability"
log "=========================================="
log "Testing thread counts: 1, 4, 8, 16, 24, 32, 48"
log ""

THREAD_COUNTS=(1 4 8 16 24 32 48)

# 如果机器有 64+ 核，测试更多线程数
if [ $(nproc) -ge 64 ]; then
    THREAD_COUNTS+=(64 96)
    log "Detected 64+ cores, will also test 64 and 96 threads"
fi

for threads in "${THREAD_COUNTS[@]}"; do
    output_file="${OUTPUT_DIR}/threads_${threads}.json"
    run_benchmark ${threads} ${output_file} || log "  (continuing despite failure)"
done

log ""
log "Experiment 1 completed"
log ""

# ============================================================================
# 实验 2：快速性能分析
# ============================================================================

log "=========================================="
log "Experiment 2: Quick Analysis"
log "=========================================="

# 提取关键指标
log "Extracting key metrics..."

{
    echo "Threads,Throughput(MOPS),LoadTime(s),P99Latency(us)"
    for threads in "${THREAD_COUNTS[@]}"; do
        json_file="${OUTPUT_DIR}/threads_${threads}.json"
        if [ -f "${json_file}" ]; then
            # 使用 jq 或 python 解析 JSON（这里假设有 python3）
            python3 -c "
import json
import sys
try:
    with open('${json_file}') as f:
        data = json.load(f)
    tput = data.get('throughput_mops', 0)
    load_time = data.get('load_time_sec', 0)
    p99 = data.get('p99_latency_us', 0)
    print(f'${threads},{tput:.2f},{load_time:.2f},{p99:.0f}')
except Exception as e:
    print(f'${threads},ERROR,ERROR,ERROR', file=sys.stderr)
    sys.exit(1)
" 2>/dev/null || echo "${threads},ERROR,ERROR,ERROR"
        else
            echo "${threads},MISSING,MISSING,MISSING"
        fi
    done
} > ${OUTPUT_DIR}/summary.csv

log "Summary saved to ${OUTPUT_DIR}/summary.csv"
log ""
cat ${OUTPUT_DIR}/summary.csv | column -t -s,
log ""

# ============================================================================
# 实验 3：生成初步分析报告
# ============================================================================

log "=========================================="
log "Experiment 3: Preliminary Analysis"
log "=========================================="

# 创建初步分析脚本
cat > ${OUTPUT_DIR}/analyze.py <<'PYTHON_SCRIPT'
#!/usr/bin/env python3
import json
import sys
import os

def load_results(output_dir):
    results = []
    thread_counts = [1, 4, 8, 16, 24, 32, 48, 64, 96]

    for threads in thread_counts:
        json_path = os.path.join(output_dir, f"threads_{threads}.json")
        if not os.path.exists(json_path):
            continue

        try:
            with open(json_path) as f:
                data = json.load(f)

            results.append({
                'threads': threads,
                'throughput': data.get('throughput_mops', 0),
                'load_time': data.get('load_time_sec', 0),
                'p99_latency': data.get('p99_latency_us', 0),
                'p50_latency': data.get('p50_latency_us', 0),
            })
        except Exception as e:
            print(f"Warning: Failed to load {json_path}: {e}", file=sys.stderr)

    return results

def analyze_scaling(results):
    if len(results) < 2:
        return None

    # 计算扩展性
    baseline = results[0]  # 单线程
    peak = max(results, key=lambda x: x['throughput'])

    ideal_speedup = peak['threads'] / baseline['threads']
    actual_speedup = peak['throughput'] / baseline['throughput']
    scaling_efficiency = actual_speedup / ideal_speedup

    return {
        'baseline_threads': baseline['threads'],
        'baseline_throughput': baseline['throughput'],
        'peak_threads': peak['threads'],
        'peak_throughput': peak['throughput'],
        'ideal_speedup': ideal_speedup,
        'actual_speedup': actual_speedup,
        'scaling_efficiency': scaling_efficiency * 100,
    }

def identify_bottlenecks(results):
    bottlenecks = []

    # 检查是否在高线程数时吞吐量饱和或下降
    if len(results) >= 3:
        last_three = results[-3:]
        throughputs = [r['throughput'] for r in last_three]

        if throughputs[-1] < throughputs[-2] * 0.95:
            bottlenecks.append("SEVERE: Throughput DECREASES at high thread count (likely severe contention)")
        elif throughputs[-1] < throughputs[-2] * 1.05:
            bottlenecks.append("WARNING: Throughput saturates at high thread count (contention bottleneck)")

    # 检查延迟增长
    if len(results) >= 2:
        low_thread = results[0]
        high_thread = results[-1]

        latency_ratio = high_thread['p99_latency'] / low_thread['p99_latency']
        thread_ratio = high_thread['threads'] / low_thread['threads']

        if latency_ratio > thread_ratio * 2:
            bottlenecks.append(f"WARNING: P99 latency grows super-linearly ({latency_ratio:.1f}x vs {thread_ratio:.0f}x threads)")

    return bottlenecks

def main():
    if len(sys.argv) < 2:
        print("Usage: analyze.py <output_dir>")
        sys.exit(1)

    output_dir = sys.argv[1]
    results = load_results(output_dir)

    if not results:
        print("Error: No valid results found")
        sys.exit(1)

    print("=" * 70)
    print("CHAT Raw ART Performance Analysis")
    print("=" * 70)
    print()

    # 打印原始结果
    print("Raw Results:")
    print(f"{'Threads':>8} {'Throughput':>12} {'LoadTime':>10} {'P50':>10} {'P99':>10}")
    print(f"{'':>8} {'(MOPS)':>12} {'(sec)':>10} {'(μs)':>10} {'(μs)':>10}")
    print("-" * 70)
    for r in results:
        print(f"{r['threads']:8d} {r['throughput']:12.2f} {r['load_time']:10.2f} "
              f"{r['p50_latency']:10.0f} {r['p99_latency']:10.0f}")
    print()

    # 扩展性分析
    scaling = analyze_scaling(results)
    if scaling:
        print("Scaling Analysis:")
        print(f"  Baseline: {scaling['baseline_threads']} thread(s), {scaling['baseline_throughput']:.2f} MOPS")
        print(f"  Peak:     {scaling['peak_threads']} threads, {scaling['peak_throughput']:.2f} MOPS")
        print(f"  Ideal speedup:    {scaling['ideal_speedup']:.2f}x")
        print(f"  Actual speedup:   {scaling['actual_speedup']:.2f}x")
        print(f"  Scaling efficiency: {scaling['scaling_efficiency']:.1f}%")
        print()

        if scaling['scaling_efficiency'] < 30:
            print("  ❌ POOR SCALING: Severe contention bottleneck detected!")
        elif scaling['scaling_efficiency'] < 50:
            print("  ⚠️  MODERATE SCALING: Contention limits scalability")
        else:
            print("  ✅ GOOD SCALING: Reasonable parallel efficiency")
        print()

    # 瓶颈识别
    bottlenecks = identify_bottlenecks(results)
    if bottlenecks:
        print("Detected Bottlenecks:")
        for i, b in enumerate(bottlenecks, 1):
            print(f"  {i}. {b}")
        print()

    # 推荐
    print("Recommendations:")
    if scaling and scaling['scaling_efficiency'] < 40:
        print("  1. Implement Adaptive Lazy Skeleton to reduce root contention")
        print("  2. Add performance counters to identify hot locks")
        print("  3. Consider Lock-Free Fast Path for single-child nodes")
    elif bottlenecks:
        print("  1. Profile with perf to identify specific hotspots")
        print("  2. Measure restart rate and lock contention")
    else:
        print("  1. Current performance looks reasonable")
        print("  2. Compare with paper's claimed 1200 MOPS (single socket, 2M keys)")
        print("  3. Investigate why performance differs from baseline")
    print()

    print("=" * 70)
    print(f"Full results saved in: {output_dir}")
    print("=" * 70)

if __name__ == '__main__':
    main()
PYTHON_SCRIPT

chmod +x ${OUTPUT_DIR}/analyze.py

log "Running preliminary analysis..."
python3 ${OUTPUT_DIR}/analyze.py ${OUTPUT_DIR} | tee ${OUTPUT_DIR}/analysis_report.txt

log ""
log "Analysis report saved to ${OUTPUT_DIR}/analysis_report.txt"
log ""

# ============================================================================
# 完成
# ============================================================================

log "=========================================="
log "Baseline Experiments Completed!"
log "=========================================="
log ""
log "Results location: ${OUTPUT_DIR}"
log ""
log "Next steps:"
log "  1. Review analysis report: cat ${OUTPUT_DIR}/analysis_report.txt"
log "  2. Examine individual results: ls ${OUTPUT_DIR}/*.json"
log "  3. If bottleneck detected, proceed with instrumented build"
log ""
log "To instrument the code for detailed profiling:"
log "  cd ~/CHAT"
log "  mkdir -p build-perf-instrumented"
log "  cd build-perf-instrumented"
log "  cmake .. -DCHAT_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release \\"
log "    -DCMAKE_CXX_FLAGS=\"-march=native -DCHAT_ENABLE_PERF_COUNTERS\""
log "  make -j\$(nproc) artpool_olc_benchmark"
log ""
log "For questions or issues, see:"
log "  ~/CHAT_PAPER/CHAT_REASEARCH/experimental-validation-plan.md"
log ""

# 生成一个简单的 README
cat > ${OUTPUT_DIR}/README.md <<'README'
# CHAT Raw ART Baseline Performance Results

This directory contains baseline performance measurements for raw ART in CHAT's CacheTable scenario.

## Files

- `threads_*.json` - Raw benchmark results for each thread count
- `threads_*.json.log` - Console output from each benchmark run
- `summary.csv` - Quick summary of all results
- `analysis_report.txt` - Preliminary bottleneck analysis
- `system_info.txt` - System configuration
- `experiment.log` - Full experiment log
- `analyze.py` - Analysis script (rerunnable)

## Quick View

```bash
# View summary
cat summary.csv | column -t -s,

# View analysis
cat analysis_report.txt

# Re-run analysis
python3 analyze.py .
```

## Next Steps

Based on the analysis report:

1. **If severe contention detected** → Implement Adaptive Lazy Skeleton
2. **If moderate scaling** → Add performance counters and profile
3. **If good scaling** → Compare with paper baseline and investigate differences

See `~/CHAT_PAPER/CHAT_REASEARCH/` for detailed optimization directions.
README

log "README created at ${OUTPUT_DIR}/README.md"
log ""
log "All done! Happy optimizing! 🚀"
