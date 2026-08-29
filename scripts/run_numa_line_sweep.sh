#!/bin/bash
# NUMA scale-up sweep: 5 systems x 4 workloads x dom{1,2,4} x 4 reps,
# chained follow-ups: sweep2 (masstree/hot), sweep3 (chat_d1 24+24 with
# CHAT_SYS_BASE_ARENA_MB=512), sweep4 (artolc d4 extra reps), sweep5 (d8).
# Mean over reps; d8 constants merged from eval-q1 Matrix A + sweep5.
#!/bin/bash
UW=/home/huajq/CHAT/build-prod/unified_workload
OUT=/home/huajq/CHAT/bench/unified/results/numa-line
mkdir -p "$OUT"
DATD=/home/huajq/ycsb-data/workloads
export CHAT_SYS_TOPO=socket44
wait_quiet() {
  local n=0
  while true; do
    local l=$(awk "{print \$1}" /proc/loadavg)
    local ok=$(awk -v l="$l" "BEGIN{print (l<60)?1:0}")
    [ "$ok" = 1 ] && return
    n=$((n+1)); [ $n -gt 15 ] && return
    sleep 60
  done
}
envtag() {  # file
  { date -u +%FT%TZ; uptime; grep MHz /proc/cpuinfo | sort | uniq -c; } > "$1"
}
run_chat() {  # dom wl rep
  local dom=$1 wl=$2 rep=$3
  local name="chat_d${dom}_${wl}_r${rep}"
  [ -f "$OUT/${name}.json" ] && return
  wait_quiet; envtag "$OUT/${name}.loadavg"
  local wnn cnn thr wn cn
  case $dom in
    1) wnn="0";   cnn="0";   thr=24; wn=1; cn=1;;
    2) wnn="0";   cnn="1";   thr=48; wn=1; cn=1;;
    4) wnn="0,1"; cnn="2,3"; thr=96; wn=2; cn=2;;
  esac
  CHAT_SYS_WN_NODES="$wnn" CHAT_SYS_CN_NODES="$cnn" timeout 900 "$UW" chat-sys-deleg \
    "$DATD/${wl}_zipf_int_100M.dat" $thr 80 20 50 \
    --variant cspl-shadow-deleg --read-coroutines 4 --read-batch 32 \
    --wn-nodes $wn --cn-nodes $cn --cn-threads $((24*dom)) \
    --output "$OUT/${name}.json" > "$OUT/${name}.log" 2>&1
  echo "$name exit=$? :: $(grep -a Mops "$OUT/${name}.log" | tail -1)"
  sleep 1
}
run_base() {  # idx dom wl rep
  local idx=$1 dom=$2 wl=$3 rep=$4
  local name="${idx}_d${dom}_${wl}_r${rep}"
  [ -f "$OUT/${name}.json" ] && return
  wait_quiet; envtag "$OUT/${name}.loadavg"
  timeout 600 "$UW" "$idx" "$DATD/${wl}_zipf_int_100M.dat" $((48*dom)) 80 20 50 \
    --output "$OUT/${name}.json" > "$OUT/${name}.log" 2>&1
  echo "$name exit=$? :: $(grep -a Mops "$OUT/${name}.log" | tail -1)"
  sleep 1
}
for rep in 1 2 3 4; do
  for wl in loadc loada loadb loadd; do
    for dom in 1 2 4; do
      run_chat $dom $wl $rep
      for idx in artolc hydralist wormhole btreeolc; do
        run_base $idx $dom $wl $rep
      done
    done
  done
done
echo NUMA-LINE-DONE
