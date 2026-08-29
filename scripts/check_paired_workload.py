#!/usr/bin/env python3
"""Fail-closed paired workload (LOAD + sync READ) gate checker.

Ingests a paired-workload-campaign/1 campaign: five CLEAR rounds, each
carrying a candidate (current) and reference (old) row for the LOAD cell and
the sync-READ cell, both emitted by the strictly paired drivers
(chat_paired_workload_driver_current / _old). The paired drivers are the
Task 8 变更 2 control: both sides run the identical 100 M-corpus LOAD
(80 M warm + 20 M timed insert through the real write path) and the identical
50 M historical-headline sync-READ stream, and only hit/miss + throughput are
compared (old TID pointers vs new logicalValue are not byte-comparable).

Acceptance gate (plan 变更 2):
  - LOAD paired-ratio median >= 1.00 AND sync-READ paired-ratio median >= 1.00
    (ratio = candidate_mops / reference_mops, median across the 5 CLEAR
    rounds — NOT ratio-of-medians);
  - both sides' CV across the 5 CLEAR rounds <= 5% for BOTH cells.

Hold reasons carry the plan's defined next step:
  - LOAD < 1.00  -> optimize the new WN flush serialize/enqueue/drain;
  - sync READ < 1.00 -> implement the coroutine read (Task 1.8) and re-pair;
  neither path shrinks the workload (resource shortfall is recorded as
  blocked/failed, never a smaller dataset).

The paired drivers and their rows are per-side binaries with process-global
old-side state, so a single run produces a campaign of five interleaved
LOAD/READ round pairs, exactly like the Task 7E direct-read campaign.
"""
import argparse
import json
import math
import pathlib
import statistics
import sys

OLD_RTREE_SHA256 = "ea8d98327640a59307e1335148803f0dd37409edef315b7dc1d15f01962fedfb"

PAIRED_SCHEMA = "paired-workload/1"
SCHEMA_VERSION = 4
MODE = "throughput"
SCENARIO = "historical-headline"
WN_NUMA = (0, 4)
CN_NUMA = (1, 2, 3, 5, 6, 7)
RANGE_NAME = "paired-workload/1"

# Formal cells: identity + the workload dimensions that pin the cell. Both
# sides must emit identical values for the checker to pair them.
READ_CELL = {
    "threads": 16,
    "operations": 50_000_000,
}
LOAD_CELL = {
    "threads": 96,
    "warmup_records": 80_000_000,
    "measure_records": 20_000_000,
    "total_records": 100_000_000,
}

THIN_LOAD_FIELDS = (
    "foreground_wall_ns",
    "foreground_mops",
    "rotation_total_ns",
    "replacement_build_ns",
    "state_close_ns",
    "active_publish_ns",
    "quiescence_ns",
    "quiescence_spin_rounds",
    "serialize_ns",
    "serialize_start_delay_ns",
    "enqueue_ns",
    "put_avg_us",
    "raw_art_avg_us",
    "protocol_avg_us",
    "protocol_retries",
    "wrong_generation_writes",
)

# Fields that must be byte-identical between the candidate and the reference
# for a pair to be eligible (the "same cell" contract).
PAIR_EQUAL = {
    "schema", "schema_version", "mode", "scenario", "round", "threads",
    "wn_nodes", "cn_nodes", "wn_numa", "cn_numa", "phys_cpus",
    "wn_requested_cpus", "cn_requested_cpus", "configured_transport_lanes",
    "base_shard_bands", "cpu_role_overlap", "corpus_sha256", "operations",
    "warmup_records", "measure_records", "total_records", "read_sha256",
    "expected_hits", "expected_misses", "active_hits", "frozen_hits",
    "base_hits", "interference_state", "retry_index",
}

# Side identities (unique per side).
CURRENT_READ = ("current", "chat_paired_workload", "production-direct-read")
OLD_READ = ("old", "chat_paired_workload", "rtree-sync-lookup")
CURRENT_LOAD = ("current", "chat_paired_workload", "production-write-path")
OLD_LOAD = ("old", "chat_paired_workload", "rtree-inline-flush")

# Formal WN / CN CPU sets (paper topology). Both sides must pin the same
# roles: 96 WN writers (cpus 0-47,192-239) and 288 CN consumers.
FORMAL_WN_CPUS = tuple(range(48)) + tuple(range(192, 240))
PAPER_CN_CPUS = tuple(range(48, 192)) + tuple(range(240, 384))


class GateError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise GateError(message)


def cpu_tuple(value):
    if isinstance(value, list):
        return tuple(value)
    result = []
    for item in str(value).split(","):
        if "-" in item:
            begin, end = (int(v) for v in item.split("-", 1))
            result.extend(range(begin, end + 1))
        else:
            result.append(int(item))
    return tuple(result)


def sample_cv(values):
    if len(values) != 5 or any(not isinstance(v, (int, float)) or
                               isinstance(v, bool) or not math.isfinite(v) or v <= 0
                               for v in values):
        raise GateError("formal CV requires exactly five positive CLEAR samples")
    return statistics.stdev(values) / statistics.mean(values) * 100.0


def paired_ratio_median(pairs):
    if len(pairs) != 5:
        raise GateError("formal cell requires exactly five CLEAR pairs")
    ratios = [p["candidate_mops"] / p["reference_mops"] for p in pairs]
    if any(not math.isfinite(r) or r <= 0 for r in ratios):
        raise GateError("formal ratios must be positive")
    return statistics.median(ratios), ratios


def cell_identity(row, kind):
    base = (row.get("schema"), row.get("schema_version"), row.get("mode"),
            row.get("scenario"), row.get("phase"), row.get("threads"),
            tuple(row.get("wn_numa", [])), tuple(row.get("cn_numa", [])))
    if kind == "read":
        return base + (row.get("operations"),)
    return base + (row.get("warmup_records"), row.get("measure_records"))


def is_formal_cell(row, kind):
    if cell_identity(row, kind) != (READ_CELL_IDENTITY if kind == "read"
                                    else LOAD_CELL_IDENTITY):
        return False
    for field, value in (READ_CELL if kind == "read" else LOAD_CELL).items():
        if row.get(field) != value:
            return False
    return True


READ_CELL_IDENTITY = (
    PAIRED_SCHEMA, SCHEMA_VERSION, MODE, SCENARIO, "read", 16, WN_NUMA, CN_NUMA,
    50_000_000,
)
LOAD_CELL_IDENTITY = (
    PAIRED_SCHEMA, SCHEMA_VERSION, MODE, SCENARIO, "load", 96, WN_NUMA, CN_NUMA,
    80_000_000, 20_000_000,
)


def validate_common(row, side, kind, round_index):
    require(isinstance(row, dict), f"{kind} {side} round {round_index}: not an object")
    require(row.get("target") == "chat_paired_workload",
            f"{kind} {side} round {round_index}: target")
    require(row.get("schema_version") == SCHEMA_VERSION,
            f"{kind} {side} round {round_index}: schema_version")
    require(tuple(row.get("wn_requested_cpus", [])) == FORMAL_WN_CPUS and
            tuple(row.get("cn_requested_cpus", [])) == PAPER_CN_CPUS and
            row.get("configured_transport_lanes") == 288 and
            row.get("base_shard_bands") ==
                [[0, 22], [22, 43], [43, 64], [64, 86], [86, 107], [107, 128]] and
            row.get("cpu_role_overlap") is False,
            f"{kind} {side} round {round_index}: configured role topology")
    for field in ("source_snapshot_id", "source_manifest_sha256", "binary_sha256"):
        require(isinstance(row.get(field), str) and row[field],
                f"{kind} {side} round {round_index}: {field}")


def validate_read_row(row, side, round_index):
    require(is_formal_cell(row, "read"),
            f"read {side} round {round_index}: formal cell identity")
    expected_identity = CURRENT_READ if side == "current" else OLD_READ
    require((row.get("side"), row.get("target"),
             row.get("comparator_identity")) == expected_identity,
            f"read {side} round {round_index}: identity")
    validate_common(row, side, "read", round_index)
    require(isinstance(row.get("throughput_mops"), (int, float)) and
            not isinstance(row.get("throughput_mops"), bool) and
            math.isfinite(row["throughput_mops"]) and
            row["throughput_mops"] > 0, f"read {side} round {round_index}: throughput")
    require(row.get("observed_hits") == row.get("expected_hits") and
            row.get("observed_misses") == row.get("expected_misses") and
            row.get("observed_hits") + row.get("observed_misses") ==
                row.get("operations"),
            f"read {side} round {round_index}: hit/miss contract")
    for field in ("active_hits", "frozen_hits", "base_hits"):
        require(isinstance(row.get(field), int) and row.get(field, -1) >= 0,
                f"read {side} round {round_index}: {field}")


def validate_load_row(row, side, round_index):
    require(is_formal_cell(row, "load"),
            f"load {side} round {round_index}: formal cell identity")
    expected_identity = CURRENT_LOAD if side == "current" else OLD_LOAD
    require((row.get("side"), row.get("target"),
             row.get("comparator_identity")) == expected_identity,
            f"load {side} round {round_index}: identity")
    validate_common(row, side, "load", round_index)
    require(isinstance(row.get("ops_per_sec"), (int, float)) and
            not isinstance(row.get("ops_per_sec"), bool) and
            math.isfinite(row["ops_per_sec"]) and
            row["ops_per_sec"] > 0, f"load {side} round {round_index}: throughput")
    require(row.get("flush_lanes_used") == 288,
            f"load {side} round {round_index}: flush lane utilization")
    require(row.get("writes_completed") == LOAD_CELL["measure_records"],
            f"load {side} round {round_index}: completed insert count")
    if side == "current":
        for field in THIN_LOAD_FIELDS:
            value = row.get(field)
            require(isinstance(value, (int, float)) and
                    not isinstance(value, bool) and math.isfinite(value) and value >= 0,
                    f"load {side} round {round_index}: thin field {field}")
        require(row.get("correctness_failure") is False,
                f"load {side} round {round_index}: correctness failure")
        require(row.get("wrong_generation_writes") == 0,
                f"load {side} round {round_index}: wrong-generation write")


def validate_pair(candidate, reference, kind, round_index):
    for field in PAIR_EQUAL:
        require(candidate.get(field) == reference.get(field),
                f"{kind} round {round_index}: pair field {field}")
    validate_read_row(candidate, "current", round_index) if kind == "read" \
        else validate_load_row(candidate, "current", round_index)
    validate_read_row(reference, "old", round_index) if kind == "read" \
        else validate_load_row(reference, "old", round_index)
    require(candidate["binary_sha256"] != reference["binary_sha256"],
            f"{kind} round {round_index}: binaries must be distinct")
    require(candidate.get("round") == round_index and
            reference.get("round") == round_index,
            f"{kind} round {round_index}: round label")


def select_pairs(campaign, kind):
    attempts = campaign.get("attempts")
    require(isinstance(attempts, list), "campaign attempts missing")
    formal = []
    for attempt in attempts:
        if not isinstance(attempt, dict) or attempt.get("kind") != kind:
            continue
        candidate, reference = attempt.get("candidate", {}), attempt.get("reference", {})
        if (is_formal_cell(candidate, kind) and
                is_formal_cell(reference, kind)):
            formal.append(attempt)
    by_round = {i: [] for i in range(5)}
    for attempt in formal:
        round_index = attempt.get("round")
        require(round_index in by_round, f"{kind}: invalid formal round")
        retry = attempt.get("attempt")
        require(isinstance(retry, int) and retry >= 0,
                f"{kind} round {round_index}: invalid retry index")
        require(retry <= 3, f"{kind} round {round_index}: retry budget exceeded")
        by_round[round_index].append(attempt)
    selected = []
    insufficient = []
    for round_index in range(5):
        attempts_for_round = sorted(by_round[round_index], key=lambda a: a["attempt"])
        require(len({a["attempt"] for a in attempts_for_round}) ==
                len(attempts_for_round),
                f"{kind} round {round_index}: duplicate attempt index")
        clear = [a for a in attempts_for_round
                 if a.get("interference_state") == "clear"]
        require(len(clear) <= 1, f"{kind} round {round_index}: multiple CLEAR attempts")
        if not clear:
            insufficient.append(round_index)
            continue
        selected.append(clear[0])
    return selected, insufficient


def _check(campaign):
    require(isinstance(campaign, dict), "campaign must be an object")
    require(campaign.get("schema") == "paired-workload-campaign/1", "campaign schema")
    require(campaign.get("paired_rounds") == 5,
            "formal paired campaign requires five rounds")
    gates = campaign.get("gates")
    require(isinstance(gates, dict) and gates, "gate evidence missing")
    failed_gates = [name for name, passed in gates.items() if passed is not True]
    require(not failed_gates, "failed gates: " + ", ".join(failed_gates))
    provenance = campaign.get("provenance")
    require(isinstance(provenance, dict) and provenance and
            all(value is True for value in provenance.values()),
            "provenance seal failed")
    details = campaign.get("provenance_details")
    require(isinstance(details, dict) and
            details.get("old_rtree_sha256") == OLD_RTREE_SHA256,
            "old CHAT_OLD rtree sha256 mismatch")
    require(campaign.get("execution_failures") == [],
            "benchmark execution failure")

    read_attempts, read_missing = select_pairs(campaign, "read")
    load_attempts, load_missing = select_pairs(campaign, "load")
    if read_missing or load_missing:
        return {"decision": "PAIRED_HOLD", "reason": "insufficient CLEAR pairs",
                "read_missing_rounds": read_missing,
                "load_missing_rounds": load_missing,
                "attempts": campaign["attempts"]}

    read_pairs, load_pairs = [], []
    current_read, old_read, current_load, old_load = [], [], [], []
    read_sources = {"current": set(), "old": set()}
    load_sources = {"current": set(), "old": set()}
    for attempt in read_attempts:
        round_index = attempt["round"]
        candidate, reference = attempt["candidate"], attempt["reference"]
        validate_pair(candidate, reference, "read", round_index)
        current_read.append(candidate["throughput_mops"])
        old_read.append(reference["throughput_mops"])
        read_pairs.append({"round": round_index,
                           "candidate_mops": candidate["throughput_mops"],
                           "reference_mops": reference["throughput_mops"]})
        read_sources["current"].add((candidate["source_snapshot_id"],
                                     candidate["binary_sha256"]))
        read_sources["old"].add((reference["source_snapshot_id"],
                                 reference["binary_sha256"]))
    for side, identities in read_sources.items():
        require(len(identities) == 1, f"read {side} source/binary changed across rounds")

    for attempt in load_attempts:
        round_index = attempt["round"]
        candidate, reference = attempt["candidate"], attempt["reference"]
        validate_pair(candidate, reference, "load", round_index)
        candidate_mops = candidate["ops_per_sec"] / 1_000_000.0
        reference_mops = reference["ops_per_sec"] / 1_000_000.0
        current_load.append(candidate_mops); old_load.append(reference_mops)
        load_pairs.append({"round": round_index, "candidate_mops": candidate_mops,
                           "reference_mops": reference_mops})
        load_sources["current"].add((candidate["source_snapshot_id"],
                                     candidate["binary_sha256"]))
        load_sources["old"].add((reference["source_snapshot_id"],
                                 reference["binary_sha256"]))
    for side, identities in load_sources.items():
        require(len(identities) == 1, f"load {side} source/binary changed across rounds")

    read_median, read_ratios = paired_ratio_median(read_pairs)
    load_median, load_ratios = paired_ratio_median(load_pairs)
    cvs = {"current_read_pct": sample_cv(current_read),
           "old_read_pct": sample_cv(old_read),
           "current_load_pct": sample_cv(current_load),
           "old_load_pct": sample_cv(old_load)}

    hold_reasons = []
    if load_median < 1.00:
        hold_reasons.append(
            "LOAD paired-ratio median below 1.00; next step is to optimize the "
            "new WN flush serialize/enqueue/drain (never shrink the workload)")
    if read_median < 1.00:
        hold_reasons.append(
            "sync READ paired-ratio median below 1.00; next step is the "
            "coroutine read (Task 1.8) then re-pair")
    if any(cv > 5.0 for cv in cvs.values()):
        hold_reasons.append("formal side CV above 5%")

    if hold_reasons:
        return {"decision": "PAIRED_HOLD",
                "hold_reasons": hold_reasons,
                "read_pairs": read_pairs, "read_ratios": read_ratios,
                "read_ratio_median": read_median,
                "load_pairs": load_pairs, "load_ratios": load_ratios,
                "load_ratio_median": load_median,
                "formal_side_cvs": cvs,
                "raw_samples": {"current_read": current_read, "old_read": old_read,
                                "current_load": current_load, "old_load": old_load},
                "attempts": campaign["attempts"]}

    return {"decision": "PAIRED_PASS",
            "read_ratio_median": read_median,
            "load_ratio_median": load_median,
            "formal_side_cvs": cvs,
            "read_pairs": read_pairs, "read_ratios": read_ratios,
            "load_pairs": load_pairs, "load_ratios": load_ratios,
            "raw_samples": {"current_read": current_read, "old_read": old_read,
                            "current_load": current_load, "old_load": old_load},
            "attempts": campaign["attempts"]}


def check_campaign(campaign):
    try:
        return _check(campaign)
    except (GateError, KeyError, TypeError, ValueError) as exc:
        return {"decision": "PAIRED_REJECT", "reason": str(exc),
                "attempts": campaign.get("attempts", []) if isinstance(campaign, dict) else []}


def report_markdown(result):
    lines = ["# Paired Workload Decision", "", f"Decision: `{result['decision']}`", ""]
    if result.get("reason"): lines += [f"Reason: {result['reason']}", ""]
    if result.get("hold_reasons"):
        lines += ["Hold reasons:", ""] + [f"- {x}" for x in result["hold_reasons"]] + [""]
    if "read_ratio_median" in result:
        lines += [f"sync READ paired-ratio median: {result['read_ratio_median']:.6f}",
                  f"LOAD paired-ratio median: {result['load_ratio_median']:.6f}", "",
                  "Formal side CVs:", ""]
        lines += [f"- {name}: {value:.6f}%" for name, value in result["formal_side_cvs"].items()]
        lines += ["", "Raw samples and all attempts are retained in the decision JSON.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--decision-json", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)
    try:
        campaign = json.loads(pathlib.Path(args.campaign).read_text())
    except Exception as exc:
        campaign = {"malformed_campaign": str(exc)}
    result = check_campaign(campaign)
    pathlib.Path(args.decision_json).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n")
    pathlib.Path(args.report).write_text(report_markdown(result))
    print(result["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
