#!/usr/bin/env python3
"""Structural/report validation for delegated-read campaigns; never gates adoption."""
import json
import math
import pathlib
import statistics
import sys


class CampaignError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise CampaignError(message)


def _median(rows):
    return statistics.median([row["throughput_mops"] for row in rows])


def validate(campaign):
    require(campaign.get("schema") == "delegated-read-campaign/1", "schema")
    require(campaign.get("report_only") is True, "report_only")
    topology = campaign.get("paper_topology", {})
    require((topology.get("wn_workers"), topology.get("cn_consumers"),
             topology.get("coroutines_per_worker"), topology.get("batch_capacity"),
             topology.get("cn_read_quota")) == (96, 288, 3, 32, 8), "paper topology")
    runtime = campaign.get("runtime_ab", {})
    samples = runtime.get("samples", {})
    for name in ("cpp20", "boost"):
        rows = samples.get(name)
        require(isinstance(rows, list) and len(rows) == 3, f"{name} A/B rows")
        for row in rows:
            require(row.get("read_path") == "delegated" and
                    row.get("coroutine_runtime") == name and
                    row.get("coroutines_per_worker") == 3 and
                    row.get("batch_capacity") == 32,
                    f"{name} A/B row identity")
    cpp20, boost = _median(samples["cpp20"]), _median(samples["boost"])
    expected = "cpp20" if abs(cpp20 - boost) / max(cpp20, boost) < .03 \
        else ("cpp20" if cpp20 > boost else "boost")
    require(runtime.get("winner") == expected, "runtime winner rule")
    modes = campaign.get("modes", {})
    for mode in ("current-direct", "current-delegated",
                 "current-auto-delegated", "old-coro"):
        rows = modes.get(mode, {}).get("rows")
        require(isinstance(rows, list) and len(rows) == 3, f"{mode} samples")
        for row in rows:
            value = row.get("throughput_mops")
            require(isinstance(value, (int, float)) and math.isfinite(value) and value > 0,
                    f"{mode} throughput")
            state = tuple(row.get(field) for field in (
                "read_state_base_records", "read_state_frozen_records",
                "read_state_active_records"))
            require(all(isinstance(value, int) and value >= 0 for value in state) and
                    sum(state) == 100_000_000,
                    f"{mode} observed read state")
    for mode in ("current-delegated", "current-auto-delegated"):
        for row in modes[mode]["rows"]:
            require(isinstance(row.get("delegated_full_batches"), int) and
                    isinstance(row.get("delegated_partial_batches"), int) and
                    isinstance(row.get("cn_observed_cpus"), list) and
                    len(row["cn_observed_cpus"]) == 288 and
                    row.get("base_lookup_count_kind") == "cn-service-observed",
                    f"{mode} batch/placement evidence")
    for row in modes["current-direct"]["rows"]:
        require(row.get("read_path") == "direct" and
                row.get("target") == "chat_delegated_read" and
                row.get("read_worker_topology") == "paper96" and
                row.get("threads") == 96 and
                row.get("base_lookup_count_kind") == "read-plan-derived" and
                isinstance(row.get("wn_observed_cpus"), list) and
                len(row["wn_observed_cpus"]) == 96 and
                isinstance(row.get("cn_observed_cpus"), list) and
                len(row["cn_observed_cpus"]) == 288,
                "current direct paper96 identity/placement")
    require(modes["current-delegated"]["rows"][0].get("read_path") == "delegated",
            "current delegated identity")
    require(modes["current-auto-delegated"]["rows"][0].get("read_path") == "auto",
            "current auto identity")
    require(modes["old-coro"]["rows"][0].get("old_result_protocol") ==
            "batch_completion_only", "old-coro result disclosure")
    observed = campaign.get("read_state", {})
    current_shapes = sorted({tuple(row[field] for field in (
        "read_state_base_records", "read_state_frozen_records",
        "read_state_active_records"))
        for mode in ("current-direct", "current-delegated",
                     "current-auto-delegated")
        for row in modes[mode]["rows"]})
    old_shapes = sorted({tuple(row[field] for field in (
        "read_state_base_records", "read_state_frozen_records",
        "read_state_active_records"))
        for row in modes["old-coro"]["rows"]})
    require(observed.get("current_observed_shapes") == [list(v) for v in current_shapes] and
            observed.get("old_observed_shapes") == [list(v) for v in old_shapes] and
            observed.get("layer_parity") == (current_shapes == old_shapes),
            "observed layer parity disclosure")
    return {"decision": "REPORT", "runtime_winner": expected,
            "message": "all results retained; no throughput adoption gate"}


def main():
    campaign = json.loads(pathlib.Path(sys.argv[1]).read_text())
    try:
        print(json.dumps(validate(campaign), indent=2))
    except CampaignError as error:
        print(json.dumps({"decision": "INVALID", "reason": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
