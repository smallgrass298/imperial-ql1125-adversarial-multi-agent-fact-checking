"""Tighten inherited Router readiness with effective-A and protocol gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from game_theory_experiments_v4.runtime import write_json


MAX_PROTOCOL_FALLBACK_RATE = 0.10


def readiness(base_ready, gate, manifests):
    effective = bool(
        gate["train_oof"].get("correction_gate_effective_and_safe")
        and gate["validation"].get("correction_gate_effective_and_safe")
    )
    rates = {
        split: float(values.get("protocol_safe_fallback_cells", 0))
        / max(1, int(values.get("cells", 0)))
        for split, values in manifests.items()
    }
    protocol_safe = all(value <= MAX_PROTOCOL_FALLBACK_RATE for value in rates.values())
    return bool(base_ready and effective and protocol_safe), {
        "inherited_router_ready": bool(base_ready),
        "effective_correction_gate_train_and_validation": effective,
        "protocol_fallback_rates": rates,
        "max_protocol_fallback_rate": MAX_PROTOCOL_FALLBACK_RATE,
        "protocol_gate_safe": protocol_safe,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--gate-summary", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--valid-manifest", required=True)
    args = parser.parse_args()
    artifact = Path(args.artifact_dir)
    summary_path = artifact / "selection_summary.json"
    policy_path = artifact / "policy.json"
    summary = json.loads(summary_path.read_text())
    policy = json.loads(policy_path.read_text())
    gate = json.loads(Path(args.gate_summary).read_text())
    manifests = {
        "train": json.loads(Path(args.train_manifest).read_text()),
        "validation": json.loads(Path(args.valid_manifest).read_text()),
    }
    base_ready = bool(summary.get("ready_for_test_candidate"))
    ready, audit = readiness(base_ready, gate, manifests)
    summary["inherited_ready_before_v1162_hardening"] = base_ready
    summary["v11_6_2_readiness_gate"] = audit
    summary["ready_for_test_candidate"] = ready
    policy["inherited_ready_before_v1162_hardening"] = bool(policy.get("ready_for_test"))
    policy["v11_6_2_readiness_gate"] = audit
    policy["ready_for_test"] = ready
    write_json(summary_path, summary)
    write_json(policy_path, policy)
    print(json.dumps(audit, indent=2))
    print(f"READY_FOR_TEST_CANDIDATE={ready}")


if __name__ == "__main__":
    main()
