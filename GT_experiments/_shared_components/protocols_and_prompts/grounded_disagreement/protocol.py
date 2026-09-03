"""Strict parsing and conservative two-order arbitration for V11.3."""

from __future__ import annotations

import re

from game_theory_experiments_v2.run_experiment import extract_field
from game_theory_experiments_v6_1.parsing import _run
from game_theory_experiments_v11_independent_debate.payoffs import materialise

from .config import ARBITER_MIN_CONFIDENCE


VALID_ERROR_TYPES = {
    "CONTRADICTION", "BOUNDARY", "ATTRIBUTION", "DATE_QUANTITY",
    "MISSING_COMPONENT", "NONE",
}


def _indices(raw, field):
    return sorted({int(value) for value in re.findall(r"\d+", extract_field(raw, field))})


def _score(raw, field):
    match = re.search(r"-?\d+(?:\.\d+)?", extract_field(raw, field))
    if not match:
        return None
    return min(5.0, max(0.0, float(match.group())))


def parse_defense(raw, visible, prompt_tokens=0, generated_tokens=0, latency_s=0.0):
    evidence = _indices(raw, "SUPPORT_EVIDENCE")
    uncertainty = extract_field(raw, "UNCERTAINTY").upper().strip()
    citations_valid = not bool(set(evidence) - set(visible))
    return {
        "role": "OriginalPDefense", "raw_output": raw,
        "supported_component": extract_field(raw, "SUPPORTED_COMPONENT").strip(),
        "evidence": evidence,
        "critique_of_a": extract_field(raw, "CRITIQUE_OF_A").strip(),
        "uncertainty": uncertainty,
        "reason": extract_field(raw, "REASON").strip(),
        "parsed_ok": bool(evidence and citations_valid and uncertainty in {"LOW", "HIGH"}),
        "citations_valid": citations_valid,
        "prompt_tokens": prompt_tokens, "generated_tokens": generated_tokens,
        "latency_s": latency_s,
    }


def parse_challenge(raw, visible, prompt_tokens=0, generated_tokens=0, latency_s=0.0):
    evidence = _indices(raw, "CONTRADICTING_EVIDENCE")
    error_type = extract_field(raw, "ERROR_TYPE").upper().strip()
    justified = extract_field(raw, "CHANGE_JUSTIFIED").upper().strip()
    citations_valid = not bool(set(evidence) - set(visible))
    evidence_semantics_ok = bool(evidence) if justified == "YES" else True
    return {
        "role": "OriginalACorrectionCertificate", "raw_output": raw,
        "target_component": extract_field(raw, "TARGET_COMPONENT").strip(),
        "error_type": error_type, "evidence": evidence,
        "change_justified": justified,
        "reason": extract_field(raw, "REASON").strip(),
        "parsed_ok": bool(
            citations_valid and evidence_semantics_ok
            and justified in {"YES", "NO"} and error_type in VALID_ERROR_TYPES
        ),
        "citations_valid": citations_valid,
        "prompt_tokens": prompt_tokens, "generated_tokens": generated_tokens,
        "latency_s": latency_s,
    }


def parse_arbiter(
    raw,
    x_side,
    y_side,
    prompt_tokens=0,
    generated_tokens=0,
    latency_s=0.0,
):
    winner_position = extract_field(raw, "WINNER").upper().strip()
    correction = extract_field(raw, "ALTERNATIVE_CORRECTION").upper().strip()
    x_score = _score(raw, "X_LABEL_SCORE")
    y_score = _score(raw, "Y_LABEL_SCORE")
    confidence = _score(raw, "CONFIDENCE")
    winner_side = x_side if winner_position == "X" else y_side if winner_position == "Y" else "P"
    parsed = (
        winner_position in {"X", "Y"}
        and correction in {"YES", "NO"}
        and x_score is not None and y_score is not None and confidence is not None
        and {x_side, y_side} == {"P", "A"}
    )
    side_scores = {
        x_side: x_score,
        y_side: y_score,
    }
    return {
        "role": "OrderBalancedBlindArbiter", "raw_output": raw,
        "x_side": x_side, "y_side": y_side,
        "winner_position": winner_position,
        "winner_side": winner_side if parsed else "P",
        "alternative_correction": correction,
        "scores": side_scores, "confidence": confidence,
        "reason": extract_field(raw, "REASON").strip(),
        "parsed_ok": bool(parsed),
        "prompt_tokens": prompt_tokens, "generated_tokens": generated_tokens,
        "latency_s": latency_s,
    }


def generate_defense(model, tokenizer, prompt, visible, max_tokens):
    raw, pt, gt, latency = _run(model, tokenizer, prompt, max_tokens)
    return parse_defense(raw, visible, pt, gt, latency)


def generate_challenge(model, tokenizer, prompt, visible, max_tokens):
    raw, pt, gt, latency = _run(model, tokenizer, prompt, max_tokens)
    return parse_challenge(raw, visible, pt, gt, latency)


def generate_arbiter(model, tokenizer, prompt, x_side, y_side, max_tokens):
    raw, pt, gt, latency = _run(model, tokenizer, prompt, max_tokens)
    return parse_arbiter(raw, x_side, y_side, pt, gt, latency)


def packet_block(packet, side):
    if side == "P":
        return "\n".join([
            f"SUPPORTED_COMPONENT: {packet.get('supported_component', '')}",
            f"SUPPORT_EVIDENCE: {packet.get('evidence', [])}",
            f"CRITIQUE: {packet.get('critique_of_a', '')}",
            f"UNCERTAINTY: {packet.get('uncertainty', '')}",
            f"REASON: {packet.get('reason', '')}",
        ])
    return "\n".join([
        f"TARGET_COMPONENT: {packet.get('target_component', '')}",
        f"ERROR_TYPE: {packet.get('error_type', '')}",
        f"CONTRADICTING_EVIDENCE: {packet.get('evidence', [])}",
        f"CHANGE_JUSTIFIED: {packet.get('change_justified', '')}",
        f"REASON: {packet.get('reason', '')}",
    ])


def resolution(defense, challenge, passes, min_confidence=ARBITER_MIN_CONFIDENCE):
    parsed = len(passes) == 2 and all(value.get("parsed_ok") for value in passes)
    both_choose_a = parsed and all(value.get("winner_side") == "A" for value in passes)
    both_certify = parsed and all(
        value.get("alternative_correction") == "YES" for value in passes
    )
    confidence_safe = parsed and all(
        float(value.get("confidence") or 0.0) >= min_confidence for value in passes
    )
    challenge_safe = bool(
        challenge.get("parsed_ok") and challenge.get("change_justified") == "YES"
    )
    winner = "A" if all((both_choose_a, both_certify, confidence_safe, challenge_safe)) else "P"
    return {
        "arbiter_called": True,
        "passes_parsed": parsed,
        "order_consistent": parsed and passes[0].get("winner_side") == passes[1].get("winner_side"),
        "both_choose_a": both_choose_a,
        "both_certify_a_correction": both_certify,
        "confidence_safe": confidence_safe,
        "challenge_certificate_safe": challenge_safe,
        "consensus_candidate": winner,
        "min_confidence": min(
            (float(value.get("confidence") or 0.0) for value in passes),
            default=0.0,
        ),
        "mean_confidence": sum(
            float(value.get("confidence") or 0.0) for value in passes
        ) / max(1, len(passes)),
        "defense_parsed": bool(defense.get("parsed_ok")),
        "challenge_parsed": bool(challenge.get("parsed_ok")),
    }


def _token_totals(*roles):
    return {
        "prompt_tokens": sum(int(role.get("prompt_tokens", 0)) for role in roles if role),
        "generated_tokens": sum(int(role.get("generated_tokens", 0)) for role in roles if role),
        "latency_s": sum(float(role.get("latency_s", 0.0)) for role in roles if role),
    }


def final_judge(proposer, adversary, defense, challenge, passes, winner, gate=None):
    chosen = adversary if winner == "A" else proposer
    totals = _token_totals(defense, challenge, *passes)
    return {
        "role": "GroundedDisagreementResolver",
        "raw_output": "\n\n".join(value.get("raw_output", "") for value in passes),
        "winner": winner,
        "label": chosen.get("label", -1),
        "evidence": sorted(set(chosen.get("evidence", []))),
        "evidence_action": "KEEP_A" if winner == "A" else "KEEP_P",
        "scores": {"p_label": None, "a_label": None,
                   "p_evidence": None, "a_evidence": None},
        "reason": (
            "Alternative passed both order-swapped arbiters and the value gate."
            if winner == "A" else
            "Conservative disagreement gate retained original P."
        ),
        "parsed_ok": bool(
            chosen.get("label") in {0, 1, 2}
            and chosen.get("evidence") and chosen.get("citations_valid", True)
        ),
        "citations_valid": bool(chosen.get("citations_valid", True)),
        "arbiter_called": True,
        "gate": gate or {},
        **totals,
    }


def agreement_judge(proposer):
    return {
        "role": "AgreementResolver", "raw_output": "", "winner": "P",
        "label": proposer.get("label", -1),
        "evidence": sorted(set(proposer.get("evidence", []))),
        "evidence_action": "KEEP_P",
        "scores": {"p_label": None, "a_label": None,
                   "p_evidence": None, "a_evidence": None},
        "reason": "Original independent labels agree; retain original P evidence.",
        "parsed_ok": bool(proposer.get("label") in {0, 1, 2} and proposer.get("evidence")),
        "citations_valid": bool(proposer.get("citations_valid", True)),
        "prompt_tokens": 0, "generated_tokens": 0, "latency_s": 0.0,
        "arbiter_called": False, "gate": {},
    }


def materialise_v113(source, defense=None, challenge=None, passes=None, winner=None, gate=None):
    """Materialise from original P/A only; no old rebuttal or Judge can leak in."""
    passes = list(passes or [])
    disagree = source["proposer"].get("label") != source["adversary"].get("label")
    if disagree:
        decision = resolution(defense or {}, challenge or {}, passes)
        selected = winner or decision["consensus_candidate"]
        judge = final_judge(
            source["proposer"], source["adversary"], defense or {},
            challenge or {}, passes, selected, gate=gate,
        )
    else:
        decision = {
            "arbiter_called": False, "consensus_candidate": "P",
            "passes_parsed": True, "order_consistent": True,
        }
        judge = agreement_judge(source["proposer"])
    record = {
        key: value for key, value in source.items()
        if key not in {
            "schema_version", "rollout_id", "source_rollout_id", "outcome",
            "role_metrics", "payoffs", "judge", "rebuttal", "argument_rebuttal",
            "defense_packet", "challenge_packet", "arbitration_passes",
            "disagreement_resolution",
        }
    }
    if str(source.get("schema_version", "")).startswith("11.3"):
        source_id = source.get("source_rollout_id") or source.get("rollout_id")
    else:
        # The immediate source is V11.2. Do not skip a generation by retaining
        # V11.2's older pointer back to V11.
        source_id = source.get("rollout_id")
    rollout_id = str(source_id).replace("v11.2:", "v11.3:", 1).replace("v11:", "v11.3:", 1)
    record.update({
        "schema_version": "11.3-grounded-disagreement-game",
        "rollout_id": rollout_id,
        "source_rollout_id": source_id,
        "rebuttal": None,
        "defense_packet": defense,
        "challenge_packet": challenge,
        "arbitration_passes": passes,
        "disagreement_resolution": decision,
        "judge": judge,
    })
    output = materialise(record)
    output["outcome"]["events"].update({
        "original_label_disagreement": disagree,
        "arbiter_called": bool(decision.get("arbiter_called")),
        "old_rebuttal_removed": True,
        "order_balanced_arbitration": bool(disagree),
    })
    return output
