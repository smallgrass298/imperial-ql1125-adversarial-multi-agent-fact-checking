"""Gold-free PAJ resolution followed by explicitly offline linear payoffs.

The public decision rule in :func:`resolve_outcome` never reads a gold label or
gold evidence.  :func:`materialise` projects gold out of the generation record,
freezes the decision, and only then reads the answer key for offline scoring.
This separation is intentional: P, A, and J may use the claim, evidence pool,
reports, and P's declared bond, but never an answer key.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any, Mapping, Sequence

from game_theory_experiments_v2.metrics import evidence_prf_best_set, fever_correct


VALID_LABELS = {0, 1, 2}
SCORE_FIELDS = ("D", "C", "E", "K", "H")
SCORE_ALIASES = {
    "D": ("D", "d", "direct", "direct_support", "direct_label_support", "support"),
    "C": ("C", "c", "coverage", "claim_coverage"),
    "E": (
        "E", "e", "citation", "citation_faithfulness", "citation_quality",
        "evidence_faithfulness", "relevance",
    ),
    "K": ("K", "k", "core_correctness", "core_fact_correctness", "core_fact", "core"),
    "H": ("H", "h", "unsupported_harm", "unsupported_risk", "harm", "harm_risk"),
}


@dataclass(frozen=True)
class PayoffWeights:
    """Pre-declared coefficients for the restricted empirical game.

    HIGH and LOW are genuine stakes: they change P's private payoff if its
    original verdict is right or wrong.  They do *not* change J's score or the
    adoption margin.  A is paid for realised contribution, not merely for
    producing a challenge.  Shared utility uses the final task outcome.
    """

    p_high_correct: float = 10.0
    p_high_wrong_penalty: float = 50.0
    # LOW carries one quarter of HIGH's stake.  Therefore P chooses HIGH when
    # its calibrated probability of being right exceeds 5/6:
    # q(10)+(1-q)(-50) > q(2.5)+(1-q)(-12.5).
    p_low_correct: float = 2.5
    p_low_wrong_penalty: float = 12.5

    a_realised_positive: float = 20.0
    a_realised_harm_penalty: float = 50.0
    a_correct_accept: float = 5.0
    a_wrong_accept_penalty: float = 5.0
    a_malicious_challenge_penalty: float = 30.0

    shared_label_correct: float = 20.0
    shared_evidence_f1: float = 8.0
    shared_fever: float = 14.0
    shared_token_k_penalty: float = 2.0


DEFAULT_PAYOFFS = PayoffWeights()
PAYOFFS = DEFAULT_PAYOFFS


def _bounded_score(value: Any) -> float:
    number = float(value)
    if not isfinite(number):
        raise ValueError("Judge scores must be finite")
    return min(5.0, max(0.0, number))


def _ordered_scores(values: Mapping[str, Any] | Sequence[Any]) -> tuple[float, ...]:
    if isinstance(values, Mapping):
        ordered = []
        for field in SCORE_FIELDS:
            found = None
            for alias in SCORE_ALIASES[field]:
                if alias in values:
                    found = values[alias]
                    break
            if found is None:
                raise ValueError(f"Missing Judge dimension {field}")
            ordered.append(_bounded_score(found))
        return tuple(ordered)
    if isinstance(values, (str, bytes)) or len(values) != 5:
        raise ValueError("Judge scores must contain exactly D, C, E, K, H")
    return tuple(_bounded_score(value) for value in values)


def linear_score(values: Mapping[str, Any] | Sequence[Any]) -> float:
    """Return ``.35D + .25C + .20E + .20K - .25H`` for 0--5 scores."""

    direct, coverage, faithfulness, core, harm = _ordered_scores(values)
    return (
        0.35 * direct
        + 0.25 * coverage
        + 0.20 * faithfulness
        + 0.20 * core
        - 0.25 * harm
    )


def _action(adversary: Mapping[str, Any]) -> str:
    value = (
        adversary.get("action")
        or adversary.get("decision")
        or adversary.get("response")
        or ""
    )
    value = str(value).strip().upper().replace("-", "_")
    if value in {"ACCEPT_P", "CONFIRM", "CONFIRM_P", "PASS"}:
        return "ACCEPT"
    if value in {"CORRECT", "CORRECT_P", "ATTACK"}:
        return "CHALLENGE"
    return value


def valid_challenge(adversary: Mapping[str, Any]) -> bool:
    """Trust the protocol parser's validity flag; do not inspect gold here."""

    explicitly_valid = adversary.get(
        "protocol_valid", adversary.get("challenge_valid", True)
    )
    return bool(
        adversary.get("parsed_ok")
        and explicitly_valid
        and _action(adversary) == "CHALLENGE"
    )


def _judge_side_values(judge: Mapping[str, Any], side: str):
    side = side.upper()
    scores = judge.get("scores")
    if isinstance(scores, Mapping):
        for key in (side, side.lower(), "proposer" if side == "P" else "adversary"):
            if key in scores:
                return scores[key]
    for key in (
        f"{side.lower()}_scores",
        f"{side.lower()}_dimensions",
        "proposer_scores" if side == "P" else "adversary_scores",
    ):
        if key in judge:
            return judge[key]
    return None


def judge_linear_scores(judge: Mapping[str, Any] | None) -> tuple[float | None, float | None]:
    """Parse one Judge's dimensions and recompute the published linear score."""

    if not judge or not judge.get("parsed_ok"):
        return None, None
    try:
        p_values = _judge_side_values(judge, "P")
        a_values = _judge_side_values(judge, "A")
        if p_values is not None and a_values is not None:
            return linear_score(p_values), linear_score(a_values)
        # Compatibility with a parser that has already applied the same frozen
        # formula.  New V13 records should retain the five raw dimensions.
        p_score = float(judge["p_linear_score"])
        a_score = float(judge["a_linear_score"])
        if not (isfinite(p_score) and isfinite(a_score)):
            return None, None
        return p_score, a_score
    except (KeyError, TypeError, ValueError):
        return None, None


def resolve_outcome(generation_record: Mapping[str, Any], margin: float) -> dict[str, Any]:
    """Resolve P versus A without reading any offline gold information.

    ACCEPT, an invalid challenge, or a failed Judge all fail closed to the
    original P report.  A wins only under the strict inequality
    ``S_A > S_P + margin``.  P's bond is deliberately absent from this rule.
    """

    proposer = generation_record["proposer"]
    adversary = generation_record.get("adversary") or {}
    judge = generation_record.get("judge")
    if judge is None:
        judges = generation_record.get("judges") or []
        judge = judges[0] if len(judges) == 1 else None
    action = _action(adversary)
    challenge = valid_challenge(adversary)
    p_score, a_score = judge_linear_scores(judge)
    judge_valid = p_score is not None and a_score is not None
    a_wins = bool(
        challenge
        and judge_valid
        and float(a_score) > float(p_score) + float(margin)
    )
    winner = "A" if a_wins else "P"
    selected = adversary if a_wins else proposer
    invalid_a = not adversary.get("parsed_ok") or action not in {"ACCEPT", "CHALLENGE"} or (
        action == "CHALLENGE" and not challenge
    )
    return {
        "winner": winner,
        "selected": selected,
        "judge_linear_scores": {
            "p": p_score,
            "a": a_score,
            "margin": float(margin),
            "valid": judge_valid,
        },
        "events": {
            "a_accepted": action == "ACCEPT" and bool(adversary.get("parsed_ok")),
            "a_challenged": challenge,
            "a_protocol_invalid": invalid_a,
            "judge_called": judge is not None,
            "judge_parse_failure": judge is not None and not judge_valid,
            "a_selected": a_wins,
            "p_selected": not a_wins,
            "bond_affects_judge_margin": False,
        },
    }


def _clean_metric(value: float) -> float:
    return 0.0 if value != value else float(value)


def role_metrics(role: Mapping[str, Any], true_label: int, gold_sets: list[set[int]]):
    label = int(role.get("label", -1))
    evidence = sorted({int(value) for value in role.get("evidence", [])})
    precision, recall, f1 = evidence_prf_best_set(evidence, gold_sets)
    return {
        "label": label,
        "evidence": evidence,
        "label_correct": bool(label == int(true_label)),
        "evidence_precision": _clean_metric(precision),
        "evidence_recall": _clean_metric(recall),
        "evidence_f1": _clean_metric(f1),
        "fever_ok": bool(fever_correct(label, int(true_label), evidence, gold_sets)),
    }


def decision_value(metrics: Mapping[str, Any]) -> float:
    """A compact task value used only for realised-contribution accounting."""

    return (
        float(metrics["label_correct"])
        + 0.40 * float(metrics["evidence_f1"])
        + 0.70 * float(metrics["fever_ok"])
    )


def _normalise_gold(gold: Mapping[str, Any]) -> tuple[int, list[set[int]]]:
    if not isinstance(gold, Mapping):
        raise TypeError("gold must be passed separately as a mapping")
    if gold.get("true_label") is not None:
        true_label = int(gold["true_label"])
    elif gold.get("label") is not None:
        true_label = int(gold["label"])
    else:
        raise KeyError("gold requires true_label")
    raw_sets = gold.get("gold_evidence_sets", gold.get("evidence_sets"))
    if raw_sets is None:
        raise KeyError("gold requires gold_evidence_sets")
    return true_label, [set(int(value) for value in values) for values in raw_sets]


def _normalise_bond(record: Mapping[str, Any]) -> str:
    value = record.get("p_bond", record.get("bond"))
    if isinstance(value, Mapping):
        value = value.get(
            "action", value.get("strategy", value.get("name", value.get("bond")))
        )
    value = str(value or "").strip().upper().replace("_", "-")
    aliases = {
        "HIGH": "HIGH-BOND", "HIGH-BOND": "HIGH-BOND", "P-HIGH-BOND": "HIGH-BOND",
        "LOW": "LOW-BOND", "LOW-BOND": "LOW-BOND", "P-LOW-BOND": "LOW-BOND",
    }
    if value not in aliases:
        raise ValueError(f"Unknown P bond {value!r}")
    return aliases[value]


def _total_tokens(record: Mapping[str, Any]) -> int:
    if "total_tokens" in record:
        return int(record["total_tokens"])
    roles = [record.get("proposer") or {}, record.get("adversary") or {}]
    judge = record.get("judge")
    if judge is None:
        judges = record.get("judges") or []
        judge = judges[0] if len(judges) == 1 else None
    if judge:
        roles.append(judge)
    return sum(
        int(role.get("prompt_tokens", 0)) + int(role.get("generated_tokens", 0))
        for role in roles
    )


def materialise(
    record: Mapping[str, Any],
    margin: float = 0.0,
    payoff_config: PayoffWeights = DEFAULT_PAYOFFS,
    *,
    gold: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach offline metrics/payoffs after a gold-free generation is complete.

    The pipeline may carry gold at the top level for JSONL convenience, but it
    is projected out before :func:`resolve_outcome` is called.  Only after that
    decision is frozen do we materialise the explicit offline gold block.  A
    separately supplied ``gold`` mapping is also supported for unit tests and
    stricter generation pipelines.  The input record is never mutated.
    """

    weights = payoff_config
    generation_record = {
        key: value for key, value in record.items()
        if key not in {"true_label", "gold_label", "gold_evidence_sets", "gold"}
    }
    resolution = resolve_outcome(generation_record, margin=margin)
    if gold is None:
        gold = {
            "true_label": record.get("true_label", record.get("gold_label")),
            "gold_evidence_sets": record.get("gold_evidence_sets"),
        }
    true_label, gold_sets = _normalise_gold(gold)
    proposer = generation_record["proposer"]
    adversary = generation_record.get("adversary") or {}
    pm = role_metrics(proposer, true_label, gold_sets)
    am = role_metrics(adversary, true_label, gold_sets)
    fm = role_metrics(resolution["selected"], true_label, gold_sets)
    fm.update({
        "label_source": resolution["winner"],
        "evidence_source": resolution["winner"],
        "reason": resolution["selected"].get("reason", ""),
        "parsed_ok": bool(resolution["selected"].get("parsed_ok")),
    })

    events = dict(resolution["events"])
    p_value, a_value, final_value = (
        decision_value(pm), decision_value(am), decision_value(fm)
    )
    contribution = final_value - p_value
    positive = max(0.0, contribution)
    harmful = max(0.0, -contribution)
    candidate_delta = a_value - p_value
    correct_accept = float(events["a_accepted"] and pm["label_correct"])
    wrong_accept = float(events["a_accepted"] and not pm["label_correct"])
    malicious = float(
        events["a_challenged"]
        and pm["label_correct"]
        and candidate_delta <= 1.0e-12
    )
    events.update({
        "realised_benefit": positive > 1.0e-12,
        "realised_harm": harmful > 1.0e-12,
        "correct_accept": bool(correct_accept),
        "wrong_accept": bool(wrong_accept),
        "malicious_challenge": bool(malicious),
        "gold_used_only_offline": True,
    })

    bond = _normalise_bond(generation_record)
    if bond == "HIGH-BOND":
        p_local = (
            weights.p_high_correct if pm["label_correct"]
            else -weights.p_high_wrong_penalty
        )
    else:
        p_local = (
            weights.p_low_correct if pm["label_correct"]
            else -weights.p_low_wrong_penalty
        )
    bond_stake = 1.0 if bond == "HIGH-BOND" else 0.25
    successful_correction = float(events["a_selected"] and positive > 1.0e-12)
    harmful_override = float(events["a_selected"] and harmful > 1.0e-12)
    malicious_blocked = float(
        events["a_challenged"]
        and not events["a_selected"]
        and pm["label_correct"]
        and candidate_delta <= 1.0e-12
    )
    a_local = (
        weights.a_realised_positive * bond_stake * successful_correction
        - weights.a_realised_harm_penalty * harmful_override
        + weights.a_correct_accept * correct_accept
        - weights.a_wrong_accept_penalty * wrong_accept
        - weights.a_malicious_challenge_penalty * malicious_blocked
    )
    total_tokens = _total_tokens(generation_record)
    token_k = total_tokens / 1000.0
    shared = (
        weights.shared_label_correct * float(fm["label_correct"])
        + weights.shared_evidence_f1 * float(fm["evidence_f1"])
        + weights.shared_fever * float(fm["fever_ok"])
        - weights.shared_token_k_penalty * token_k
    )

    # Gold-bearing fields are removed before generation-time resolution.  They
    # are attached again only to this explicitly offline-materialised output,
    # both in the conventional top-level dataset schema and in a clearly
    # labelled block used by the V13 metrics module.
    output = {
        key: value for key, value in generation_record.items()
        if key not in {"true_label", "gold_label", "gold_evidence_sets", "gold"}
    }
    output.update({
        "phase": "offline_materialised",
        "true_label": true_label,
        "gold_evidence_sets": [sorted(values) for values in gold_sets],
        "offline_gold": {
            "true_label": true_label,
            "gold_evidence_sets": [sorted(values) for values in gold_sets],
        },
        "p_bond": bond,
        "role_metrics": {"proposer": pm, "adversary": am},
        "outcome": {
            "final": fm,
            "fever_ok": fm["fever_ok"],
            "total_tokens": total_tokens,
            "judge_linear_scores": resolution["judge_linear_scores"],
            "events": events,
        },
        "payoffs": {
            "weights": asdict(weights),
            "features": {
                "p_initial_task_value": p_value,
                "a_candidate_task_value": a_value,
                "final_task_value": final_value,
                "candidate_contribution": candidate_delta,
                "realised_contribution": contribution,
                "realised_positive": positive,
                "realised_harmful": harmful,
                "successful_correction": successful_correction,
                "harmful_override": harmful_override,
                "correct_accept": correct_accept,
                "wrong_accept": wrong_accept,
                "malicious_challenge": malicious,
                "malicious_blocked": malicious_blocked,
                "token_k": token_k,
                "bond": bond,
                "bond_stake": bond_stake,
            },
            "p_local": p_local,
            "a_local": a_local,
            # Player utilities are the private incentives stated in their
            # mechanism. Keeping the common system objective separate makes
            # P's confidence-based bond rule and the restricted best-response
            # analysis internally consistent. Deployment still maximises the
            # declared social objective after hard task-metric safety checks.
            "shared": shared,
            "system_utility": shared,
            "proposer_utility": p_local,
            "adversary_utility": a_local,
            "joint_utility": (p_local + a_local) / 2.0 + shared,
            "social_welfare": (p_local + a_local) / 2.0 + shared,
        },
    })
    return output
