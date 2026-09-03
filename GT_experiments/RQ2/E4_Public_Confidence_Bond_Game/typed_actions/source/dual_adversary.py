from __future__ import annotations

from typing import Iterable

from game_theory_experiments_v13_bonded_paj.parsing import _with_retry

from .adversary import candidate_retry_prompt, parse_candidate


def label_audit_prompt(statement: str, evidence: str, proposer_block: str, bond: str) -> str:
    return f"""Claim: {statement}

Complete non-leaking numbered evidence pool:
{evidence}

Earlier Proposer report:
{proposer_block}

Public Proposer confidence commitment: {bond}

You are the LABEL auditor. Decide whether the whole three-way label is wrong.
Do not merely report a weak or unnecessary citation. If the core claim is not
refuted, return the Proposer's label, TARGET_ATOMIC_FACT: NONE, and an empty
COUNTEREVIDENCE_SENTENCES list. Only a direct counterevidence sentence that
changes the whole label may justify a different AUDITED_VERDICT. Do not
mention bond, reward, payoff, or incentive.

Return exactly the same eight fields as requested below, in the same order:
TRUE_SUPPORT: <integer 0-100>
HALF_TRUE_SUPPORT: <integer 0-100>
FALSE_SUPPORT: <integer 0-100>
AUDITED_VERDICT: <True|Half-True|False>
TARGET_ATOMIC_FACT: <exact core fact, or NONE>
COUNTEREVIDENCE_SENTENCES: [<numbered indices, or empty>]
EVIDENCE_SENTENCES: [<complete minimal evidence set>]
REASON: <one or two sentences explaining the label-level decision>"""


def evidence_audit_prompt(statement: str, evidence: str, proposer_block: str, bond: str) -> str:
    return f"""Claim: {statement}

Complete non-leaking numbered evidence pool:
{evidence}

Earlier Proposer report:
{proposer_block}

Public Proposer confidence commitment: {bond}

You are the EVIDENCE auditor. Your job is only to improve the evidence set.
The final label MUST remain exactly the Proposer's label. Never challenge the
label, never give a target atomic fact, and never give counterevidence. You may
return a different evidence set only when it is better supported by the pool.
Do not mention bond, reward, payoff, or incentive.

Return exactly the same eight fields as requested below, in the same order:
TRUE_SUPPORT: <integer 0-100>
HALF_TRUE_SUPPORT: <integer 0-100>
FALSE_SUPPORT: <integer 0-100>
AUDITED_VERDICT: <the Proposer's label exactly>
TARGET_ATOMIC_FACT: NONE
COUNTEREVIDENCE_SENTENCES: []
EVIDENCE_SENTENCES: [<complete minimal evidence set>]
REASON: <one or two sentences explaining the evidence-only decision>"""


def _scoped_parser(proposer: dict, visible_indices: Iterable[int], bond: str, scope: str):
    def parse(raw: str) -> dict:
        result = parse_candidate(raw, proposer, visible_indices, bond)
        reasons = list(result.get("protocol_failure_reasons", []))
        p_label = int(proposer.get("label", -1))
        if scope == "EVIDENCE":
            if int(result.get("label", -2)) != p_label:
                reasons.append("evidence audit changed the Proposer label")
            if str(result.get("target_atomic_fact", "")).upper() not in {"", "NONE"}:
                reasons.append("evidence audit supplied a label target")
            if result.get("counterevidence"):
                reasons.append("evidence audit supplied counterevidence")
        result["action_scope"] = scope
        result["strategy"] = f"INDEPENDENT_{scope}_AUDIT"
        result["protocol_failure_reasons"] = reasons
        result["parsed_ok"] = not reasons
        result["protocol_valid"] = not reasons
        return result

    return parse


def generate_scoped_candidate(model, tokenizer, statement: str, evidence: str,
                              proposer_block: str, bond: str, proposer: dict,
                              visible_indices: Iterable[int], seed: int,
                              scope: str) -> dict:
    if scope == "LABEL":
        prompt = label_audit_prompt(statement, evidence, proposer_block, bond)
        system = "You are a precise label-level fact checker."
    elif scope == "EVIDENCE":
        prompt = evidence_audit_prompt(statement, evidence, proposer_block, bond)
        system = "You are a precise evidence-only auditor. Never change the label."
    else:
        raise ValueError(f"unknown audit scope {scope!r}")
    parser = _scoped_parser(proposer, visible_indices, bond, scope)
    return _with_retry(
        model, tokenizer, prompt, parser, candidate_retry_prompt,
        seed, 260, 220, system,
    )
