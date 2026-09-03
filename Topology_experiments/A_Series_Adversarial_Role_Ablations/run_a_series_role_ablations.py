"""
A-series adversarial role-ablation experiment runner.
===========================================================

Runs the single-agent baseline and every multi-agent configuration on the
PolitiHop test set (200 claims), keeping the model, prompt style, evidence
input, decoding, and metrics IDENTICAL across configurations so that agent
TOPOLOGY is the only variable.

Configurations:
  S0     Single-agent evidence-citation control (P2-style, numbered ruling).
         NOTE: This is NOT a strict reproduction of the original exp2 P2
         (Macro F1=0.7897), which used plain-text ruling and no evidence
         citation. S0 uses the new evidence-citation protocol; exp2 P2 is
         kept as a historical reference.
  A2-1   Proposer + Judge                          (judge, no adversary)
  A2-2   Proposer + Adversary [two-role, three-turn adversarial self-resolution]
         Turn 1: Proposer gives initial verdict.
         Turn 2: Adversary challenges and gives its own verdict.
         Turn 3: Proposer self-resolves using Refiner prompt (no independent judge).
  A2-3   Proposer + Refiner (Self-Refine style)    (self-revision control)
  A3     Proposer + Adversary + Judge              (MAIN METHOD, 3 turns)
  A4     Proposer + Evidence-Adv + Logic-Adv + Judge (4 turns)
  SC-3   Self-Consistency: 3x P2 sampled + majority vote
         Only non-greedy config (T=0.7); compute-matched stochastic control.

Usage:
  python run_a_series_role_ablations.py --config A3
  python run_a_series_role_ablations.py --config all
  python run_a_series_role_ablations.py --config A3 --seeds 0 1 2
  python run_a_series_role_ablations.py --config A3 --max-samples 30
  python run_a_series_role_ablations.py --config SC-3 --sc-k 3
"""

import os
import json
import time
import argparse
import numpy as np

import common as C
import agents as A

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Token budgets are configurable through the command-line options in main().
# These defaults apply when no budget option is supplied.
MAX_TOK_PROPOSER = 220
MAX_TOK_ADVERSARY = 260
MAX_TOK_REFINER = 260
MAX_TOK_JUDGE = 260

ALL_CONFIGS = ['S0', 'A2-1', 'A2-2', 'A2-3', 'A3', 'A3-b', 'A3-c', 'A3R', 'A4', 'A4-b', 'SC-3']

# Namespaces output files (results/<RUN_TAG>_records_*.json, <RUN_TAG>_summary.json)
# so that concurrent runs in the same directory use separate result files.
# Set via --tag on the command line; defaults to '' (original filenames).
RUN_TAG = ''


# --------------------------------------------------------------------------------------
# A single agent turn -> parsed (label, evidence_idxs, raw_text) + accounting
# --------------------------------------------------------------------------------------
def agent_turn(model, tok, user_msg, max_tokens, acct,
               do_sample=False, temperature=1.0, scan_from_end=False):
    t0 = time.time()
    text, ptok, gtok = C.generate(
        model, tok, A.SYSTEM_MSG, [{"role": "user", "content": user_msg}],
        max_new_tokens=max_tokens, do_sample=do_sample, temperature=temperature)
    acct['llm_calls'] += 1
    acct['prompt_tokens'] += ptok
    acct['gen_tokens'] += gtok
    acct['latency_s'] += time.time() - t0
    label = C.parse_label(text, scan_from_end=scan_from_end)
    ev = C.parse_evidence_indices(text)
    reason = _extract_reason(text)
    return label, ev, reason, text


def _extract_reason(text):
    for line in text.split('\n'):
        s = line.strip()
        if s.lower().startswith('reason'):
            return s.split(':', 1)[-1].strip()[:300]
    return text.strip()[:300]


def _new_acct():
    return {'llm_calls': 0, 'prompt_tokens': 0, 'gen_tokens': 0, 'latency_s': 0.0}


# --------------------------------------------------------------------------------------
# Configuration handlers. Each returns (final_label, final_ev_idxs, acct).
# --------------------------------------------------------------------------------------
def run_S0(model, tok, row, seed):
    """Single-agent evidence-citation control (P2-style, numbered ruling).

    Uses the same verdict-first format and EVIDENCE_SENTENCES output as all
    multi-agent configs, so comparisons are apples-to-apples.
    Historical reference: original exp2 P2 (plain-text ruling, no citation)
    achieved Macro F1 = 0.7897; S0 may differ because the protocol changed.
    """
    acct = _new_acct()
    p = A.proposer_prompt(row['statement'], row['numbered_ruling'])
    label, ev, _, _ = agent_turn(model, tok, p, MAX_TOK_PROPOSER, acct,
                                 scan_from_end=False)
    return label, ev, acct


def _proposer(model, tok, row, acct):
    p = A.proposer_prompt(row['statement'], row['numbered_ruling'])
    label, ev, reason, _ = agent_turn(model, tok, p, MAX_TOK_PROPOSER, acct,
                                      scan_from_end=False)
    block = A.format_block("Proposer", label, ev, reason, C.TARGET_NAMES)
    return label, ev, reason, block


def run_A2_1(model, tok, row, seed):
    """Proposer + Judge (no adversary)."""
    acct = _new_acct()
    p_label, p_ev, _, p_block = _proposer(model, tok, row, acct)
    j = A.judge_prompt(row['statement'], row['numbered_ruling'], p_block)
    j_label, j_ev, _, _ = agent_turn(model, tok, j, MAX_TOK_JUDGE, acct,
                                     scan_from_end=False)
    if j_label == -1:
        j_label, j_ev = p_label, p_ev
    return j_label, j_ev, acct


def run_A2_2(model, tok, row, seed):
    """Two-role, three-turn adversarial self-resolution (no independent judge).

    Turn 1 — Proposer:  gives initial verdict.
    Turn 2 — Adversary: challenges and gives its own verdict.
    Turn 3 — Resolver:  Proposer model (via Refiner prompt) reconsiders given
                        the challenge and issues the final verdict.

    This differs from A3 (same call count, 3 turns) in that there is no
    independent Judge: the agent that originally proposed the verdict is also
    the one that resolves the conflict, which may introduce self-serving bias.
    """
    acct = _new_acct()
    p_label, p_ev, _, p_block = _proposer(model, tok, row, acct)
    adv = A.adversary_prompt(row['statement'], row['numbered_ruling'], p_block)
    a_label, a_ev, a_reason, _ = agent_turn(model, tok, adv, MAX_TOK_ADVERSARY,
                                            acct, scan_from_end=False)
    # No independent judge: the proposer resolves the disagreement itself.
    a_block = A.format_block("Adversary", a_label, a_ev, a_reason, C.TARGET_NAMES)
    resolve = A.self_resolve_prompt(row['statement'], row['numbered_ruling'],
                                    p_block, a_block)
    r_label, r_ev, _, _ = agent_turn(model, tok, resolve, MAX_TOK_REFINER, acct,
                                     scan_from_end=False)
    if r_label == -1:
        r_label, r_ev = p_label, p_ev
    return r_label, r_ev, acct


def run_A2_3(model, tok, row, seed):
    """Proposer + Refiner (Self-Refine style)."""
    acct = _new_acct()
    p_label, p_ev, _, p_block = _proposer(model, tok, row, acct)
    ref = A.refiner_prompt(row['statement'], row['numbered_ruling'], p_block)
    r_label, r_ev, _, _ = agent_turn(model, tok, ref, MAX_TOK_REFINER, acct,
                                     scan_from_end=False)
    if r_label == -1:
        r_label, r_ev = p_label, p_ev
    return r_label, r_ev, acct


def run_A3(model, tok, row, seed):
    """Proposer + Adversary + Judge (MAIN METHOD)."""
    acct = _new_acct()
    p_label, p_ev, _, p_block = _proposer(model, tok, row, acct)
    adv = A.adversary_prompt(row['statement'], row['numbered_ruling'], p_block)
    a_label, a_ev, a_reason, _ = agent_turn(model, tok, adv, MAX_TOK_ADVERSARY,
                                            acct, scan_from_end=False)
    a_block = A.format_block("Adversary", a_label, a_ev, a_reason, C.TARGET_NAMES)
    transcript = p_block + "\n\n" + a_block
    j = A.judge_prompt(row['statement'], row['numbered_ruling'], transcript)
    j_label, j_ev, _, _ = agent_turn(model, tok, j, MAX_TOK_JUDGE, acct,
                                     scan_from_end=False)
    if j_label == -1:
        j_label, j_ev = p_label, p_ev
    return j_label, j_ev, acct


def run_A3R(model, tok, row, seed):
    """Proposer + Adversary + Proposer Rebuttal + Judge (A3 with rebuttal round).

    Same as A3 but adds one extra turn: the Proposer sees the Adversary's
    challenge and responds (defend or revise). The Judge then sees the full
    3-turn exchange (proposal, challenge, rebuttal) before deciding.
    This tests whether giving the Proposer a chance to defend reduces the
    Judge's tendency to side with the Adversary on borderline cases.
    """
    acct = _new_acct()
    p_label, p_ev, p_reason, p_block = _proposer(model, tok, row, acct)

    # Adversary challenges
    adv = A.adversary_prompt(row['statement'], row['numbered_ruling'], p_block)
    a_label, a_ev, a_reason, _ = agent_turn(model, tok, adv, MAX_TOK_ADVERSARY,
                                            acct, scan_from_end=False)
    a_block = A.format_block("Adversary", a_label, a_ev, a_reason, C.TARGET_NAMES)

    # Proposer rebuts
    reb = A.rebuttal_prompt(row['statement'], row['numbered_ruling'],
                            p_block, a_block)
    r_label, r_ev, r_reason, _ = agent_turn(model, tok, reb, MAX_TOK_REFINER,
                                            acct, scan_from_end=False)
    r_block = A.format_block("ProposerRebuttal", r_label, r_ev, r_reason,
                             C.TARGET_NAMES)

    # Judge decides based on full exchange
    transcript = p_block + "\n\n" + a_block + "\n\n" + r_block
    j = A.judge_prompt(row['statement'], row['numbered_ruling'], transcript)
    j_label, j_ev, _, _ = agent_turn(model, tok, j, MAX_TOK_JUDGE, acct,
                                     scan_from_end=False)
    if j_label == -1:
        j_label, j_ev = p_label, p_ev
    return j_label, j_ev, acct


def run_A3_b(model, tok, row, seed):
    """Proposer + Refiner + Judge (3-agent, no adversary).

    Tests whether self-revision + independent arbitration (without adversarial
    challenge) is sufficient. Compared to A3: replaces Adversary with Refiner.
    """
    acct = _new_acct()
    p_label, p_ev, _, p_block = _proposer(model, tok, row, acct)

    # Refiner revises Proposer's assessment
    ref = A.refiner_prompt(row['statement'], row['numbered_ruling'], p_block)
    r_label, r_ev, r_reason, _ = agent_turn(model, tok, ref, MAX_TOK_REFINER,
                                            acct, scan_from_end=False)
    r_block = A.format_block("Refiner", r_label, r_ev, r_reason, C.TARGET_NAMES)

    # Judge arbitrates between original and revised
    transcript = p_block + "\n\n" + r_block
    j = A.judge_prompt(row['statement'], row['numbered_ruling'], transcript)
    j_label, j_ev, _, _ = agent_turn(model, tok, j, MAX_TOK_JUDGE, acct,
                                     scan_from_end=False)
    if j_label == -1:
        j_label, j_ev = p_label, p_ev
    return j_label, j_ev, acct


def run_A3_c(model, tok, row, seed):
    """Proposer + Adversary + Synthesis Refiner (3-agent, no independent Judge).

    Tests whether adversarial challenge + neutral synthesis (without an
    independent judge) is sufficient. The Refiner sees both Proposer and
    Adversary and synthesizes a final verdict.
    """
    acct = _new_acct()
    p_label, p_ev, _, p_block = _proposer(model, tok, row, acct)

    # Adversary challenges
    adv = A.adversary_prompt(row['statement'], row['numbered_ruling'], p_block)
    a_label, a_ev, a_reason, _ = agent_turn(model, tok, adv, MAX_TOK_ADVERSARY,
                                            acct, scan_from_end=False)
    a_block = A.format_block("Adversary", a_label, a_ev, a_reason, C.TARGET_NAMES)

    # Synthesis Refiner integrates both viewpoints (no independent Judge)
    transcript = p_block + "\n\n" + a_block
    syn = A.synthesis_refiner_prompt(row['statement'], row['numbered_ruling'],
                                     transcript)
    s_label, s_ev, _, _ = agent_turn(model, tok, syn, MAX_TOK_REFINER, acct,
                                     scan_from_end=False)
    if s_label == -1:
        s_label, s_ev = p_label, p_ev
    return s_label, s_ev, acct


def run_A4_b(model, tok, row, seed):
    """Proposer + Adversary + Synthesis Refiner + Judge (4-agent).

    Compared to A4 (two specialised adversaries + Judge), A4-b uses one general
    adversary, then a Refiner that synthesizes the debate, then a Judge that
    makes the final call. Tests "challenge + synthesize + arbitrate" vs
    "multi-dimensional challenge + arbitrate".
    """
    acct = _new_acct()
    p_label, p_ev, _, p_block = _proposer(model, tok, row, acct)

    # Adversary challenges
    adv = A.adversary_prompt(row['statement'], row['numbered_ruling'], p_block)
    a_label, a_ev, a_reason, _ = agent_turn(model, tok, adv, MAX_TOK_ADVERSARY,
                                            acct, scan_from_end=False)
    a_block = A.format_block("Adversary", a_label, a_ev, a_reason, C.TARGET_NAMES)

    # Synthesis Refiner integrates
    debate = p_block + "\n\n" + a_block
    syn = A.synthesis_refiner_prompt(row['statement'], row['numbered_ruling'], debate)
    s_label, s_ev, s_reason, _ = agent_turn(model, tok, syn, MAX_TOK_REFINER,
                                            acct, scan_from_end=False)
    s_block = A.format_block("Synthesizer", s_label, s_ev, s_reason, C.TARGET_NAMES)

    # Judge makes final decision seeing the full chain
    transcript = p_block + "\n\n" + a_block + "\n\n" + s_block
    j = A.judge_prompt(row['statement'], row['numbered_ruling'], transcript)
    j_label, j_ev, _, _ = agent_turn(model, tok, j, MAX_TOK_JUDGE, acct,
                                     scan_from_end=False)
    if j_label == -1:
        j_label, j_ev = p_label, p_ev
    return j_label, j_ev, acct


def run_A4(model, tok, row, seed):
    """Proposer + Evidence-Adversary + Logic-Adversary + Judge."""
    acct = _new_acct()
    p_label, p_ev, _, p_block = _proposer(model, tok, row, acct)

    ev_adv = A.evidence_adversary_prompt(row['statement'],
                                         row['numbered_ruling'], p_block)
    ea_label, ea_ev, ea_reason, _ = agent_turn(model, tok, ev_adv,
                                               MAX_TOK_ADVERSARY, acct,
                                               scan_from_end=False)
    ea_block = A.format_block("EvidenceAdversary", ea_label, ea_ev, ea_reason,
                              C.TARGET_NAMES)

    lg_adv = A.logic_adversary_prompt(row['statement'],
                                      row['numbered_ruling'], p_block)
    la_label, la_ev, la_reason, _ = agent_turn(model, tok, lg_adv,
                                               MAX_TOK_ADVERSARY, acct,
                                               scan_from_end=False)
    la_block = A.format_block("LogicAdversary", la_label, la_ev, la_reason,
                              C.TARGET_NAMES)

    transcript = p_block + "\n\n" + ea_block + "\n\n" + la_block
    j = A.judge_prompt(row['statement'], row['numbered_ruling'], transcript)
    j_label, j_ev, _, _ = agent_turn(model, tok, j, MAX_TOK_JUDGE, acct,
                                     scan_from_end=False)
    if j_label == -1:
        j_label, j_ev = p_label, p_ev
    return j_label, j_ev, acct


def run_SC3(model, tok, row, seed, sc_k=3):
    """Self-Consistency: sample the SAME P2 proposer sc_k times, majority vote.

    Cost control: isolates whether A3's gains come from adversarial structure
    or merely from spending more compute (multiple samples). Uses temperature
    sampling with per-sample seeds derived from `seed`.
    """
    import torch
    acct = _new_acct()
    votes = []
    ev_by_label = {0: [], 1: [], 2: []}
    p = A.proposer_prompt(row['statement'], row['numbered_ruling'])
    for k in range(sc_k):
        torch.manual_seed(1000 * seed + k)
        label, ev, _, _ = agent_turn(model, tok, p, MAX_TOK_PROPOSER, acct,
                                     do_sample=True, temperature=0.7,
                                     scan_from_end=False)
        if label != -1:
            votes.append(label)
            ev_by_label[label].append(ev)
    if not votes:
        return -1, set(), acct
    # Majority vote; ties broken by the majority class (False=2) for consistency
    counts = {l: votes.count(l) for l in set(votes)}
    top = max(counts.values())
    winners = [l for l, c in counts.items() if c == top]
    final = 2 if 2 in winners else sorted(winners)[0]
    # Evidence: union of citations from the winning-label samples
    ev_union = set()
    for e in ev_by_label[final]:
        ev_union |= e
    return final, ev_union, acct


HANDLERS = {
    'S0': run_S0, 'A2-1': run_A2_1, 'A2-2': run_A2_2, 'A2-3': run_A2_3,
    'A3': run_A3, 'A3-b': run_A3_b, 'A3-c': run_A3_c,
    'A3R': run_A3R, 'A4': run_A4, 'A4-b': run_A4_b, 'SC-3': run_SC3,
}


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
def run_config(model, tok, test_data, config, seed, sc_k, max_samples):
    n = len(test_data) if max_samples is None else min(max_samples, len(test_data))
    handler = HANDLERS[config]
    print(f"\n{'#' * 66}\n# Config: {config}   seed={seed}   samples={n}\n{'#' * 66}")

    records = []
    t_start = time.time()
    for i in range(n):
        row = test_data[i]
        if config == 'SC-3':
            label, ev, acct = handler(model, tok, row, seed, sc_k=sc_k)
        else:
            label, ev, acct = handler(model, tok, row, seed)

        parsed_ok = (label != -1)
        pred = label if parsed_ok else 2  # default to majority class, honest reporting

        ev_p, ev_r, ev_f = C.evidence_prf_best_set(ev, row['gold_sets'])
        fever = C.fever_style_correct(pred, row['label'], ev, row['gold_sets'])

        rec = {
            'index': i,
            'article_id': row['article_id'],
            'true_label': row['label'],
            'pred_label': pred,
            'parsed_ok': parsed_ok,
            'pred_evidence': sorted(ev),
            'ev_prec': ev_p, 'ev_rec': ev_r, 'ev_f1': ev_f,
            'fever_ok': fever,
            'llm_calls': acct['llm_calls'],
            'prompt_tokens': acct['prompt_tokens'],
            'gen_tokens': acct['gen_tokens'],
            'latency_s': acct['latency_s'],
            'statement': row['statement'],
        }
        # A3-GT-DA attaches a game_log with strategy choices, judge scores,
        # winner, and (after run) offline payoffs for game-theoretic analysis.
        if 'game_log' in acct:
            rec['game_log'] = acct['game_log']
        records.append(rec)
        if (i + 1) % 10 == 0 or i == n - 1:
            el = time.time() - t_start
            print(f"  [{i+1}/{n}] {el:.0f}s elapsed, "
                  f"~{el / (i + 1) * (n - i - 1):.0f}s remaining")

    tag = f"{config} (seed {seed})"
    result = C.evaluate(records, tag)
    result['seed'] = seed
    result['config_id'] = config

    # Persist per-claim log for this config/seed. `tag` namespaces the output
    # files so two runs (e.g. different token budgets) started in the same
    # directory at the same time never overwrite each other's results.
    prefix = f'{RUN_TAG}_' if RUN_TAG else ''
    log_path = os.path.join(SCRIPT_DIR, 'results',
                            f'{prefix}records_{config}_seed{seed}.json')
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(C.to_native(records), f, indent=2, ensure_ascii=False)
    print(f"  Per-claim log -> {log_path}")
    return result


def main():
    global MAX_TOK_PROPOSER, MAX_TOK_ADVERSARY, MAX_TOK_REFINER, MAX_TOK_JUDGE, RUN_TAG
    ap = argparse.ArgumentParser(description="Multi-agent role-ablation runner")
    ap.add_argument('--config', type=str, default='A3',
                    choices=ALL_CONFIGS + ['all'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0],
                    help='One or more seeds (report mean +/- std across seeds)')
    ap.add_argument('--sc-k', type=int, default=3,
                    help='Number of samples for SC-3 self-consistency')
    ap.add_argument('--max-samples', type=int, default=None)
    ap.add_argument('--model', type=str, default=C.MODEL_NAME)
    ap.add_argument('--tag', type=str, default='',
                    help='Namespace prefix for output files in results/, e.g. '
                         '"pilot" or "safetok", so concurrent runs in the same '
                         'directory never overwrite each other (default: none)')
    ap.add_argument('--max-tok-proposer', type=int, default=MAX_TOK_PROPOSER,
                    help=f'Max new tokens for Proposer turns (default {MAX_TOK_PROPOSER})')
    ap.add_argument('--max-tok-adversary', type=int, default=MAX_TOK_ADVERSARY,
                    help=f'Max new tokens for Adversary/EvidenceAdv/LogicAdv turns (default {MAX_TOK_ADVERSARY})')
    ap.add_argument('--max-tok-refiner', type=int, default=MAX_TOK_REFINER,
                    help=f'Max new tokens for Refiner turns (default {MAX_TOK_REFINER})')
    ap.add_argument('--max-tok-judge', type=int, default=MAX_TOK_JUDGE,
                    help=f'Max new tokens for Judge turns (default {MAX_TOK_JUDGE})')
    args = ap.parse_args()

    # Apply CLI-provided token budgets (module-level globals used by every handler).
    MAX_TOK_PROPOSER = args.max_tok_proposer
    MAX_TOK_ADVERSARY = args.max_tok_adversary
    MAX_TOK_REFINER = args.max_tok_refiner
    MAX_TOK_JUDGE = args.max_tok_judge
    RUN_TAG = args.tag
    print(f"Token budgets: proposer={MAX_TOK_PROPOSER} adversary={MAX_TOK_ADVERSARY} "
          f"refiner={MAX_TOK_REFINER} judge={MAX_TOK_JUDGE}")
    print(f"Run tag: {RUN_TAG!r} (output files prefixed with this)")

    print("Loading test data...")
    test_data = C.load_test_data()
    dist = {C.TARGET_NAMES[i]: sum(1 for r in test_data if r['label'] == i)
            for i in range(3)}
    print(f"  Test samples: {len(test_data)}   distribution: {dist}")
    n_with_gold = sum(1 for r in test_data if r['gold_sets'])
    print(f"  Claims with gold evidence: {n_with_gold}/{len(test_data)}")

    # Gold evidence coverage after 600-word truncation.
    # FEVER-style joint score is only fully fair for claims where at least one
    # complete gold set is still visible after truncation.
    cov = C.gold_coverage_report(test_data)
    print(f"\n  Gold evidence coverage after truncation:")
    print(f"    Full coverage (>=1 complete gold set visible): "
          f"{cov['full_coverage_count']}/{cov['total']} "
          f"({cov['full_coverage_rate']:.1%})")
    print(f"    Partial only (all gold sets truncated):        "
          f"{cov['partial_only_count']}/{cov['total']} "
          f"({cov['partial_only_rate']:.1%})")
    print(f"    No gold annotation:                            "
          f"{cov['no_gold_count']}/{cov['total']} "
          f"({cov['no_gold_rate']:.1%})")
    if cov['partial_only_rate'] > 0.10:
        print("  WARNING: >10% of claims have all gold evidence truncated. "
              "FEVER-style joint score will be underestimated for these claims. "
              "Consider noting this limitation in the dissertation.")

    model, tok = C.load_model(args.model)

    configs = ALL_CONFIGS if args.config == 'all' else [args.config]
    all_results = []
    for config in configs:
        for seed in args.seeds:
            all_results.append(
                run_config(model, tok, test_data, config, seed,
                           args.sc_k, args.max_samples))

    # Summary (aggregated across seeds per config).
    print("\n\n" + "=" * 96)
    print("SUMMARY (mean over seeds)")
    print("=" * 96)
    header = (f"{'Config':<8} | {'MacroF1':<8} | {'Acc':<6} | {'Half-F1':<8} | "
              f"{'F->H':<5} | {'EvF1':<6} | {'FEVER':<6} | {'Calls':<6} | {'Tok/claim':<9}")
    print(header)
    print("-" * 96)

    by_config = {}
    for r in all_results:
        by_config.setdefault(r['config_id'], []).append(r)

    summary = {}
    for config in configs:
        rs = by_config[config]
        def m(k):
            return float(np.mean([x[k] for x in rs]))
        def s(k):
            return float(np.std([x[k] for x in rs]))
        tok_claim = m('prompt_tokens_per_claim') + m('gen_tokens_per_claim')
        print(f"{config:<8} | {m('macro_f1'):<8.4f} | {m('accuracy'):<6.3f} | "
              f"{m('f1_half'):<8.3f} | {m('false_to_half'):<5.1f} | "
              f"{m('evidence_f1'):<6.3f} | {m('fever_joint'):<6.3f} | "
              f"{m('llm_calls_per_claim'):<6.2f} | {tok_claim:<9.0f}")
        summary[config] = {
            'seeds': args.seeds,
            'macro_f1_mean': m('macro_f1'), 'macro_f1_std': s('macro_f1'),
            'accuracy_mean': m('accuracy'),
            'f1_half_mean': m('f1_half'),
            'false_to_half_mean': m('false_to_half'),
            'evidence_f1_mean': m('evidence_f1'),
            'fever_joint_mean': m('fever_joint'),
            'llm_calls_per_claim': m('llm_calls_per_claim'),
            'tokens_per_claim': tok_claim,
            'per_seed': rs,
        }
    print("-" * 96)
    print("Historical reference (exp2, original P2 protocol, plain-text ruling): "
          "Macro F1 = 0.7897, Acc = 0.860, F->H = 17")
    print("NOTE: S0 uses the new evidence-citation protocol and may differ from above.")
    print("=" * 96)

    prefix = f'{RUN_TAG}_' if RUN_TAG else ''
    out_path = os.path.join(SCRIPT_DIR, 'results', f'{prefix}summary.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(C.to_native({'model': args.model, 'summary': summary}),
                  f, indent=2, ensure_ascii=False)
    print(f"\nSummary saved to: {out_path}")


if __name__ == '__main__':
    main()
