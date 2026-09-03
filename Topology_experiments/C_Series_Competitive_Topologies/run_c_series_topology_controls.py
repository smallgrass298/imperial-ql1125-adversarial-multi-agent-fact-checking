"""
C-series competitive topology-control experiment runner.
=====================================================================

Nine FULLY-DESIGNED collaboration paradigms, three at each agent count, so the
effect of scale (2 vs 3 vs 4 agents) is measured fairly -- each scale gets its
best shot rather than being represented by ablation variants.

Configurations (implemented in topology_agents.py):
  2-agent:
    C2-1  Proposer + Judge               (2 calls)
    C2-2  Proposer + Verifier            (2 calls)
    C2-3  Dual-Proposer consensus        (3 calls: P, P2, reconcile)
  3-agent:
    C3-1  Proposer + Adversary + Judge   (3 calls)
    C3-2  Proposer + Verifier + Judge    (3 calls)
    C3-3  Proposer + Critic + Reviser    (3 calls)
  4-agent:
    C4-1  Proposer + EvidenceAdv + LogicAdv + Judge  (4 calls)  [reuses A4 idea]
    C4-2  Proposer + Adversary + Verifier + Judge    (4 calls)
    C4-3  Dual-Proposer + Adversary + Judge          (4 calls)

Also runs S0 (single-agent control) for the 1-agent point on the curve.

Usage:
  python run_c_series_topology_controls.py --config all --seeds 0 --tag comp
  python run_c_series_topology_controls.py --config C3-2 --max-samples 30
"""

import os
import json
import time
import argparse
import numpy as np

import common as C
import topology_agents as A

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MAX_TOK_PROPOSER = 220
MAX_TOK_ADVERSARY = 260
MAX_TOK_REFINER = 260
MAX_TOK_JUDGE = 260

ALL_CONFIGS = ['S0',
               'C2-1', 'C2-2', 'C2-3',
               'C3-1', 'C3-2', 'C3-3',
               'C4-1', 'C4-2', 'C4-3']

RUN_TAG = ''


# --------------------------------------------------------------------------------------
# One agent turn -> (label, evidence_idxs, reason, raw_text) + accounting
# --------------------------------------------------------------------------------------
def agent_turn(model, tok, user_msg, max_tokens, acct,
               do_sample=False, temperature=1.0):
    t0 = time.time()
    text, ptok, gtok = C.generate(
        model, tok, A.SYSTEM_MSG, [{"role": "user", "content": user_msg}],
        max_new_tokens=max_tokens, do_sample=do_sample, temperature=temperature)
    acct['llm_calls'] += 1
    acct['prompt_tokens'] += ptok
    acct['gen_tokens'] += gtok
    acct['latency_s'] += time.time() - t0
    label = C.parse_label(text, scan_from_end=False)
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


def _proposer(model, tok, row, acct):
    p = A.proposer_prompt(row['statement'], row['numbered_ruling'])
    label, ev, reason, _ = agent_turn(model, tok, p, MAX_TOK_PROPOSER, acct)
    block = A.format_block("Proposer", label, ev, reason, C.TARGET_NAMES)
    return label, ev, reason, block


def _proposer2(model, tok, row, acct):
    p = A.proposer_prompt_v2(row['statement'], row['numbered_ruling'])
    label, ev, reason, _ = agent_turn(model, tok, p, MAX_TOK_PROPOSER, acct)
    block = A.format_block("Expert2", label, ev, reason, C.TARGET_NAMES)
    return label, ev, reason, block


# --------------------------------------------------------------------------------------
# 1-agent control
# --------------------------------------------------------------------------------------
def run_S0(model, tok, row, seed):
    acct = _new_acct()
    label, ev, _, _ = agent_turn(
        model, tok, A.proposer_prompt(row['statement'], row['numbered_ruling']),
        MAX_TOK_PROPOSER, acct)
    return label, ev, acct


# --------------------------------------------------------------------------------------
# 2-agent paradigms
# --------------------------------------------------------------------------------------
def run_C2_1(model, tok, row, seed):
    """Proposer + Judge (independent arbitration)."""
    acct = _new_acct()
    p_label, p_ev, _, p_block = _proposer(model, tok, row, acct)
    j = A.judge_prompt(row['statement'], row['numbered_ruling'], p_block)
    j_label, j_ev, _, _ = agent_turn(model, tok, j, MAX_TOK_JUDGE, acct)
    if j_label == -1:
        j_label, j_ev = p_label, p_ev
    return j_label, j_ev, acct


def run_C2_2(model, tok, row, seed):
    """Proposer + Verifier (constructive evidence checking; Verifier decides)."""
    acct = _new_acct()
    p_label, p_ev, _, p_block = _proposer(model, tok, row, acct)
    v = A.verifier_prompt(row['statement'], row['numbered_ruling'], p_block)
    v_label, v_ev, _, _ = agent_turn(model, tok, v, MAX_TOK_REFINER, acct)
    if v_label == -1:
        v_label, v_ev = p_label, p_ev
    return v_label, v_ev, acct


def run_C2_3(model, tok, row, seed):
    """Dual-Proposer consensus: two independent experts, then reconcile."""
    acct = _new_acct()
    e1_label, e1_ev, _, e1_block = _proposer(model, tok, row, acct)
    e2_label, e2_ev, _, e2_block = _proposer2(model, tok, row, acct)
    con = A.consensus_prompt(row['statement'], row['numbered_ruling'],
                             e1_block, e2_block)
    c_label, c_ev, _, _ = agent_turn(model, tok, con, MAX_TOK_JUDGE, acct)
    if c_label == -1:
        c_label, c_ev = e1_label, e1_ev
    return c_label, c_ev, acct


# --------------------------------------------------------------------------------------
# 3-agent paradigms
# --------------------------------------------------------------------------------------
def run_C3_1(model, tok, row, seed):
    """Proposer + Adversary + Judge (adversarial debate -> arbiter)."""
    acct = _new_acct()
    p_label, p_ev, _, p_block = _proposer(model, tok, row, acct)
    adv = A.adversary_prompt(row['statement'], row['numbered_ruling'], p_block)
    a_label, a_ev, a_reason, _ = agent_turn(model, tok, adv, MAX_TOK_ADVERSARY, acct)
    a_block = A.format_block("Adversary", a_label, a_ev, a_reason, C.TARGET_NAMES)
    j = A.judge_prompt(row['statement'], row['numbered_ruling'],
                       p_block + "\n\n" + a_block)
    j_label, j_ev, _, _ = agent_turn(model, tok, j, MAX_TOK_JUDGE, acct)
    if j_label == -1:
        j_label, j_ev = p_label, p_ev
    return j_label, j_ev, acct


def run_C3_2(model, tok, row, seed):
    """Proposer + Verifier + Judge (constructive check -> arbiter)."""
    acct = _new_acct()
    p_label, p_ev, _, p_block = _proposer(model, tok, row, acct)
    v = A.verifier_prompt(row['statement'], row['numbered_ruling'], p_block)
    v_label, v_ev, v_reason, _ = agent_turn(model, tok, v, MAX_TOK_REFINER, acct)
    v_block = A.format_block("Verifier", v_label, v_ev, v_reason, C.TARGET_NAMES)
    j = A.judge_prompt(row['statement'], row['numbered_ruling'],
                       p_block + "\n\n" + v_block)
    j_label, j_ev, _, _ = agent_turn(model, tok, j, MAX_TOK_JUDGE, acct)
    if j_label == -1:
        j_label, j_ev = p_label, p_ev
    return j_label, j_ev, acct


def run_C3_3(model, tok, row, seed):
    """Proposer + Critic + Reviser (iterative constructive improvement)."""
    acct = _new_acct()
    p_label, p_ev, _, p_block = _proposer(model, tok, row, acct)
    crit = A.critic_prompt(row['statement'], row['numbered_ruling'], p_block)
    c_label, c_ev, c_reason, _ = agent_turn(model, tok, crit, MAX_TOK_ADVERSARY, acct)
    c_block = A.format_block("Critic", c_label, c_ev, c_reason, C.TARGET_NAMES)
    rev = A.reviser_prompt(row['statement'], row['numbered_ruling'],
                           p_block, c_block)
    r_label, r_ev, _, _ = agent_turn(model, tok, rev, MAX_TOK_REFINER, acct)
    if r_label == -1:
        r_label, r_ev = p_label, p_ev
    return r_label, r_ev, acct


# --------------------------------------------------------------------------------------
# 4-agent paradigms
# --------------------------------------------------------------------------------------
def run_C4_1(model, tok, row, seed):
    """Proposer + Evidence-Adversary + Logic-Adversary + Judge.

    Uses the dedicated evidence_adversary_prompt / logic_adversary_prompt (kept
    byte-identical to ../multiagent A4), so C4-1 is a faithful reproduction of
    A4 rather than an approximation."""
    acct = _new_acct()
    p_label, p_ev, _, p_block = _proposer(model, tok, row, acct)

    ea = A.evidence_adversary_prompt(row['statement'], row['numbered_ruling'], p_block)
    ea_label, ea_ev, ea_reason, _ = agent_turn(model, tok, ea, MAX_TOK_ADVERSARY, acct)
    ea_block = A.format_block("EvidenceAdversary", ea_label, ea_ev, ea_reason, C.TARGET_NAMES)

    la = A.logic_adversary_prompt(row['statement'], row['numbered_ruling'], p_block)
    la_label, la_ev, la_reason, _ = agent_turn(model, tok, la, MAX_TOK_ADVERSARY, acct)
    la_block = A.format_block("LogicAdversary", la_label, la_ev, la_reason, C.TARGET_NAMES)

    j = A.judge_prompt(row['statement'], row['numbered_ruling'],
                       p_block + "\n\n" + ea_block + "\n\n" + la_block)
    j_label, j_ev, _, _ = agent_turn(model, tok, j, MAX_TOK_JUDGE, acct)
    if j_label == -1:
        j_label, j_ev = p_label, p_ev
    return j_label, j_ev, acct


def run_C4_2(model, tok, row, seed):
    """Proposer + Adversary + Verifier + Judge (challenge + constructive check)."""
    acct = _new_acct()
    p_label, p_ev, _, p_block = _proposer(model, tok, row, acct)

    adv = A.adversary_prompt(row['statement'], row['numbered_ruling'], p_block)
    a_label, a_ev, a_reason, _ = agent_turn(model, tok, adv, MAX_TOK_ADVERSARY, acct)
    a_block = A.format_block("Adversary", a_label, a_ev, a_reason, C.TARGET_NAMES)

    v = A.verifier_prompt(row['statement'], row['numbered_ruling'], p_block)
    v_label, v_ev, v_reason, _ = agent_turn(model, tok, v, MAX_TOK_REFINER, acct)
    v_block = A.format_block("Verifier", v_label, v_ev, v_reason, C.TARGET_NAMES)

    j = A.judge_prompt(row['statement'], row['numbered_ruling'],
                       p_block + "\n\n" + a_block + "\n\n" + v_block)
    j_label, j_ev, _, _ = agent_turn(model, tok, j, MAX_TOK_JUDGE, acct)
    if j_label == -1:
        j_label, j_ev = p_label, p_ev
    return j_label, j_ev, acct


def run_C4_3(model, tok, row, seed):
    """Dual-Proposer + Adversary + Judge (panel + challenge -> arbiter)."""
    acct = _new_acct()
    e1_label, e1_ev, _, e1_block = _proposer(model, tok, row, acct)
    e2_label, e2_ev, _, e2_block = _proposer2(model, tok, row, acct)

    # Adversary challenges the panel (sees both experts)
    panel = e1_block + "\n\n" + e2_block
    adv = A.adversary_prompt(row['statement'], row['numbered_ruling'], panel)
    a_label, a_ev, a_reason, _ = agent_turn(model, tok, adv, MAX_TOK_ADVERSARY, acct)
    a_block = A.format_block("Adversary", a_label, a_ev, a_reason, C.TARGET_NAMES)

    j = A.judge_prompt(row['statement'], row['numbered_ruling'],
                       panel + "\n\n" + a_block)
    j_label, j_ev, _, _ = agent_turn(model, tok, j, MAX_TOK_JUDGE, acct)
    if j_label == -1:
        j_label, j_ev = e1_label, e1_ev
    return j_label, j_ev, acct


HANDLERS = {
    'S0': run_S0,
    'C2-1': run_C2_1, 'C2-2': run_C2_2, 'C2-3': run_C2_3,
    'C3-1': run_C3_1, 'C3-2': run_C3_2, 'C3-3': run_C3_3,
    'C4-1': run_C4_1, 'C4-2': run_C4_2, 'C4-3': run_C4_3,
}


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
def run_config(model, tok, test_data, config, seed, max_samples):
    n = len(test_data) if max_samples is None else min(max_samples, len(test_data))
    handler = HANDLERS[config]
    print(f"\n{'#' * 66}\n# Config: {config}   seed={seed}   samples={n}\n{'#' * 66}")

    records = []
    t_start = time.time()
    for i in range(n):
        row = test_data[i]
        label, ev, acct = handler(model, tok, row, seed)
        parsed_ok = (label != -1)
        pred = label if parsed_ok else 2  # default to majority class

        ev_p, ev_r, ev_f = C.evidence_prf_best_set(ev, row['gold_sets'])
        fever = C.fever_style_correct(pred, row['label'], ev, row['gold_sets'])

        records.append({
            'index': i, 'article_id': row['article_id'],
            'true_label': row['label'], 'pred_label': pred, 'parsed_ok': parsed_ok,
            'pred_evidence': sorted(ev),
            'ev_prec': ev_p, 'ev_rec': ev_r, 'ev_f1': ev_f, 'fever_ok': fever,
            'llm_calls': acct['llm_calls'], 'prompt_tokens': acct['prompt_tokens'],
            'gen_tokens': acct['gen_tokens'], 'latency_s': acct['latency_s'],
            'statement': row['statement'],
        })
        if (i + 1) % 20 == 0:
            el = time.time() - t_start
            print(f"  [{i+1}/{n}] {el:.0f}s elapsed, "
                  f"~{el / (i + 1) * (n - i - 1):.0f}s remaining")

    result = C.evaluate(records, f"{config} (seed {seed})")
    result['seed'] = seed
    result['config_id'] = config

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
    ap = argparse.ArgumentParser(description="Competitive multi-agent comparison")
    ap.add_argument('--config', type=str, default='all',
                    choices=ALL_CONFIGS + ['all'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--max-samples', type=int, default=None)
    ap.add_argument('--model', type=str, default=C.MODEL_NAME)
    ap.add_argument('--tag', type=str, default='')
    ap.add_argument('--max-tok-proposer', type=int, default=MAX_TOK_PROPOSER)
    ap.add_argument('--max-tok-adversary', type=int, default=MAX_TOK_ADVERSARY)
    ap.add_argument('--max-tok-refiner', type=int, default=MAX_TOK_REFINER)
    ap.add_argument('--max-tok-judge', type=int, default=MAX_TOK_JUDGE)
    args = ap.parse_args()

    MAX_TOK_PROPOSER = args.max_tok_proposer
    MAX_TOK_ADVERSARY = args.max_tok_adversary
    MAX_TOK_REFINER = args.max_tok_refiner
    MAX_TOK_JUDGE = args.max_tok_judge
    RUN_TAG = args.tag
    print(f"Token budgets: proposer={MAX_TOK_PROPOSER} adversary={MAX_TOK_ADVERSARY} "
          f"refiner={MAX_TOK_REFINER} judge={MAX_TOK_JUDGE}")
    print(f"Run tag: {RUN_TAG!r}")

    print("Loading test data...")
    test_data = C.load_test_data()
    dist = {C.TARGET_NAMES[i]: sum(1 for r in test_data if r['label'] == i)
            for i in range(3)}
    print(f"  Test samples: {len(test_data)}   distribution: {dist}")

    model, tok = C.load_model(args.model)

    configs = ALL_CONFIGS if args.config == 'all' else [args.config]
    all_results = []
    for config in configs:
        for seed in args.seeds:
            all_results.append(
                run_config(model, tok, test_data, config, seed, args.max_samples))

    # Summary grouped by agent count.
    print("\n\n" + "=" * 100)
    print("SUMMARY (competitive comparison)")
    print("=" * 100)
    header = (f"{'Config':<8} | {'MacroF1':<8} | {'Acc':<6} | {'Half-F1':<8} | "
              f"{'True-F1':<8} | {'F->H':<5} | {'EvF1':<6} | {'FEVER':<6} | "
              f"{'Calls':<6} | {'Tok/claim':<9}")
    print(header)
    print("-" * 100)

    summary = {}
    for r in all_results:
        cfg = r['config_id']
        tok_claim = r['prompt_tokens_per_claim'] + r['gen_tokens_per_claim']
        print(f"{cfg:<8} | {r['macro_f1']:<8.4f} | {r['accuracy']:<6.3f} | "
              f"{r['f1_half']:<8.3f} | {r['f1_true']:<8.3f} | "
              f"{r['false_to_half']:<5d} | {r['evidence_f1']:<6.3f} | "
              f"{r['fever_joint']:<6.3f} | {r['llm_calls_per_claim']:<6.2f} | "
              f"{tok_claim:<9.0f}")
        summary[cfg] = r
    print("=" * 100)

    prefix = f'{RUN_TAG}_' if RUN_TAG else ''
    out_path = os.path.join(SCRIPT_DIR, 'results', f'{prefix}summary.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(C.to_native({'model': args.model, 'summary': summary}),
                  f, indent=2, ensure_ascii=False)
    print(f"\nSummary saved to: {out_path}")


if __name__ == '__main__':
    main()
