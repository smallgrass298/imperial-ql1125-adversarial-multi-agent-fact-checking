"""Run item-level adversary diagnostics on a saved A3 rollout.

The analysis is read-only. Reference evidence and visible sentence indices are
loaded from each saved record so that the diagnostic uses the same evaluation
context as the original run.
"""

import argparse
import json
import math
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
NAMES = ['True', 'Half-True', 'False']

A3_MACRO, A3_EV_F1, A3_FEVER = 0.6863, 0.4845, 0.5450

DEFAULT = ROOT / 'hpc_results_v2_full_2026-07-23' / \
    'v2finaltest_test_records_A3.json'


def macro_f1(gold, pred):
    tot = 0.0
    for k in range(3):
        tp = sum(1 for g, p in zip(gold, pred) if g == k and p == k)
        fp = sum(1 for g, p in zip(gold, pred) if g != k and p == k)
        fn = sum(1 for g, p in zip(gold, pred) if g == k and p != k)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        tot += 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return tot / 3


def per_class(gold, pred):
    out = []
    for k in range(3):
        tp = sum(1 for g, p in zip(gold, pred) if g == k and p == k)
        fp = sum(1 for g, p in zip(gold, pred) if g != k and p == k)
        fn = sum(1 for g, p in zip(gold, pred) if g == k and p != k)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return out


def acc(gold, pred):
    return sum(1 for g, p in zip(gold, pred) if g == p) / len(gold)


def ev_prf(pred, gold_sets):
    if not gold_sets:
        return float('nan'), float('nan'), float('nan')
    best = (0.0, 0.0, 0.0)
    for g in gold_sets:
        if not g:
            continue
        inter = len(pred & g)
        p = inter / len(pred) if pred else 0.0
        r = inter / len(g) if g else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        if f > best[2]:
            best = (p, r, f)
    return best


def fever_ok(pl, tl, pred, gold_sets):
    if pl != tl:
        return False
    if not gold_sets:
        return True
    return any(g and g.issubset(pred) for g in gold_sets)


def nanmean(xs):
    xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float('nan')


def r_actual(r):
    return r['actual']


def r_p_only(r):
    return r['p'] if r['p'] != -1 else 2


def r_judge_only(r):
    return r['j'] if r['j'] != -1 else r_p_only(r)


def r_strict_half(r):
    p, a = r['p'], r['a']
    if p == -1:
        return a if a != -1 else 2
    if a == -1:
        return p
    if {p, a} == {0, 2}:
        return 1
    if p == a:
        return p
    if p == 1:
        return a
    if a == 1:
        return p
    return p


def r_and_gate(r):
    p, a = r['p'], r['a']
    if p == -1 or a == -1:
        return p if p != -1 else (a if a != -1 else 2)
    if p == 0 and a == 0:
        return 0
    if p == 2 or a == 2:
        return 2
    return 1


def r_majority(r):
    v = [x for x in (r['p'], r['a'], r['j']) if x != -1]
    if not v:
        return 2
    c = {x: v.count(x) for x in set(v)}
    top = max(c.values())
    w = [x for x, k in c.items() if k == top]
    return w[0] if top >= 2 and len(w) == 1 else r_p_only(r)


def r_oneway(r):
    p, a = r['p'], r['a']
    if p == -1:
        return a if a != -1 else 2
    return a if (p == 1 and a in (0, 2)) else p


def r_oneway_judge(r):
    p, a, j = r['p'], r['a'], r['j']
    if p == -1:
        return a if a != -1 else 2
    return a if (p == 1 and a in (0, 2) and j == a) else p


def r_a_when_disagree(r):
    p, a = r['p'], r['a']
    if p == -1:
        return a if a != -1 else 2
    return a if a != -1 else p


def r_judge_if_disagree(r):
    p, a, j = r['p'], r['a'], r['j']
    if p == -1:
        return a if a != -1 else 2
    if a == p:
        return p
    return j if j != -1 else p


RULES = [
    ("actual output", r_actual),
    ("P-only", r_p_only),
    ("judge-only", r_judge_only),
    ("majority-vote", r_majority),
    ("strict-half", r_strict_half),
    ("and-gate", r_and_gate),
    ("oneway-gate", r_oneway),
    ("oneway+judge", r_oneway_judge),
    ("A on disagreement", r_a_when_disagree),
    ("Judge on disagreement", r_judge_if_disagree),
]


def load(path):
    with open(path, encoding='utf-8') as f:
        recs = json.load(f)
    rows = []
    for r in recs:
        rows.append({
            'gold': r['true_label'],
            'actual': r['pred_label'],
            'p': r['proposer'].get('label', -1),
            'a': r['adversary'].get('label', -1),
            'j': r['judge'].get('label', -1),
            'p_ev': set(r['proposer'].get('evidence') or []),
            'a_ev': set(r['adversary'].get('evidence') or []),
            'j_ev': set(r['judge'].get('evidence') or []),
            'actual_ev': set(r.get('pred_evidence') or []),
            'gold_sets': [set(g) for g in (r.get('gold_evidence_sets') or [])],
            'kept': set(r.get('visible_evidence_indices') or []),
            'events': r.get('events') or {},
        })
    return rows


def expand(ev, kept, radius):
    if radius <= 0:
        return set(ev)
    out = set(ev)
    for i in ev:
        for d in range(1, radius + 1):
            if i - d in kept:
                out.add(i - d)
            if i + d in kept:
                out.add(i + d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', type=str, default=str(DEFAULT))
    args = ap.parse_args()
    path = Path(args.records)
    if not path.is_absolute():
        path = (PACKAGE / args.records).resolve()
    if not path.exists():
        print(f"File not found: {path}")
        return

    rows = load(path)
    gold = [r['gold'] for r in rows]
    n = len(rows)
    print(f"\nData: {path.name}   samples: {n}")
    print(f"Gold distribution: {({NAMES[k]: gold.count(k) for k in range(3)})}")

    print("\n" + "=" * 78)
    print("  (1) Individual-agent performance")
    print("=" * 78)
    print(f"{'Source':<16}{'Acc':>8}{'MacroF1':>9}{'True':>7}{'Half':>7}"
          f"{'False':>7}{'EvF1':>8}{'Mean refs':>10}")
    for key, ek, lab in [('p', 'p_ev', 'P (Proposer)'),
                         ('a', 'a_ev', 'A (Adversary)'),
                         ('j', 'j_ev', 'Judge')]:
        pred = [r[key] if r[key] != -1 else 2 for r in rows]
        f = per_class(gold, pred)
        evf = nanmean([ev_prf(r[ek], r['gold_sets'])[2] for r in rows])
        sz = sum(len(r[ek]) for r in rows) / n
        print(f"{lab:<16}{acc(gold, pred):>8.4f}{macro_f1(gold, pred):>9.4f}"
              f"{f[0]:>7.3f}{f[1]:>7.3f}{f[2]:>7.3f}{evf:>8.4f}{sz:>7.1f}")

    print("\n" + "=" * 78)
    print("  (2) Gold-free label rules")
    print("=" * 78)
    p_m = macro_f1(gold, [r_p_only(r) for r in rows])
    print(f"{'Rule':<22}{'Acc':>8}{'MacroF1':>9}{'vs A3':>9}"
          f"{'vs P-only':>10}{'Changes':>8}")
    best = None
    for lab, fn in RULES:
        pred = [fn(r) for r in rows]
        m = macro_f1(gold, pred)
        nd = sum(1 for r, q in zip(rows, pred) if q != r_p_only(r))
        mk = "  <-- above P-only" if m > p_m + 1e-9 else ""
        print(f"{lab:<22}{acc(gold, pred):>8.4f}{m:>9.4f}"
              f"{m - A3_MACRO:>+9.4f}{m - p_m:>+10.4f}{nd:>6}{mk}")
        if best is None or m > best[1]:
            best = (lab, m)
    print(f"\nA3 output MacroF1 = {A3_MACRO:.4f}   P-only = {p_m:.4f}")
    print(f"Best rule: {best[0]}  {best[1]:.4f} "
          f"({best[1] - A3_MACRO:+.4f} vs A3, {best[1] - p_m:+.4f} vs P-only)")

    print("\n" + "=" * 78)
    print("  (3) Oracle upper bounds (gold-based diagnostic)")
    print("=" * 78)
    print(f"{'Candidate source':<20}{'Coverage':>10}{'MacroF1 bound':>15}")
    for srcs, lab in [(['p'], 'P only'), (['p', 'a'], 'P or A'),
                      (['p', 'a', 'j'], 'P, A or Judge')]:
        cov = sum(1 for r in rows
                  if r['gold'] in [r[s] for s in srcs if r[s] != -1]) / n
        pred = [r['gold'] if r['gold'] in [r[s] for s in srcs if r[s] != -1]
                else r_p_only(r) for r in rows]
        print(f"{lab:<20}{cov:>10.1%}{macro_f1(gold, pred):>13.4f}")

    pw = [r for r in rows if r['p'] != r['gold']]
    pr_ = [r for r in rows if r['p'] == r['gold']]
    if pw:
        a_ok = sum(1 for r in pw if r['a'] == r['gold'])
        j_ok = sum(1 for r in pw if r['j'] == r['gold'])
        a_bad = sum(1 for r in pr_ if r['a'] != r['gold'])
        print(f"\nP wrong on {len(pw)}: A correct on {a_ok} ({a_ok/len(pw):.1%}); "
              f"Judge correct on {j_ok} ({j_ok/len(pw):.1%})")
        print(f"P correct on {len(pr_)}: A wrong on {a_bad} ({a_bad/len(pr_):.1%})")
        print(f"Always follow A on disagreement: {a_ok} rescued, {a_bad} damaged, "
              f"net {a_ok - a_bad:+d}")

    print("\n" + "=" * 78)
    print("  (4) Evidence aggregation with P's label fixed")
    print("=" * 78)
    print(f"{'Strategy':<20}{'Ev-P':>8}{'Ev-R':>8}{'Ev-F1':>8}{'vs A3':>9}"
          f"{'FEVER':>8}{'vs A3':>9}{'Mean refs':>10}")
    strat = [
        ("actual", lambda r: r['actual_ev'], True),
        ("P", lambda r: r['p_ev'], False),
        ("A", lambda r: r['a_ev'], False),
        ("Judge", lambda r: r['j_ev'], False),
        ("P∩A", lambda r: r['p_ev'] & r['a_ev'], False),
        ("P∪A", lambda r: r['p_ev'] | r['a_ev'], False),
        ("P∪A∪J", lambda r: r['p_ev'] | r['a_ev'] | r['j_ev'], False),
        ("P∪A∪J+window1",
         lambda r: expand(r['p_ev'] | r['a_ev'] | r['j_ev'], r['kept'], 1),
         False),
        ("P∪A∪J+window2",
         lambda r: expand(r['p_ev'] | r['a_ev'] | r['j_ev'], r['kept'], 2),
         False),
        ("all-visible bound", lambda r: set(r['kept']), False),
    ]
    for lab, sel, use_actual in strat:
        ps, rs, fs, fv, sz = [], [], [], [], []
        for r in rows:
            ev = sel(r)
            a_, b_, c_ = ev_prf(ev, r['gold_sets'])
            ps.append(a_)
            rs.append(b_)
            fs.append(c_)
            lbl = r['actual'] if use_actual else r_p_only(r)
            fv.append(1.0 if fever_ok(lbl, r['gold'], ev, r['gold_sets'])
                      else 0.0)
            sz.append(len(ev))
        f1, fev = nanmean(fs), sum(fv) / len(fv)
        mk = ""
        if f1 > A3_EV_F1 and fev > A3_FEVER:
            mk = "  <== both above A3"
        elif fev > A3_FEVER:
            mk = "  <- FEVER above A3"
        elif f1 > A3_EV_F1:
            mk = "  <- EvF1 above A3"
        print(f"{lab:<18}{nanmean(ps):>8.4f}{nanmean(rs):>8.4f}{f1:>8.4f}"
              f"{f1 - A3_EV_F1:>+9.4f}{fev:>8.4f}{fev - A3_FEVER:>+9.4f}"
              f"{sum(sz)/len(sz):>7.1f}{mk}")

    print("\n" + "=" * 78)
    print("  (5) P/A error dependence")
    print("=" * 78)
    bw = sum(1 for r in rows if r['p'] != r['gold'] and r['a'] != r['gold'])
    op = sum(1 for r in rows if r['p'] != r['gold'] and r['a'] == r['gold'])
    oa = sum(1 for r in rows if r['p'] == r['gold'] and r['a'] != r['gold'])
    bo = n - bw - op - oa
    print(f"{'':<12}{'A correct':>10}{'A wrong':>10}")
    print(f"{'P correct':<12}{bo:>10}{oa:>10}")
    print(f"{'P wrong':<12}{op:>10}{bw:>10}")
    pe, ae = (op + bw) / n, (oa + bw) / n
    print(f"\nP error rate={pe:.3f}  A error rate={ae:.3f}  joint error={bw/n:.3f}  "
          f"independence expectation={pe*ae:.3f}")
    if pe * ae > 0:
        print(f"Observed/independent = {(bw/n)/(pe*ae):.2f}x")

    if rows[0]['events']:
        print("\n" + "=" * 78)
        print("  (6) Annotated game events")
        print("=" * 78)
        for k in ['confirm', 'challenge', 'valid_correction',
                  'correct_confirmation', 'baseless_challenge', 'missed_error',
                  'ineffective_challenge', 'judge_flip', 'beneficial_flip',
                  'harmful_flip']:
            print(f"  {k:<26}{sum(1 for r in rows if r['events'].get(k)):>4}")
    print()


if __name__ == '__main__':
    main()
