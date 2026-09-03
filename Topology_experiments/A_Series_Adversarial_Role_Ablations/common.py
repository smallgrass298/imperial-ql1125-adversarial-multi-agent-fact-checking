"""
Shared utilities for the multi-agent fact-checking experiments.
================================================================

This module centralises everything that must stay IDENTICAL across the
single-agent baseline (S0) and every multi-agent configuration (A2-*, A3, A4,
SC-3), so that the only variable changing between runs is the agent topology.

It reuses the exact conventions of the strongest single-agent baseline
(exp2 P2, Macro F1 = 0.7897):
  - Model:   meta-llama/Llama-3.1-8B-Instruct, FP16, greedy decoding
  - Label:   official annotated_label (3-class: True / Half-True / False)
  - Input:   statement + ruling (verdict sentences filtered, <= 600 words)
  - Metric:  Macro F1 (primary), plus per-class P/R/F1, Kappa, confusion matrix

NEW in the multi-agent stage (added here, absent from the baselines):
  - The ruling is presented as a NUMBERED sentence list whose indices are the
    ORIGINAL positions in the parsed ruling. This lets every agent cite the
    sentence indices it relied on (EVIDENCE_SENTENCES: [i, j, ...]).
  - Those cited indices are scored against the dataset's `annotated_evidence`
    field using Evidence Precision / Recall / F1 and a FEVER-style joint score,
    following the PolitiHop task definition (Ostrowski et al., 2020).
"""

import os
import re
import csv
import ast
import json
import time
import numpy as np

# --------------------------------------------------------------------------------------
# Config (kept identical to the P2 baseline)
# --------------------------------------------------------------------------------------
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"

ANNOTATED_LABEL_MAP = {'true': 0, 'half-true': 1, 'false': 2}
TARGET_NAMES = ['True', 'Half-True', 'False']

# Filter explicit verdict sentences from the ruling (anti-leakage), same as baseline
VERDICT_RE = re.compile(
    r'\b(we rate|our ruling|rate this|rate the claim|pants on fire)\b',
    re.IGNORECASE
)
MAX_RULING_WORDS = 600


def default_test_path():
    """Locate politihop_test.tsv relative to the repo layout."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(os.path.dirname(here), 'data', 'politihop_test.tsv'),
        os.path.join(here, '..', 'data', 'politihop_test.tsv'),
        os.path.join(os.getcwd(), 'politihop_test.tsv'),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]


# --------------------------------------------------------------------------------------
# Ruling parsing with ORIGINAL-index preservation (needed for evidence alignment)
# --------------------------------------------------------------------------------------
def parse_ruling_sentences(raw):
    """Parse the ruling field into a list of sentence strings (original order)."""
    try:
        sents = json.loads(raw)
        if not isinstance(sents, list):
            sents = [str(raw)]
    except Exception:
        try:
            sents = ast.literal_eval(str(raw))
            if not isinstance(sents, list):
                sents = [str(raw)]
        except Exception:
            sents = [str(raw)]
    return [str(s) for s in sents]


def build_numbered_ruling(raw):
    """
    Return (numbered_text, kept_indices) where:
      - kept_indices are the ORIGINAL sentence indices retained after filtering
        verdict-leaking sentences and applying the 600-word budget;
      - numbered_text presents those sentences as "[idx] sentence" lines so the
        model can cite indices that map back onto `annotated_evidence`.
    """
    sents = parse_ruling_sentences(raw)
    kept = []
    word_budget = MAX_RULING_WORDS
    for idx, s in enumerate(sents):
        if VERDICT_RE.search(s):
            continue  # drop verdict-leaking sentences (same policy as baseline)
        n_words = len(s.split())
        if word_budget - n_words < 0 and kept:
            break
        word_budget -= n_words
        kept.append((idx, s))
    numbered_text = "\n".join(f"[{idx}] {s}" for idx, s in kept)
    kept_indices = [idx for idx, _ in kept]
    return numbered_text, kept_indices


def parse_gold_evidence(raw):
    """
    Parse `annotated_evidence` into a list of gold evidence SETS (each a set of
    ints). Multiple sets represent alternative valid reasoning chains, so a
    prediction only has to match ONE of them (FEVER-style).

    Raw format example: {"1": ["13","14","15"], "0": ["11"], "2": ["13,14"]}
    Note: some entries pack several indices in one comma-joined string.
    """
    try:
        d = ast.literal_eval(str(raw))
    except Exception:
        try:
            d = json.loads(raw)
        except Exception:
            return []
    if not isinstance(d, dict):
        return []
    sets = []
    for v in d.values():
        idxs = set()
        items = v if isinstance(v, list) else [v]
        for item in items:
            for piece in str(item).split(','):
                piece = piece.strip()
                if piece.isdigit():
                    idxs.add(int(piece))
        if idxs:
            sets.append(idxs)
    return sets


# --------------------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------------------
def load_test_data(path=None):
    """
    Load the PolitiHop test split. Each returned row is a dict with:
      statement, label (int 0/1/2), numbered_ruling (str), kept_indices (list),
      gold_sets (list[set[int]]), article_id.
    """
    if path is None:
        path = default_test_path()
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            lbl = str(row.get('annotated_label', '')).strip().lower()
            if lbl not in ANNOTATED_LABEL_MAP:
                continue
            numbered_ruling, kept_indices = build_numbered_ruling(row['ruling'])
            rows.append({
                'article_id': str(row.get('article_id', '')),
                'statement': str(row['statement']),
                'label': ANNOTATED_LABEL_MAP[lbl],
                'numbered_ruling': numbered_ruling,
                'kept_indices': kept_indices,
                'gold_sets': parse_gold_evidence(row.get('annotated_evidence', '')),
            })
    return rows


def gold_coverage_report(data):
    """
    Summarise gold-evidence coverage after the 600-word truncation.

    The three rates distinguish claims with a complete visible reference set,
    claims with only partial reference evidence, and claims without an evidence
    annotation.
    """
    n = len(data)
    full = 0     # At least one complete reference set remains visible.
    partial = 0  # Reference evidence exists, but no complete set is visible.
    no_gold = 0  # No reference evidence is annotated.

    for row in data:
        kept = set(row['kept_indices'])
        gold_sets = row['gold_sets']
        if not gold_sets:
            no_gold += 1
            continue
        if any(gs.issubset(kept) for gs in gold_sets):
            full += 1
        else:
            partial += 1

    return {
        'total': n,
        'full_coverage_count': full,
        'full_coverage_rate': full / n,
        'partial_only_count': partial,
        'partial_only_rate': partial / n,
        'no_gold_count': no_gold,
        'no_gold_rate': no_gold / n,
    }


# --------------------------------------------------------------------------------------
# Output parsing: verdict + cited evidence sentence indices
# --------------------------------------------------------------------------------------
_VERDICT_LINE_RE = re.compile(
    r'(?:final\s+)?(?:verdict|answer|classification|conclusion|rating)\s*[:\-]\s*'
    r'\**\s*(true|half[\s-]?true|false)',
    re.IGNORECASE
)


def _map_label_string(s):
    s = s.strip().lower().strip('*').strip()
    if s == 'true':
        return 0
    if s in ('half-true', 'half true', 'halftrue'):
        return 1
    if s == 'false':
        return 2
    return -1


def parse_label(text, scan_from_end=True):
    """
    Extract the verdict from an agent output. We only trust an explicit
    'VERDICT: xxx' line (never scrape the reasoning body), matching the strict
    parsing policy validated in the baseline. Returns 0/1/2 or -1.

    scan_from_end=True  -> for reason-then-verdict outputs (verdict is last).
    scan_from_end=False -> for verdict-then-reason outputs (verdict is first).
    """
    lines = text.strip().split('\n')
    ordered = reversed(lines) if scan_from_end else lines
    for line in ordered:
        m = _VERDICT_LINE_RE.search(line.strip().lower())
        if m:
            return _map_label_string(m.group(1))
    # Fallback: a bare label word alone on the first non-empty line.
    for line in lines:
        stripped = line.strip().lower().strip('*').strip()
        if not stripped:
            continue
        lbl = _map_label_string(stripped)
        if lbl != -1:
            return lbl
        break
    return -1


_EVIDENCE_LINE_RE = re.compile(
    r'evidence(?:_sentences|\s+sentences)?\s*[:\-]\s*(.+)', re.IGNORECASE)


def parse_evidence_indices(text):
    """
    Extract the cited evidence sentence indices from an 'EVIDENCE_SENTENCES: [..]'
    line. Returns a set[int] (possibly empty). Tolerant of brackets, spaces,
    'none', and stray prose after the list.
    """
    for line in text.split('\n'):
        m = _EVIDENCE_LINE_RE.search(line)
        if m:
            payload = m.group(1)
            nums = re.findall(r'\d+', payload)
            return set(int(n) for n in nums)
    # Fallback: no dedicated line -> no evidence cited.
    return set()


# --------------------------------------------------------------------------------------
# Evidence-alignment metrics (PolitiHop task definition; FEVER-style joint score)
# --------------------------------------------------------------------------------------
def evidence_prf_best_set(pred_idxs, gold_sets):
    """
    Evidence Precision/Recall/F1 for a single claim, scored against the
    BEST-MATCHING gold set (since multiple valid reasoning chains exist, a
    prediction only needs to align with one of them).

    Returns (precision, recall, f1). If there is no gold evidence, returns
    (nan, nan, nan) so the claim is excluded from evidence averages.
    """
    if not gold_sets:
        return (float('nan'), float('nan'), float('nan'))
    pred = set(pred_idxs)
    best = (0.0, 0.0, 0.0)
    for gold in gold_sets:
        if not gold:
            continue
        inter = len(pred & gold)
        prec = inter / len(pred) if pred else 0.0
        rec = inter / len(gold) if gold else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best[2]:
            best = (prec, rec, f1)
    return best


def fever_style_correct(pred_label, true_label, pred_idxs, gold_sets):
    """
    FEVER-style joint correctness: the label must be correct AND the cited
    evidence must FULLY COVER at least one complete gold evidence set (one whole
    valid reasoning chain), following Ostrowski et al. (2020).

    If a claim has no gold evidence, joint correctness falls back to label-only.
    """
    if pred_label != true_label:
        return False
    if not gold_sets:
        return True  # no evidence annotation -> label decides
    pred = set(pred_idxs)
    return any(gold and gold.issubset(pred) for gold in gold_sets)


# --------------------------------------------------------------------------------------
# Model loading + generation (identical policy to the baseline)
# --------------------------------------------------------------------------------------
def load_model(model_name=MODEL_NAME):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    print(f"\nLoading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if torch.cuda.is_available():
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        gpu_name = torch.cuda.get_device_properties(0).name
        print(f"  GPU: {gpu_name} ({gpu_mem:.1f} GB)")
        if gpu_mem >= 16:
            print("  Loading FP16...")
            model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=torch.float16, device_map="auto")
        else:
            print("  Loading 4-bit...")
            from transformers import BitsAndBytesConfig
            bnb = BitsAndBytesConfig(load_in_4bit=True,
                                     bnb_4bit_compute_dtype=torch.float16,
                                     bnb_4bit_quant_type="nf4")
            model = AutoModelForCausalLM.from_pretrained(
                model_name, quantization_config=bnb, device_map="auto")
    else:
        print("  WARNING: CPU mode (very slow)")
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32, device_map="cpu")
    model.eval()
    print("  Model loaded.")
    return model, tokenizer


def count_tokens(tokenizer, system_msg, messages):
    """Count the prompt tokens for a chat exchange (for cost accounting)."""
    chat = [{"role": "system", "content": system_msg}] + messages
    ids = tokenizer.apply_chat_template(chat, add_generation_prompt=True,
                                        return_tensors="pt")
    if hasattr(ids, 'input_ids'):
        ids = ids.input_ids
    return int(ids.shape[1])


def generate(model, tokenizer, system_msg, messages, max_new_tokens,
             do_sample=False, temperature=1.0):
    """
    Generate an assistant turn given a system message and a list of prior
    {role, content} messages. Returns (response_text, prompt_tokens, new_tokens).
    Greedy by default (reproducible), matching the baseline.
    """
    import torch
    chat = [{"role": "system", "content": system_msg}] + messages
    input_ids = tokenizer.apply_chat_template(
        chat, add_generation_prompt=True, return_tensors="pt")
    if hasattr(input_ids, 'input_ids'):
        input_ids = input_ids.input_ids
    input_ids = input_ids.to(model.device)
    prompt_len = input_ids.shape[1]

    gen_kwargs = dict(max_new_tokens=max_new_tokens,
                      pad_token_id=tokenizer.eos_token_id)
    if do_sample:
        gen_kwargs.update(do_sample=True, temperature=temperature)
    else:
        gen_kwargs.update(do_sample=False, temperature=1.0)

    with torch.no_grad():
        out = model.generate(input_ids, **gen_kwargs)
    new = out[0][prompt_len:]
    text = tokenizer.decode(new, skip_special_tokens=True).strip()
    return text, prompt_len, int(new.shape[0])


# --------------------------------------------------------------------------------------
# Evaluation (label metrics + evidence metrics + cost)
# --------------------------------------------------------------------------------------
def _nanmean(xs):
    xs = [x for x in xs if not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(xs)) if xs else float('nan')


def evaluate(records, config_name):
    """
    Compute and print all metrics for one configuration.

    `records` is a list of per-claim dicts, each with:
      true_label, pred_label (ints), parsed_ok (bool),
      ev_prec, ev_rec, ev_f1 (floats, may be nan), fever_ok (bool),
      prompt_tokens, gen_tokens, llm_calls, latency_s.
    """
    from sklearn.metrics import (
        f1_score, precision_score, recall_score,
        classification_report, confusion_matrix, cohen_kappa_score,
    )
    y_true = np.array([r['true_label'] for r in records])
    y_pred = np.array([r['pred_label'] for r in records])
    n = len(records)

    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    micro_f1 = f1_score(y_true, y_pred, average='micro', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    macro_p = precision_score(y_true, y_pred, average='macro', zero_division=0)
    macro_r = recall_score(y_true, y_pred, average='macro', zero_division=0)
    per_p = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_r = recall_score(y_true, y_pred, average=None, zero_division=0)
    acc = float(np.mean(y_true == y_pred))
    kappa = cohen_kappa_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    unparseable = sum(1 for r in records if not r['parsed_ok'])
    false_to_half = int(cm[2][1])
    half_to_false = int(cm[1][2])
    true_to_half = int(cm[0][1])

    ev_prec = _nanmean([r['ev_prec'] for r in records])
    ev_rec = _nanmean([r['ev_rec'] for r in records])
    ev_f1 = _nanmean([r['ev_f1'] for r in records])
    n_ev = sum(1 for r in records
               if not (isinstance(r['ev_f1'], float) and np.isnan(r['ev_f1'])))
    fever = float(np.mean([1.0 if r['fever_ok'] else 0.0 for r in records]))

    total_calls = sum(r['llm_calls'] for r in records)
    total_prompt_tok = sum(r['prompt_tokens'] for r in records)
    total_gen_tok = sum(r['gen_tokens'] for r in records)
    total_lat = sum(r['latency_s'] for r in records)

    print("\n" + "=" * 66)
    print(f"### {config_name} ###")
    print(f"  Accuracy:        {acc:.4f}")
    print(f"  Macro F1:        {macro_f1:.4f}   (primary)")
    print(f"  Micro F1:        {micro_f1:.4f}")
    print(f"  Weighted F1:     {weighted_f1:.4f}")
    print(f"  Macro Precision: {macro_p:.4f}")
    print(f"  Macro Recall:    {macro_r:.4f}")
    print(f"  Cohen's Kappa:   {kappa:.4f}")
    print(f"  Per-class F1:    True={per_class[0]:.3f}  "
          f"Half-True={per_class[1]:.3f}  False={per_class[2]:.3f}")
    print(f"  Unparseable:     {unparseable}")
    print(f"  False->Half:     {false_to_half}    Half->False: {half_to_false}"
          f"    True->Half: {true_to_half}")
    print("-" * 66)
    print(f"  Evidence Precision: {ev_prec:.4f}")
    print(f"  Evidence Recall:    {ev_rec:.4f}")
    print(f"  Evidence F1:        {ev_f1:.4f}   (over {n_ev} claims w/ gold)")
    print(f"  FEVER-style joint:  {fever:.4f}")
    print("-" * 66)
    print(f"  LLM calls/claim:   {total_calls / n:.2f}")
    print(f"  Prompt tokens/claim: {total_prompt_tok / n:.1f}")
    print(f"  Gen tokens/claim:    {total_gen_tok / n:.1f}")
    print(f"  Latency/claim:       {total_lat / n:.2f}s")
    print("-" * 66)
    print("Confusion Matrix (rows=true, cols=pred):")
    print("           Pred_True  Pred_Half  Pred_False")
    print(f"  True       {cm[0][0]:4d}      {cm[0][1]:4d}       {cm[0][2]:4d}")
    print(f"  Half-True  {cm[1][0]:4d}      {cm[1][1]:4d}       {cm[1][2]:4d}")
    print(f"  False      {cm[2][0]:4d}      {cm[2][1]:4d}       {cm[2][2]:4d}")
    print("-" * 66)
    print(classification_report(y_true, y_pred, target_names=TARGET_NAMES,
                                zero_division=0))
    print("=" * 66)

    return {
        'config': config_name,
        'n': n,
        'accuracy': acc,
        'macro_f1': float(macro_f1),
        'micro_f1': float(micro_f1),
        'weighted_f1': float(weighted_f1),
        'macro_precision': float(macro_p),
        'macro_recall': float(macro_r),
        'cohens_kappa': float(kappa),
        'f1_true': float(per_class[0]),
        'f1_half': float(per_class[1]),
        'f1_false': float(per_class[2]),
        'precision_per_class': [float(x) for x in per_p],
        'recall_per_class': [float(x) for x in per_r],
        'unparseable': unparseable,
        'false_to_half': false_to_half,
        'half_to_false': half_to_false,
        'true_to_half': true_to_half,
        'evidence_precision': ev_prec,
        'evidence_recall': ev_rec,
        'evidence_f1': ev_f1,
        'evidence_n_claims': n_ev,
        'fever_joint': fever,
        'llm_calls_per_claim': total_calls / n,
        'prompt_tokens_per_claim': total_prompt_tok / n,
        'gen_tokens_per_claim': total_gen_tok / n,
        'latency_per_claim': total_lat / n,
        'confusion_matrix': cm.tolist(),
    }


def to_native(obj):
    """Recursively convert numpy types for JSON serialisation."""
    if isinstance(obj, dict):
        return {k: to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj
