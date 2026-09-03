"""
P3 Fix Experiment (exp3): Explicit Label Definitions in CoT Prompt
==================================================================

Background
----------
Exp2 (6_LLM_Baseline.py) revealed a systematic failure in P3 (Explain-Then-Predict):
  - 56 / 150 False claims were misclassified as Half-True  (37%)
  - 16 /  21 True  claims were misclassified as Half-True  (76%)
  - Confusion matrix was almost entirely collapsed onto Half-True for minority classes

Qualitative error analysis (analyze_fence_sitting.py) identified the root cause:
  The model applies an implicit rule:
    "claim is based on some real facts BUT is exaggerated/misleading"  →  Half-True
  This is WRONG for PolitiHop. A misleading or exaggerated claim is False, not Half-True.
  Half-True is reserved for claims where the same statement contains BOTH a true part
  AND a false part (e.g. "A happened and B happened" where A is true but B is false).

Fix
---
Add an explicit LABEL DEFINITIONS block to the P3 prompt that:
  1. Precisely defines all three classes
  2. Explicitly forbids using Half-True for "false-but-based-on-real-facts" cases
  3. Gives a concrete decision rule to anchor the CoT conclusion

Everything else is IDENTICAL to exp2 (6_LLM_Baseline.py):
  - Same model  : meta-llama/Llama-3.1-8B-Instruct FP16
  - Same data   : PolitiHop test 200 claims, official annotated_label
  - Same input  : statement + ruling (verdict sentences filtered, ≤600 words)
  - Same parsing: strict VERDICT: line scan from the end, -1 → majority-class default
  - Same tokens : max_new_tokens = 600 for P3
  - Only P3 runs by default (P1/P2 unchanged from exp2, no need to re-run)

This script only exposes --strategy P3 (default) so it cannot accidentally overwrite
the exp2 P1/P2 results. Results are saved to p3fix_results.json and
all_responses_P3fix.json to keep exp2 artefacts intact for comparison.

Usage
-----
  python 7_P3_Fix.py                    # run P3-Fix on all 200 test claims
  python 7_P3_Fix.py --max-samples 10   # quick sanity check (10 claims)
  python 7_P3_Fix.py --model <name>     # override model (default: Llama-3.1-8B-Instruct)
"""

import os
import re
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, classification_report
from transformers import AutoTokenizer, AutoModelForCausalLM

# --------------------------------------------------------------------------------------
# Config  (identical to 6_LLM_Baseline.py)
# --------------------------------------------------------------------------------------
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(DATA_DIR), 'data')
TEST_PATH = os.path.join(DATA_DIR, 'politihop_test.tsv')
if not os.path.exists(TEST_PATH):
    DATA_DIR = os.getcwd()
    TEST_PATH = os.path.join(DATA_DIR, 'politihop_test.tsv')

ANNOTATED_LABEL_MAP = {'true': 0, 'half-true': 1, 'false': 2}
TARGET_NAMES = ['True', 'Half-True', 'False']

VERDICT_RE = re.compile(
    r'\b(we rate|our ruling|rate this|rate the claim|pants on fire)\b',
    re.IGNORECASE
)
MAX_RULING_WORDS = 600


# --------------------------------------------------------------------------------------
# Data loading  (identical to 6_LLM_Baseline.py)
# --------------------------------------------------------------------------------------
def clean_ruling(raw):
    try:
        sents = json.loads(raw)
        if not isinstance(sents, list):
            sents = [str(raw)]
    except Exception:
        sents = [str(raw)]
    kept = [s for s in sents if not VERDICT_RE.search(str(s))]
    text = ' '.join(str(s) for s in kept)
    words = text.split()
    if len(words) > MAX_RULING_WORDS:
        text = ' '.join(words[:MAX_RULING_WORDS]) + '...'
    return text


def load_test_data(path):
    df = pd.read_csv(path, sep='\t')
    df['label'] = df['annotated_label'].astype(str).str.lower().map(ANNOTATED_LABEL_MAP)
    df = df[~df['label'].isna()].copy()
    df['label'] = df['label'].astype(int)
    df['ruling_clean'] = df['ruling'].apply(clean_ruling)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Prompt templates
# --------------------------------------------------------------------------------------
SYSTEM_MSG = (
    "You are an expert fact-checker. Your task is to verify political claims "
    "based on the provided evidence. You must classify each claim as exactly "
    "one of: True, Half-True, or False."
)

# P3-Fix: identical CoT structure as exp2, but with an explicit label-definition block
# inserted before the reasoning steps. This directly targets the "fence-sitting" bug
# where the model incorrectly mapped "misleading/exaggerated claim" → Half-True.
PROMPT_P3_FIX = """Claim: {statement}

Evidence: {ruling}

LABEL DEFINITIONS (read carefully before reasoning):
- True      : The claim is factually accurate as stated, supported by the evidence.
- False     : The claim is factually wrong, exaggerated, or misleading — even if it
              is based on some real facts. A claim that misrepresents real events is
              FALSE, not Half-True.
- Half-True : Use ONLY when the claim contains BOTH a genuinely true element AND a
              genuinely false element within the same statement
              (e.g. "A and B both happened" where A is verified true but B is verified
              false). Do NOT use Half-True merely because a false claim references
              something real, or because you are uncertain.

Decision rule:
  Ask yourself: "Is the claim itself — taken as a whole — accurate?"
  - Yes, fully → True
  - No (wrong, exaggerated, or misleading, even if partly grounded in fact) → False
  - The statement has one true part AND one false part, both clearly identifiable → Half-True

Based on the evidence above, think step by step:
1. What are the key facts in the evidence?
2. Do they support, partially support, or contradict the claim?
3. Applying the definitions above, what is your final verdict?

Provide your reasoning, then on the LAST line write ONLY your verdict in this exact format:
VERDICT: True
or
VERDICT: Half-True
or
VERDICT: False

Reasoning:"""


def build_prompt(statement, ruling):
    return PROMPT_P3_FIX.format(statement=statement, ruling=ruling)


# --------------------------------------------------------------------------------------
# Label parsing  (identical to P3 branch in 6_LLM_Baseline.py)
# --------------------------------------------------------------------------------------
def parse_label(text):
    lines = text.strip().split('\n')
    for line in reversed(lines):
        line_lower = line.strip().lower()
        if not line_lower:
            continue
        verdict_match = re.search(
            r'(?:final\s+)?(?:verdict|answer|classification|conclusion|rating)\s*[:\-]\s*\**\s*(true|half[\s-]?true|false)',
            line_lower
        )
        if verdict_match:
            return _map_label_string(verdict_match.group(1).strip())
    return -1  # unparseable — do NOT scrape reasoning chain


def _map_label_string(s):
    s = s.strip().lower()
    if s == 'true':
        return 0
    elif s in ('half-true', 'half true', 'halftrue'):
        return 1
    elif s == 'false':
        return 2
    return -1


# --------------------------------------------------------------------------------------
# Model loading  (identical to 6_LLM_Baseline.py)
# --------------------------------------------------------------------------------------
def load_model(model_name):
    print(f"\nLoading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if torch.cuda.is_available():
        device = "cuda"
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        gpu_name = torch.cuda.get_device_properties(0).name
        print(f"  GPU: {gpu_name} ({gpu_mem:.1f} GB)")
        if gpu_mem >= 16:
            print("  Loading FP16...")
            model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=torch.float16, device_map="auto")
        else:
            print("  Loading 4-bit quantization...")
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name, quantization_config=bnb_config, device_map="auto")
    else:
        print("  WARNING: No GPU. CPU mode (very slow, for logic testing only).")
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32, device_map="cpu")

    model.eval()
    print("  Model loaded.")
    return model, tokenizer


# --------------------------------------------------------------------------------------
# Inference  (identical to 6_LLM_Baseline.py)
# --------------------------------------------------------------------------------------
def generate_response(model, tokenizer, system_msg, user_msg, max_new_tokens=600):
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user",   "content": user_msg},
    ]
    input_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt")
    if hasattr(input_ids, 'input_ids'):
        input_ids = input_ids.input_ids
    input_ids = input_ids.to(model.device)
    prompt_len = input_ids.shape[1]

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = outputs[0][prompt_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# --------------------------------------------------------------------------------------
# Evaluation  (identical to 6_LLM_Baseline.py)
# --------------------------------------------------------------------------------------
def evaluate(y_true, y_pred, strategy_name, unparseable_count):
    from sklearn.metrics import (precision_score, recall_score,
                                 confusion_matrix, cohen_kappa_score)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    macro_f1     = f1_score(y_true, y_pred, average='macro',    zero_division=0)
    micro_f1     = f1_score(y_true, y_pred, average='micro',    zero_division=0)
    weighted_f1  = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    per_class    = f1_score(y_true, y_pred, average=None,       zero_division=0)
    macro_prec   = precision_score(y_true, y_pred, average='macro', zero_division=0)
    macro_rec    = recall_score(y_true, y_pred, average='macro',    zero_division=0)
    accuracy     = float(np.mean(y_true == y_pred))
    kappa        = cohen_kappa_score(y_true, y_pred)
    cm           = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    print("\n" + "=" * 60)
    print(f"### {strategy_name} ###")
    print(f"  Accuracy:         {accuracy:.4f}")
    print(f"  Macro F1:         {macro_f1:.4f}")
    print(f"  Micro F1:         {micro_f1:.4f}")
    print(f"  Weighted F1:      {weighted_f1:.4f}")
    print(f"  Macro Precision:  {macro_prec:.4f}")
    print(f"  Macro Recall:     {macro_rec:.4f}")
    print(f"  Cohen's Kappa:    {kappa:.4f}")
    print(f"  Per-class F1: True={per_class[0]:.3f}, "
          f"Half-True={per_class[1]:.3f}, False={per_class[2]:.3f}")
    print(f"  Unparseable: {unparseable_count}")
    print("-" * 60)
    print("Confusion Matrix (rows=true, cols=predicted):")
    print(f"           Pred_True  Pred_Half  Pred_False")
    print(f"  True       {cm[0][0]:4d}      {cm[0][1]:4d}       {cm[0][2]:4d}")
    print(f"  Half-True  {cm[1][0]:4d}      {cm[1][1]:4d}       {cm[1][2]:4d}")
    print(f"  False      {cm[2][0]:4d}      {cm[2][1]:4d}       {cm[2][2]:4d}")
    print("-" * 60)
    print(classification_report(y_true, y_pred, target_names=TARGET_NAMES,
                                zero_division=0))
    print("=" * 60)

    return {
        'strategy': strategy_name,
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'micro_f1': micro_f1,
        'weighted_f1': weighted_f1,
        'macro_precision': macro_prec,
        'macro_recall': macro_rec,
        'cohens_kappa': kappa,
        'f1_true': float(per_class[0]),
        'f1_half': float(per_class[1]),
        'f1_false': float(per_class[2]),
        'unparseable': unparseable_count,
        'confusion_matrix': cm.tolist(),
    }


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def run(model, tokenizer, test_df, max_samples=None):
    n = len(test_df) if max_samples is None else min(max_samples, len(test_df))
    strategy_name = "P3-Fix"
    max_tokens = 600   # same as exp2 P3

    print(f"\n{'#' * 60}")
    print(f"# Strategy: {strategy_name}")
    print(f"# Samples : {n}")
    print(f"# Change  : explicit label definitions added to prompt")
    print(f"{'#' * 60}")

    y_true, y_pred = [], []
    unparseable = 0
    unparseable_examples = []
    all_records = []

    start_time = time.time()

    for i in range(n):
        row    = test_df.iloc[i]
        prompt = build_prompt(row['statement'], row['ruling_clean'])
        resp   = generate_response(model, tokenizer, SYSTEM_MSG, prompt, max_tokens)
        pred   = parse_label(resp)

        parsed_ok = (pred != -1)
        if pred == -1:
            unparseable += 1
            unparseable_examples.append({
                'index':           int(i),
                'article_id':      str(row.get('article_id', '')),
                'true_label':      TARGET_NAMES[int(row['label'])],
                'statement':       str(row['statement']),
                'response_preview': resp[:200],
                'response_full':   resp,
            })
            pred = 2  # default to majority class (False)

        all_records.append({
            'index':       int(i),
            'article_id':  str(row.get('article_id', '')),
            'true_label':  TARGET_NAMES[int(row['label'])],
            'pred_label':  TARGET_NAMES[int(pred)],
            'parsed_ok':   bool(parsed_ok),
            'correct':     bool(int(pred) == int(row['label'])),
            'statement':   str(row['statement']),
            'response_full': resp,
        })

        y_true.append(row['label'])
        y_pred.append(pred)

        if (i + 1) % 20 == 0:
            elapsed = time.time() - start_time
            rate    = (i + 1) / elapsed
            eta     = (n - i - 1) / rate
            print(f"  [{i+1}/{n}] {elapsed:.0f}s elapsed, "
                  f"~{eta:.0f}s remaining, {unparseable} unparseable")

    elapsed = time.time() - start_time
    print(f"\n  Completed in {elapsed:.1f}s ({elapsed/n:.2f}s per sample)")

    # Save unparseable outputs
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if unparseable_examples:
        path = os.path.join(base_dir, 'unparseable_P3fix.json')
        with open(path, 'w') as f:
            json.dump(_to_native(unparseable_examples), f, indent=2, ensure_ascii=False)
        print(f"  {unparseable} unparseable outputs → {path}")

    # Save full per-sample log
    all_path = os.path.join(base_dir, 'all_responses_P3fix.json')
    with open(all_path, 'w') as f:
        json.dump(_to_native(all_records), f, indent=2, ensure_ascii=False)
    print(f"  Full log ({len(all_records)} records) → {all_path}")

    result = evaluate(y_true, y_pred,
                      f"{strategy_name} ({MODEL_NAME.split('/')[-1]})",
                      unparseable)
    return result


def _to_native(obj):
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main():
    parser = argparse.ArgumentParser(
        description="P3-Fix: CoT with explicit label definitions (exp3)")
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Max test samples (default: all 200)')
    parser.add_argument('--model', type=str, default=MODEL_NAME,
                        help=f'HuggingFace model name (default: {MODEL_NAME})')
    args = parser.parse_args()

    print("Loading test data...")
    test_df = load_test_data(TEST_PATH)
    print(f"  Test samples: {len(test_df)}")
    print(f"  Label distribution: {dict(test_df['label'].value_counts().sort_index())}")

    model, tokenizer = load_model(args.model)
    result = run(model, tokenizer, test_df, args.max_samples)

    # Summary vs exp2 baselines
    print("\n\n" + "=" * 70)
    print("COMPARISON: exp2 P3 vs exp3 P3-Fix")
    print("=" * 70)
    print(f"{'Strategy':<30} | {'Macro F1':<10} | {'True F1':<9} | "
          f"{'Half F1':<9} | {'False F1':<9} | {'Unparse'}")
    print("-" * 70)
    # exp2 numbers hard-coded for reference
    ref = [
        ("exp2 P3 (token=600, no defs)", 0.5241, 0.385, 0.423, 0.765, 0),
        (result['strategy'],
         result['macro_f1'], result['f1_true'],
         result['f1_half'],  result['f1_false'], result['unparseable']),
    ]
    for row in ref:
        print(f"{row[0]:<30} | {row[1]:<10.4f} | {row[2]:<9.3f} | "
              f"{row[3]:<9.3f} | {row[4]:<9.3f} | {row[5]}")
    print("-" * 70)
    print("\nReference (BERT baselines):")
    print("  B1 Non-text RF : Macro F1 = 0.4233")
    print("  B2 BERT text   : Macro F1 = 0.4600")
    print("  B3 BERT fusion : Macro F1 = 0.5000")
    print("  P1 Predict-Only: Macro F1 = 0.7675")
    print("  P2 Pred-Explain: Macro F1 = 0.7897")
    print("=" * 70)

    # Save results
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(base_dir, 'p3fix_results.json')
    with open(out_path, 'w') as f:
        json.dump(_to_native({
            'experiment': 'exp3_p3_fix',
            'description': 'P3 CoT with explicit label definitions to fix fence-sitting',
            'model': args.model,
            'result': result,
            'reference_exp2': {
                'P3_macro_f1':  0.5241,
                'P3_f1_true':   0.385,
                'P3_f1_half':   0.423,
                'P3_f1_false':  0.765,
                'P3_unparseable': 0,
            },
        }), f, indent=2)
    print(f"\nResults saved to: {out_path}")


if __name__ == '__main__':
    main()
