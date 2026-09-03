"""
Few-Shot Label Calibration Experiment (exp4)
=============================================

Goal: Test whether few-shot examples can calibrate the model's label boundary,
specifically fixing P3's "fence-sitting" problem where False claims with partial
factual basis are systematically misclassified as Half-True.

Design:
  - 3-shot examples from the TRAINING set (one per class), chosen to anchor
    the False/Half-True boundary:
      False example:    core assertion is wrong despite real background
      Half-True example: same statement has one true part AND one false part
      True example:     evidence supports the core fact even if not perfectly precise
  - Two strategies tested:
      FS-P2: Few-shot + Predict-Then-Explain (verdict first, then reasoning)
      FS-P3: Few-shot + Explain-Then-Predict (CoT reasoning, then verdict)
  - Everything else identical to 6_LLM_Baseline.py (exp2):
      Model: meta-llama/Llama-3.1-8B-Instruct FP16
      Data: PolitiHop test 200 claims, official annotated_label
      Input: statement + ruling (verdict sentences filtered, ≤600 words)
      Parsing: strict VERDICT: line scan
      max_new_tokens: P2=200, P3=600

Usage:
  python 8_P3_FewShot.py                        # run both FS-P2 and FS-P3
  python 8_P3_FewShot.py --strategy FS-P2       # only few-shot P2
  python 8_P3_FewShot.py --strategy FS-P3       # only few-shot P3
  python 8_P3_FewShot.py --max-samples 5        # quick sanity check
"""

import os
import re
import json
import time
import argparse
import numpy as np
import torch
from sklearn.metrics import f1_score, classification_report
from transformers import AutoTokenizer, AutoModelForCausalLM

# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(SCRIPT_DIR)), 'data')
TEST_PATH = os.path.join(DATA_DIR, 'politihop_test.tsv')
if not os.path.exists(TEST_PATH):
    # fallback: data/ next to baseline/
    DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), '..', 'data')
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
# Data loading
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
    import csv
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            lbl = row['annotated_label'].strip().lower()
            if lbl in ANNOTATED_LABEL_MAP:
                row['label'] = ANNOTATED_LABEL_MAP[lbl]
                row['ruling_clean'] = clean_ruling(row['ruling'])
                rows.append(row)
    return rows


# --------------------------------------------------------------------------------------
# Few-shot examples (from TRAINING set)
# Selected to anchor the False / Half-True boundary.
# --------------------------------------------------------------------------------------

# Each example has: statement, short evidence summary, verdict, one-line explanation
FEW_SHOT_EXAMPLES = [
    {
        "label": "False",
        "statement": "The Democrat controlled House never even asked John Bolton to testify.",
        "evidence_summary": (
            "House Democrats asked Bolton to testify on Nov. 7, but he declined at "
            "the White House's directive. The White House blocked multiple officials "
            "from testifying. Bolton said he would testify only if subpoenaed and if "
            "a court ruled he should obey."
        ),
        "explanation": (
            "The core assertion ('never even asked') is factually wrong — Democrats "
            "did ask Bolton to testify. Although Bolton ultimately did not appear, "
            "that does not change the fact that the request was made. The claim "
            "misrepresents a real event, so it is False."
        ),
    },
    {
        "label": "Half-True",
        "statement": (
            "The president has exploded the debt by more than $3 trillion — all to "
            "give billion-dollar tax cuts to the wealthiest few."
        ),
        "evidence_summary": (
            "The national debt did increase by roughly $3 trillion under Trump "
            "(true part). However, attributing the entire increase solely to tax "
            "cuts for the wealthy is wrong: bipartisan spending bills (including "
            "ones Democrats voted for) also contributed, and the tax cuts benefited "
            "a broader range of taxpayers, not only the wealthiest (false part)."
        ),
        "explanation": (
            "The statement contains one verifiably true element (debt increased ~$3T) "
            "AND one verifiably false element (attributing it entirely to tax cuts for "
            "the rich). Because both a true part and a false part coexist in the same "
            "statement, this is Half-True."
        ),
    },
    {
        "label": "True",
        "statement": (
            "If you're a black woman, you're 320% more likely to die from "
            "complications in childbirth."
        ),
        "evidence_summary": (
            "CDC data from 2019 confirms that pregnancy-related mortality among "
            "black women is approximately 3.2 times (320%) higher than among white "
            "women. Multiple expert sources corroborate this figure."
        ),
        "explanation": (
            "The core factual claim is supported by authoritative CDC data. The "
            "exact multiplier varies slightly by year (3.0–3.5x), but 320% is "
            "within the documented range. The claim is True."
        ),
    },
]


def format_few_shot_block():
    """Build the few-shot examples block to prepend to the prompt."""
    lines = ["Here are three verified examples showing how to apply the labels:\n"]
    for i, ex in enumerate(FEW_SHOT_EXAMPLES, 1):
        lines.append(f"--- Example {i} ---")
        lines.append(f"Claim: {ex['statement']}")
        lines.append(f"Evidence: {ex['evidence_summary']}")
        lines.append(f"Explanation: {ex['explanation']}")
        lines.append(f"VERDICT: {ex['label']}")
        lines.append("")
    lines.append("--- Now classify the following claim ---\n")
    return "\n".join(lines)


FEW_SHOT_BLOCK = format_few_shot_block()


# --------------------------------------------------------------------------------------
# Prompt templates
# --------------------------------------------------------------------------------------
SYSTEM_MSG = (
    "You are an expert fact-checker. Your task is to verify political claims "
    "based on the provided evidence. You must classify each claim as exactly "
    "one of: True, Half-True, or False.\n\n"
    "Label definitions:\n"
    "- True: the core factual assertion is supported by the evidence.\n"
    "- False: the core assertion is wrong, exaggerated, or misleading — even "
    "if some background facts are real.\n"
    "- Half-True: the SAME statement contains both a verifiably true part AND "
    "a verifiably false part."
)

PROMPT_FS_P2 = """{fewshot}Claim: {statement}

Evidence: {ruling}

Based on the evidence above:
1. On the FIRST line, write ONLY your verdict in this exact format:
VERDICT: True
or
VERDICT: Half-True
or
VERDICT: False
2. Then, on the following lines, briefly explain your reasoning.

VERDICT:"""

PROMPT_FS_P3 = """{fewshot}Claim: {statement}

Evidence: {ruling}

Based on the evidence above, think step by step:
1. What is the core assertion of the claim?
2. Does the evidence verify or refute this core assertion?
3. Is any part of the claim true AND another part false within the same statement?
4. What is your final verdict?

Provide your reasoning, then on the LAST line write ONLY your verdict in this exact format:
VERDICT: True
or
VERDICT: Half-True
or
VERDICT: False

Reasoning:"""


def build_prompt(strategy, statement, ruling):
    if strategy == 'FS-P2':
        return PROMPT_FS_P2.format(fewshot=FEW_SHOT_BLOCK,
                                   statement=statement, ruling=ruling)
    elif strategy == 'FS-P3':
        return PROMPT_FS_P3.format(fewshot=FEW_SHOT_BLOCK,
                                   statement=statement, ruling=ruling)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


# --------------------------------------------------------------------------------------
# Label parsing
# --------------------------------------------------------------------------------------
def parse_label(text, strategy):
    if strategy == 'FS-P3':
        lines = text.strip().split('\n')
        for line in reversed(lines):
            line_lower = line.strip().lower()
            if not line_lower:
                continue
            m = re.search(
                r'(?:final\s+)?(?:verdict|answer|classification|conclusion|rating)\s*[:\-]\s*\**\s*(true|half[\s-]?true|false)',
                line_lower
            )
            if m:
                return _map(m.group(1).strip())
        return -1

    if strategy == 'FS-P2':
        lines = text.strip().split('\n')
        for line in lines:
            line_lower = line.strip().lower()
            if not line_lower:
                continue
            m = re.search(
                r'(?:final\s+)?(?:verdict|answer|classification|conclusion|rating)\s*[:\-]\s*\**\s*(true|half[\s-]?true|false)',
                line_lower
            )
            if m:
                return _map(m.group(1).strip())
        for line in lines:
            line_lower = line.strip().lower().strip('*').strip()
            if not line_lower:
                continue
            label = _map(line_lower)
            if label != -1:
                return label
            break
        return -1

    return -1


def _map(s):
    s = s.strip().lower()
    if s == 'true':
        return 0
    elif s in ('half-true', 'half true', 'halftrue'):
        return 1
    elif s == 'false':
        return 2
    return -1


# --------------------------------------------------------------------------------------
# Model loading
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
            print("  Loading 4-bit...")
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4")
            model = AutoModelForCausalLM.from_pretrained(
                model_name, quantization_config=bnb_config, device_map="auto")
    else:
        print("  WARNING: CPU mode (very slow)")
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32, device_map="cpu")

    model.eval()
    print("  Model loaded.")
    return model, tokenizer


# --------------------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------------------
def generate_response(model, tokenizer, system_msg, user_msg, max_new_tokens):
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
            input_ids, max_new_tokens=max_new_tokens,
            do_sample=False, temperature=1.0,
            pad_token_id=tokenizer.eos_token_id)

    new_tokens = outputs[0][prompt_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
def evaluate(y_true, y_pred, strategy_name, unparseable_count):
    from sklearn.metrics import (precision_score, recall_score,
                                 confusion_matrix, cohen_kappa_score)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    macro_f1    = f1_score(y_true, y_pred, average='macro',    zero_division=0)
    micro_f1    = f1_score(y_true, y_pred, average='micro',    zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    per_class   = f1_score(y_true, y_pred, average=None,       zero_division=0)
    macro_prec  = precision_score(y_true, y_pred, average='macro', zero_division=0)
    macro_rec   = recall_score(y_true, y_pred, average='macro',    zero_division=0)
    accuracy    = float(np.mean(y_true == y_pred))
    kappa       = cohen_kappa_score(y_true, y_pred)
    cm          = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    # Count specific error types
    false_to_half = int(cm[2][1])
    true_to_half  = int(cm[0][1])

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
    print(f"  False→Half-True: {false_to_half}")
    print(f"  True→Half-True:  {true_to_half}")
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
        'false_to_half': false_to_half,
        'true_to_half': true_to_half,
        'confusion_matrix': cm.tolist(),
    }


# --------------------------------------------------------------------------------------
# Run strategy
# --------------------------------------------------------------------------------------
def run_strategy(model, tokenizer, test_data, strategy, max_samples=None):
    n = len(test_data) if max_samples is None else min(max_samples, len(test_data))

    max_tokens = 200 if strategy == 'FS-P2' else 600

    print(f"\n{'#' * 60}")
    print(f"# Strategy: {strategy} (3-shot label calibration)")
    print(f"# Samples : {n}")
    print(f"# Tokens  : {max_tokens}")
    print(f"{'#' * 60}")

    y_true, y_pred = [], []
    unparseable = 0
    all_records = []

    start_time = time.time()

    for i in range(n):
        row = test_data[i]
        prompt = build_prompt(strategy, row['statement'], row['ruling_clean'])
        resp = generate_response(model, tokenizer, SYSTEM_MSG, prompt, max_tokens)
        pred = parse_label(resp, strategy)

        parsed_ok = (pred != -1)
        if pred == -1:
            unparseable += 1
            pred = 2  # default to majority class

        all_records.append({
            'index': i,
            'article_id': str(row.get('article_id', '')),
            'true_label': TARGET_NAMES[int(row['label'])],
            'pred_label': TARGET_NAMES[int(pred)],
            'parsed_ok': bool(parsed_ok),
            'correct': bool(int(pred) == int(row['label'])),
            'statement': str(row['statement']),
            'response_full': resp,
        })

        y_true.append(row['label'])
        y_pred.append(pred)

        if (i + 1) % 20 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            eta = (n - i - 1) / rate
            print(f"  [{i+1}/{n}] {elapsed:.0f}s elapsed, "
                  f"~{eta:.0f}s remaining, {unparseable} unparseable")

    elapsed = time.time() - start_time
    print(f"\n  Completed in {elapsed:.1f}s ({elapsed/n:.2f}s per sample)")

    # Save full per-sample log
    log_path = os.path.join(SCRIPT_DIR, f'all_responses_{strategy}.json')
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(_to_native(all_records), f, indent=2, ensure_ascii=False)
    print(f"  Full log → {log_path}")

    result = evaluate(y_true, y_pred, strategy, unparseable)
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


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Few-Shot Label Calibration (exp4)")
    parser.add_argument('--strategy', type=str, default='all',
                        choices=['FS-P2', 'FS-P3', 'all'],
                        help='Strategy (default: all)')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Max test samples (default: all 200)')
    parser.add_argument('--model', type=str, default=MODEL_NAME)
    args = parser.parse_args()

    print("Loading test data...")
    test_data = load_test_data(TEST_PATH)
    print(f"  Test samples: {len(test_data)}")

    model, tokenizer = load_model(args.model)

    strategies = ['FS-P2', 'FS-P3'] if args.strategy == 'all' else [args.strategy]
    results = []

    for strategy in strategies:
        result = run_strategy(model, tokenizer, test_data, strategy, args.max_samples)
        results.append(result)

    # Summary table
    print("\n\n" + "=" * 80)
    print("SUMMARY: Few-Shot Label Calibration Results")
    print("=" * 80)
    print(f"Model: {args.model}")
    print(f"Few-shot: 3-shot (1 per class) from training set")
    print()
    print(f"{'Strategy':<15} | {'Macro F1':<9} | {'Acc':<6} | {'Kappa':<6} | "
          f"{'True':<6} | {'Half':<6} | {'False':<6} | {'F→H':<4} | {'T→H':<4} | {'Unp'}")
    print("-" * 80)
    for r in results:
        print(f"{r['strategy']:<15} | {r['macro_f1']:<9.4f} | {r['accuracy']:<6.3f} | "
              f"{r['cohens_kappa']:<6.3f} | {r['f1_true']:<6.3f} | {r['f1_half']:<6.3f} | "
              f"{r['f1_false']:<6.3f} | {r['false_to_half']:<4d} | {r['true_to_half']:<4d} | "
              f"{r['unparseable']}")
    print("-" * 80)

    # Reference comparison
    print("\nReference (zero-shot from exp2):")
    print(f"  ZS-P1: Macro F1=0.7675, Acc=0.840, Kappa=0.651, F→H= 21, T→H= 7")
    print(f"  ZS-P2: Macro F1=0.7897, Acc=0.860, Kappa=0.685, F→H= 17, T→H= 6")
    print(f"  ZS-P3: Macro F1=0.5241, Acc=0.635, Kappa=0.337, F→H= 56, T→H=16")
    print("=" * 80)

    # Save results
    out_path = os.path.join(SCRIPT_DIR, 'fewshot_results.json')
    with open(out_path, 'w') as f:
        json.dump(_to_native({
            'experiment': 'exp4_fewshot_label_calibration',
            'model': args.model,
            'fewshot_examples': FEW_SHOT_EXAMPLES,
            'results': results,
            'reference_zeroshot': {
                'P1': {'macro_f1': 0.7675, 'accuracy': 0.840, 'kappa': 0.651},
                'P2': {'macro_f1': 0.7897, 'accuracy': 0.860, 'kappa': 0.685},
                'P3': {'macro_f1': 0.5241, 'accuracy': 0.635, 'kappa': 0.337},
            }
        }), f, indent=2)
    print(f"\nResults saved to: {out_path}")


if __name__ == '__main__':
    main()
