"""
LLM Baseline (Tier 3): Llama 3.1 8B Instruct
==============================================

Goal: Evaluate a single LLM (no multi-agent debate) on the PolitiHop test set
using three prompting strategies, as a direct control for the adversarial
multi-agent framework.

Prompting strategies:
  P1 — Predict-Only: output label directly
  P2 — Predict-Then-Explain: label first, then explanation
  P3 — Explain-Then-Predict: Chain-of-Thought reasoning, then label

All conventions from 4_HybridInvestigation.py are preserved:
  - Label: annotated_label (3-class: True / Half-True / False)
  - Input: statement + ruling (verdict sentences filtered)
  - Primary metric: Macro F1 (plus Micro F1 and per-class P/R/F1)
  - Test set: 200 claims (same as B1/B2/B3)

Model: meta-llama/Llama-3.1-8B-Instruct (FP16, ~16GB VRAM)
Hardware: RTX 4080 (16GB) or better

Usage:
  python 6_LLM_Baseline.py                    # run all 3 strategies
  python 6_LLM_Baseline.py --strategy P1      # run only Predict-Only
  python 6_LLM_Baseline.py --strategy P3      # run only CoT
  python 6_LLM_Baseline.py --max-samples 10   # quick test on 10 samples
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
# Config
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

# Regex to filter explicit verdict sentences from the ruling
VERDICT_RE = re.compile(
    r'\b(we rate|our ruling|rate this|rate the claim|pants on fire)\b',
    re.IGNORECASE
)

# Max tokens for the ruling text (to fit in context window)
MAX_RULING_WORDS = 600


# --------------------------------------------------------------------------------------
# Data loading (same logic as 4_HybridInvestigation.py)
# --------------------------------------------------------------------------------------
def clean_ruling(raw):
    """Parse ruling JSON and remove verdict-leaking sentences."""
    try:
        sents = json.loads(raw)
        if not isinstance(sents, list):
            sents = [str(raw)]
    except Exception:
        sents = [str(raw)]
    kept = [s for s in sents if not VERDICT_RE.search(str(s))]
    text = ' '.join(str(s) for s in kept)
    # Truncate to MAX_RULING_WORDS to fit context window
    words = text.split()
    if len(words) > MAX_RULING_WORDS:
        text = ' '.join(words[:MAX_RULING_WORDS]) + '...'
    return text


def load_test_data(path):
    """Load test split with cleaned ruling and labels."""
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

PROMPT_P1 = """Claim: {statement}

Evidence: {ruling}

Based on the evidence above, classify this claim as exactly one of: True, Half-True, or False.

Your answer (one word only):"""

PROMPT_P2 = """Claim: {statement}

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

PROMPT_P3 = """Claim: {statement}

Evidence: {ruling}

Based on the evidence above, think step by step:
1. What are the key facts in the evidence?
2. Do they support, partially support, or contradict the claim?
3. What is your final verdict?

Provide your reasoning, then on the LAST line write ONLY your verdict in this exact format:
VERDICT: True
or
VERDICT: Half-True
or
VERDICT: False

Reasoning:"""


def build_prompt(strategy, statement, ruling):
    """Build the full prompt for a given strategy."""
    if strategy == 'P1':
        template = PROMPT_P1
    elif strategy == 'P2':
        template = PROMPT_P2
    elif strategy == 'P3':
        template = PROMPT_P3
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return template.format(statement=statement, ruling=ruling)


# --------------------------------------------------------------------------------------
# Label parsing from LLM output
# --------------------------------------------------------------------------------------
def parse_label(text, strategy):
    """
    Extract the predicted label from LLM output.
    Returns one of {0, 1, 2} or -1 if unparseable.
    """
    text_lower = text.strip().lower()

    # For P3, parse only the explicit verdict line, not the reasoning chain.
    if strategy == 'P3':
        # 1) Strict: look for a "VERDICT: xxx" (or Final Verdict/Answer/Conclusion)
        #    line, scanning from the end. This is the model's stated conclusion.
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

        # 2) Treat a missing verdict line as an unparseable response. A label
        #    mentioned inside the reasoning is not a final prediction.
        return -1

    # For P2: the prompt forces a "VERDICT: xxx" on the first line, then the
    # explanation follows. We only parse the explicit verdict, scanning lines
    # from the top, and never scrape the explanation text (which could contain
    # a label word in an intermediate sentence).
    if strategy == 'P2':
        lines = text.strip().split('\n')
        for line in lines:
            line_lower = line.strip().lower()
            if not line_lower:
                continue
            verdict_match = re.search(
                r'(?:final\s+)?(?:verdict|answer|classification|conclusion|rating)\s*[:\-]\s*\**\s*(true|half[\s-]?true|false)',
                line_lower
            )
            if verdict_match:
                return _map_label_string(verdict_match.group(1).strip())
        # Also accept the case where the very first non-empty line is just the
        # bare label (e.g. the model wrote "False" right after "VERDICT:").
        for line in lines:
            line_lower = line.strip().lower().strip('*').strip()
            if not line_lower:
                continue
            label = _map_label_string(line_lower)
            if label != -1:
                return label
            break  # only inspect the first non-empty line for a bare label
        # No explicit verdict found -> unparseable (do NOT scrape explanation).
        return -1

    # Generic fallback: find any of the three labels
    # Priority: exact match first, then search
    if text_lower.strip() in ['true', 'false', 'half-true', 'half true', 'halftrue']:
        return _map_label_string(text_lower.strip())

    # Search for labels in text (take the first occurrence)
    # Be careful: "half-true" must be checked before "true" to avoid false match
    half_true_match = re.search(r'\bhalf[\s-]?true\b', text_lower)
    if half_true_match:
        return 1

    # Check for "false" before "true" since "false" contains no substring issue
    false_match = re.search(r'\bfalse\b', text_lower)
    true_match = re.search(r'\btrue\b', text_lower)

    if false_match and true_match:
        # Both found — take whichever appears last (likely the final answer)
        if false_match.start() > true_match.start():
            return 2
        else:
            return 0
    elif false_match:
        return 2
    elif true_match:
        return 0

    return -1  # unparseable


def _map_label_string(s):
    """Map a label string to index."""
    s = s.strip().lower()
    if s in ['true']:
        return 0
    elif s in ['half-true', 'half true', 'halftrue']:
        return 1
    elif s in ['false']:
        return 2
    return -1


# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------
def load_model(model_name):
    """Load model and tokenizer. Auto-detects best device and precision."""
    print(f"\nLoading model: {model_name}")
    print("This may take a few minutes on first run (downloading weights)...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Detect available hardware
    if torch.cuda.is_available():
        device = "cuda"
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        gpu_name = torch.cuda.get_device_properties(0).name
        print(f"  GPU detected: {gpu_name} ({gpu_mem:.1f} GB)")

        if gpu_mem >= 16:
            # Enough for FP16 (half precision) — best quality
            print("  Loading in FP16 (half precision)...")
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=torch.float16,
                device_map="auto",
            )
        else:
            # Need 4-bit quantization to fit
            print("  GPU memory < 16GB, loading in 4-bit quantization...")
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map="auto",
            )
    else:
        # CPU fallback (very slow, only for testing logic)
        print("  WARNING: No GPU detected! Running on CPU (very slow).")
        print("  Use this only to test the script logic on 1-2 samples.")
        device = "cpu"
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float32,
            device_map="cpu",
        )

    model.eval()
    print(f"  Model loaded successfully on {device}.")
    return model, tokenizer


# --------------------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------------------
def generate_response(model, tokenizer, system_msg, user_msg, max_new_tokens=256):
    """Generate a response from the model using chat template."""
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    # Use the model's chat template
    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    )
    # apply_chat_template may return a tensor or BatchEncoding
    if hasattr(input_ids, 'input_ids'):
        input_ids = input_ids.input_ids
    input_ids = input_ids.to(model.device)
    prompt_len = input_ids.shape[1]

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,        # greedy decoding for reproducibility
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only the new tokens (exclude the prompt)
    new_tokens = outputs[0][prompt_len:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return response.strip()


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
def evaluate(y_true, y_pred, strategy_name, unparseable_count):
    """Print evaluation metrics matching the format of B1/B2/B3."""
    from sklearn.metrics import precision_score, recall_score, confusion_matrix, cohen_kappa_score

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    micro_f1 = f1_score(y_true, y_pred, average='micro', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    macro_precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    accuracy = np.mean(y_true == y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    print("\n" + "=" * 60)
    print(f"### {strategy_name} ###")
    print(f"  Accuracy:         {accuracy:.4f}")
    print(f"  Macro F1:         {macro_f1:.4f}")
    print(f"  Micro F1:         {micro_f1:.4f}")
    print(f"  Weighted F1:      {weighted_f1:.4f}")
    print(f"  Macro Precision:  {macro_precision:.4f}")
    print(f"  Macro Recall:     {macro_recall:.4f}")
    print(f"  Cohen's Kappa:    {kappa:.4f}")
    print(f"  Per-class F1: True={per_class[0]:.3f}, "
          f"Half-True={per_class[1]:.3f}, False={per_class[2]:.3f}")
    print(f"  Unparseable outputs: {unparseable_count}")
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
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'cohens_kappa': kappa,
        'f1_true': per_class[0],
        'f1_half': per_class[1],
        'f1_false': per_class[2],
        'unparseable': unparseable_count,
        'confusion_matrix': cm.tolist(),
    }


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def run_strategy(model, tokenizer, test_df, strategy, max_samples=None):
    """Run a single prompting strategy on the test set."""
    n = len(test_df) if max_samples is None else min(max_samples, len(test_df))

    y_true = []
    y_pred = []
    unparseable = 0
    unparseable_examples = []
    all_records = []   # full per-sample log (for error diagnosis)

    print(f"\n{'#' * 60}")
    print(f"# Strategy: {strategy}")
    print(f"# Samples: {n}")
    print(f"{'#' * 60}")

    # Set max tokens based on strategy
    if strategy == 'P1':
        max_tokens = 20       # just need the label
    elif strategy == 'P2':
        max_tokens = 200      # label + short explanation
    else:  # P3
        max_tokens = 600      # reasoning chain + verdict line (raised from 400
        #                       to avoid truncating the final VERDICT line)

    start_time = time.time()

    for i in range(n):
        row = test_df.iloc[i]
        prompt = build_prompt(strategy, row['statement'], row['ruling_clean'])

        response = generate_response(
            model, tokenizer, SYSTEM_MSG, prompt, max_new_tokens=max_tokens
        )

        pred = parse_label(response, strategy)

        parsed_ok = (pred != -1)
        if pred == -1:
            # Unparseable — default to majority class (False=2) and log
            unparseable += 1
            unparseable_examples.append({
                'index': int(i),
                'article_id': str(row.get('article_id', '')),
                'true_label': TARGET_NAMES[int(row['label'])],
                'statement': str(row['statement']),
                'response_preview': response[:200],
                'response_full': response,
            })
            pred = 2  # default to majority class

        # Full per-sample record (every sample, for error diagnosis)
        all_records.append({
            'index': int(i),
            'article_id': str(row.get('article_id', '')),
            'true_label': TARGET_NAMES[int(row['label'])],
            'pred_label': TARGET_NAMES[int(pred)],
            'parsed_ok': bool(parsed_ok),
            'correct': bool(int(pred) == int(row['label'])),
            'statement': str(row['statement']),
            'response_full': response,
        })

        y_true.append(row['label'])
        y_pred.append(pred)

        # Progress update every 20 samples
        if (i + 1) % 20 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            eta = (n - i - 1) / rate
            print(f"  [{i+1}/{n}] {elapsed:.0f}s elapsed, "
                  f"~{eta:.0f}s remaining, "
                  f"{unparseable} unparseable so far")

    elapsed = time.time() - start_time
    print(f"\n  Completed in {elapsed:.1f}s ({elapsed/n:.2f}s per sample)")

    # Print count of unparseable examples (details saved to file, not printed,
    # to avoid Unicode encoding issues in the PBS log).
    if unparseable_examples:
        print(f"\n  {len(unparseable_examples)} unparseable outputs "
              f"(full details saved to unparseable_{strategy}.json)")

        # Save ALL unparseable outputs to a separate file for review
        unparseable_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            f'unparseable_{strategy}.json'
        )
        with open(unparseable_path, 'w') as f:
            json.dump(_to_native(unparseable_examples), f, indent=2, ensure_ascii=False)
        print(f"  All {len(unparseable_examples)} unparseable outputs saved to: {unparseable_path}")

    # Save the full per-sample log (every sample, with complete model output)
    # so we can diagnose systematic error patterns (e.g. fence-sitting on Half-True).
    all_records_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f'all_responses_{strategy}.json'
    )
    with open(all_records_path, 'w') as f:
        json.dump(_to_native(all_records), f, indent=2, ensure_ascii=False)
    print(f"  Full per-sample log ({len(all_records)} records) saved to: {all_records_path}")

    # Evaluate
    result = evaluate(y_true, y_pred, f"{strategy} ({MODEL_NAME.split('/')[-1]})",
                      unparseable)
    return result


def _to_native(obj):
    """Recursively convert numpy types to native Python types for JSON."""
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
    parser = argparse.ArgumentParser(description="LLM Baseline for PolitiHop")
    parser.add_argument('--strategy', type=str, default='all',
                        choices=['P1', 'P2', 'P3', 'all'],
                        help='Prompting strategy (default: all)')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Max test samples (default: all 200)')
    parser.add_argument('--model', type=str, default=MODEL_NAME,
                        help=f'Model name (default: {MODEL_NAME})')
    args = parser.parse_args()

    # Load data
    print("Loading test data...")
    test_df = load_test_data(TEST_PATH)
    print(f"  Test samples: {len(test_df)}")
    print(f"  Label distribution: {dict(test_df['label'].value_counts().sort_index())}")

    # Load model
    model, tokenizer = load_model(args.model)

    # Run strategies
    strategies = ['P1', 'P2', 'P3'] if args.strategy == 'all' else [args.strategy]
    results = []

    for strategy in strategies:
        result = run_strategy(model, tokenizer, test_df, strategy, args.max_samples)
        results.append(result)

    # Final summary table
    print("\n\n" + "=" * 70)
    print("SUMMARY: LLM Baseline Results")
    print("=" * 70)
    print(f"Model: {args.model}")
    print(f"{'Strategy':<25} | {'Macro F1':<10} | {'Micro F1':<10} | "
          f"{'True':<6} | {'Half':<6} | {'False':<6} | {'Unparse'}")
    print("-" * 70)
    for r in results:
        print(f"{r['strategy']:<25} | {r['macro_f1']:<10.4f} | {r['micro_f1']:<10.4f} | "
              f"{r['f1_true']:<6.3f} | {r['f1_half']:<6.3f} | {r['f1_false']:<6.3f} | "
              f"{r['unparseable']}")
    print("-" * 70)

    # Comparison with B1/B2/B3
    print("\nReference (from 4_HybridInvestigation.py):")
    print(f"  B1 Non-text RF:     Macro F1 = 0.4233")
    print(f"  B2 BERT text:       Macro F1 = 0.4600")
    print(f"  B3 BERT fusion:     Macro F1 = 0.5000")
    print("=" * 70)

    # Save results to file
    results_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                'llm_baseline_results.json')
    with open(results_path, 'w') as f:
        json.dump(_to_native({
            'model': args.model,
            'results': results,
            'reference': {
                'B1_macro_f1': 0.4233,
                'B2_macro_f1': 0.4600,
                'B3_macro_f1': 0.5000,
            }
        }), f, indent=2)
    print(f"\nResults saved to: {results_path}")


if __name__ == '__main__':
    main()
