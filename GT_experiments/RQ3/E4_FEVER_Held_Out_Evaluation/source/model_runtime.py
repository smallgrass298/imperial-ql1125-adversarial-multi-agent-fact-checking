"""Generate one falsification-first Proposer report for each FEVER claim."""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from FEVER_in_domain_framework import SCHEMA_VERSION
from .io_utils import append_jsonl, load_jsonl


LABELS = {"SUPPORTS": 0, "REFUTES": 1}
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
SYSTEM_MESSAGE = (
    "You are an evidence-grounded fact checker. Use only the numbered evidence "
    "provided by the user and follow the requested output format exactly."
)


def prompt_for(row):
    return f"""Claim: {row['claim']}

Numbered evidence board:
{row['numbered_evidence']}

Actively try to refute the claim before accepting it. Check names, dates,
quantities, negation and attribution. Choose SUPPORTS only when the complete
claim follows from the evidence; otherwise choose REFUTES. Return the smallest
complete set of evidence sentences.

Respond exactly as:
VERDICT: <SUPPORTS|REFUTES>
EVIDENCE_SENTENCES: [<comma-separated indices>]
CLAIM_COMPONENTS: <semicolon-separated factual components>
EVIDENCE_LINKS: <brief mapping from components to indices>
REASON: <one or two evidence-grounded sentences>"""


def extract_field(text, name):
    pattern = rf"(?im)^\s*{re.escape(name)}\s*:\s*(.*?)\s*$"
    match = re.search(pattern, str(text))
    return match.group(1).strip() if match else ""


def parse_report(raw, visible_indices):
    verdict = extract_field(raw, "VERDICT").upper()
    evidence = sorted({
        int(value)
        for value in re.findall(r"\d+", extract_field(raw, "EVIDENCE_SENTENCES"))
    })
    visible = set(int(value) for value in visible_indices)
    citations_valid = not bool(set(evidence) - visible)
    return {
        "raw_output": raw,
        "label": LABELS.get(verdict, -1),
        "label_text": verdict,
        "evidence": evidence,
        "claim_components": extract_field(raw, "CLAIM_COMPONENTS"),
        "evidence_links": extract_field(raw, "EVIDENCE_LINKS"),
        "reason": extract_field(raw, "REASON"),
        "parsed_ok": verdict in LABELS,
        "citations_valid": citations_valid,
    }


def load_model(model_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading model: {model_name}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if torch.cuda.is_available():
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float16, device_map="auto"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32, device_map="cpu"
        )
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt, max_new_tokens, system_message=SYSTEM_MESSAGE):
    import torch

    chat = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": prompt},
    ]
    encoded = tokenizer.apply_chat_template(
        chat, add_generation_prompt=True, return_tensors="pt"
    )
    input_ids = encoded.input_ids if hasattr(encoded, "input_ids") else encoded
    input_ids = input_ids.to(model.device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=model.device)
    prompt_tokens = int(input_ids.shape[1])
    started = time.time()
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )
    generated = output[0][prompt_tokens:]
    return (
        tokenizer.decode(generated, skip_special_tokens=True).strip(),
        prompt_tokens,
        int(generated.shape[0]),
        float(time.time() - started),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", default="FEVER_in_domain_framework/data/fever_binary_100.jsonl"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    args = parser.parse_args()

    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= shard-index < num-shards")
    rows = [
        row for position, row in enumerate(load_jsonl(args.input))
        if position % args.num_shards == args.shard_index
    ]
    completed = {int(row["fever_id"]) for row in load_jsonl(args.output)}
    model = tokenizer = None
    if any(int(row["fever_id"]) not in completed for row in rows):
        model, tokenizer = load_model(args.model)

    for position, row in enumerate(rows, 1):
        fever_id = int(row["fever_id"])
        if fever_id in completed:
            continue
        raw, prompt_tokens, generated_tokens, latency = generate(
            model, tokenizer, prompt_for(row), args.max_new_tokens
        )
        proposer = parse_report(raw, row["visible_evidence_indices"])
        proposer.update({
            "strategy": "P-FALSIFY",
            "model": args.model,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "latency_s": latency,
        })
        append_jsonl(
            args.output,
            {
                "schema_version": SCHEMA_VERSION,
                **row,
                "proposer": proposer,
            },
        )
        completed.add(fever_id)
        print(f"claim {position}/{len(rows)} fever_id={fever_id} complete", flush=True)

    if len(completed) != len(rows):
        raise RuntimeError(f"Incomplete shard: {len(completed)}/{len(rows)}")
    print(f"Saved {len(completed)} reports to {Path(args.output)}")


if __name__ == "__main__":
    main()
