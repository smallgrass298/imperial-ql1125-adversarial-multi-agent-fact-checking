"""Encode unique train/validation Router contexts and fit PCA on train only."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np

from multiagent import common

from .features import adversary_context, context_key, proposer_context
from .runtime import load_jsonl
from .semantic import EmbeddingProjector, encode_context, save_cache


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--output-cache", required=True)
    parser.add_argument("--output-projector", required=True)
    parser.add_argument(
        "--raw-checkpoint",
        default=None,
        help="Resumable raw-vector checkpoint; defaults beside output cache.",
    )
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--dimensions", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=768)
    return parser.parse_args()


def contexts(records):
    output = {}
    for row in records:
        p_context = proposer_context(row["statement"], row["numbered_ruling"])
        output[p_context] = None
        a_context = adversary_context(
            row["statement"], row["numbered_ruling"], row["proposer"]
        )
        output[a_context] = None
    return list(output)


def main():
    args = parse_args()
    train_contexts = contexts(load_jsonl(args.train))
    valid_contexts = contexts(load_jsonl(args.valid))
    train_set = set(train_contexts)
    all_contexts = train_contexts + [
        value for value in valid_contexts if value not in train_set
    ]
    checkpoint_path = Path(
        args.raw_checkpoint or f"{args.output_cache}.raw_checkpoint.joblib"
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    raw_by_key = (
        joblib.load(checkpoint_path) if checkpoint_path.exists() else {}
    )
    print(
        f"contexts={len(all_contexts)} "
        f"checkpointed={len(raw_by_key)}"
    )
    model, tokenizer = common.load_model(args.model)
    for index, text in enumerate(all_contexts, 1):
        key = context_key(text)
        if key not in raw_by_key:
            raw_by_key[key] = encode_context(
                model, tokenizer, text, max_length=args.max_length
            )
        if index % 25 == 0:
            temporary = checkpoint_path.with_suffix(
                checkpoint_path.suffix + ".tmp"
            )
            joblib.dump(raw_by_key, temporary)
            temporary.replace(checkpoint_path)
            print(
                f"processed {index}/{len(all_contexts)} "
                f"saved={len(raw_by_key)}",
                flush=True,
            )
    temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    joblib.dump(raw_by_key, temporary)
    temporary.replace(checkpoint_path)
    raw = [raw_by_key[context_key(text)] for text in all_contexts]
    train_raw = raw[: len(train_contexts)]
    dimensions = min(
        args.dimensions,
        len(train_raw) - 1,
        train_raw[0].shape[0],
    )
    projector = EmbeddingProjector(dimensions=dimensions).fit(train_raw)
    projected = [projector.transform(vector) for vector in raw]
    Path(args.output_cache).parent.mkdir(parents=True, exist_ok=True)
    save_cache(args.output_cache, all_contexts, projected)
    projector.save(args.output_projector)
    print(
        f"Saved {len(all_contexts)} projected contexts "
        f"({dimensions} dimensions)"
    )


if __name__ == "__main__":
    main()
