"""Build resumable frozen-Llama embeddings for gold-free semantic features."""

from __future__ import annotations

import argparse
import hashlib
import pickle
import re
from pathlib import Path

import numpy as np

from multiagent import common
from game_theory_experiments_v6_1.evidence_views import parse_numbered_ruling
from game_theory_experiments_v8_evidence_game.runtime import load_jsonl
from game_theory_experiments_v8_5_1_post_selector.fit_selector import (
    clean_split, groups, test_claim_keys,
)

from .config import EMBEDDING_CACHE, TEST_TSV, TRAIN_ROLLOUT, VALID_ROLLOUT


def normalise_text(text):
    return " ".join(str(text).strip().split())


def text_key(text):
    return hashlib.sha256(normalise_text(text).encode("utf-8")).hexdigest()


def claim_parts(row):
    raw = str(row.get("proposer", {}).get("claim_components", "")).strip()
    parts = [
        normalise_text(value)
        for value in re.split(r"(?:\n+|\s*[;|]\s*|\s+\d+[.)]\s+)", raw)
        if len(normalise_text(value).split()) >= 3
    ]
    if len(parts) < 2:
        parts = [
            normalise_text(value)
            for value in re.split(
                r"(?<=[,;:])\s+|\s+(?:and|but|while|whereas|because)\s+",
                str(row["statement"]), flags=re.IGNORECASE,
            )
            if len(normalise_text(value).split()) >= 3
        ]
    return parts or [normalise_text(row["statement"])]


def semantic_texts(row):
    values = {
        normalise_text(row["statement"]),
        normalise_text(row.get("proposer", {}).get("reason", "")),
        normalise_text(row.get("proposer", {}).get("claim_components", "")),
        *claim_parts(row),
        *(normalise_text(text) for _, text in parse_numbered_ruling(row["numbered_ruling"])),
    }
    return {value for value in values if value}


def clean_accept_rows(train_path, valid_path, test_path):
    test_keys = test_claim_keys(test_path)
    raw_train, raw_valid = load_jsonl(train_path), load_jsonl(valid_path)
    valid = clean_split(raw_valid, test_keys)
    valid_keys = {row["claim_key"] for row in valid}
    train = clean_split(raw_train, test_keys | valid_keys)
    train_groups, valid_groups = groups(train), groups(valid)
    return (
        [cells["A-ACCEPT"] for cells in train_groups.values()],
        [cells["A-ACCEPT"] for cells in valid_groups.values()],
    )


def _device(model):
    backbone = getattr(model, "model", None)
    if backbone is None:
        get_base_model = getattr(model, "get_base_model", None)
        backbone = get_base_model() if get_base_model else model
    return backbone, next(backbone.parameters()).device


def encode_batch(model, tokenizer, texts, max_length=160):
    import torch

    backbone, device = _device(model)
    encoded = tokenizer(
        list(texts), return_tensors="pt", padding=True, truncation=True,
        max_length=max_length,
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        output = backbone(
            **encoded, output_hidden_states=False, use_cache=False,
            return_dict=True,
        )
    hidden = output.last_hidden_state.float()
    mask = encoded["attention_mask"].float().unsqueeze(-1)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    pooled = torch.nn.functional.normalize(pooled, dim=1)
    vectors = pooled.cpu().numpy().astype(np.float16)
    del output, hidden, pooled, encoded
    return vectors


def save_cache(path, cache):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(cache, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def load_cache(path):
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("rb") as handle:
        return pickle.load(handle)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(TRAIN_ROLLOUT))
    parser.add_argument("--valid", default=str(VALID_ROLLOUT))
    parser.add_argument("--test-tsv", default=str(TEST_TSV))
    parser.add_argument("--output", default=str(EMBEDDING_CACHE))
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    train, valid = clean_accept_rows(args.train, args.valid, args.test_tsv)
    texts = sorted(set().union(*(semantic_texts(row) for row in train + valid)))
    cache = load_cache(args.output)
    missing = [text for text in texts if text_key(text) not in cache]
    print(
        f"clean_train={len(train)} clean_valid={len(valid)} "
        f"unique_texts={len(texts)} checkpointed={len(cache)} missing={len(missing)}",
        flush=True,
    )
    if missing:
        model, tokenizer = common.load_model(args.model)
        batches = [
            missing[start:start + args.batch_size]
            for start in range(0, len(missing), args.batch_size)
        ]
        for batch_index, batch in enumerate(batches, 1):
            vectors = encode_batch(
                model, tokenizer, batch, max_length=args.max_length,
            )
            cache.update({text_key(text): vector for text, vector in zip(batch, vectors)})
            if batch_index % args.checkpoint_every == 0 or batch_index == len(batches):
                save_cache(args.output, cache)
                print(
                    f"embedded_batch={batch_index}/{len(batches)} cached={len(cache)}",
                    flush=True,
                )
    else:
        save_cache(args.output, cache)
    missing_after = [text for text in texts if text_key(text) not in cache]
    if missing_after:
        raise RuntimeError(f"Embedding cache is incomplete: {len(missing_after)} missing")
    print(f"Saved {len(cache)} semantic vectors to {args.output}")


if __name__ == "__main__":
    main()
