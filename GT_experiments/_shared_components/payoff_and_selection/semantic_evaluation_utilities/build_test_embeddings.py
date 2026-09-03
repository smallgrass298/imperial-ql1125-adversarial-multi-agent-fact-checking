"""Append gold-free test texts to the frozen V8.6 embedding cache."""

from __future__ import annotations

import argparse
from pathlib import Path

from multiagent import common
from game_theory_experiments_v8_evidence_game.runtime import load_jsonl
from game_theory_experiments_v8_5_1_post_selector.fit_selector import groups
from game_theory_experiments_v8_6_semantic_edits.embeddings import (
    encode_batch, load_cache, save_cache, semantic_texts, text_key,
)

from .config import (
    SOURCE_EMBEDDINGS, SOURCE_TEST, TEST_EMBEDDINGS, TEST_SHARDS, TEST_SIZE,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-test", default=str(SOURCE_TEST / "rollouts"))
    parser.add_argument("--source-embeddings", default=str(SOURCE_EMBEDDINGS))
    parser.add_argument("--output", default=str(TEST_EMBEDDINGS))
    parser.add_argument("--num-shards", type=int, default=TEST_SHARDS)
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-length", type=int, default=160)
    return parser.parse_args()


def test_groups(path, num_shards):
    records = []
    root = Path(path)
    for shard in range(num_shards):
        source = root / f"test_shard{shard:02d}-of-{num_shards:02d}.jsonl"
        if not source.exists():
            raise FileNotFoundError(source)
        records.extend(load_jsonl(source))
    output = groups(records)
    if len(output) != TEST_SIZE:
        raise RuntimeError(f"Expected {TEST_SIZE} test claims, found {len(output)}")
    return output


def main():
    args = parse_args()
    game = test_groups(args.source_test, args.num_shards)
    rows = [cells["A-ACCEPT"] for cells in game.values()]
    texts = sorted(set().union(*(semantic_texts(row) for row in rows)))
    output = Path(args.output)
    cache = load_cache(output) if output.exists() else load_cache(args.source_embeddings)
    missing = [text for text in texts if text_key(text) not in cache]
    print(
        f"test_claims={len(rows)} unique_test_texts={len(texts)} "
        f"cached={len(cache)} missing={len(missing)}",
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
            if batch_index % 10 == 0 or batch_index == len(batches):
                save_cache(output, cache)
                print(
                    f"embedded_batch={batch_index}/{len(batches)} cached={len(cache)}",
                    flush=True,
                )
    else:
        save_cache(output, cache)
    unresolved = [text for text in texts if text_key(text) not in cache]
    if unresolved:
        raise RuntimeError(f"Test cache incomplete: {len(unresolved)} texts missing")
    print(f"Saved combined cache to {output}")


if __name__ == "__main__":
    main()
