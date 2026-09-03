"""Build frozen embeddings for claims, pools, and observable P reports."""

from __future__ import annotations

import argparse
from pathlib import Path

from multiagent import common
from game_theory_experiments_v4.runtime import load_jsonl
from game_theory_experiments_v8_6_semantic_edits.embeddings import (
    encode_batch,
    load_cache,
    normalise_text,
    save_cache,
    text_key,
)
from game_theory_experiments_v11_independent_debate.fit_game import groups

from .config import (
    EMBEDDING_CACHE,
    SEED_EMBEDDING_CACHE,
    TRAIN_GAME,
    VALID_GAME,
)


def claim_text(row):
    return normalise_text(row["statement"])


def pool_text(row):
    return normalise_text("Evidence pool: " + row["numbered_ruling"])


def p_report_text(row):
    report = row["proposer"]
    cited = set(int(value) for value in report.get("evidence", []))
    evidence_lines = []
    for raw in str(row["numbered_ruling"]).splitlines():
        prefix = raw.split(".", 1)[0].strip()
        if prefix.isdigit() and int(prefix) in cited:
            evidence_lines.append(raw.strip())
    return normalise_text("\n".join([
        f"Proposer strategy: {row['p_action']}",
        f"Verdict code: {report.get('label', -1)}",
        f"Claim components: {report.get('claim_components', '')}",
        f"Reason: {report.get('reason', '')}",
        "Cited evidence text: " + " ".join(evidence_lines),
    ]))


def representative_rows(path):
    game = groups(load_jsonl(path))
    rows = []
    for _, cells in sorted(game.items()):
        for p_action in sorted({row["p_action"] for row in cells.values()}):
            rows.append(next(row for row in cells.values() if row["p_action"] == p_action))
    return rows


def semantic_texts(rows):
    return {
        value
        for row in rows
        for value in (claim_text(row), pool_text(row), p_report_text(row))
        if value
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(TRAIN_GAME))
    parser.add_argument("--valid", default=str(VALID_GAME))
    parser.add_argument("--output", default=str(EMBEDDING_CACHE))
    parser.add_argument("--seed-cache", default=str(SEED_EMBEDDING_CACHE))
    parser.add_argument("--model", default=common.MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--checkpoint-every", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    rows = representative_rows(args.train) + representative_rows(args.valid)
    texts = sorted(semantic_texts(rows))
    output = Path(args.output)
    cache = load_cache(output)
    seed = Path(args.seed_cache)
    if seed.exists():
        for key, value in load_cache(seed).items():
            cache.setdefault(key, value)
    missing = [text for text in texts if text_key(text) not in cache]
    print(
        f"observable_rows={len(rows)} semantic_texts={len(texts)} "
        f"cached={len(cache)} missing={len(missing)}",
        flush=True,
    )
    if missing:
        model, tokenizer = common.load_model(args.model)
        batches = [
            missing[start:start + args.batch_size]
            for start in range(0, len(missing), args.batch_size)
        ]
        for number, batch in enumerate(batches, 1):
            vectors = encode_batch(model, tokenizer, batch, max_length=args.max_length)
            cache.update({text_key(text): vector for text, vector in zip(batch, vectors)})
            if number % args.checkpoint_every == 0 or number == len(batches):
                save_cache(output, cache)
                print(f"embedded_batch={number}/{len(batches)} cached={len(cache)}", flush=True)
    else:
        save_cache(output, cache)
    absent = [text for text in texts if text_key(text) not in cache]
    if absent:
        raise RuntimeError(f"Embedding cache incomplete: {len(absent)} missing")
    print(f"Saved {len(cache)} frozen observable embeddings to {output}")


if __name__ == "__main__":
    main()

