#!/usr/bin/env python3
"""Retrieve external Wikipedia passages for each English-normalized Twitter post."""

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from rag_retriever_twitter import BGERetriever, clean_post
from twitter_io import read_split

# --- Default Paths (Modify as needed) ---
DEFAULT_CORPUS_DIR = "source/twitter_dataset/twitter_paired/tweets_english"
DEFAULT_OUTPUT_DIR = "twitter_rag_retrieved_cache"
DEFAULT_CACHE_PATH = "rag_cache/twitter_wikipedia_search_cache.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache", default=DEFAULT_CACHE_PATH)
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    retriever = BGERetriever(device=device, cache_path=args.cache)

    for split in args.splits:
        rows = read_split(args.corpus_dir, split)
        if args.limit is not None:
            rows = rows[:args.limit]

        output_path = output_dir / f"{split}_retrieved_evidence.jsonl"
        done_ids = set()
        if output_path.exists():
            with output_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        done_ids.add(str(json.loads(line)["id"]))
                    except (ValueError, KeyError):
                        continue

        with output_path.open("a", encoding="utf-8") as handle:
            for idx, row in enumerate(tqdm(rows, desc=f"Retrieving {split}")):
                if str(row["id"]) in done_ids:
                    continue
                cleaned = clean_post(row["text"])
                query = " ".join(cleaned.split()[:45])[:300].strip()
                passages = retriever.retrieve(query, cleaned[:1000])
                output = {**row, "idx": idx, "query": query, "passages": passages}
                handle.write(json.dumps(output, ensure_ascii=False) + "\n")
                handle.flush()
                done_ids.add(str(row["id"]))

        print(f"[Done] {split}: {len(rows)} manifest rows, {len(done_ids)} rows recorded in {output_path}")


if __name__ == "__main__":
    main()