#!/usr/bin/env python3
"""Retrieve external passages for each Fakeddit post."""
import argparse
import json
import torch
from pathlib import Path

from fakeddit_io import read_split
from rag_retriever import BGERetriever, clean_post


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", default="source/subset_output")
    parser.add_argument("--output-dir", default="rag_retrieved_cache")
    parser.add_argument("--cache", default="rag_cache/wikipedia_search_cache.jsonl")
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine the best available hardware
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
            for idx, row in enumerate(rows):
                if str(row["id"]) in done_ids:
                    continue
                query = " ".join(clean_post(row["text"]).split()[:45])[:300].strip()
                passages = retriever.retrieve(query, clean_post(row["text"])[:1000])
                output = {**row, "idx": idx, "query": query, "passages": passages}
                handle.write(json.dumps(output, ensure_ascii=False) + "\n")
                handle.flush()
                done_ids.add(str(row["id"]))
        print(f"[Done] {split}: {len(rows)} manifest rows, {len(done_ids)} rows recorded in {output_path}")


if __name__ == "__main__":
    main()