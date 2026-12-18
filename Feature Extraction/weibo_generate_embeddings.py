#!/usr/bin/env python3
"""Align the existing three-scale Weibo image-embedding pickle to Step 2 JSONL by sample ID."""
import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np


def image_key_from_any(path_or_name: str) -> str:
    """Normalize any image path or filename to a base key without extension."""
    base = os.path.basename(str(path_or_name).strip())
    return os.path.splitext(base)[0]


def normalize_image_embedding(value, sample_id: str) -> np.ndarray:
    arr = np.asarray(value)
    arr = np.squeeze(arr)
    if arr.shape == (1536,):
        arr = np.repeat(arr[None, :], 3, axis=0)
    if arr.shape != (3, 1536):
        raise ValueError(
            f"Embedding for ID {sample_id!r} has shape {np.asarray(value).shape}; "
            "expected (1536,), (3,1536), or singleton-expanded equivalent."
        )
    arr = arr.astype(np.float32, copy=False)
    if not np.isfinite(arr).all():
        raise ValueError(f"Embedding for ID {sample_id!r} contains NaN or infinity")
    return arr


def find_image_embedding(row: dict, embeddings: dict):
    """Look up the first matching normalized image key from pipe-delimited row['image']."""
    raw_images = str(row.get("image", "")).split("|")
    for img in raw_images:
        img_key = image_key_from_any(img)
        if img_key and img_key in embeddings:
            return embeddings[img_key]
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pickle", default="source/weibo_dataset/img_emb_qwen25_3scale.pkl")
    parser.add_argument("--jsonl-dir", default="Qwen_weibo_dataset_rag_wikipedia")
    parser.add_argument("--output-dir", default="Qwen_weibo_dataset_all_rag")
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    args = parser.parse_args()

    pickle_path = Path(args.pickle)
    if not pickle_path.is_file():
        raise FileNotFoundError(f"Required existing image-feature pickle not found: {pickle_path}")
    with pickle_path.open("rb") as handle:
        raw_embeddings = pickle.load(handle)
    if not isinstance(raw_embeddings, dict):
        raise TypeError(f"Expected pickle to contain dict[image_key -> embedding], got {type(raw_embeddings).__name__}")

    embeddings = {}
    for key, value in raw_embeddings.items():
        normalized_key = image_key_from_any(key)
        if normalized_key:
            embeddings[normalized_key] = value

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        jsonl_path = Path(args.jsonl_dir) / f"{split}_retrieved.jsonl"
        if not jsonl_path.is_file():
            raise FileNotFoundError(f"Run Step 2 first; missing {jsonl_path}")
        with jsonl_path.open("r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]

        all_ids = [str(row["id"]).strip() for row in rows]
        if len(all_ids) != len(set(all_ids)):
            raise ValueError(f"Duplicate IDs in {jsonl_path}; cannot align pickle features unambiguously")

        aligned_ids = []
        aligned_vectors = []
        skipped = 0

        for row in rows:
            sample_id = str(row["id"]).strip()
            raw_vec = find_image_embedding(row, embeddings)
            if raw_vec is None:
                skipped += 1
                continue
            aligned_ids.append(sample_id)
            aligned_vectors.append(normalize_image_embedding(raw_vec, sample_id))

        image_matrix = (
            np.stack(aligned_vectors)
            if aligned_vectors
            else np.empty((0, 3, 1536), dtype=np.float32)
        )
        np.save(output_dir / f"{split}_image_embed.npy", image_matrix, allow_pickle=False)
        # Preserve post IDs so the LoRA dataset loader maps features back to JSONL rows.
        np.save(output_dir / f"{split}_image_ids.npy", np.asarray(aligned_ids, dtype=str), allow_pickle=False)
        print(
            f"[Done] {split}: {len(aligned_ids)} IDs aligned ({skipped} without image skipped); "
            f"image matrix shape={image_matrix.shape}"
        )


if __name__ == "__main__":
    main()