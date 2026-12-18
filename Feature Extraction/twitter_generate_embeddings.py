#!/usr/bin/env python3
"""Align the existing three-scale image-embedding pickle to Step 2 JSONL by tweet ID (or image filename fallback)."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

# --- Default Paths (Modify as needed) ---
DEFAULT_PICKLE_PATH = "source/twitter_dataset/twitter_paired/img_emb_qwen25_3scale.pkl"
DEFAULT_JSONL_DIR = "Qwen_twitter_dataset_rag_wikipedia"
DEFAULT_OUTPUT_DIR = "Qwen_twitter_dataset_all_rag"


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


def lookup_embedding(row: dict, embeddings: dict):
    """Look up embedding by tweet ID first, falling back to image filename/stem if pickle was keyed by image."""
    sample_id = str(row["id"]).strip()
    if sample_id in embeddings:
        return embeddings[sample_id]

    img_name = str(row.get("image", "")).strip()
    if img_name:
        if img_name in embeddings:
            return embeddings[img_name]
        img_stem = Path(img_name).stem
        if img_stem in embeddings:
            return embeddings[img_stem]
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pickle", default=DEFAULT_PICKLE_PATH)
    parser.add_argument("--jsonl-dir", default=DEFAULT_JSONL_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    args = parser.parse_args()

    pickle_path = Path(args.pickle)
    if not pickle_path.is_file():
        raise FileNotFoundError(f"Required existing image-feature pickle not found: {pickle_path}")

    with pickle_path.open("rb") as handle:
        raw_embeddings = pickle.load(handle)
    if not isinstance(raw_embeddings, dict):
        raise TypeError(f"Expected pickle to contain dict[id -> embedding], got {type(raw_embeddings).__name__}")

    embeddings = {}
    for key, value in raw_embeddings.items():
        normalized_key = str(key).strip()
        if normalized_key in embeddings:
            raise ValueError(f"Multiple pickle keys normalize to the same key: {normalized_key!r}")
        embeddings[normalized_key] = value

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        jsonl_path = Path(args.jsonl_dir) / f"{split}_retrieved.jsonl"
        if not jsonl_path.is_file():
            raise FileNotFoundError(f"Run Step 2 first; missing {jsonl_path}")

        with jsonl_path.open("r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]

        ids = [str(row["id"]).strip() for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate IDs in {jsonl_path}; cannot align pickle features unambiguously")

        missing = []
        aligned_vectors = []
        for row in rows:
            sample_id = str(row["id"]).strip()
            emb = lookup_embedding(row, embeddings)
            if emb is None:
                missing.append(sample_id)
            else:
                aligned_vectors.append(normalize_image_embedding(emb, sample_id))

        if missing:
            raise KeyError(
                f"{split}: {len(missing)} sample IDs have no entry in {pickle_path}; "
                f"examples: {missing[:10]}. No partial matrix was written."
            )

        image_matrix = (
            np.stack(aligned_vectors) if aligned_vectors else np.empty((0, 3, 1536), dtype=np.float32)
        )
        np.save(output_dir / f"{split}_image_embed.npy", image_matrix, allow_pickle=False)
        np.save(output_dir / f"{split}_image_ids.npy", np.asarray(ids, dtype=str), allow_pickle=False)
        print(f"[Done] {split}: {len(ids)} IDs aligned; image matrix shape={image_matrix.shape}")


if __name__ == "__main__":
    main()