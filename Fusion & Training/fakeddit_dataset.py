#!/usr/bin/env python3
"""ID-joined dataset for the user's end-to-end Fakeddit model."""
import json

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class RawFakedditDataset(Dataset):
    def __init__(
        self,
        raw_jsonl,
        image_npy,
        image_ids_npy,
        tokenizer_name="Qwen/Qwen2-VL-2B-Instruct",
        max_length=80,
        evidence_source="generated",  # "generated" or "passages"
    ):
        with open(raw_jsonl, "r", encoding="utf-8") as f:
            self.raw_data = [json.loads(line) for line in f if line.strip()]

        image_features = np.load(image_npy, allow_pickle=False)
        image_ids = np.load(image_ids_npy, allow_pickle=True).astype(str)
        if len(image_features) != len(image_ids):
            raise ValueError(
                f"Image feature count ({len(image_features)}) != ID count ({len(image_ids)})"
            )
        # Repeated IDs are allowed: multiple posts can reuse the same image.
        self.images_by_id = {key: image_features[i] for i, key in enumerate(image_ids)}

        record_ids = [str(row.get("id", "")) for row in self.raw_data]
        missing = [sample_id for sample_id in record_ids if sample_id not in self.images_by_id]
        if missing:
            raise ValueError(
                f"{len(missing)} JSONL records lack image features. Example IDs: {missing[:5]}"
            )
        if evidence_source not in {"generated", "passages"}:
            raise ValueError("evidence_source must be 'generated' or 'passages'")

        self.evidence_source = evidence_source
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __len__(self):
        return len(self.raw_data)

    def _tokenize(self, text):
        return self.tokenizer(
            text or "",
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

    def __getitem__(self, idx):
        row = self.raw_data[idx]
        text = str(row.get("text", "")).strip()
        if not text:
            raise ValueError(f"Missing full post text for id={row.get('id')}")
        caption = str(row.get("caption", "") or "").strip()

        if self.evidence_source == "generated":
            evidence = " ".join(
                part for part in (
                    str(row.get("B", "") or "").strip(),
                    str(row.get("I", "") or "").strip(),
                ) if part
            )
        else:
            evidence = " | ".join(
                f"{p.get('title', '')}. {p.get('text', '')}"
                for p in row.get("passages", [])
            ).strip()

        t = self._tokenize(text)
        b = self._tokenize(evidence)
        c = self._tokenize(caption)
        image = np.asarray(self.images_by_id[str(row["id"])])
        image = np.squeeze(image)
        if image.shape == (1536,):
            image = np.repeat(image[None, :], 3, axis=0)
        if image.shape != (3, 1536):
            raise ValueError(
                f"Image features for id={row['id']} have shape {image.shape}; expected (3, 1536)"
            )

        return (
            t.input_ids.squeeze(0),
            t.attention_mask.squeeze(0),
            b.input_ids.squeeze(0),
            b.attention_mask.squeeze(0),
            c.input_ids.squeeze(0),
            c.attention_mask.squeeze(0),
            torch.as_tensor(image, dtype=torch.float32),
            torch.tensor(int(row["label"]), dtype=torch.long),
        )
