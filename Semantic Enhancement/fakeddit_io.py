"""Shared Fakeddit manifest and image-path helpers for the SEL-PMF pipeline."""
from __future__ import annotations

import os
import torch
from pathlib import Path

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def parse_fakeddit_line(line: str, default_label: int) -> dict | None:
    """Parse id ==sep== text ==sep== image(s) [==sep== label]."""
    line = line.strip()
    if not line:
        return None
    parts = [part.strip() for part in line.split(" ==sep== ")]
    if len(parts) < 3:
        raise ValueError(f"Expected at least 3 ' ==sep== ' fields, got {len(parts)}: {line[:160]!r}")

    sample_id, text, image_field = parts[:3]
    if len(parts) >= 4:
        try:
            label = int(parts[3])
        except ValueError:
            label = default_label
    else:
        label = default_label
    if not sample_id:
        raise ValueError(f"Empty sample ID in manifest row: {line[:160]!r}")
    image_name = image_field.split(",", 1)[0].strip()
    return {"id": sample_id, "text": text, "image": image_name, "label": label}


def resolve_image_path(image_field: str, sample_id: str, image_dir: str | Path) -> Path:
    """Resolve the manifest image token, falling back to sample_id only if needed."""
    root = Path(image_dir)
    token = (image_field or "").split(",", 1)[0].strip()
    candidates: list[Path] = []
    if token:
        token_path = Path(token)
        if token_path.is_absolute():
            candidates.append(token_path)
        candidates.append(root / token_path.name)
        if not token_path.suffix:
            candidates.extend(root / f"{token_path.name}{ext}" for ext in IMAGE_EXTENSIONS)
    if sample_id:
        candidates.extend(root / f"{sample_id}{ext}" for ext in IMAGE_EXTENSIONS)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    tried = ", ".join(str(path) for path in candidates[:8]) or "<no candidates>"
    raise FileNotFoundError(
        f"Image not found for sample id {sample_id!r} (manifest image {image_field!r}). Tried: {tried}"
    )


def read_split(corpus_dir: str | Path, split: str) -> list[dict]:
    """Read rumor/nonrumor files in the same order used by the retrieval stage."""
    records: list[dict] = []
    for suffix, label in (("rumor", 1), ("nonrumor", 0)):
        path = Path(corpus_dir) / f"{split}_{suffix}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Required manifest is missing: {path}")
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    record = parse_fakeddit_line(line, label)
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
                if record is not None:
                    records.append(record)
    ids = [str(record["id"]) for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate sample IDs found in {split} manifests; ID-based alignment is ambiguous")
    return records