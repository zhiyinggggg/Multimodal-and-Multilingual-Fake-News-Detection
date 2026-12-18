"""Shared Weibo manifest and recursive image-path helpers."""
from __future__ import annotations

import html
import re
from pathlib import Path

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff")
_RECURSIVE_IMG_CACHE: dict[str, dict[str, Path]] = {}


def parse_weibo_line(line: str, default_label: int) -> dict | None:
    """Parse id ==sep== text ==sep== image(s) [==sep== label]."""
    line = line.strip()
    if not line:
        return None
    parts = [part.strip() for part in line.split(" ==sep== ")]
    if len(parts) < 3:
        raise ValueError(f"Expected at least 3 ' ==sep== ' fields, got {len(parts)}: {line[:160]!r}")
    sample_id, text, image_field = parts[:3]
    text = html.unescape(text).replace("\\n", " ").strip()
    if len(parts) >= 4:
        try:
            label = int(parts[3])
        except ValueError:
            label = default_label
    else:
        label = default_label
    if not sample_id:
        raise ValueError(f"Empty sample ID in manifest row: {line[:160]!r}")
    image_name = re.split(r"[|,]", image_field, maxsplit=1)[0].strip()
    return {"id": sample_id, "text": text, "image": image_name, "label": label}


def resolve_image_path(image_field: str, sample_id: str, image_dir: str | Path) -> Path:
    """Resolve image filename across single or ':'-separated directories (including subfolders)."""
    token = re.split(r"[|,]", image_field or "", maxsplit=1)[0].strip()
    target_name = Path(token).name if token else ""
    target_stem = Path(token).stem if token else ""
    roots = [Path(p) for p in str(image_dir).split(":") if p.strip()]
    cache_key = "|".join(str(r.resolve()) for r in roots)
    if cache_key not in _RECURSIVE_IMG_CACHE:
        index: dict[str, Path] = {}
        for root in roots:
            if not root.exists():
                continue
            for path in root.rglob("*"):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    index.setdefault(path.name, path)
                    index.setdefault(path.stem, path)
        _RECURSIVE_IMG_CACHE[cache_key] = index
    index = _RECURSIVE_IMG_CACHE[cache_key]
    for key in (target_name, target_stem, sample_id):
        if key and key in index:
            return index[key]
    raise FileNotFoundError(
        f"Image not found for sample id {sample_id!r} (manifest image {image_field!r}) in {image_dir}"
    )


def read_split(corpus_dir: str | Path, split: str) -> list[dict]:
    """Read {split}_rumor.txt and {split}_nonrumor.txt in deterministic order."""
    records: list[dict] = []
    for suffix, label in (("rumor", 1), ("nonrumor", 0)):
        path = Path(corpus_dir) / f"{split}_{suffix}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Required manifest is missing: {path}")
        with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    record = parse_weibo_line(line, label)
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
                if record is not None:
                    records.append(record)
    ids = [str(record["id"]) for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate sample IDs found in {split} manifests; ID-based alignment is ambiguous")
    return records