#!/usr/bin/env python3
"""Generate image captions plus text background/evidence in the JSONL format core training expects."""

import argparse
import json
import re
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

from twitter_io import resolve_image_path

# --- Default Paths (Modify as needed) ---
DEFAULT_INPUT_DIR = "twitter_rag_retrieved_cache"
DEFAULT_IMAGE_DIRS = (
    "source/twitter_dataset/DevSetImages:"
    "source/twitter_dataset/TestSetImages:"
    "source/twitter_dataset/twitter_paired/images"
)
DEFAULT_OUTPUT_DIR = "Qwen_twitter_dataset_rag_wikipedia"

PROMPT = (
    "You are an objective multimodal fact-checking assistant. Use the image, post, and reference passages.\n"
    "Return a concise factual image caption and transcribe visible text when possible.\n"
    "For B, provide relevant background grounded in the passages; say when they are insufficient.\n"
    "For I, state objective evidence and any supported mismatch among the image, post, and passages. "
    "Do not decide truth solely from prior knowledge or invent unsupported facts.\n"
    'Return only JSON: {"caption":"...","B":"...","I":"..."}'
)

TEXT_ONLY_PROMPT = (
    "You are an objective fact-checking assistant. The source image is unavailable, so do not describe it "
    "or claim to have checked image-text consistency. Use only the post and reference passages.\n"
    "For B, provide relevant background grounded in the passages; say when they are insufficient.\n"
    "For I, state the objective evidence available from the post and passages, and explicitly say that the "
    "image could not be assessed. Do not decide truth solely from prior knowledge or invent unsupported facts.\n"
    'Return only JSON: {"caption":"","B":"...","I":"..."}'
)


def format_passages(passages):
    if not passages:
        return "No external passages available."
    return "\n".join(f"[{i}] ({p.get('title', '')}) {p.get('text', '')}" for i, p in enumerate(passages, 1))


def parse_json_response(response: str) -> tuple[str, str, str]:
    match = re.search(r"\{[\s\S]*\}", response)
    if match:
        try:
            data = json.loads(match.group(0))
            return tuple(str(data.get(key, "")).strip() for key in ("caption", "B", "I"))
        except (ValueError, TypeError):
            pass
    return "", "", ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR)
    parser.add_argument("--image-dir", default=DEFAULT_IMAGE_DIRS)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    tok = getattr(processor, "tokenizer", processor)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, trust_remote_code=True, torch_dtype=dtype
    ).to(device).eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        input_path = Path(args.input_dir) / f"{split}_retrieved_evidence.jsonl"
        if not input_path.is_file():
            raise FileNotFoundError(f"Run Step 1 first; missing {input_path}")

        with input_path.open("r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]

        output_path = output_dir / f"{split}_retrieved.jsonl"
        completed = {}
        if output_path.exists():
            with output_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        row = json.loads(line)
                        completed[str(row["id"])] = row
                    except (ValueError, KeyError):
                        continue

        pending = [row for row in rows if str(row["id"]) not in completed]

        for row in pending:
            try:
                row["_image_path"] = str(resolve_image_path(row.get("image", ""), str(row["id"]), args.image_dir))
            except FileNotFoundError as exc:
                row["_image_path"] = None
                print(f"[Warning] {exc}. Will generate text-only B/I and leave caption empty.")

        with output_path.open("a", encoding="utf-8") as handle:
            for start in tqdm(range(0, len(pending), args.batch_size), desc=f"Enhancing {split}"):
                batch = pending[start:start + args.batch_size]

                for has_image in (True, False):
                    group = [row for row in batch if bool(row["_image_path"]) == has_image]
                    if not group:
                        continue

                    images, prompts = [], []
                    for row in group:
                        content = []
                        if has_image:
                            image = Image.open(row["_image_path"]).convert("RGB")
                            images.append(image)
                            content.append({"type": "image", "image": image})

                        task_prompt = PROMPT if has_image else TEXT_ONLY_PROMPT
                        content.append(
                            {
                                "type": "text",
                                "text": (
                                    f"{task_prompt}\n\nReference passages:\n{format_passages(row.get('passages', []))}"
                                    f"\n\nNews: {row.get('text', '')}"
                                ),
                            }
                        )
                        prompts.append(
                            processor.apply_chat_template(
                                [{"role": "user", "content": content}],
                                tokenize=False,
                                add_generation_prompt=True,
                            )
                        )

                    processor_args = {"text": prompts, "padding": True, "return_tensors": "pt"}
                    if has_image:
                        processor_args["images"] = images

                    inputs = processor(**processor_args).to(device)
                    with torch.inference_mode():
                        generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)

                    new_tokens = generated[:, inputs["input_ids"].shape[1]:]
                    responses = processor.batch_decode(new_tokens, skip_special_tokens=True)

                    for row, response in zip(group, responses):
                        caption, background, evidence = parse_json_response(response)
                        if not has_image:
                            caption = ""
                        if not caption and not background and not evidence:
                            background = "Model response could not be parsed as the requested JSON."

                        record = {
                            "idx": row["idx"],
                            "id": str(row["id"]),
                            "label": int(row["label"]),
                            "text": row["text"],
                            "image": row.get("image", ""),
                            "caption": caption,
                            "image_available": has_image,
                            "B": background,
                            "I": evidence,
                            "passages": row.get("passages", []),
                            "raw": response,
                        }
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()

                    del inputs, generated, new_tokens
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    for image in images:
                        image.close()

        # Ensure a complete one-to-one output set and stable manifest order
        with output_path.open("r", encoding="utf-8") as handle:
            final_by_id = {str(row["id"]): row for row in (json.loads(line) for line in handle if line.strip())}

        missing = [str(row["id"]) for row in rows if str(row["id"]) not in final_by_id]
        if missing:
            raise RuntimeError(f"{split}: semantic enhancement missing {len(missing)} IDs, e.g. {missing[:5]}")

        temp_path = output_path.with_suffix(".jsonl.tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                saved = final_by_id[str(row["id"])]
                merged = {
                    **{key: value for key, value in row.items() if key != "_image_path"},
                    "caption": saved.get("caption", ""),
                    "image_available": saved.get("image_available", bool(saved.get("caption"))),
                    "B": saved.get("B", ""),
                    "I": saved.get("I", ""),
                    "raw": saved.get("raw", ""),
                }
                handle.write(json.dumps(merged, ensure_ascii=False) + "\n")
        temp_path.replace(output_path)
        print(f"[Done] {split}: wrote {len(rows)} aligned records to {output_path}")


if __name__ == "__main__":
    main()