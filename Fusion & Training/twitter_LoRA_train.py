#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train Twitter LoRA + TriBranchMSCAN with validation-based checkpointing."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
from transformers import AutoTokenizer, Qwen2VLForConditionalGeneration

from twitter_model import FocalLoss, TriBranchMSCAN

# --- Default Paths & Hyperparameters (Modify as needed) ---
TRAIN_JSONL = "Qwen_twitter_dataset_rag_wikipedia/train_retrieved.jsonl"
TEST_JSONL = "Qwen_twitter_dataset_rag_wikipedia/test_retrieved.jsonl"
TRAIN_IMAGE_NPY = "Qwen_twitter_dataset_all_rag/train_image_embed.npy"
TEST_IMAGE_NPY = "Qwen_twitter_dataset_all_rag/test_image_embed.npy"
TRAIN_IMAGE_IDS_NPY = "Qwen_twitter_dataset_all_rag/train_image_ids.npy"
TEST_IMAGE_IDS_NPY = "Qwen_twitter_dataset_all_rag/test_image_ids.npy"

BEST_MSCAN_PATH = "twitter_mscan_best.pth"
BEST_ADAPTER_DIR = "twitter_lora_adapter_best"

MODEL_NAME = "Qwen/Qwen2-VL-2B-Instruct"
EPOCHS = 15
PATIENCE = 5
VALIDATION_FRACTION = 0.10
SPLIT_SEED = 42
BATCH_SIZE = 4
ACCUMULATION_STEPS = 16
LEARNING_RATE = 5e-5
MAX_LENGTH = 80


def check_input_files(paths):
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(
            "Required input file(s) not found. Run from the project root and check:\n  "
            + "\n  ".join(missing)
        )


class RawTwitterDataset(Dataset):
    def __init__(self, raw_jsonl, image_npy, image_ids_npy, tokenizer_name=MODEL_NAME, max_length=MAX_LENGTH):
        print(f"Loading data from {raw_jsonl}...")
        with open(raw_jsonl, "r", encoding="utf-8") as handle:
            self.raw_data = [json.loads(line) for line in handle if line.strip()]

        image_features = np.load(image_npy, allow_pickle=False)
        image_ids = np.load(image_ids_npy, allow_pickle=False).astype(str)

        if len(image_features) != len(image_ids):
            raise ValueError(
                f"Image feature count ({len(image_features)}) != ID count ({len(image_ids)}) for {raw_jsonl}"
            )
        if image_features.ndim != 3 or image_features.shape[1:] != (3, 1536):
            raise ValueError(f"Expected image feature shape (N, 3, 1536); got {image_features.shape}")

        ids = [str(sample_id).strip() for sample_id in image_ids]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate image IDs found in {image_ids_npy}")
        self.images_by_id = {sample_id: image_features[i] for i, sample_id in enumerate(ids)}

        row_ids = [str(row.get("id", "")).strip() for row in self.raw_data]
        if any(not sample_id for sample_id in row_ids):
            raise ValueError(f"A row in {raw_jsonl} has an empty sample ID")
        if len(row_ids) != len(set(row_ids)):
            raise ValueError(f"Duplicate sample IDs found in {raw_jsonl}")

        missing_ids = [sample_id for sample_id in row_ids if sample_id not in self.images_by_id]
        if missing_ids:
            raise ValueError(
                f"{len(missing_ids)} JSONL IDs have no matching image feature; examples: {missing_ids[:10]}"
            )

        bad_labels = sorted({int(row.get("label", -1)) for row in self.raw_data} - {0, 1})
        if bad_labels:
            raise ValueError(f"Expected binary labels 0/1 in {raw_jsonl}; found {bad_labels}")

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __len__(self):
        return len(self.raw_data)

    def _tokenize(self, text):
        return self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

    def __getitem__(self, index):
        row = self.raw_data[index]
        sample_id = str(row["id"]).strip()
        main_text = str(row.get("text", "")).strip()
        caption_text = str(row.get("caption", "")).strip()
        label = int(row["label"])

        biip_text = (
            " ".join(
                part
                for part in (str(row.get("B", "")).strip(), str(row.get("I", "")).strip())
                if part
            )
            or "none"
        )

        text_tokens = self._tokenize(main_text)
        biip_tokens = self._tokenize(biip_text)
        caption_tokens = self._tokenize(caption_text)
        image = torch.as_tensor(self.images_by_id[sample_id], dtype=torch.float32)

        return (
            text_tokens.input_ids.squeeze(0),
            text_tokens.attention_mask.squeeze(0),
            biip_tokens.input_ids.squeeze(0),
            biip_tokens.attention_mask.squeeze(0),
            caption_tokens.input_ids.squeeze(0),
            caption_tokens.attention_mask.squeeze(0),
            image,
            torch.tensor(label, dtype=torch.long),
        )


def get_device_and_dtype():
    if torch.cuda.is_available():
        capability = torch.cuda.get_device_capability()
        dtype = torch.bfloat16 if capability[0] >= 8 else torch.float16
        return "cuda", dtype
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


class EndToEndTwitterModel(nn.Module):
    def __init__(self, device_name, model_dtype, model_name=MODEL_NAME, mscan_embed_dim=1536):
        super().__init__()
        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=model_dtype,
            device_map="auto" if device_name == "cuda" else None,
        )
        if device_name == "mps":
            base_model = base_model.to("mps")

        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.1,
            bias="none",
            task_type="FEATURE_EXTRACTION",
        )
        self.qwen_encoder = get_peft_model(base_model.model, lora_config)
        self.qwen_encoder.print_trainable_parameters()

        self.mscan = TriBranchMSCAN(
            embed_dim=mscan_embed_dim, num_heads=8, dropout=0.4, out_dim=2
        ).to(base_model.device)

    def forward(
        self,
        text_input_ids,
        text_mask,
        biip_input_ids,
        biip_mask,
        caption_input_ids,
        caption_mask,
        image_3sc,
    ):
        text_embeds = self.qwen_encoder(
            input_ids=text_input_ids, attention_mask=text_mask
        ).last_hidden_state
        biip_embeds = self.qwen_encoder(
            input_ids=biip_input_ids, attention_mask=biip_mask
        ).last_hidden_state
        caption_embeds = self.qwen_encoder(
            input_ids=caption_input_ids, attention_mask=caption_mask
        ).last_hidden_state

        return self.mscan(
            text_embeds.float(), image_3sc.float(), biip_embeds.float(), caption_embeds.float()
        )


def autocast_context(device_name, dtype):
    if device_name == "cuda":
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def move_batch_to_device(batch, device):
    return [tensor.to(device) for tensor in batch]


def evaluate(model, loader, loss_func, device, device_name, model_dtype, description):
    model.eval()
    loss_total = 0.0
    count = 0
    y_true, y_pred = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc=description):
            t_ids, t_mask, b_ids, b_mask, c_ids, c_mask, images, labels = move_batch_to_device(batch, device)
            with autocast_context(device_name, model_dtype):
                logits = model(t_ids, t_mask, b_ids, b_mask, c_ids, c_mask, images)
                loss = loss_func(logits, labels)

            loss_total += loss.item() * labels.size(0)
            count += labels.size(0)
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())

    if count == 0:
        raise ValueError(f"{description} loader is empty")
    return loss_total / count, np.asarray(y_true), np.asarray(y_pred)


def print_metrics(split_name, loss, y_true, y_pred):
    print(
        f"{split_name}: loss={loss:.4f} | accuracy={accuracy_score(y_true, y_pred):.4f} | "
        f"macro_precision={precision_score(y_true, y_pred, average='macro', zero_division=0):.4f} | "
        f"macro_recall={recall_score(y_true, y_pred, average='macro', zero_division=0):.4f} | "
        f"macro_F1={f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}"
    )
    for label, name in ((1, "Rumor"), (0, "NonRumor")):
        print(
            f"  {name}: "
            f"P={precision_score(y_true, y_pred, labels=[label], average='macro', zero_division=0):.4f} "
            f"R={recall_score(y_true, y_pred, labels=[label], average='macro', zero_division=0):.4f} "
            f"F1={f1_score(y_true, y_pred, labels=[label], average='macro', zero_division=0):.4f}"
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-jsonl", default=TRAIN_JSONL)
    parser.add_argument("--test-jsonl", default=TEST_JSONL)
    parser.add_argument("--train-image-npy", default=TRAIN_IMAGE_NPY)
    parser.add_argument("--test-image-npy", default=TEST_IMAGE_NPY)
    parser.add_argument("--train-image-ids-npy", default=TRAIN_IMAGE_IDS_NPY)
    parser.add_argument("--test-image-ids-npy", default=TEST_IMAGE_IDS_NPY)
    parser.add_argument("--best-mscan-path", default=BEST_MSCAN_PATH)
    parser.add_argument("--best-adapter-dir", default=BEST_ADAPTER_DIR)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--accum-steps", type=int, default=ACCUMULATION_STEPS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    return parser.parse_args()


def train():
    args = parse_args()
    device_name, model_dtype = get_device_and_dtype()
    device = torch.device(device_name)
    print(f"Running on: {device}; model dtype: {model_dtype}")

    check_input_files([
        args.train_jsonl,
        args.train_image_npy,
        args.train_image_ids_npy,
        args.test_jsonl,
        args.test_image_npy,
        args.test_image_ids_npy,
    ])

    full_train_dataset = RawTwitterDataset(
        raw_jsonl=args.train_jsonl,
        image_npy=args.train_image_npy,
        image_ids_npy=args.train_image_ids_npy,
        tokenizer_name=args.model_name,
    )

    labels = np.asarray([int(row["label"]) for row in full_train_dataset.raw_data])
    indices = np.arange(len(labels))
    train_indices, val_indices = train_test_split(
        indices,
        test_size=VALIDATION_FRACTION,
        random_state=SPLIT_SEED,
        stratify=labels,
    )

    train_subset = Subset(full_train_dataset, train_indices.tolist())
    val_subset = Subset(full_train_dataset, val_indices.tolist())

    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    train_eval_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=False)
    val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False)

    test_dataset = RawTwitterDataset(
        raw_jsonl=args.test_jsonl,
        image_npy=args.test_image_npy,
        image_ids_npy=args.test_image_ids_npy,
        tokenizer_name=args.model_name,
    )
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    if not len(train_loader):
        raise ValueError("Training loader has no batches; check dataset and batch size.")

    print(
        f"Split sizes: train={len(train_subset)}, validation={len(val_subset)}, test={len(test_dataset)}"
    )

    model = EndToEndTwitterModel(device_name, model_dtype, model_name=args.model_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_func = FocalLoss(gamma=2.0)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device_name == "cuda" and model_dtype == torch.float16)
    )

    best_val_loss = float("inf")
    best_lora_state = None
    best_epoch = None
    patience_counter = 0

    print(f"Training up to {args.epochs} epochs; early stopping patience={args.patience}.")

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_total = 0.0
        train_count = 0

        for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch + 1} Train")):
            t_ids, t_mask, b_ids, b_mask, c_ids, c_mask, images, batch_labels = move_batch_to_device(batch, device)

            with autocast_context(device_name, model_dtype):
                logits = model(t_ids, t_mask, b_ids, b_mask, c_ids, c_mask, images)
                loss = loss_func(logits, batch_labels)

            scaled_loss = loss / args.accum_steps
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            train_loss_total += loss.item() * batch_labels.size(0)
            train_count += batch_labels.size(0)

            is_boundary = (step + 1) % args.accum_steps == 0
            is_last_batch = (step + 1) == len(train_loader)
            if is_boundary or is_last_batch:
                remainder = (step + 1) % args.accum_steps
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                if is_last_batch and remainder:
                    correction = args.accum_steps / remainder
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(correction)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        train_loss_online = train_loss_total / train_count
        print(f"\nEpoch {epoch + 1}/{args.epochs} training pass loss={train_loss_online:.4f}")

        train_eval_loss, train_y, train_pred = evaluate(
            model,
            train_eval_loader,
            loss_func,
            device,
            device_name,
            model_dtype,
            f"Epoch {epoch + 1} Train metrics",
        )
        val_loss, val_y, val_pred = evaluate(
            model,
            val_loader,
            loss_func,
            device,
            device_name,
            model_dtype,
            f"Epoch {epoch + 1} Validation",
        )

        print_metrics(f"Epoch {epoch + 1} Train", train_eval_loss, train_y, train_pred)
        print_metrics(f"Epoch {epoch + 1} Validation", val_loss, val_y, val_pred)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            patience_counter = 0
            best_lora_state = {
                key: value.detach().cpu().clone()
                for key, value in get_peft_model_state_dict(model.qwen_encoder).items()
            }
            torch.save(model.mscan.state_dict(), args.best_mscan_path)
            model.qwen_encoder.save_pretrained(args.best_adapter_dir)
            print(f"Validation loss improved; saved best checkpoint from epoch {best_epoch}.")
        else:
            patience_counter += 1
            print(f"No validation-loss improvement: {patience_counter}/{args.patience}")
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch + 1}; best epoch was {best_epoch}.")
                break

    if best_lora_state is None:
        raise RuntimeError("No validation checkpoint was saved.")

    set_peft_model_state_dict(model.qwen_encoder, best_lora_state)
    model.mscan.load_state_dict(torch.load(args.best_mscan_path, map_location=device))

    print(f"\nEvaluating best validation checkpoint (epoch {best_epoch}) on test set once.")
    test_loss, test_y, test_pred = evaluate(
        model,
        test_loader,
        loss_func,
        device,
        device_name,
        model_dtype,
        "Final Test Evaluation",
    )
    print_metrics("Final Test", test_loss, test_y, test_pred)
    print(f"Best validation loss: {best_val_loss:.4f} at epoch {best_epoch}")
    print(f"Saved MSCAN checkpoint: {args.best_mscan_path}")
    print(f"Saved LoRA adapter: {args.best_adapter_dir}/")


if __name__ == "__main__":
    train()