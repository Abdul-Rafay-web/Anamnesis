"""Stage 1: Contrastive Fine-Tuning of SapBERT with InfoNCE + Hard Negatives.

Base model: `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` (110M params, CLS pooling).
Objective:  InfoNCE (Multiple Negatives Ranking) with in-batch negatives PLUS
            explicit same-family / opposite-laterality hard negatives.

Run on Google Colab / Kaggle GPU:
    python training/train_biencoder.py --epochs 4 --batch-size 64
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

DEFAULT_MODEL = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class ContrastiveTripletDataset(Dataset[dict[str, Any]]):
    """Yields (query, positive_text, hard_negative_texts) triplets."""

    def __init__(self, rows: list[dict[str, Any]], num_hard_negs: int = 2) -> None:
        self.rows = rows
        self.num_hard_negs = num_hard_negs

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        negs: list[str] = list(row.get("hard_negative_texts") or [])
        if len(negs) > self.num_hard_negs:
            # Always keep the #1 hardest negative (usually opposite laterality) + random sample
            chosen = [negs[0], *random.sample(negs[1:], self.num_hard_negs - 1)]
        else:
            chosen = negs
        return {
            "query": str(row["query"]),
            "positive": str(row["positive_text"]),
            "hard_negs": chosen,
        }


def cls_pool_and_normalize(model_output: Any) -> torch.Tensor:
    """SapBERT uses [CLS] token pooling + L2 unit normalization."""
    cls_emb: torch.Tensor = model_output.last_hidden_state[:, 0]
    return F.normalize(cls_emb, p=2, dim=-1)


@torch.no_grad()
def encode_texts(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    texts: list[str],
    device: torch.device,
    batch_size: int = 128,
    max_length: int = 64,
) -> torch.Tensor:
    model.eval()
    chunks: list[torch.Tensor] = []
    use_amp = device.type == "cuda"
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            out = model(**enc)
            emb = cls_pool_and_normalize(out)
        chunks.append(emb.float().cpu())
    return torch.cat(chunks, dim=0)


def evaluate_retrieval(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    catalog: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    device: torch.device,
    max_length: int = 64,
    return_top_k: int = 0,
) -> tuple[dict[str, float], list[list[str]]]:
    """Compute Recall@1, Recall@5, Recall@10, MRR@10 against the full catalog."""
    catalog_ids = [str(c["code_id"]) for c in catalog]
    catalog_texts = [str(c["text"]) for c in catalog]
    queries = [str(r["query"]) for r in eval_rows]
    gold_ids = [str(r["code_id"]) for r in eval_rows]

    cat_emb = encode_texts(model, tokenizer, catalog_texts, device, max_length=max_length)
    q_emb = encode_texts(model, tokenizer, queries, device, max_length=max_length)

    sims = q_emb @ cat_emb.T  # [N_eval, N_catalog] cosine similarities
    top_k = max(10, return_top_k)
    top_indices = torch.topk(sims, k=min(top_k, len(catalog_ids)), dim=-1).indices.tolist()

    r1 = r5 = r10 = 0
    mrr10 = 0.0
    retrieved_ids: list[list[str]] = []

    for gold, idxs in zip(gold_ids, top_indices, strict=True):
        ranked = [catalog_ids[i] for i in idxs]
        if return_top_k > 0:
            retrieved_ids.append(ranked[:return_top_k])
        if gold == ranked[0]:
            r1 += 1
        if gold in ranked[:5]:
            r5 += 1
        if gold in ranked[:10]:
            r10 += 1
            rank = ranked[:10].index(gold) + 1
            mrr10 += 1.0 / rank

    n = max(1, len(eval_rows))
    metrics = {
        "n_queries": float(len(eval_rows)),
        "recall_at_1": round(r1 / n, 4),
        "recall_at_5": round(r5 / n, 4),
        "recall_at_10": round(r10 / n, 4),
        "mrr_at_10": round(mrr10 / n, 4),
    }
    return metrics, retrieved_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Contrastive fine-tuning for SapBERT")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--data-dir", type=Path, default=Path("training/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("training/checkpoints/sapbert"))
    parser.add_argument("--results-dir", type=Path, default=Path("training/results"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--num-hard-negs", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BiEncoder] Device: {device} | Base model: {args.model_name}")

    catalog = load_jsonl(args.data_dir / "catalog.jsonl")
    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    val_rows = load_jsonl(args.data_dir / "val.jsonl")
    test_rows = load_jsonl(args.data_dir / "test.jsonl")
    curated_test_rows = [r for r in test_rows if r.get("source") == "curated_clinical"]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(device)

    # 1. Baseline evaluation BEFORE fine-tuning
    print("[BiEncoder] Evaluating BASE SapBERT (before fine-tuning)...")
    base_val, _ = evaluate_retrieval(model, tokenizer, catalog, val_rows, device, args.max_length)
    base_test_all, _ = evaluate_retrieval(
        model, tokenizer, catalog, test_rows, device, args.max_length
    )
    base_test_curated, _ = evaluate_retrieval(
        model, tokenizer, catalog, curated_test_rows, device, args.max_length
    )
    print(f"  BASE Val       : {base_val}")
    print(f"  BASE Test (All): {base_test_all}")
    print(f"  BASE Test (Hard Clinical/Bilingual): {base_test_curated}")

    # 2. Contrastive training loop (InfoNCE + explicit hard negatives)
    dataset = ContrastiveTripletDataset(train_rows, num_hard_negs=args.num_hard_negs)

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        queries = [b["query"] for b in batch]
        positives = [b["positive"] for b in batch]
        hard_negs = [neg for b in batch for neg in b["hard_negs"]]
        return {"queries": queries, "positives": positives, "hard_negs": hard_negs}

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_fn,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    best_val_mrr = -1.0
    history: list[dict[str, Any]] = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        t0 = time.perf_counter()

        for step, batch in enumerate(loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            q_enc = tokenizer(
                batch["queries"],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)
            cand_texts = batch["positives"] + batch["hard_negs"]
            c_enc = tokenizer(
                cand_texts,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)

            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                q_emb = cls_pool_and_normalize(model(**q_enc))
                c_emb = cls_pool_and_normalize(model(**c_enc))
                logits = (q_emb @ c_emb.T) / args.temperature
                labels = torch.arange(q_emb.size(0), device=device)
                loss = F.cross_entropy(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item())

            if step % max(1, len(loader) // 4) == 0 or step == len(loader):
                print(
                    f"  Epoch {epoch}/{args.epochs} | Step {step}/{len(loader)} "
                    f"| Loss: {running_loss / step:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}"
                )

        avg_loss = round(running_loss / max(1, len(loader)), 4)
        val_metrics, _ = evaluate_retrieval(
            model, tokenizer, catalog, val_rows, device, args.max_length
        )
        epoch_sec = round(time.perf_counter() - t0, 1)
        print(
            f"[Epoch {epoch}] {epoch_sec}s | Train Loss={avg_loss} "
            f"| Val R@1={val_metrics['recall_at_1']:.4f} "
            f"R@5={val_metrics['recall_at_5']:.4f} MRR@10={val_metrics['mrr_at_10']:.4f}"
        )
        history.append(
            {"epoch": epoch, "train_loss": avg_loss, "val": val_metrics, "sec": epoch_sec}
        )

        if val_metrics["mrr_at_10"] > best_val_mrr:
            best_val_mrr = val_metrics["mrr_at_10"]
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)
            print(f"  -> Saved new best checkpoint (Val MRR@10={best_val_mrr:.4f})")

    total_train_sec = round(time.perf_counter() - started, 1)

    # 3. Reload best checkpoint and evaluate on held-out TEST set
    best_model = AutoModel.from_pretrained(args.output_dir).to(device)
    ft_test_all, test_top10 = evaluate_retrieval(
        best_model, tokenizer, catalog, test_rows, device, args.max_length, return_top_k=10
    )
    ft_test_curated, _ = evaluate_retrieval(
        best_model, tokenizer, catalog, curated_test_rows, device, args.max_length
    )

    # Also mine top-10 candidates for val/train to feed Stage 2 Cross-Encoder
    _, val_top10 = evaluate_retrieval(
        best_model, tokenizer, catalog, val_rows, device, args.max_length, return_top_k=10
    )

    print("\n=== STAGE 1 RESULTS (Held-Out Test Set) ===")
    print(f"  Full Test ({int(ft_test_all['n_queries'])} queries):")
    print(f"    Recall@1 : {base_test_all['recall_at_1']:.4f} -> {ft_test_all['recall_at_1']:.4f}")
    print(f"    Recall@5 : {base_test_all['recall_at_5']:.4f} -> {ft_test_all['recall_at_5']:.4f}")
    print(f"    MRR@10   : {base_test_all['mrr_at_10']:.4f} -> {ft_test_all['mrr_at_10']:.4f}")
    print(f"  Hard Clinical / Bilingual Test ({int(ft_test_curated['n_queries'])} queries):")
    bc, fc = base_test_curated, ft_test_curated
    print(f"    Recall@1 : {bc['recall_at_1']:.4f} -> {fc['recall_at_1']:.4f}")
    print(f"    Recall@5 : {bc['recall_at_5']:.4f} -> {fc['recall_at_5']:.4f}")
    print(f"    MRR@10   : {bc['mrr_at_10']:.4f} -> {fc['mrr_at_10']:.4f}")

    loss_desc = (
        f"InfoNCE(temperature={args.temperature}) + {args.num_hard_negs} explicit hard negatives"
    )
    result_payload = {
        "stage": "biencoder_sapbert_contrastive",
        "base_model": args.model_name,
        "loss": loss_desc,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "train_seconds": total_train_sec,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "base_test_all": base_test_all,
        "finetuned_test_all": ft_test_all,
        "base_test_curated": base_test_curated,
        "finetuned_test_curated": ft_test_curated,
        "epoch_history": history,
    }
    (args.results_dir / "biencoder_metrics.json").write_text(
        json.dumps(result_payload, indent=2) + "\n", encoding="utf-8"
    )
    (args.results_dir / "stage1_candidates.json").write_text(
        json.dumps({"val_top10": val_top10, "test_top10": test_top10}),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
