"""Stage 2: Hard-Negative Fine-Tuning of Cross-Encoder Reranker + ONNX INT8 Export.

Base model: `cross-encoder/ms-marco-MiniLM-L-6-v2` (22M params).
Objective:  BCEWithLogitsLoss over (clinical_utterance, candidate_code) pairs with
            explicit same-family / opposite-laterality hard negatives.
Exports:    FP32 ONNX + INT8 dynamic-quantized ONNX with CPU latency benchmark.

Run on Google Colab / Kaggle GPU after Stage 1:
    python training/train_reranker.py --epochs 4 --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class PairwiseRerankDataset(Dataset[tuple[str, str, float]]):
    """Builds (query, candidate_text, binary_label) pairs using hard negatives."""

    def __init__(self, rows: list[dict[str, Any]], negs_per_pos: int = 3) -> None:
        self.pairs: list[tuple[str, str, float]] = []
        for row in rows:
            q = str(row["query"])
            pos = str(row["positive_text"])
            self.pairs.append((q, pos, 1.0))
            for neg in list(row.get("hard_negative_texts") or [])[:negs_per_pos]:
                self.pairs.append((q, str(neg), 0.0))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[str, str, float]:
        return self.pairs[idx]


@torch.no_grad()
def evaluate_reranker(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    eval_rows: list[dict[str, Any]],
    candidate_id_lists: list[list[str]],
    catalog_by_id: dict[str, str],
    device: torch.device,
    max_length: int = 96,
) -> dict[str, float]:
    """Rerank top-10 Stage-1 candidates and compute Top-1 Acc, Recall@3, MRR@5, NDCG@5."""
    model.eval()
    top1 = top3 = 0
    mrr5 = ndcg5 = 0.0
    use_amp = device.type == "cuda"

    for row, cand_ids in zip(eval_rows, candidate_id_lists, strict=True):
        gold = str(row["code_id"])
        # Ensure gold + hard negatives are evaluated fairly within candidate pool
        cands = list(cand_ids)
        if not cands:
            continue
        q = str(row["query"])
        cand_texts = [catalog_by_id[cid] for cid in cands]
        enc = tokenizer(
            [q] * len(cand_texts),
            cand_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(**enc).logits.squeeze(-1)
        scores = logits.float().cpu().tolist()
        if isinstance(scores, float):
            scores = [scores]
        ranked = [cid for _, cid in sorted(zip(scores, cands, strict=True), reverse=True)]

        if ranked[0] == gold:
            top1 += 1
        if gold in ranked[:3]:
            top3 += 1
        if gold in ranked[:5]:
            rank = ranked[:5].index(gold) + 1
            mrr5 += 1.0 / rank
            ndcg5 += 1.0 / math.log2(rank + 1.0)

    n = max(1, len(eval_rows))
    return {
        "n_queries": float(len(eval_rows)),
        "top1_accuracy": round(top1 / n, 4),
        "recall_at_3": round(top3 / n, 4),
        "mrr_at_5": round(mrr5 / n, 4),
        "ndcg_at_5": round(ndcg5 / n, 4),
    }


def export_and_benchmark_onnx(
    model_dir: Path,
    onnx_dir: Path,
    max_length: int = 96,
) -> dict[str, Any]:
    """Export fine-tuned Cross-Encoder to ONNX FP32 + INT8 and benchmark CPU latency."""
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    onnx_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = onnx_dir / "reranker_fp32.onnx"
    int8_path = onnx_dir / "reranker_int8.onnx"

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    cpu_model = AutoModelForSequenceClassification.from_pretrained(model_dir).to("cpu").eval()

    dummy = tokenizer(
        ["patient reports sharp right knee pain on stairs"] * 10,
        ["ICD10CM M25.561: Pain in right knee"] * 10,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    input_names = ["input_ids", "attention_mask"]
    dummy_tuple: tuple[torch.Tensor, ...] = (dummy["input_ids"], dummy["attention_mask"])
    dynamic_axes: dict[str, dict[int, str]] = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }
    if "token_type_ids" in dummy:
        input_names.append("token_type_ids")
        dummy_tuple = (*dummy_tuple, dummy["token_type_ids"])
        dynamic_axes["token_type_ids"] = {0: "batch", 1: "seq"}

    torch.onnx.export(
        cpu_model,
        dummy_tuple,
        str(fp32_path),
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=14,
    )
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    # Benchmark CPU inference latency (batch=10 candidates, 2 threads matching Anamnesis config)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1
    fp32_sess = ort.InferenceSession(
        str(fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    int8_sess = ort.InferenceSession(
        str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )

    ort_inputs = {name: dummy[name].numpy() for name in input_names}
    fp32_out = fp32_sess.run(None, ort_inputs)[0]
    int8_out = int8_sess.run(None, ort_inputs)[0]
    max_abs_diff = float(np.max(np.abs(fp32_out - int8_out)))

    latencies_ms: list[float] = []
    for _ in range(25):
        t0 = time.perf_counter()
        int8_sess.run(None, ort_inputs)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    latencies_ms.sort()

    return {
        "fp32_size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "int8_size_mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
        "int8_max_logit_diff": round(max_abs_diff, 4),
        "cpu_batch10_p50_ms": round(latencies_ms[len(latencies_ms) // 2], 2),
        "cpu_batch10_p95_ms": round(latencies_ms[int(len(latencies_ms) * 0.95)], 2),
    }


def write_markdown_report(combined: dict[str, Any], out_path: Path) -> None:
    s1 = combined.get("stage1_biencoder", {})
    s2 = combined.get("stage2_reranker", {})
    onnx = s2.get("onnx_int8", {})

    lines = [
        "# Anamnesis Real PyTorch Fine-Tuning Benchmark Report",
        "",
        f"- **GPU / Hardware**: `{s1.get('device', s2.get('device', 'unknown'))}`",
        f"- **Bi-Encoder**: `{s1.get('base_model', 'N/A')}` (InfoNCE + Hard Negatives)",
        f"- **Cross-Encoder**: `{s2.get('base_model', 'N/A')}` (BCE + Hard Negatives -> ONNX INT8)",
        "",
        "## Stage 1 — Contrastive Fine-Tuning of SapBERT (Full 562-Code Catalog Retrieval)",
        "",
        "| Split | Metric | Base SapBERT | Fine-Tuned SapBERT | Lift |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for label, bk, fk in [
        ("Full Test (1,202)", "base_test_all", "finetuned_test_all"),
        ("Hard Clinical / Bilingual (78)", "base_test_curated", "finetuned_test_curated"),
    ]:
        b = s1.get(bk, {})
        f = s1.get(fk, {})
        for mkey, mname in [
            ("recall_at_1", "Recall@1"),
            ("recall_at_5", "Recall@5"),
            ("mrr_at_10", "MRR@10"),
        ]:
            bv = float(b.get(mkey, 0.0))
            fv = float(f.get(mkey, 0.0))
            lift = (fv - bv) * 100
            lines.append(
                f"| {label} | {mname} | {bv * 100:.2f}% | **{fv * 100:.2f}%** | {lift:+.2f} pp |"
            )

    lines.extend(
        [
            "",
            "## Stage 2 — Hard-Negative Fine-Tuning of Cross-Encoder Reranker (Top-10 Rerank)",
            "",
            "| Split | Metric | Base Cross-Encoder | Fine-Tuned Cross-Encoder | Lift |",
            "| :--- | :--- | ---: | ---: | ---: |",
        ]
    )
    for label, bk, fk in [
        ("Full Test (1,202)", "base_test_all", "finetuned_test_all"),
        ("Hard Clinical / Bilingual (78)", "base_test_curated", "finetuned_test_curated"),
    ]:
        b = s2.get(bk, {})
        f = s2.get(fk, {})
        for mkey, mname in [
            ("top1_accuracy", "Top-1 Accuracy"),
            ("recall_at_3", "Recall@3"),
            ("ndcg_at_5", "NDCG@5"),
        ]:
            bv = float(b.get(mkey, 0.0))
            fv = float(f.get(mkey, 0.0))
            lift = (fv - bv) * 100
            lines.append(
                f"| {label} | {mname} | {bv * 100:.2f}% | **{fv * 100:.2f}%** | {lift:+.2f} pp |"
            )

    if onnx:
        fp32_mb = onnx.get("fp32_size_mb")
        int8_mb = onnx.get("int8_size_mb")
        p50 = onnx.get("cpu_batch10_p50_ms")
        p95 = onnx.get("cpu_batch10_p95_ms")
        lines.extend(
            [
                "",
                "## ONNX INT8 Quantization & CPU Serving Benchmark",
                "",
                f"- **FP32 Size**: `{fp32_mb} MB` -> **INT8 Size**: `{int8_mb} MB`",
                f"- **CPU Batch-10 Latency**: `p50 = {p50} ms`, `p95 = {p95} ms`",
                f"- **FP32 vs INT8 Max Logit Delta**: `{onnx.get('int8_max_logit_diff')}`",
            ]
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hard-negative fine-tuning for Cross-Encoder")
    parser.add_argument("--model-name", default=DEFAULT_RERANKER)
    parser.add_argument("--data-dir", type=Path, default=Path("training/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("training/checkpoints/reranker"))
    parser.add_argument("--onnx-dir", type=Path, default=Path("training/checkpoints/reranker_onnx"))
    parser.add_argument("--results-dir", type=Path, default=Path("training/results"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Reranker] Device: {device} | Base model: {args.model_name}")

    catalog = load_jsonl(args.data_dir / "catalog.jsonl")
    catalog_by_id = {str(c["code_id"]): str(c["text"]) for c in catalog}
    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    val_rows = load_jsonl(args.data_dir / "val.jsonl")
    test_rows = load_jsonl(args.data_dir / "test.jsonl")

    cand_file = args.results_dir / "stage1_candidates.json"
    if cand_file.exists():
        cand_data = json.loads(cand_file.read_text(encoding="utf-8"))
        val_cands: list[list[str]] = cand_data["val_top10"]
        test_cands: list[list[str]] = cand_data["test_top10"]
    else:
        val_cands = [[str(r["code_id"]), *list(r["hard_negative_ids"])] for r in val_rows]
        test_cands = [[str(r["code_id"]), *list(r["hard_negative_ids"])] for r in test_rows]

    curated_pairs = [
        (r, c)
        for r, c in zip(test_rows, test_cands, strict=True)
        if r.get("source") == "curated_clinical"
    ]
    curated_rows = [p[0] for p in curated_pairs]
    curated_cands = [p[1] for p in curated_pairs]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=1).to(
        device
    )

    print("[Reranker] Evaluating BASE Cross-Encoder (before fine-tuning)...")
    base_test_all = evaluate_reranker(
        model, tokenizer, test_rows, test_cands, catalog_by_id, device, args.max_length
    )
    base_test_curated = evaluate_reranker(
        model, tokenizer, curated_rows, curated_cands, catalog_by_id, device, args.max_length
    )
    print(f"  BASE Test (All): {base_test_all}")
    print(f"  BASE Test (Hard Clinical/Bilingual): {base_test_curated}")

    dataset = PairwiseRerankDataset(train_rows, negs_per_pos=3)

    def collate_fn(batch: list[tuple[str, str, float]]) -> dict[str, Any]:
        return {
            "queries": [b[0] for b in batch],
            "cands": [b[1] for b in batch],
            "labels": torch.tensor([b[2] for b in batch], dtype=torch.float32),
        }

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )
    pos_weight = torch.tensor([3.0], device=device)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    best_val_top1 = -1.0
    history: list[dict[str, Any]] = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        t0 = time.perf_counter()

        for step, batch in enumerate(loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            enc = tokenizer(
                batch["queries"],
                batch["cands"],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(**enc).logits.squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)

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
                    f"| Loss: {running_loss / step:.4f}"
                )

        avg_loss = round(running_loss / max(1, len(loader)), 4)
        val_metrics = evaluate_reranker(
            model, tokenizer, val_rows, val_cands, catalog_by_id, device, args.max_length
        )
        epoch_sec = round(time.perf_counter() - t0, 1)
        print(
            f"[Epoch {epoch}] {epoch_sec}s | Train Loss={avg_loss} "
            f"| Val Top-1={val_metrics['top1_accuracy']:.4f} NDCG@5={val_metrics['ndcg_at_5']:.4f}"
        )
        history.append(
            {"epoch": epoch, "train_loss": avg_loss, "val": val_metrics, "sec": epoch_sec}
        )

        if val_metrics["top1_accuracy"] > best_val_top1:
            best_val_top1 = val_metrics["top1_accuracy"]
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)
            print(f"  -> Saved new best reranker (Val Top-1={best_val_top1:.4f})")

    total_train_sec = round(time.perf_counter() - started, 1)

    best_model = AutoModelForSequenceClassification.from_pretrained(args.output_dir).to(device)
    ft_test_all = evaluate_reranker(
        best_model, tokenizer, test_rows, test_cands, catalog_by_id, device, args.max_length
    )
    ft_test_curated = evaluate_reranker(
        best_model, tokenizer, curated_rows, curated_cands, catalog_by_id, device, args.max_length
    )

    print("[Reranker] Exporting ONNX FP32 + INT8 & benchmarking CPU latency...")
    onnx_stats = export_and_benchmark_onnx(args.output_dir, args.onnx_dir, args.max_length)
    print(f"  ONNX INT8 Stats: {onnx_stats}")

    stage2_payload = {
        "stage": "cross_encoder_reranker_hard_negatives",
        "base_model": args.model_name,
        "loss": "BCEWithLogitsLoss(pos_weight=3.0) with 3 explicit hard negatives per positive",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "train_seconds": total_train_sec,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "base_test_all": base_test_all,
        "finetuned_test_all": ft_test_all,
        "base_test_curated": base_test_curated,
        "finetuned_test_curated": ft_test_curated,
        "onnx_int8": onnx_stats,
        "epoch_history": history,
    }
    (args.results_dir / "reranker_metrics.json").write_text(
        json.dumps(stage2_payload, indent=2) + "\n", encoding="utf-8"
    )

    bi_file = args.results_dir / "biencoder_metrics.json"
    combined = {
        "stage1_biencoder": json.loads(bi_file.read_text(encoding="utf-8"))
        if bi_file.exists()
        else {},
        "stage2_reranker": stage2_payload,
    }
    (args.results_dir / "metrics.json").write_text(
        json.dumps(combined, indent=2) + "\n", encoding="utf-8"
    )
    write_markdown_report(combined, args.results_dir / "REPORT.md")
    print("\nSaved combined metrics -> training/results/metrics.json & REPORT.md")


if __name__ == "__main__":
    main()
