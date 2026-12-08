# Anamnesis Real PyTorch Fine-Tuning Benchmark Report

- **GPU / Hardware**: `Tesla T4` (Google Colab, `fp16` mixed precision)
- **Dataset**: 562 Anamnesis codes (532 public-domain ICD-10-CM + 30 clean CPT), 4,998 train / 1,176 val / 1,202 strictly held-out test queries (0% query overlap), including 78 curated layperson / clinician-shorthand / bilingual Roman-Urdu test utterances.
- **Stage 1 Bi-Encoder**: `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` (110M params, InfoNCE `τ=0.05` + 2 explicit opposite-laterality / same-family hard negatives, 4 epochs, 129.4s).
- **Stage 2 Cross-Encoder**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (22M params, `BCEWithLogitsLoss(pos_weight=3.0)` + 3 explicit hard negatives per positive, 4 epochs, exported to single-file INT8 ONNX).

## Stage 1 — Contrastive Fine-Tuning of SapBERT (Full 562-Code Catalog Retrieval)

| Split | Metric | Base SapBERT | Fine-Tuned SapBERT | Lift |
| :--- | :--- | ---: | ---: | ---: |
| Full Test (1,202) | Recall@1 | 78.79% | **98.84%** | +20.05 pp |
| Full Test (1,202) | Recall@5 | 94.34% | **99.58%** | +5.24 pp |
| Full Test (1,202) | MRR@10 | 85.68% | **99.11%** | +13.43 pp |
| Hard Clinical / Bilingual (78) | Recall@1 | 53.85% | **82.05%** | +28.20 pp |
| Hard Clinical / Bilingual (78) | Recall@5 | 66.67% | **93.59%** | +26.92 pp |
| Hard Clinical / Bilingual (78) | MRR@10 | 59.66% | **86.29%** | +26.63 pp |

## Stage 2 — Hard-Negative Fine-Tuning of Cross-Encoder Reranker (Top-10 Rerank)

| Split | Metric | Base Cross-Encoder | Fine-Tuned Cross-Encoder | Lift |
| :--- | :--- | ---: | ---: | ---: |
| Full Test (1,202) | Top-1 Accuracy | 68.64% | **95.84%** | +27.20 pp |
| Full Test (1,202) | Recall@3 | 91.93% | **98.67%** | +6.74 pp |
| Full Test (1,202) | NDCG@5 | 84.16% | **97.75%** | +13.59 pp |
| Hard Clinical / Bilingual (78) | Top-1 Accuracy | 50.00% | **58.97%** | +8.97 pp |
| Hard Clinical / Bilingual (78) | Recall@3 | 66.67% | **79.49%** | +12.82 pp |
| Hard Clinical / Bilingual (78) | NDCG@5 | 62.99% | **74.39%** | +11.40 pp |

## ONNX INT8 Quantization & CPU Serving Benchmark

- **Single-File INT8 Model Size**: `22.42 MB` (dynamic INT8 quantization of 22M-param MiniLM cross-encoder)
- **CPU Batch-10 Latency (2 threads)**: `p50 = 220.56 ms`, `p95 = 301.77 ms`
- **FP32 vs INT8 Max Logit Delta**: `1.3353`
