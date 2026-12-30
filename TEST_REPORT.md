# Verification report

## Tested environment

Python 3.12.16 · CPU · NumPy 2.3.5 · PyMuPDF 1.26.6 · FAISS 1.16.1 · sentence-transformers 5.7.0 · PyTorch 2.16.0+cpu · google-genai 3.12.0.

The official PDF was downloaded successfully and inspected with PyMuPDF. Its SHA-256 is:

```text
aafab72084ef1cb64e005c76e0e1ee02c6b41e2727b0077e4ff69511eaf397ee
```

| Check | Actual result |
|---|---|
| Document physical pages | 24 |
| Extracted substantive sections | 1–7 |
| Indexed physical pages | 3–15 |
| Section 8 start verified | Page 16, excluded |
| Normalized section text lengths | 5932, 4187, 8441, 435, 2368, 12037, 353 characters |
| Indexed chunks | 78 |
| MiniLM and E5 embedding matrices | (78, 384) each |
| Automated tests | 16 passed, 0 failures |
| Notebook | Valid notebook schema; all code cells compile; outputs cleared |
| Secret scan | No Google API key pattern detected in deliverable source |
| Gemini integration | Mocked SDK call only; live generation not executed |

The previous notebook contained a literal secret. It was not reused, copied into this project, or tested. The owner should revoke that old key, even if it was never committed.

## Measured MiniLM + BGE results

Ten bilingual benchmark questions were evaluated using the real downloaded multilingual MiniLM and BGE reranker, FAISS, top-10 initial retrieval and top-3 final context.

| Metric | Initial @10 | Dense baseline @3 | Reranked @3 |
|---|---:|---:|---:|
| Hit rate | 0.400 | 0.300 | 0.400 |
| Precision | 0.040 | 0.100 | 0.133 |
| Recall | 0.300 | 0.250 | 0.300 |
| MRR | 0.192 | 0.167 | 0.350 |
| nDCG | 0.207 | 0.181 | 0.300 |

Mean measured retrieval time: 19.9 ms per question. Mean measured reranking time: 3545.7 ms per question. These timings exclude first-run downloads, model loading and indexing, and vary by device.

Reranking improved the measured top-3 ranking metrics, but the initial top-10 pool contained a labeled match for only four of the ten questions. The selected evidence for the original human-resource question was present in the final context (chunk C045). Relevant evidence beyond the manually labeled clauses may exist; this is a narrow retrieval benchmark, not a claim that 40% of all generated answers are correct.

Full per-question data: `results/benchmark_minilm.json`.

## Measured E5 + BGE results

The same ten questions, chunk corpus, FAISS backend and BGE reranker were used. E5 uses the model's query and passage prefixes.

| Metric | Initial @10 | Dense baseline @3 | Reranked @3 |
|---|---:|---:|---:|
| Hit rate | 0.800 | 0.400 | 0.600 |
| Precision | 0.090 | 0.133 | 0.233 |
| Recall | 0.600 | 0.300 | 0.500 |
| MRR | 0.339 | 0.267 | 0.483 |
| nDCG | 0.374 | 0.242 | 0.450 |

Mean measured retrieval: 20.9 ms. Mean reranking: 3854.1 ms. The original human-resource question had a labeled match at rank 1 after reranking (C045). The infrastructure question still missed its labeled specific clauses, although earlier summary passages may provide relevant evidence.

Full per-question data: `results/benchmark_e5.json`.

E5 is the default CLI/notebook configuration; MiniLM remains available for reproduction. The small benchmark was used for model selection and should not be interpreted as an independent estimate of production accuracy.

## Not tested

- Live Gemini generation or availability of the configured model for a particular account.
- Factual entailment of real LLM answers, actual abstention performance, or end-to-end answer correctness.
- Full notebook execution through a Jupyter kernel (the underlying CLI and model components were exercised; notebook structure and syntax were checked).
- Installation on Windows, GPU execution, dependency compatibility across every allowed version, and robustness to changed PDF editions.

No GitHub repository was created or modified.
