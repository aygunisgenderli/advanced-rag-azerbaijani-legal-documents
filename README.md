# Advanced RAG for Azerbaijani Legal Documents

A multilingual retrieval-augmented generation (RAG) pipeline for the **National AI Strategy of Azerbaijan, 2025–2028**. This project extends a course assignment into a reproducible document QA workflow, with cross-encoder reranking, source citations, and a retrieval benchmark.

The system accepts Azerbaijani or English questions and generates an Azerbaijani-language answer grounded in the supplied context.

## Architecture

```mermaid
flowchart TD
    A[Official PDF] --> B[Validate sections 1–7]
    B --> C[500-character chunks / 50 overlap]
    C --> D[Multilingual embeddings (E5 / MiniLM)]
    D --> E[Normalized FAISS index]
    Q[Question] --> F[Query embedding]
    F --> G[Cosine similarity / top 10]
    E --> G
    G --> H[Multilingual BGE cross-encoder]
    H --> I[Top 3 passages + page metadata]
    I --> J[Gemini + grounded system prompt]
    Q --> J
    J --> K[Azerbaijani answer + validated source IDs]
```

| Component | Implementation |
|---|---|
| Official source | [Presidential strategy, 19 March 2025](https://president.az/az/articles/view/68365) |
| PDF extraction | PyMuPDF; heading and physical-page validation |
| Chunking | 500 characters, 50 overlap, section-aware |
| Embedding model | [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (default); [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) (original baseline) |
| Retrieval | L2-normalized FAISS IndexFlatIP (exact cosine), optional NumPy |
| Reranker | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) |
| Generation | Gemini via [Google Gen AI SDK](https://ai.google.dev/gemini-api/docs/text-generation), configurable model |
| Evaluation | 10 bilingual questions; clause-based relevance labels; baseline vs reranked rankings |

### Data scope and provenance

The official [PDF](https://static.president.az/upload/Files/2025/03/19/5a0fb1886a7316cb1b95458f366c1bd6_3415396.pdf) has 24 physical pages. The cover and table of contents are extracted separately; only the seven substantive sections (pages 3–15) are indexed. The parser verifies the known edition's headings, including the Section 8 heading on page 16, before splitting by exact boundary. It raises an error if the expected structure is missing rather than using an arbitrary percentage of the text.

The original notebook's saved ranking included Section 8 material and selected unrelated passages for the assignment's human-resource question. The updated parser corrects the scope, and the multilingual cross-encoder is intended to address the language mismatch. Improvement must be measured rather than assumed.

## Quick start

Recommended: Python 3.11 or 3.12. Run commands from the repository root.

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The first run downloads the official PDF and pretrained models; allow several GB of disk space and time for model loading. CPU execution is supported but reranking can be slow. For CPU-only PyTorch installation, follow [PyTorch installation guidance](https://pytorch.org/get-started/locally/) before installing the remaining dependencies. If downloading the PDF fails, save it manually as `data/az_ai_strategy.pdf` from the official source.

### Retrieval and reranking (no API key)

```bash
python run.py --retrieve-only --query "What are the strategic goals for human resource development in AI?"
```

For a NumPy vector store instead of FAISS, add `--backend numpy`. E5 is the default because it performed better on the measured benchmark. Its query and passage prefixes are handled automatically. To reproduce the original MiniLM configuration, add `--embedding minilm`.

### Generate an answer

Copy `.env.example` to `.env` (Windows: `Copy-Item .env.example .env`; macOS/Linux: `cp .env.example .env`). Configure your own authorized Gemini API key locally. Never commit or share the key. The model defaults to the original notebook's `gemini-2.5-flash`; set `GEMINI_MODEL` to an available model if needed. Model availability, quotas and API costs depend on the provider and account.

```bash
python run.py --query "Azərbaycanın süni intellekt üzrə infrastruktur planları nələrdir?"
```

For the notebook workflow:

```bash
python -m jupyterlab
```

Open `advanced_rag_pipeline.ipynb` and run cells in sequence. The generation cell skips calls without a configured key.

A retrieved citation has the format `[C001]`, followed by the actual section and physical PDF pages, with a source link. The generator is instructed to abstain if the evidence is insufficient. The validator rejects missing or unknown chunk IDs; it does not independently prove that a cited passage entails every claim.

## Evaluation

```bash
python run.py --evaluate
```

The benchmark uses ten hand-selected questions with identifiable evidence in sections 4–7, specified by clause IDs (or an entire short section). Gold chunk IDs are derived from overlap with those source spans, so the labels do not depend on hard-coded chunk IDs. These are targeted, incomplete relevance annotations, not an exhaustive judgment of every relevant passage.

The report compares:
- Initial dense retrieval at K=10 (candidate pool coverage).
- Dense retrieval top 3 (baseline).
- Cross-encoder reranking top 3 (same cutoff for a fair comparison).

Metrics: Hit Rate, Precision, Recall, MRR and nDCG using binary relevance; per-query timings in milliseconds. A reranker cannot recover relevant passages absent from the candidate pool. CLI reports are saved locally to `results/evaluation_minilm.json` or `results/evaluation_e5.json`. The notebook writes `results/evaluation.json`. Measured benchmark snapshots are included separately. The benchmark measures retrieval relevance, not LLM factual accuracy or answer completeness.

### Measured results (10 questions)

| Embedding + ranking | Hit@3 | Recall@3 | MRR@3 | nDCG@3 |
|---|---:|---:|---:|---:|
| MiniLM, dense | 0.30 | 0.25 | 0.167 | 0.181 |
| MiniLM + BGE | 0.40 | 0.30 | 0.350 | 0.300 |
| E5, dense | 0.40 | 0.30 | 0.267 | 0.242 |
| E5 + BGE | 0.60 | 0.50 | 0.483 | 0.450 |

E5 increased the initial Hit@10 from 0.40 to 0.80. This supports making E5 the default for this prototype, but the benchmark is small and was used for model selection; it is not an independent test set. Four questions still missed their labeled evidence at top 3.

See [TEST_REPORT.md](TEST_REPORT.md) for full results, test scope and limitations. Run both configurations with `python run.py --evaluate --embedding minilm` and `python run.py --evaluate --embedding e5`.

## Project layout

```text
advanced-rag-azerbaijani-legal-documents/
├── advanced_rag_pipeline.ipynb
├── run.py
├── rag/
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── generation.py
│   └── evaluation.py
├── data/
│   └── evaluation_questions.json
├── tests/
│   └── test_pipeline.py
├── results/
│   ├── benchmark_e5.json
│   ├── benchmark_minilm.json
│   └── .gitkeep
├── README.md
├── TEST_REPORT.md
├── requirements.txt
├── .env.example
└── .gitignore
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover chunk boundaries, PDF scope (when the official PDF is present), normalized cosine search, FAISS/NumPy parity, cross-encoder ranking logic using a deterministic test double, metric calculations, missing-key handling, citation validation and a mocked Gemini SDK call. No original secret is included, and no live Gemini call is needed for unit tests.

## Limitations

- The parser is deliberately specific to the verified March 2025 edition; other PDFs need their own extraction configuration.
- Fixed character windows can break words or sentences. Section boundaries and overlap reduce, but do not eliminate, context loss.
- Multilingual support does not guarantee high relevance for Azerbaijani. Empirical evaluation is necessary.
- The small, targeted benchmark is not a production-grade or independently annotated gold standard.
- Source IDs are checked mechanically; a human should verify factual claims against the PDF.
- This is an educational prototype, not legal advice or a source of current implementation status. Strategy commitments should not be presented as completed actions.
- PDF, model weights, temporary generated reports and local credentials are excluded; measured benchmark snapshots are retained.

## References

- [Official strategy and PDF](https://president.az/az/articles/view/68365)
- [Multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small)
- [Sentence Transformers multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
- [BGE multilingual reranker](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Gemini text generation](https://ai.google.dev/gemini-api/docs/text-generation)
