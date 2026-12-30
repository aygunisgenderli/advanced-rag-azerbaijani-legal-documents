"""Command-line demo and retrieval-only evaluation."""
import argparse
import json
from pathlib import Path
from rag.ingestion import download_pdf, read_strategy, create_chunks
from rag.retrieval import build_models, Retriever, EMBEDDING_MODEL, E5_EMBEDDING_MODEL, RERANKER_MODEL
from rag.generation import rag_pipeline
from rag.evaluation import evaluate

DEFAULT_QUERY = "What are the strategic goals for human resource development in AI?"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", default="data/az_ai_strategy.pdf")
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--backend", choices=["faiss", "numpy"], default="faiss")
    parser.add_argument("--embedding", choices=["minilm", "e5"], default="e5")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--retrieve-only", action="store_true")
    args = parser.parse_args()
    document = read_strategy(download_pdf(args.pdf))
    chunks = create_chunks(document["sections"])
    embedding_name = E5_EMBEDDING_MODEL if args.embedding == "e5" else EMBEDDING_MODEL
    embedder, reranker = build_models(embedding_name)
    retriever = Retriever(chunks, embedder, args.backend, embedding_model=embedding_name)
    print(f"Indexed {len(chunks)} chunks; shape {retriever.embeddings.shape}; PDF SHA256: {document['sha256']}")
    if args.evaluate:
        report = evaluate(retriever, reranker, document["sections"])
        report.update(pdf_sha256=document["sha256"], embedding_model=embedding_name,
                      reranker_model=RERANKER_MODEL, backend=args.backend)
        output = Path(f"results/evaluation_{args.embedding}.json")
        output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report["summary"], indent=2))
        print("Saved", output)
        return
    result = rag_pipeline(args.query, retriever, reranker, generate=not args.retrieve_only)
    for stage in ("initial", "final"):
        print(f"\n{stage.upper()}:")
        for c in result[stage]:
            print(c.chunk.id, f"section={c.chunk.section}", f"pages={c.chunk.pages}",
                  f"cosine={c.cosine:.4f}", f"rerank={c.rerank_score}")
            print(c.chunk.text)
    if "answer" in result:
        print("\n" + result["answer"])
        for s in result["sources"]:
            print(f"[{s['id']}] section {s['section']}, pages {s['pages']}: {s['url']}")


if __name__ == "__main__":
    main()
