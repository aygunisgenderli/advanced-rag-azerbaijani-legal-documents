import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock
import numpy as np
from rag.ingestion import Section, create_chunks, read_strategy
from rag.retrieval import Candidate, Retriever, normalize_vectors, rerank, E5_EMBEDDING_MODEL
from rag.generation import ABSTAIN, make_context, validate_answer, generate_answer, rag_pipeline
from rag.evaluation import load_questions, relevant_ids, metrics, evaluate


class FakeEmbedder:
    def encode(self, texts, **kwargs):
        vectors = {"alpha": [1, 0], "beta": [0, 2], "gamma": [1, 1], "query": [4, 0]}
        return np.array([vectors.get(t, [1, 0]) for t in texts], dtype=np.float32)


class FakeReranker:
    def predict(self, pairs):
        return [10 if text == "beta" else 0 for _, text in pairs]


def fixture():
    sections = [Section(i, f"S{i}", text, ((i+2, 0, len(text)),))
                for i, text in enumerate(["alpha", "beta", "gamma"], 1)]
    return sections, create_chunks(sections)


class ChunkTests(unittest.TestCase):
    def test_overlap_and_page_mapping(self):
        text = "a"*600 + "b"*400
        s = Section(1, "One", text, ((3, 0, 600), (4, 600, 1000)))
        chunks = create_chunks([s])
        self.assertEqual([len(c.text) for c in chunks], [500, 500, 100])
        self.assertEqual(chunks[0].text[-50:], chunks[1].text[:50])
        self.assertEqual(chunks[1].pages, (3, 4))
        self.assertEqual(chunks[-1].end, 1000)

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            create_chunks([], 500, 500)

    def test_no_cross_section_chunk(self):
        _, chunks = fixture()
        self.assertEqual([c.section for c in chunks], [1, 2, 3])


class RetrievalTests(unittest.TestCase):
    def test_cosine_and_topk(self):
        _, chunks = fixture()
        r = Retriever(chunks, FakeEmbedder(), "numpy")
        results = r.search("query", 10)
        self.assertEqual([c.chunk.text for c in results], ["alpha", "gamma", "beta"])
        self.assertAlmostEqual(results[0].cosine, 1)
        self.assertAlmostEqual(results[1].cosine, 2**-.5, places=6)

    def test_e5_prefixes(self):
        _, chunks = fixture()
        embedder = MagicMock()
        embedder.encode.side_effect = [np.array([[1,0],[0,1],[1,1]]), np.array([[1,0]])]
        r = Retriever(chunks, embedder, "numpy", embedding_model=E5_EMBEDDING_MODEL)
        r.search("query")
        self.assertEqual(embedder.encode.call_args_list[0].args[0], ["passage: alpha", "passage: beta", "passage: gamma"])
        self.assertEqual(embedder.encode.call_args_list[1].args[0], ["query: query"])

    def test_faiss_matches_numpy(self):
        _, chunks = fixture()
        a = Retriever(chunks, FakeEmbedder(), "numpy").search("query")
        b = Retriever(chunks, FakeEmbedder(), "faiss").search("query")
        self.assertEqual([c.chunk.id for c in a], [c.chunk.id for c in b])
        np.testing.assert_allclose([c.cosine for c in a], [c.cosine for c in b], atol=1e-6)

    def test_rerank_reorders_and_does_not_mutate(self):
        _, chunks = fixture()
        initial = Retriever(chunks, FakeEmbedder(), "numpy").search("query")
        final = rerank("query", initial, FakeReranker(), 1)
        self.assertEqual(final[0].chunk.text, "beta")
        self.assertIsNone(initial[0].rerank_score)

    def test_bad_vector_and_query(self):
        with self.assertRaises(ValueError):
            normalize_vectors([[0, 0]])
        _, chunks = fixture()
        r = Retriever(chunks, FakeEmbedder(), "numpy")
        with self.assertRaises(ValueError):
            r.search(" ")

    def test_retrieval_only_pipeline(self):
        _, chunks = fixture()
        r = Retriever(chunks, FakeEmbedder(), "numpy")
        result = rag_pipeline("query", r, FakeReranker(), 3, 1, generate=False)
        self.assertEqual(result["final"][0].chunk.text, "beta")
        self.assertNotIn("answer", result)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        _, chunks = fixture()
        self.candidates = [Candidate(chunks[0], 1.0)]

    def test_citations(self):
        self.assertIn("[C001]", make_context(self.candidates))
        self.assertEqual(validate_answer("Cavab [C001].", self.candidates)[0]["pages"], [3])
        self.assertEqual(validate_answer(ABSTAIN, self.candidates), [])
        for bad in ["No citation", "Cavab [C099]", ""]:
            with self.assertRaises(ValueError):
                validate_answer(bad, self.candidates)

    @patch.dict(os.environ, {"GEMINI_API_KEY": ""})
    @patch("dotenv.load_dotenv")
    def test_missing_key(self, _):
        with self.assertRaises(RuntimeError):
            generate_answer("query", self.candidates)

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-placeholder"})
    @patch("google.genai.Client")
    def test_mock_sdk(self, factory):
        client = MagicMock()
        factory.return_value.__enter__.return_value = client
        client.models.generate_content.return_value = SimpleNamespace(text="Cavab [C001].")
        result = generate_answer("query", self.candidates, model="test-model")
        self.assertEqual(result["sources"][0]["section"], 1)
        call = client.models.generate_content.call_args.kwargs
        self.assertIn("[C001]", call["contents"])
        self.assertTrue(call["config"].system_instruction)
        self.assertEqual(call["model"], "test-model")


class EvaluationTests(unittest.TestCase):
    def test_metrics_known_values(self):
        m = metrics(["x", "a", "b"], {"a", "b"}, 3)
        self.assertAlmostEqual(m["precision"], 2/3)
        self.assertEqual(m["recall"], 1)
        self.assertEqual(m["mrr"], .5)
        self.assertGreater(m["ndcg"], 0)
        self.assertLess(m["ndcg"], 1)

    def test_fair_cutoff(self):
        sections, chunks = fixture()
        r = Retriever(chunks, FakeEmbedder(), "numpy")
        report = evaluate(r, FakeReranker(), sections, [
            {"id": "test", "question": "query", "section": 2, "clauses": []}], 3, 1)
        s = report["summary"]
        self.assertEqual(s["initial_at_k"]["recall"], 1)
        self.assertEqual(s["baseline_at_final_k"]["hit"], 0)
        self.assertEqual(s["reranked_at_final_k"]["hit"], 1)


@unittest.skipUnless(Path("data/az_ai_strategy.pdf").exists(), "Official PDF not downloaded")
class OfficialPDFTests(unittest.TestCase):
    def test_actual_document(self):
        doc = read_strategy("data/az_ai_strategy.pdf")
        sections = doc["sections"]
        self.assertEqual([s.number for s in sections], list(range(1, 8)))
        chunks = create_chunks(sections)
        self.assertEqual(len(chunks), 78)
        self.assertTrue(all(3 <= p <= 15 for c in chunks for p in c.pages))
        self.assertNotIn("8. Strategiyanın həyata keçirilməsi üzrə Tədbirlər Planı", sections[-1].text)
        self.assertEqual(chunks[-1].section, 7)
        for q in load_questions():
            self.assertTrue(relevant_ids(q, sections, chunks))

    def test_reject_truncated_pdf(self):
        import fitz
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "truncated.pdf"
            with fitz.open("data/az_ai_strategy.pdf") as pdf:
                pdf.delete_page(23)
                pdf.save(path)
            with self.assertRaises(ValueError):
                read_strategy(path)


if __name__ == "__main__":
    unittest.main()
