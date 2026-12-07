import unittest

from scripts.rag_benchmark import (
    BM25Index,
    CORPUS_PATH,
    QUESTIONS_PATH,
    citation_scores,
    fact_score,
    load_jsonl,
    retrieval_metrics,
)


class RagBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents = load_jsonl(CORPUS_PATH)
        cls.questions = load_jsonl(QUESTIONS_PATH)
        cls.index = BM25Index(cls.documents)

    def test_unique_ids(self):
        document_ids = [document["id"] for document in self.documents]
        question_ids = [question["id"] for question in self.questions]
        self.assertEqual(len(document_ids), len(set(document_ids)))
        self.assertEqual(len(question_ids), len(set(question_ids)))

    def test_relevant_documents_exist(self):
        document_ids = {document["id"] for document in self.documents}
        for question in self.questions:
            self.assertTrue(
                set(question["relevant_doc_ids"]) <= document_ids,
                question["id"],
            )

    def test_bm25_retrieves_first_document(self):
        question = self.questions[0]
        results = self.index.search(question["question"], top_k=4)
        self.assertEqual(results[0]["id"], "doc-001")

    def test_fact_and_citation_scores(self):
        facts, missing = fact_score(
            "最少 12 位，最近 5 个密码不能重复。",
            [["12"], ["5"]],
        )
        self.assertEqual(facts, 1.0)
        self.assertEqual(missing, [])
        precision, recall = citation_scores(
            ["doc-001", "doc-002"],
            ["doc-001"],
        )
        self.assertEqual(precision, 0.5)
        self.assertEqual(recall, 1.0)

    def test_retrieval_metrics(self):
        metrics = retrieval_metrics(
            ["doc-002", "doc-001", "doc-003"],
            ["doc-001"],
        )
        self.assertEqual(metrics["hit"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["reciprocal_rank"], 0.5)
        self.assertGreater(metrics["ndcg"], 0)


if __name__ == "__main__":
    unittest.main()
