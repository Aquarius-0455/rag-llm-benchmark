import unittest

from scripts.hybrid_benchmark import rrf_fuse
from scripts.rag_benchmark import load_jsonl
from scripts.hybrid_benchmark import HARD_QUESTIONS_PATH


class HybridBenchmarkTests(unittest.TestCase):
    def test_rrf_fuses_two_rankings(self):
        fused = rrf_fuse(
            [
                ["doc-001", "doc-002", "doc-003"],
                ["doc-002", "doc-001", "doc-004"],
            ],
            rrf_k=60,
            top_k=3,
        )
        self.assertEqual(fused[:2], ["doc-001", "doc-002"])
        self.assertIn("doc-003", fused)

    def test_hard_questions_are_valid(self):
        questions = load_jsonl(HARD_QUESTIONS_PATH)
        self.assertEqual(len(questions), 23)
        self.assertEqual(len({question["id"] for question in questions}), 23)
        self.assertEqual(
            sum(1 for question in questions if not question["answerable"]),
            5,
        )


if __name__ == "__main__":
    unittest.main()
