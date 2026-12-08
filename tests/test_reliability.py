import unittest

from scripts.reliability import (
    summarize_repeated_tasks,
    unbiased_pass_at_k,
)


class ReliabilityTests(unittest.TestCase):
    def test_unbiased_pass_at_k(self):
        self.assertEqual(unbiased_pass_at_k(10, 0, 3), 0.0)
        self.assertEqual(unbiased_pass_at_k(10, 10, 3), 1.0)
        self.assertIsNone(unbiased_pass_at_k(2, 1, 3))

    def test_strict_and_any_success(self):
        rows = []
        for task_id, outcomes in {
            "q1": [True, True, True],
            "q2": [True, False, True],
            "q3": [False, False, False],
        }.items():
            for passed in outcomes:
                rows.append({
                    "model_label": "model",
                    "question_id": task_id,
                    "end_to_end_pass": passed,
                })

        metrics, task_rows = summarize_repeated_tasks(rows, 3)
        self.assertEqual(metrics["model"]["pass_at_k_tasks"], 2)
        self.assertEqual(metrics["model"]["pass_pow_k_tasks"], 1)
        self.assertEqual(metrics["model"]["intermittent_failure_tasks"], 1)
        self.assertAlmostEqual(
            metrics["model"]["average_successes_per_task"],
            5 / 3,
        )
        self.assertEqual(len(task_rows), 3)


if __name__ == "__main__":
    unittest.main()
