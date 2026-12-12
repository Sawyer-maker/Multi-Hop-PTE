from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eval.evaluate_results_corrected import eval_results
from eval.summarize_agent_prefix_outputs import extract_row as extract_summary_row
from eval.summarize_agent_prefix_outputs import run_slice, slim_prediction_row


class AgentPrefixEvalOutputTests(unittest.TestCase):
    def test_corrected_hit_keeps_hit_at_1_and_adds_hit_any(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "id": "q1",
                        "question": "who?",
                        "prediction": ["wrong", "gold answer"],
                        "ground_truth": ["gold answer"],
                        "prediction_stage": "initial",
                        "llm_call_count": 2,
                        "llm_prompt_tokens": 11,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            metrics = eval_results(
                path,
                {"q1": {"sub": True, "hop": 2}},
                {"q1": [("h", "r", "gold answer")]},
                output_name="detail.jsonl",
            )
            detail = json.loads((Path(tmp) / "detail.jsonl").read_text(encoding="utf-8"))

        self.assertEqual(metrics["hit"], 0.0)
        self.assertEqual(metrics["hit_at_1"], 0.0)
        self.assertEqual(metrics["hit_any"], 100.0)
        self.assertEqual(detail["hit"], 0.0)
        self.assertEqual(detail["hit_at_1"], 0.0)
        self.assertEqual(detail["hit_any"], 1.0)
        self.assertEqual(detail["prediction_stage"], "initial")
        self.assertEqual(detail["llm_call_count"], 2)
        self.assertEqual(detail["llm_prompt_tokens"], 11)

    def test_run_slice_leaves_only_corrected_detail_and_usage(self) -> None:
        rows = [
            {
                "id": "q1",
                "question": "who?",
                "prediction": ["gold answer"],
                "ground_truth": ["gold answer"],
                "llm_call_count": 1,
                "llm_prompt_tokens": 10,
                "llm_completion_tokens": 3,
                "llm_total_tokens": 13,
                "elapsed_seconds": 2.5,
                "llm_elapsed_seconds": 1.5,
                "llm_calls": [{"stage": "controller"}],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp) / "_eval_slices_initial"
            result = run_slice(
                "sub_true",
                rows,
                {"q1": {"sub": True, "hop": 1}},
                {"q1": [("h", "r", "gold answer")]},
                work_root,
            )
            files = sorted(path.name for path in work_root.iterdir())

        self.assertEqual(files, ["sub_true__corrected_detailed_eval_result.jsonl"])
        self.assertNotIn("evaluate_results", result)
        self.assertIn("evaluate_results_corrected", result)
        self.assertEqual(result["usage"]["llm_call_count"], 1)
        self.assertEqual(result["usage"]["llm_prompt_tokens"], 10)
        self.assertEqual(result["usage"]["non_llm_elapsed_seconds"], 1.0)

    def test_stage_prediction_row_preserves_full_useful_fields(self) -> None:
        row = slim_prediction_row(
            {
                "id": "q1",
                "question": "who?",
                "initial_prediction": ["ans"],
                "initial_source": "controller",
                "ground_truth": ["ans"],
                "llm_calls": [{"stage": "controller"}],
                "llm_total_tokens": 7,
            },
            "initial_prediction",
        )

        self.assertEqual(row["prediction"], ["ans"])
        self.assertEqual(row["prediction_stage"], "initial")
        self.assertEqual(row["prediction_source"], "controller")
        self.assertEqual(row["llm_calls"], [{"stage": "controller"}])
        self.assertEqual(row["llm_total_tokens"], 7)

    def test_full_mode_summary_maps_hit_to_hit_any_and_hit1_to_hit_at_1(self) -> None:
        row = extract_summary_row(
            {
                "model": "32B",
                "dataset": "cwq",
                "method_label": "Qwen3-Reranker-8B_reranker",
                "fh": "10",
                "sh": "5",
                "icl": "2",
                "compression": "compressed",
            },
            "final",
            {
                "evaluate_results_corrected": {
                    "hit": 11.0,
                    "hit_at_1": 22.0,
                    "hit_any": 33.0,
                    "f1": 44.0,
                    "exact_match": 55.0,
                    "precision": 66.0,
                    "recall": 77.0,
                    "micro_f1": 88.0,
                }
            },
            {
                "llm_call_count": 0.0,
                "llm_prompt_tokens": 0.0,
                "llm_completion_tokens": 0.0,
                "llm_total_tokens": 0.0,
                "sample_elapsed_seconds": 0.0,
                "llm_elapsed_seconds": 0.0,
                "non_llm_elapsed_seconds": 0.0,
            },
            {
                "tree_raw_chars": 0.0,
                "tree_rendered_chars": 0.0,
                "tree_compression_ratio": 0.0,
            },
            1,
        )

        self.assertEqual(row["Hit"], 33.0)
        self.assertEqual(row["Hit@1"], 22.0)


if __name__ == "__main__":
    unittest.main()
