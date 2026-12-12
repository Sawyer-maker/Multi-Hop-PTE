import unittest
from unittest.mock import patch

from src.common import RERANK_PROMPTS, RELATION_RERANK_PROMPT_NAME, RerankerModel, path_document_text


class ReleaseTests(unittest.TestCase):
    def test_graph_scorer_uses_raw_predicates_and_spaced_arrows(self):
        relation = "location.country.languages_spoken"
        text = path_document_text(
            ["Jamaica", "Jamaican English"], [relation],
            relation_strategy="research_v2_no_prefix_raw",
            path_strategy="spaced_arrow",
            relation_map={relation: "languages spoken"},
        )
        self.assertEqual(text, "Jamaica -> languages spoken (location.country.languages_spoken) -> Jamaican English")

    @patch.dict("os.environ", PTE_RERANK_URL="http://localhost:30002/v1/rerank")
    @patch("src.common.requests.get")
    @patch("src.common.requests.post")
    def test_reranker_keeps_document_order_across_batches(self, post, get):
        model = "Qwen/Qwen3-Reranker-8B"
        get.return_value.json.return_value = {"data": [{"id": model}]}
        post.return_value.json.side_effect = [
            [{"index": 1, "score": 0.7}, {"index": 0, "score": 0.1}],
            [{"index": 0, "score": 0.4}],
        ]
        scorer = RerankerModel(model, batch_size=2)
        scores = scorer.score("question", ["a", "b", "c"], RELATION_RERANK_PROMPT_NAME)
        self.assertEqual(scores, [0.1, 0.7, 0.4])
        self.assertEqual(post.call_args.kwargs["json"]["instruct"], RERANK_PROMPTS[RELATION_RERANK_PROMPT_NAME])
        with self.assertRaisesRegex(ValueError, "0.6B"):
            RerankerModel("Qwen/Qwen3-Reranker-0.6B")
