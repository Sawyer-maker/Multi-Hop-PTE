from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_agent_prefix_reasoning as agent
from build_subgraph_path_index_simple import simple_index_rows_path


class AgentPrefixReasoningTests(unittest.TestCase):
    def test_conservative_controller_policy_is_cli_default(self) -> None:
        original_argv = sys.argv
        try:
            sys.argv = ["run_agent_prefix_reasoning.py", "--dataset-name", "RoG-cwq"]
            args = agent.parse_args()
        finally:
            sys.argv = original_argv
        self.assertEqual(args.controller_expansion_policy, "legacy")
        self.assertEqual(args.final_answer_policy, "evidence_guard")
        self.assertEqual(args.kg_endpoint_fallback_limit, 3)
        self.assertEqual(args.initial_lookahead_hops, 2)
        self.assertEqual(args.request_seed, -1)

    def test_chat_request_seed_is_recorded_and_offset_by_prior_calls(self) -> None:
        captured: list[dict] = []

        class Completions:
            def create(self, **kwargs):
                captured.append(kwargs)
                return SimpleNamespace(
                    model_dump=lambda: {"model": "Qwen/Qwen3-8B", "usage": {}},
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content="{}"),
                            finish_reason="stop",
                        )
                    ],
                )

        client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
        args = argparse.Namespace(
            dry_run=False,
            model_name="Qwen/Qwen3-8B",
            temperature=0.0,
            max_tokens=16,
            effective_llm_provider="qwen_vllm",
            effective_response_format="none",
            openai_api_base="http://127.0.0.1:30000/v1",
            llm_provider="qwen_vllm",
            response_format="none",
            llm_thinking_mode="default",
            request_seed=2027,
        )
        calls = [{"stage": "earlier", "usage": {}}]
        agent.chat_or_empty(client, [{"role": "user", "content": "q"}], args, "final_answer", calls)
        self.assertEqual(captured[0]["seed"], 2028)
        self.assertEqual(calls[-1]["request_seed"], 2028)

    def test_simple_path_index_path_is_reranker_scoped(self) -> None:
        path = simple_index_rows_path("data", "RoG-cwq", "test", "Qwen/Qwen3-Reranker-8B")
        self.assertEqual(
            path.as_posix(),
            "data/subgraph_dataset/Qwen3-Reranker-8B/cwq/test_subgraph_path_index_simple.jsonl",
        )
        self.assertNotIn("Embedding", path.parts)

    def test_fallback_triple_limit_is_current_default(self) -> None:
        self.assertEqual(agent.FALLBACK_TRIPLE_LIMIT, 150)

    def test_union_selection_is_bounded_and_mixes_path_relation_rank(self) -> None:
        selected, source = agent.combine_ranked_relations(["p1", "p2", "p3"], ["r1", "r2", "p2"], "union", "union", 4)
        self.assertEqual(source, "union")
        self.assertEqual(selected, ["p1", "r1", "p2", "r2"])

    def test_intersection_and_empty_fallback_are_bounded(self) -> None:
        selected, source = agent.combine_ranked_relations(["a", "b", "c"], ["c", "b", "x"], "intersection", "union", 1)
        self.assertEqual((source, selected), ("intersection", ["b"]))
        selected, source = agent.combine_ranked_relations(["a", "b", "c"], ["x", "y", "z"], "intersection", "union", 2)
        self.assertEqual((source, selected), ("intersection_empty_union_fallback", ["a", "x"]))

    def test_effective_rank_limit_fixed_preserves_target(self) -> None:
        limit, stats = agent.effective_rank_limit([5.0, 4.0, 3.0, 2.0], 2, "fixed")
        self.assertEqual(limit, 2)
        self.assertFalse(stats["adaptive_changed"])

    def test_effective_rank_limit_score_gap_can_expand_but_not_shrink(self) -> None:
        expanded, expanded_stats = agent.effective_rank_limit(
            [5.0, 4.9, 4.8, 1.0, 0.9],
            2,
            "score_gap",
            min_k=1,
            max_k=5,
            score_gap_ratio=0.15,
        )
        recall_safe, recall_safe_stats = agent.effective_rank_limit(
            [5.0, 1.0, 0.9, 0.8, 0.7],
            3,
            "score_gap",
            min_k=1,
            max_k=5,
            score_gap_ratio=0.15,
        )
        self.assertEqual(expanded, 3)
        self.assertEqual(recall_safe, 3)
        self.assertTrue(expanded_stats["adaptive_changed"])
        self.assertFalse(recall_safe_stats["adaptive_changed"])

    def test_high_first_hop_budget_disables_adaptive_expansion(self) -> None:
        self.assertEqual(
            agent.effective_top_k_policies("score_gap", 15, 15),
            ("fixed", "fixed", "high_first_hop_budget"),
        )
        self.assertEqual(
            agent.effective_top_k_policies("score_gap", 15, 15, "fixed_first"),
            ("fixed", "score_gap", "high_first_hop_budget"),
        )
        self.assertEqual(agent.effective_top_k_policies("score_gap", 14, 15), ("score_gap", "score_gap", ""))
        self.assertEqual(agent.effective_top_k_policies("score_gap", 25, 0), ("score_gap", "score_gap", ""))

    def test_top_k_policy_for_args_supports_legacy_namespaces(self) -> None:
        args = argparse.Namespace(top_k_policy="score_gap", first_hop_top_k=25)
        self.assertEqual(agent.top_k_policy_for_args(args), ("fixed", "high_first_hop_budget"))
        self.assertEqual(
            agent.top_k_policies_for_args(args),
            ("fixed", "fixed", "high_first_hop_budget"),
        )

    def test_score_gap_ratios_can_differ_by_hop(self) -> None:
        args = argparse.Namespace(
            adaptive_score_gap_ratio=0.15,
            first_hop_score_gap_ratio=0.2,
            second_hop_score_gap_ratio=0.1,
        )
        self.assertEqual(agent.score_gap_ratios_for_args(args), (0.2, 0.1))

    def test_evidence_guard_restores_supported_initial_when_final_is_empty(self) -> None:
        initial = {
            "status": "answerable",
            "results": [
                {
                    "answer": "Canada",
                    "paths": ["Steve Nash->people.person.nationality->Canada"],
                    "evidence": "The validated path ends at Canada.",
                    "validated_paths": ["Steve Nash->people.person.nationality->Canada"],
                    "validated_path_records": [
                        {
                            "q_entity": "Steve Nash",
                            "nodes": ["Steve Nash", "Canada"],
                            "relations": ["people.person.nationality"],
                        }
                    ],
                }
            ],
        }
        guarded, report = agent.reconcile_final_answer(
            initial,
            {"status": "not_available", "results": []},
            "evidence_guard",
        )
        self.assertEqual(agent.final_predictions(guarded), ["Canada"])
        self.assertTrue(report["applied"])
        self.assertEqual(report["mode"], "initial_evidence_guard")

    def test_evidence_guard_does_not_restore_unsupported_initial(self) -> None:
        initial = {
            "status": "answerable",
            "results": [
                {
                    "answer": "Canada",
                    "paths": ["Steve Nash->people.person.place_of_birth->Johannesburg"],
                    "evidence": "Unsupported guess.",
                    "path_validation_failed": True,
                }
            ],
        }
        guarded, report = agent.reconcile_final_answer(
            initial,
            {"status": "not_available", "results": []},
            "evidence_guard",
        )
        self.assertEqual(guarded, {"status": "not_available", "results": []})
        self.assertFalse(report["applied"])

    def test_evidence_guard_keeps_nonempty_final_without_union(self) -> None:
        initial = {
            "status": "answerable",
            "results": [
                {
                    "answer": "Canada",
                    "paths": ["Steve Nash->people.person.nationality->Canada"],
                    "validated_paths": ["Steve Nash->people.person.nationality->Canada"],
                }
            ],
        }
        final = {
            "status": "answerable",
            "results": [
                {
                    "answer": "South Africa",
                    "paths": ["Steve Nash->people.person.place_of_birth->Johannesburg->location.location.containedby->South Africa"],
                    "reasoning_steps": ["The final verifier selected South Africa."],
                }
            ],
        }
        guarded, report = agent.reconcile_final_answer(initial, final, "evidence_guard")
        self.assertEqual(agent.final_predictions(guarded), ["South Africa"])
        self.assertFalse(report["applied"])

    def test_evidence_guard_uses_kg_endpoints_only_after_other_answers_are_empty(self) -> None:
        paths = [
            {"q_entity": "Lassen Peak", "direction": "forward", "nodes": ["Lassen Peak", "California"], "relations": ["containedby"]},
            {"q_entity": "Lassen Peak", "direction": "forward", "nodes": ["Lassen Peak", "Shasta County"], "relations": ["containedby"]},
        ]
        fallback = agent.kg_endpoint_fallback_result(paths, ["Lassen Peak"], 2)
        guarded, report = agent.reconcile_final_answer(
            {"status": "not_available", "results": []},
            {"status": "not_available", "results": []},
            "evidence_guard",
            fallback,
        )
        self.assertEqual(agent.final_predictions(guarded), ["California", "Shasta County"])
        self.assertEqual(report["mode"], "kg_endpoint_guard")

    def test_kg_endpoint_fallback_skips_topic_and_hidden_entities(self) -> None:
        paths = [
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "Q"], "relations": ["loop"]},
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "m.0123"], "relations": ["hidden"]},
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "Visible"], "relations": ["answer"]},
        ]
        result = agent.kg_endpoint_fallback_result(paths, ["Q"], 3)
        self.assertEqual(agent.final_predictions(result), ["Visible"])

    def test_expandable_seed_paths_skips_closed_and_already_expanded_paths(self) -> None:
        rows = [
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "A"], "relations": ["r1"]},
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "B", "C"], "relations": ["r2", "r3"]},
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "D"], "relations": ["r4"]},
        ]
        expanded = {agent.compact_reasoning_path_text(rows[0])}
        selected = agent.expandable_seed_paths(rows, max_depth=2, expanded_seed_keys=expanded)
        self.assertEqual([agent.compact_reasoning_path_text(row) for row in selected], ["Q->r4->D"])

    def test_expandable_seed_paths_skips_graph_dead_ends(self) -> None:
        dead = {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "Dead"], "relations": ["r_dead"]}
        live = {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "Live"], "relations": ["r_live"]}
        selected = agent.expandable_seed_paths(
            [dead, live],
            max_depth=3,
            expanded_seed_keys=set(),
            forward_adj={"Live": [("r_answer", "Answer")]},
            backward_adj={},
        )
        self.assertEqual(selected, [live])

    def test_corrected_prediction_hits_match_official_bidirectional_rule(self) -> None:
        hit_at_1, hit_any = agent.corrected_prediction_hits(
            ["Spanish"], ["Spanish Language"], "What language is spoken there?"
        )
        self.assertEqual((hit_at_1, hit_any), (1.0, 1.0))

    def test_retry_policy_does_not_stop_when_only_one_branch_reaches_max_depth(self) -> None:
        rows = [
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "A"], "relations": ["r1"]},
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "B", "C"], "relations": ["r2", "r3"]},
        ]
        self.assertTrue(agent.controller_round_limit_reached("legacy", 0, 6, rows, 2))
        self.assertFalse(agent.controller_round_limit_reached("retry_expandable", 0, 6, rows, 2))
        self.assertTrue(agent.controller_round_limit_reached("retry_expandable", 6, 6, rows, 2))

    def test_pruned_relation_only_retries_live_seed_without_union(self) -> None:
        originals = {
            "select_first_hop_entries": agent.select_first_hop_entries,
            "materialize_first_hop": agent.materialize_first_hop,
            "expand_and_select_hop": agent.expand_and_select_hop,
            "run_controller_on_tree": agent.run_controller_on_tree,
            "build_first_hop_recovery": agent.build_first_hop_recovery,
            "render_tree_guarded": agent.render_tree_guarded,
            "render_extension_windows_guarded": agent.render_extension_windows_guarded,
            "build_final_context": agent.build_final_context,
        }
        dead = {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "Dead"], "relations": ["r_dead"], "rerank_score": 0.0}
        live = {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "Live"], "relations": ["r_live"], "rerank_score": 1.0}
        answer_path = {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "Live", "Answer"], "relations": ["r_live", "r_answer"], "rerank_score": 1.0}
        expansion_modes: list[str] = []
        expansion_seeds: list[list[str]] = []
        expand_calls = 0
        controller_calls = 0

        def fake_expand(*args, **kwargs):
            nonlocal expand_calls
            expand_calls += 1
            if expand_calls == 1:
                return [], []
            expansion_modes.append(args[10])
            expansion_seeds.append([agent.seed_endpoint(row) for row in args[1]])
            if expand_calls == 2:
                return [], []
            return [answer_path], []

        def fake_controller(tree_text, sample, args, client, calls, stage):
            nonlocal controller_calls
            controller_calls += 1
            if controller_calls == 1:
                parsed = {"status": "pruned", "results": []}
            else:
                parsed = {
                    "status": "answerable",
                    "results": [{"answer": "Answer", "paths": ["Q->r_live->Live->r_answer->Answer"], "evidence": ""}],
                }
            return {"stage": stage, "parsed": parsed}, parsed

        try:
            agent.select_first_hop_entries = lambda *args, **kwargs: ([
                {"q_entity": "Q", "direction": "forward", "relation": "r_dead"},
                {"q_entity": "Q", "direction": "forward", "relation": "r_live"},
            ], [])
            agent.materialize_first_hop = lambda *args, **kwargs: [dead, live]
            agent.expand_and_select_hop = fake_expand
            agent.run_controller_on_tree = fake_controller
            agent.build_first_hop_recovery = lambda *args, **kwargs: ([], [], [])
            agent.render_tree_guarded = lambda *args, **kwargs: ("tree", False, 4, 4)
            agent.render_extension_windows_guarded = lambda *args, **kwargs: ("tree", False, 4, 4)
            agent.build_final_context = lambda *args, **kwargs: ("context", 1, False)
            args = argparse.Namespace(
                first_hop_top_k=2,
                second_hop_top_k=1,
                max_depth=2,
                dataset_name="RoG-webqsp",
                first_hop_selection_mode="relation_only",
                next_hop_selection_mode="relation_only",
                reranker_batch_size=1,
                matched_path_limit=20,
                context_char_budget=10000,
                max_expansion_seeds=1,
                controller_expansion_policy="retry_expandable",
                controller_max_rounds=4,
                final_answer_policy="evidence_guard",
                dry_run=True,
            )
            sample = {
                "id": "s1",
                "question": "Which answer?",
                "q_entity": ["Q"],
                "answer": ["Answer"],
                "graph": [["Q", "r_dead", "Dead"], ["Dead", "r_discard", "Discard"], ["Q", "r_live", "Live"], ["Live", "r_answer", "Answer"]],
            }
            row = agent.process_sample(
                sample,
                {"id": "s1", "ground": [{"hop": 2}]},
                {"relation_scores": {"r_dead": 3.0, "r_live": 2.0, "r_answer": 3.0, "r_discard": 1.0}, "triple_scores": {}, "triple_score_items": []},
                None,
                "",
                {},
                args,
                None,
            )
        finally:
            for name, value in originals.items():
                setattr(agent, name, value)

        self.assertEqual(expansion_modes, ["relation_only", "relation_only"])
        self.assertEqual(expansion_seeds, [["Dead"], ["Live"]])
        self.assertEqual(row["controller_stop_reason"], "answerable")
        self.assertGreaterEqual(row["controller_seed_retry_count"], 1)
        self.assertEqual(row["final_prediction"], ["Answer"])

    def test_relation_only_score_gap_uses_per_group_effective_k(self) -> None:
        forward = {"Q": [(f"r{i}", f"A{i}") for i in range(1, 6)]}
        triple_scores = {("Q", f"r{i}", f"A{i}"): float(6 - i) for i in range(1, 6)}
        relation_scores = {"r1": 5.0, "r2": 4.9, "r3": 4.8, "r4": 1.0, "r5": 0.9}
        entries, stats = agent.top_relation_entries_for_q_entity(
            "Q",
            forward,
            {},
            triple_scores,
            relation_scores,
            2,
            "relation_only",
            "union",
            top_k_policy="score_gap",
            min_k=1,
            max_k=5,
            score_gap_ratio=0.15,
        )
        self.assertEqual([row["relation"] for row in entries], ["r1", "r2", "r3"])
        self.assertEqual(stats["effective_top_k"], 3)
        self.assertEqual(stats["selection_source"], "relation_only_score_gap")

    def test_later_hop_path_and_union_use_dynamic_effective_k(self) -> None:
        class GapReranker:
            def score(self, question, docs, prompt_name, batch_size=0):
                return [5.0, 4.9, 4.8, 1.0, 0.9]

        base = [{"q_entity": "Q", "direction": "forward", "nodes": ["Q", "A"], "relations": ["r0"]}]
        forward = {"A": [(f"r{i}", f"B{i}") for i in range(1, 6)]}
        relation_scores = {f"r{i}": float(6 - i) for i in range(1, 6)}
        for mode in ("path_only", "union"):
            with self.subTest(mode=mode):
                _selected, stats = agent.expand_and_select_hop(
                    "q?",
                    base,
                    forward,
                    {},
                    GapReranker(),
                    "relation_without_prefix",
                    {},
                    relation_scores,
                    8,
                    2,
                    mode,
                    "union",
                    {},
                    top_k_policy="score_gap",
                    max_k=5,
                    score_gap_ratio=0.15,
                )
                self.assertGreaterEqual(len(stats[0]["selected_relations"]), 3)
                self.assertTrue(stats[0]["path_top_k_policy"]["adaptive_changed"])

    def test_selection_and_validation_helpers_do_not_take_gold_inputs(self) -> None:
        for fn in [
            agent.top_relation_entries_for_q_entity,
            agent.select_first_hop_entries,
            agent.expand_and_select_hop,
        ]:
            with self.subTest(fn=fn.__name__):
                names = fn.__code__.co_varnames[: fn.__code__.co_argcount]
                self.assertFalse({"gold", "ground_truth", "answers", "answer_entities"} & set(names))

    def test_runtime_prompt_builders_do_not_accept_gold_inputs(self) -> None:
        for fn in [
            agent.build_reasoning_prompt,
            agent.build_final_answer_prompt,
            agent.build_terminal_knowledge_prompt,
        ]:
            with self.subTest(fn=fn.__name__):
                names = fn.__code__.co_varnames[: fn.__code__.co_argcount]
                self.assertFalse({"gold", "ground_truth", "answers", "answer_entities"} & set(names))

    def test_source_snapshot_is_immutable_on_resume(self) -> None:
        from unittest.mock import MagicMock

        source = MagicMock()
        source.read_bytes.return_value = b"current"
        snapshot = MagicMock()
        snapshot.exists.return_value = True
        snapshot.read_bytes.return_value = b"old"
        snapshot.parent = "run"
        with self.assertRaisesRegex(SystemExit, "agent source differs"):
            agent.prepare_source_snapshot(snapshot, source, force=False)

    def test_expand_selection_small_group_skips_rerank_for_all_modes(self) -> None:
        class NoCallReranker:
            def score(self, *args, **kwargs):
                raise AssertionError("path rerank should be skipped")

        base = [{"q_entity": "Q", "direction": "forward", "nodes": ["Q", "A"], "relations": ["r0"], "rerank_score": 1.0}]
        forward = {"A": [("r1", "B1"), ("r2", "B2"), ("r3", "B3")]}
        relation_scores = {"r1": 0.1, "r2": 0.3, "r3": 0.2}
        for mode in ["path_only", "relation_only", "intersection", "union"]:
            with self.subTest(mode=mode):
                stage_stats: dict[str, object] = {}
                selected, stats = agent.expand_and_select_hop(
                    "q?", base, forward, {}, NoCallReranker(), "relation_without_prefix", {}, relation_scores, 1, 5, mode, "union", stage_stats
                )
                self.assertEqual(stats[0]["selected_relations"], ["r2", "r3", "r1"])
                self.assertEqual(stats[0]["selection_source"], f"{mode}_small_group_skip")
                self.assertTrue(stats[0]["rerank_skipped"])
                self.assertEqual(stats[0]["rerank_skip_reason"], "candidate_relation_count_le_topk")
                self.assertEqual(stage_stats["rerank_short_circuit_count"], 1)
                self.assertEqual(len(selected), 3)

    def test_runtime_score_completion_scores_missing_fields_in_memory(self) -> None:
        class FakeRuntimeScorer:
            def __init__(self) -> None:
                self.calls: list[tuple[str, list[str], str, str]] = []

            def score(self, query, documents, rerank_prompt_name, embedding_prompt_name):
                self.calls.append((query, documents, rerank_prompt_name, embedding_prompt_name))
                return [float(idx + 1) for idx, _doc in enumerate(documents)]

        forward = {"Q": [("r1", "A"), ("r2", "B")], "A": [("r3", "C")]}
        backward = {"Q": [("r4", "D")]}
        scorer = FakeRuntimeScorer()
        payload = agent.complete_runtime_scores("question?", ["Q"], forward, backward, {"relation_scores": {}, "triple_scores": {}, "triple_score_items": []}, scorer, "relation_without_prefix", {})
        self.assertEqual(set(payload["relation_scores"]), {"r1", "r2", "r3"})
        self.assertEqual(set(payload["triple_scores"]), {("Q", "r1", "A"), ("Q", "r2", "B"), ("D", "r4", "Q")})
        self.assertEqual({(row["head"], row["relation"], row["tail"]) for row in payload["triple_score_items"]}, set(payload["triple_scores"]))
        self.assertEqual(len(scorer.calls), 2)
        self.assertEqual(len(scorer.calls[0][1]), 3)
        self.assertEqual(len(scorer.calls[1][1]), 3)
        self.assertEqual(scorer.calls[0][2], agent.RELATION_RERANK_PROMPT_NAME)
        self.assertEqual(scorer.calls[0][3], agent.RELATION_RETRIEVAL_QUERY_PROMPT_NAME)
        self.assertEqual(scorer.calls[1][2], agent.PATH_RERANK_PROMPT_NAME)
        self.assertEqual(scorer.calls[1][3], agent.PATH_RETRIEVAL_QUERY_PROMPT_NAME)

    def test_runtime_score_completion_preserves_existing_scores(self) -> None:
        class FakeRuntimeScorer:
            def score(self, query, documents, rerank_prompt_name, embedding_prompt_name):
                return [9.0 for _doc in documents]

        payload = agent.complete_runtime_scores(
            "question?",
            ["Q"],
            {"Q": [("r1", "A")]},
            {},
            {
                "relation_scores": {"r1": 1.5},
                "triple_scores": {("Q", "r1", "A"): 2.5},
                "triple_score_items": [{"head": "Q", "relation": "r1", "tail": "A", "score": 2.5}],
            },
            FakeRuntimeScorer(),
            "relation_without_prefix",
            {},
        )
        self.assertEqual(payload["relation_scores"]["r1"], 1.5)
        self.assertEqual(payload["triple_scores"][("Q", "r1", "A")], 2.5)

    def test_runtime_score_completion_uses_canonical_path_docs(self) -> None:
        class FakeRuntimeScorer:
            def __init__(self) -> None:
                self.calls: list[tuple[str, list[str], str, str]] = []

            def score(self, query, documents, rerank_prompt_name, embedding_prompt_name):
                self.calls.append((query, documents, rerank_prompt_name, embedding_prompt_name))
                return [1.0 for _doc in documents]

        scorer = FakeRuntimeScorer()
        agent.complete_runtime_scores(
            "question?",
            ["Q"],
            {"Q": [("kg.some_relation", "m.cvt1")]},
            {"Q": [("kg.other_relation", "m.cvt2")]},
            {"relation_scores": {}, "triple_scores": {}, "triple_score_items": []},
            scorer,
            "relation_without_prefix",
            {},
        )
        path_docs = scorer.calls[1][1]
        self.assertIn("Q->some relation->Compound Value Type", path_docs)
        self.assertIn("Compound Value Type->other relation->Q", path_docs)

    def test_embedding_score_row_payload_maps_indices_to_scores(self) -> None:
        rerank_row = {
            "relation_scores": [["r1", "Relation: r1", 0.1], ["r2", "Relation: r2", 0.2]],
            "triple_scores": [
                ["Q", "r1", "A", "Q->r1->A", 0.3],
                ["A", "r2", "B", "A->r2->B", 0.4],
            ],
        }
        embedding_row = {
            "path_scores": [[1, 0.9], [0, 0.8]],
            "relation_scores": [[1, 0.7], [0, 0.6]],
        }
        payload = agent.embedding_score_row_payload(rerank_row, embedding_row)
        self.assertEqual(payload["relation_scores"], {"r2": 0.7, "r1": 0.6})
        self.assertEqual(payload["triple_scores"], {("A", "r2", "B"): 0.9, ("Q", "r1", "A"): 0.8})
        self.assertEqual({(row["head"], row["relation"], row["tail"]) for row in payload["triple_score_items"]}, {("Q", "r1", "A"), ("A", "r2", "B")})

    def test_first_hop_small_group_keeps_all_relations_for_all_modes(self) -> None:
        forward = {"Q": [("r1", "A1"), ("r2", "A2"), ("r3", "A3")]}
        triple_scores = {("Q", "r1", "A1"): 0.1, ("Q", "r2", "A2"): 0.9, ("Q", "r3", "A3"): 0.2}
        relation_scores = {"r1": 0.3, "r2": 0.1, "r3": 0.2}
        for mode in ["path_only", "relation_only", "intersection", "union"]:
            with self.subTest(mode=mode):
                entries, stats = agent.top_relation_entries_for_q_entity("Q", forward, {}, triple_scores, relation_scores, 5, mode, "union")
                self.assertEqual(stats["selected_relations"], ["forward:r1", "forward:r3", "forward:r2"])
                self.assertEqual(
                    stats["selected_direction_relations"],
                    [
                        {"direction": "forward", "relation": "r1"},
                        {"direction": "forward", "relation": "r3"},
                        {"direction": "forward", "relation": "r2"},
                    ],
                )
                self.assertEqual(stats["selection_source"], f"{mode}_small_group_skip")
                self.assertTrue(stats["rerank_skipped"])
                self.assertEqual(stats["rerank_skip_reason"], "candidate_relation_count_le_topk")
                self.assertEqual({row["relation"] for row in entries}, {"r1", "r2", "r3"})

    def test_first_hop_selection_is_direction_relation_grained(self) -> None:
        forward = {"Q": [("r", "A")]}
        backward = {"Q": [("r", "B")]}
        triple_scores = {
            ("Q", "r", "A"): 10.0,
            ("B", "r", "Q"): 1.0,
        }
        entries, stats = agent.top_relation_entries_for_q_entity("Q", forward, backward, triple_scores, {"r": 0.0}, 1, "path_only", "union")
        self.assertEqual([(row["direction"], row["relation"]) for row in entries], [("forward", "r")])
        self.assertEqual(stats["selected_relations"], ["forward:r"])
        self.assertEqual(stats["selected_direction_relations"], [{"direction": "forward", "relation": "r"}])

        entries, stats = agent.top_relation_entries_for_q_entity("Q", forward, backward, triple_scores, {"r": 1.0}, 1, "relation_only", "union")
        self.assertEqual([(row["direction"], row["relation"]) for row in entries], [("forward", "r")])
        self.assertEqual(stats["selected_relations"], ["forward:r"])

    def test_relation_only_skips_path_rerank_even_when_group_exceeds_topk(self) -> None:
        class NoCallReranker:
            def score(self, *args, **kwargs):
                raise AssertionError("relation_only should not path-rerank")

        base = [{"q_entity": "Q", "direction": "forward", "nodes": ["Q", "A"], "relations": ["r0"], "rerank_score": 1.0}]
        forward = {"A": [("r1", "B1"), ("r2", "B2"), ("r3", "B3")]}
        relation_scores = {"r1": 0.2, "r2": 0.4, "r3": 0.1}
        stage_stats: dict[str, object] = {}
        selected, stats = agent.expand_and_select_hop(
            "q?", base, forward, {}, NoCallReranker(), "relation_without_prefix", {}, relation_scores, 1, 2, "relation_only", "union", stage_stats
        )
        self.assertEqual(stats[0]["selected_relations"], ["r2", "r1"])
        self.assertEqual(stats[0]["rerank_skip_reason"], "relation_only")
        self.assertTrue(stats[0]["rerank_skipped"])
        self.assertEqual(stage_stats["rerank_short_circuit_count"], 1)
        self.assertEqual({agent.agent_relations(row)[-1] for row in selected}, {"r1", "r2"})

    def test_path_based_modes_rerank_when_group_exceeds_topk(self) -> None:
        class CountingReranker:
            def __init__(self) -> None:
                self.calls = 0

            def score(self, question, docs, prompt_name, batch_size=0):
                self.calls += 1
                return list(range(len(docs), 0, -1))

        base = [{"q_entity": "Q", "direction": "forward", "nodes": ["Q", "A"], "relations": ["r0"], "rerank_score": 1.0}]
        forward = {"A": [("r1", "B1"), ("r2", "B2"), ("r3", "B3")]}
        relation_scores = {"r1": 0.2, "r2": 0.4, "r3": 0.1}
        for mode in ["path_only", "intersection", "union"]:
            with self.subTest(mode=mode):
                reranker = CountingReranker()
                selected, stats = agent.expand_and_select_hop(
                    "q?", base, forward, {}, reranker, "relation_without_prefix", {}, relation_scores, 1, 2, mode, "union", {}
                )
                self.assertEqual(reranker.calls, 1)
                self.assertFalse(stats[0]["rerank_skipped"])
                self.assertLessEqual(len(stats[0]["selected_relations"]), 2)
                self.assertTrue(selected)

    def test_path_rerank_is_batched_across_groups(self) -> None:
        class CountingReranker:
            def __init__(self) -> None:
                self.calls = 0

            def score(self, question, docs, prompt, batch_size):
                self.calls += 1
                return list(range(len(docs)))

        base = [
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "A"], "relations": ["r0"], "rerank_score": 1.0},
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "B"], "relations": ["r9"], "rerank_score": 1.0},
        ]
        forward = {
            "A": [("ra", "A1"), ("rb", "A2"), ("rc", "A3")],
            "B": [("rd", "B1"), ("re", "B2"), ("rf", "B3")],
        }
        reranker = CountingReranker()
        stage_stats = {}
        selected, stats = agent.expand_and_select_hop(
            "q?", base, forward, {}, reranker, "relation_without_prefix", {}, {}, 2, 1, "path_only", "union", stage_stats
        )
        self.assertEqual(reranker.calls, 1)
        self.assertEqual(stage_stats["rerank_call_count"], 1)
        self.assertEqual(stage_stats["rerank_candidate_count"], 6)
        self.assertEqual(len(stats), 2)
        self.assertEqual(len(selected), 2)

    def test_uncompressed_tree_renders_one_block_per_path(self) -> None:
        paths = [
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "A"], "relations": ["r"], "rerank_score": 2.0},
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "B"], "relations": ["r"], "rerank_score": 1.0},
        ]
        text = agent.render_uncompressed_tree_for_q_entities(["Q"], paths)
        self.assertEqual(text.count("Topic Entity: Q"), 2)
        self.assertIn("->r->A", text)
        self.assertIn("->r->B", text)
        self.assertNotIn("A; B", text)

    def test_compressed_tree_stats_compare_raw_and_rendered_chars(self) -> None:
        args = argparse.Namespace(context_char_budget=10000, matched_path_limit=20, reranker_batch_size=1, prefix_tree_compression="compressed")
        paths = [
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "A"], "relations": ["r"], "rerank_score": 2.0},
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "B"], "relations": ["r"], "rerank_score": 1.0},
        ]
        text, truncated, raw_chars, rendered_chars = agent.render_tree_guarded(["Q"], paths, args)
        self.assertFalse(truncated)
        self.assertEqual(rendered_chars, len(text))
        self.assertGreater(raw_chars, rendered_chars)
        self.assertLess(agent.tree_compression_ratio(raw_chars, rendered_chars), 1.0)

    def test_uncompressed_tree_stats_use_raw_text_as_controller_text(self) -> None:
        args = argparse.Namespace(context_char_budget=10000, matched_path_limit=20, reranker_batch_size=1, prefix_tree_compression="uncompressed")
        paths = [
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "A"], "relations": ["r"], "rerank_score": 1.0},
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "B"], "relations": ["r"], "rerank_score": 0.5},
        ]
        expected = agent.render_uncompressed_tree_for_q_entities(["Q"], paths)
        text, truncated, raw_chars, rendered_chars = agent.render_tree_guarded(["Q"], paths, args)
        self.assertFalse(truncated)
        self.assertEqual(text, expected)
        self.assertEqual(raw_chars, len(expected))
        self.assertEqual(rendered_chars, len(expected))
        self.assertEqual(agent.tree_compression_ratio(raw_chars, rendered_chars), 1.0)

    def test_empty_tree_stats_are_zero(self) -> None:
        args = argparse.Namespace(context_char_budget=10000, matched_path_limit=20, reranker_batch_size=1, prefix_tree_compression="compressed")
        text, truncated, raw_chars, rendered_chars = agent.render_tree_guarded(["Q"], [], args)
        self.assertEqual(text, "")
        self.assertFalse(truncated)
        self.assertEqual(raw_chars, 0)
        self.assertEqual(rendered_chars, 0)
        self.assertEqual(agent.tree_compression_ratio(raw_chars, rendered_chars), 0.0)

    def test_canonical_path_rerank_text_replaces_endpoint_cvt(self) -> None:
        text = agent.canonical_path_rerank_text(
            ["m.cvt1", "A"],
            ["kg.some_relation"],
            "relation_without_prefix",
            {},
        )
        self.assertEqual(text, "Compound Value Type->some relation->A")

    def test_canonical_path_rerank_text_removes_internal_cvt(self) -> None:
        text = agent.canonical_path_rerank_text(
            ["Afghanistan", "m.0493b56", "Sunni Islam"],
            ["location.statistical_region.religions", "location.religion_percentage.religion"],
            "relation_without_prefix",
            {},
        )
        self.assertEqual(text, "Afghanistan->religions then religion->Sunni Islam")

    def test_canonical_path_rerank_keeps_non_cvt_intermediate(self) -> None:
        text = agent.canonical_path_rerank_text(
            ["Q", "Visible Entity", "A"],
            ["kg.first_relation", "kg.second_relation"],
            "relation_without_prefix",
            {},
        )
        self.assertEqual(text, "Q->first relation->Visible Entity->second relation->A")

    def test_path_rerank_dedupes_internal_cvt_variants(self) -> None:
        class CountingReranker:
            def __init__(self) -> None:
                self.calls = 0
                self.docs: list[str] = []

            def score(self, question, docs, prompt_name, batch_size=0):
                self.calls += 1
                self.docs.extend(docs)
                return [7.0 for _ in docs]

        rows = [
            {
                "nodes": ["Afghanistan", "m.0493b56", "Sunni Islam"],
                "relations": ["location.statistical_region.religions", "location.religion_percentage.religion"],
                "rerank_score": agent.UNSCORED_PATH_RERANK_SCORE,
                "path_rerank_pending": True,
            },
            {
                "nodes": ["Afghanistan", "m.0493b5d", "Sunni Islam"],
                "relations": ["location.statistical_region.religions", "location.religion_percentage.religion"],
                "rerank_score": agent.UNSCORED_PATH_RERANK_SCORE,
                "path_rerank_pending": True,
            },
        ]
        reranker = CountingReranker()
        stage_stats: dict[str, object] = {}
        agent.score_path_records("q?", rows, reranker, "relation_without_prefix", {}, 8, stage_stats)
        self.assertEqual(reranker.calls, 1)
        self.assertEqual(reranker.docs, ["Afghanistan->religions then religion->Sunni Islam"])
        self.assertEqual(stage_stats["rerank_call_count"], 1)
        self.assertEqual(stage_stats["rerank_candidate_count"], 1)
        self.assertEqual([row["rerank_score"] for row in rows], [7.0, 7.0])
        self.assertEqual(rows[0]["path_score_key"], rows[1]["path_score_key"])

    def test_path_rerank_sample_cache_reuses_score(self) -> None:
        class CountingReranker:
            def __init__(self) -> None:
                self.calls = 0
                self._path_score_cache: dict[str, float] = {}

            def score(self, question, docs, prompt_name, batch_size=0):
                self.calls += 1
                return [3.0 for _ in docs]

        first = [{
            "nodes": ["A", "m.cvt1", "B"],
            "relations": ["kg.r1", "kg.r2"],
            "rerank_score": agent.UNSCORED_PATH_RERANK_SCORE,
            "path_rerank_pending": True,
        }]
        second = [{
            "nodes": ["A", "m.cvt2", "B"],
            "relations": ["kg.r1", "kg.r2"],
            "rerank_score": agent.UNSCORED_PATH_RERANK_SCORE,
            "path_rerank_pending": True,
        }]
        reranker = CountingReranker()
        stats1: dict[str, object] = {}
        stats2: dict[str, object] = {}
        agent.score_path_records("q?", first, reranker, "relation_without_prefix", {}, 8, stats1)
        agent.score_path_records("q?", second, reranker, "relation_without_prefix", {}, 8, stats2)
        self.assertEqual(reranker.calls, 1)
        self.assertEqual(second[0]["rerank_score"], 3.0)
        self.assertEqual(stats2, {})

    def test_ensure_path_scores_keeps_existing_local_score(self) -> None:
        class NoCallReranker:
            def score(self, *args, **kwargs):
                raise AssertionError("existing local score should not be reranked")

        rows = [{"nodes": ["Q", "A"], "relations": ["kg.r"], "rerank_score": 5.0, "path_rerank_pending": False}]
        agent.ensure_path_scores("q?", rows, NoCallReranker(), "relation_without_prefix", {}, 8, {})
        self.assertEqual(rows[0]["rerank_score"], 5.0)

    def test_runtime_scores_dedupe_canonical_one_hop_docs(self) -> None:
        class CountingScorer:
            def __init__(self) -> None:
                self.docs: list[str] = []

            def score(self, query, documents, rerank_prompt_name, embedding_prompt_name):
                self.docs.extend(documents)
                return [9.0 for _ in documents]

        scorer = CountingScorer()
        score_row = {"relation_scores": {"kg.r": 1.0}, "triple_scores": {}, "triple_score_items": []}
        updated = agent.complete_runtime_scores(
            "q?",
            ["Q"],
            {"Q": [("kg.r", "m.cvt1"), ("kg.r", "m.cvt2")]},
            {},
            score_row,
            scorer,
            "relation_without_prefix",
            {},
        )
        self.assertEqual(scorer.docs, ["Q->r->Compound Value Type"])
        self.assertEqual(updated["triple_scores"][("Q", "kg.r", "m.cvt1")], 9.0)
        self.assertEqual(updated["triple_scores"][("Q", "kg.r", "m.cvt2")], 9.0)

    def test_terminal_knowledge_aggregation_drops_not_available(self) -> None:
        parsed = agent.aggregate_answerable_results([
            {"status": "not_available", "results": []},
            {"status": "answerable", "results": [{"answer": "Swiss franc", "paths": ["p1"], "reasoning_steps": ["r"]}]},
            {"status": "answerable", "results": [{"answer": "Swiss franc", "paths": ["p2"], "reasoning_steps": ["r"]}]},
        ])
        self.assertEqual(parsed["status"], "answerable")
        self.assertEqual(agent.final_predictions(parsed), ["Swiss franc"])
        self.assertEqual(parsed["results"][0]["answer_vote_count"], 2)

    def test_next_hop_grouping_can_preserve_frontier_provenance(self) -> None:
        class NoCallReranker:
            def score(self, *args, **kwargs):
                raise AssertionError("small groups should skip path rerank")

        base = [
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "A"], "relations": ["r0"], "rerank_score": 1.0},
            {"q_entity": "Q", "direction": "forward", "nodes": ["Q", "B"], "relations": ["r0"], "rerank_score": 1.0},
        ]
        forward = {
            "A": [("r1", "A1")],
            "B": [("r1", "B1")],
        }
        relation_scores = {"r1": 1.0}

        _, relation_prefix_stats = agent.expand_and_select_hop(
            "q?", base, forward, {}, NoCallReranker(), "relation_without_prefix", {}, relation_scores, 1, 5, "union", "union", grouping="relation_prefix"
        )
        _, frontier_stats = agent.expand_and_select_hop(
            "q?", base, forward, {}, NoCallReranker(), "relation_without_prefix", {}, relation_scores, 1, 5, "union", "union", grouping="frontier"
        )

        self.assertEqual(len(relation_prefix_stats), 1)
        self.assertEqual(relation_prefix_stats[0]["next_hop_grouping"], "relation_prefix")
        self.assertEqual(relation_prefix_stats[0]["frontier"], "")
        self.assertEqual(len(frontier_stats), 2)
        self.assertEqual([row["frontier"] for row in frontier_stats], ["A", "B"])
        self.assertEqual({row["next_hop_grouping"] for row in frontier_stats}, {"frontier"})

    def test_result_items_prefers_answer_over_path_endpoint(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [{"answer": "A", "paths": ["Q->r->B"], "evidence": ""}],
        }
        self.assertEqual(agent.result_items(parsed), [{"answer": "A", "paths": ["Q->r->B"], "evidence": ""}])
        self.assertEqual(agent.final_predictions(parsed), ["A"])

    def test_result_summary_omits_empty_paths_and_evidence(self) -> None:
        parsed = {"status": "answerable", "results": [{"answer": "A", "paths": [], "evidence": ""}]}
        self.assertEqual(agent.result_summary_text(parsed), "1. answer: A")

    def test_recovery_excludes_only_same_topic_direction_relation(self) -> None:
        q_entities = ["A", "B"]
        previous = [{"q_entity": "A", "direction": "forward", "relation": "r"}]
        forward = {"A": [("r", "A1")], "B": [("r", "B1")]}
        triple_scores = {("A", "r", "A1"): 0.9, ("B", "r", "B1"): 0.8}
        entries, _stats = agent.select_first_hop_entries(q_entities, forward, {}, triple_scores, {"r": 1.0}, 5, "union", "union", {
            (str(e["q_entity"]), str(e["direction"]), str(e["relation"])) for e in previous
        })
        self.assertNotIn(("A", "forward", "r"), {(e["q_entity"], e["direction"], e["relation"]) for e in entries})
        self.assertIn(("B", "forward", "r"), {(e["q_entity"], e["direction"], e["relation"]) for e in entries})

    def test_semicolon_path_endpoint_does_not_add_sibling_answer(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [{"answer": "A", "paths": ["Q->r->A; B"], "evidence": ""}],
        }
        self.assertEqual(agent.final_predictions(parsed), ["A"])

    def test_empty_answer_falls_back_to_single_endpoint_only(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [{"answer": "", "paths": ["Q->r->A"], "evidence": ""}],
        }
        self.assertEqual(agent.final_predictions(parsed), ["A"])

    def test_empty_answer_falls_back_to_sibling_endpoint_values(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [{"answer": "", "paths": ["Q->r->A; B"], "evidence": ""}],
        }
        self.assertEqual(agent.final_predictions(parsed), ["A", "B"])

    def test_final_predictions_split_semicolon_answer_string(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [
                {
                    "answer": "2010 World Series; 2014 World Series; 2012 World Series",
                    "paths": ["Q->r->2010 World Series; 2014 World Series; 2012 World Series"],
                    "evidence": "",
                }
            ],
        }
        self.assertEqual(agent.final_predictions(parsed), ["2010 World Series", "2014 World Series", "2012 World Series"])

    def test_final_predictions_split_two_answer_string(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [
                {
                    "answer": "Jamaican English; Jamaican Creole English Language",
                    "paths": ["Jamaica->location.country.languages_spoken->Jamaican English; Jamaican Creole English Language"],
                    "evidence": "",
                }
            ],
        }
        self.assertEqual(agent.final_predictions(parsed), ["Jamaican English", "Jamaican Creole English Language"])

    def test_final_predictions_split_comma_answer_when_path_endpoint_supports_items(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [
                {
                    "answer": "Arizona, Nevada",
                    "paths": ["Colorado River->location.location.time_zones->Mountain Time Zone<-location.location.time_zones<-Arizona; Nevada; Utah"],
                    "evidence": "",
                }
            ],
        }
        self.assertEqual(agent.final_predictions(parsed), ["Arizona", "Nevada"])

    def test_final_predictions_do_not_split_entity_internal_comma(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [
                {
                    "answer": "John Dalberg-Acton, 1st Baron Acton",
                    "paths": ["Montesquieu->influence.influence_node.influenced->John Dalberg-Acton, 1st Baron Acton; Adam Smith"],
                    "evidence": "",
                }
            ],
        }
        self.assertEqual(agent.final_predictions(parsed), ["John Dalberg-Acton, 1st Baron Acton"])

    def test_final_predictions_ignore_reasoning_steps_field(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [
                {
                    "answer": "Confederate States of America",
                    "paths": ["Confederate States Army->military.armed_force.military_combatant->Confederate States of America->location.country.capital->Montgomery"],
                    "reasoning_steps": [
                        "Check the battle entity.",
                        "Select the entity satisfying the Montgomery constraint.",
                    ],
                }
            ],
        }
        self.assertEqual(agent.final_predictions(parsed), ["Confederate States of America"])

    def test_final_predictions_complete_short_answer_from_unique_path_entity(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [
                {
                    "answer": "2014",
                    "paths": ["Lou Seal->sports.mascot.team->San Francisco Giants<-sports.sports_championship_event.champion<-2014 World Series"],
                    "reasoning_steps": ["Select the championship event won by the team."],
                }
            ],
        }
        self.assertEqual(agent.final_predictions(parsed), ["2014 World Series"])
        canonicalized = agent.canonicalize_parsed_result_answers(parsed)
        self.assertEqual(canonicalized["results"][0]["answer"], "2014 World Series")
        self.assertTrue(canonicalized["results"][0]["answer_canonicalized"])
        self.assertEqual(canonicalized["results"][0]["canonicalization_reason"], "unique_containment")

    def test_final_predictions_keep_ambiguous_short_answer(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [
                {
                    "answer": "2014",
                    "paths": ["Q->r->2014 World Series; 2014 Major League Baseball season"],
                    "reasoning_steps": ["Ambiguous year mention."],
                }
            ],
        }
        self.assertEqual(agent.final_predictions(parsed), ["2014"])
        canonicalized = agent.canonicalize_parsed_result_answers(parsed)
        self.assertEqual(canonicalized["results"][0]["answer"], "2014")
        self.assertFalse(canonicalized["results"][0]["answer_canonicalized"])
        self.assertEqual(canonicalized["results"][0]["canonicalization_reason"], "ambiguous")

    def test_final_answer_prompt_uses_vicksburg_step_by_step_icl(self) -> None:
        prompt = agent.build_final_answer_prompt("q?", "Q->r->A", "1. answer: B")
        contents = "\n\n".join(str(message.get("content", "")) for message in prompt)
        self.assertIn("What group that was based in Montgomery fought in the Battle of Vicksburg?", contents)
        self.assertIn("Confederate States of America", contents)
        self.assertIn("Proposed Answers are candidates only", contents)
        self.assertNotIn("What currency is used in the country where the Jamaican dollar is used as money?", contents)
        self.assertNotIn("Top reranked triples:", prompt[-1]["content"])

    def test_reasoning_steps_schema_is_final_only(self) -> None:
        controller_item = agent.CONTROLLER_SCHEMA["properties"]["results"]["items"]
        final_item = agent.FINAL_SR_SCHEMA["properties"]["results"]["items"]
        self.assertNotIn("reasoning_steps", controller_item["properties"])
        self.assertNotIn("reasoning_steps", controller_item["required"])
        self.assertIn("evidence", controller_item["properties"])
        self.assertIn("evidence", controller_item["required"])
        self.assertIn("reasoning_steps", final_item["properties"])
        self.assertIn("reasoning_steps", final_item["required"])
        self.assertNotIn("evidence", final_item["properties"])
        self.assertNotIn("evidence", final_item["required"])

    def test_parse_llm_payload_accepts_mixed_direction_json(self) -> None:
        raw = (
            '{"status":"answerable","results":[{"answer":"Cuban peso","paths":'
            '["Cuban convertible peso<-location.country.currency_used<-Cuba->location.country.currency_used->Cuban peso"],'
            '"evidence":"ok"}]}'
        )
        parsed = agent.parse_llm_payload(raw, agent.ALLOWED_STATUS)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["status"], "answerable")

    def test_mixed_direction_controller_paths_split_and_match(self) -> None:
        cases = [
            (
                "Cuban convertible peso<-location.country.currency_used<-Cuba->location.country.currency_used->Cuban peso",
                [
                    {"direction": "backward", "nodes": ["Cuba", "Cuban convertible peso"], "relations": ["location.country.currency_used"]},
                    {"direction": "forward", "nodes": ["Cuba", "Cuban peso"], "relations": ["location.country.currency_used"]},
                ],
                [
                    "Cuban convertible peso<-location.country.currency_used<-Cuba",
                    "Cuba->location.country.currency_used->Cuban peso",
                ],
            ),
            (
                "Frankfort<-location.us_state.capital<-Kentucky->location.location.containedby->United States",
                [
                    {"direction": "backward", "nodes": ["Kentucky", "Frankfort"], "relations": ["location.us_state.capital"]},
                    {"direction": "forward", "nodes": ["Kentucky", "United States"], "relations": ["location.location.containedby"]},
                ],
                [
                    "Frankfort<-location.us_state.capital<-Kentucky",
                    "Kentucky->location.location.containedby->United States",
                ],
            ),
            (
                "NBC Nightside->tv.tv_program.filming_locations->Charlotte<-location.location.containedby<-Mecklenburg County",
                [
                    {"direction": "forward", "nodes": ["NBC Nightside", "Charlotte"], "relations": ["tv.tv_program.filming_locations"]},
                    {"direction": "backward", "nodes": ["Mecklenburg County", "Charlotte"], "relations": ["location.location.containedby"]},
                ],
                [
                    "NBC Nightside->tv.tv_program.filming_locations->Charlotte",
                    "Charlotte<-location.location.containedby<-Mecklenburg County",
                ],
            ),
        ]
        for raw_path, explored, expected_paths in cases:
            with self.subTest(path=raw_path):
                parsed = {"status": "answerable", "results": [{"answer": "candidate", "paths": [raw_path], "evidence": "ok"}]}
                normalized, report = agent.normalize_controller_result_paths(parsed, explored)
                self.assertIsNotNone(normalized)
                self.assertEqual(normalized["results"][0]["paths"], [raw_path])
                self.assertEqual(normalized["results"][0]["validated_paths"], expected_paths)
                self.assertEqual(report["accepted_result_count"], 1)
                self.assertEqual(report["path_validation_status"], "accepted")

    def test_malformed_mixed_path_is_recorded_without_controller_retry(self) -> None:
        parsed = {
            "status": "expand",
            "results": [
                {
                    "answer": "South Dakota",
                    "paths": ["Missouri River<-location.location.partially_containedby->South Dakota"],
                    "evidence": "bad arrows",
                }
            ],
        }
        normalized, report = agent.normalize_controller_result_paths(parsed, [])
        self.assertIsNotNone(normalized)
        self.assertFalse(report["path_validation_retryable"])
        self.assertIn("path_parse_failed", report["rejection_reasons"])

    def test_controller_validation_does_not_require_answer_entity_in_path(self) -> None:
        parsed = {"status": "answerable", "results": [{"answer": "not in path", "paths": ["Q->r->A"], "evidence": "ok"}]}
        explored = [{"direction": "forward", "nodes": ["Q", "A"], "relations": ["r"]}]
        normalized, report = agent.normalize_controller_result_paths(parsed, explored)
        self.assertIsNotNone(normalized)
        self.assertEqual(normalized["results"][0]["answer"], "not in path")
        self.assertEqual(report["accepted_result_count"], 1)

    def test_answerable_keeps_prediction_when_path_validation_fails(self) -> None:
        parsed = {"status": "answerable", "results": [{"answer": "A", "paths": ["Q->bad->Missing"], "evidence": "llm answer"}]}
        explored = [{"direction": "forward", "nodes": ["Q", "B"], "relations": ["r"]}]
        normalized, report = agent.normalize_controller_result_paths(parsed, explored)
        self.assertEqual(normalized["status"], "answerable")
        self.assertEqual(agent.final_predictions(normalized), ["A"])
        self.assertEqual(normalized["results"][0]["paths"], ["Q->bad->Missing"])
        self.assertTrue(normalized["results"][0]["path_validation_failed"])
        self.assertFalse(report["path_validation_retryable"])
        self.assertEqual(report["path_validation_status"], "path_validation_failed")

    def test_parse_compact_relation_chain_path(self) -> None:
        spec = agent.parse_arrow_path("Karl Benz->people.person.education->education.education.institution->Karlsruhe Institute of Technology")
        self.assertIsNotNone(spec)
        self.assertEqual(spec["q_entity"], "Karl Benz")
        self.assertEqual(spec["direction"], "forward")
        self.assertEqual(spec["relations"], ["people.person.education", "education.education.institution"])
        self.assertEqual(spec["endpoint"], "Karlsruhe Institute of Technology")
        self.assertEqual(spec["triples"], [])
        self.assertTrue(spec["compact_relation_chain"])

    def test_parse_open_relation_prefix_path(self) -> None:
        spec = agent.parse_arrow_path("Gozo->location.administrative_division.country->Malta->travel.travel_destination.tourist_attractions")
        self.assertIsNotNone(spec)
        self.assertEqual(spec["q_entity"], "Gozo")
        self.assertEqual(spec["direction"], "forward")
        self.assertEqual(spec["relations"], ["location.administrative_division.country", "travel.travel_destination.tourist_attractions"])
        self.assertEqual(spec["nodes"], ["Gozo", "Malta"])
        self.assertEqual(spec["endpoint"], "")
        self.assertTrue(spec["open_relation_prefix"])

    def test_parse_single_hop_open_relation_prefix_path(self) -> None:
        spec = agent.parse_arrow_path("Coalition Provisional Authority->common.topic.webpage")
        self.assertIsNotNone(spec)
        self.assertEqual(spec["q_entity"], "Coalition Provisional Authority")
        self.assertEqual(spec["direction"], "forward")
        self.assertEqual(spec["relations"], ["common.topic.webpage"])
        self.assertEqual(spec["nodes"], ["Coalition Provisional Authority"])
        self.assertEqual(spec["endpoint"], "")
        self.assertTrue(spec["open_relation_prefix"])

    def test_parse_open_compact_relation_chain_path(self) -> None:
        spec = agent.parse_arrow_path("Drew Brees->people.person.education->education.education.institution")
        self.assertIsNotNone(spec)
        self.assertEqual(spec["q_entity"], "Drew Brees")
        self.assertEqual(spec["direction"], "forward")
        self.assertEqual(spec["relations"], ["people.person.education", "education.education.institution"])
        self.assertEqual(spec["endpoint"], "")
        self.assertTrue(spec["compact_relation_chain"])
        self.assertTrue(spec["open_relation_prefix"])

    def test_parse_hybrid_expansion_intent_path(self) -> None:
        spec = agent.parse_arrow_path("A->kg.r1->B->kg.r2->kg.r3->D")
        self.assertIsNotNone(spec)
        self.assertEqual(spec["q_entity"], "A")
        self.assertEqual(spec["direction"], "forward")
        self.assertEqual(spec["relations"], ["kg.r1", "kg.r2", "kg.r3"])
        self.assertEqual(spec["nodes"], ["A", "B", "D"])
        self.assertEqual(spec["endpoint"], "D")
        self.assertEqual(spec["node_constraints"], {0: "A", 1: "B", 3: "D"})
        self.assertTrue(spec["compact_relation_chain"])
        self.assertTrue(spec["hybrid_relation_chain"])

    def test_parse_missing_q_entity_suffix_path(self) -> None:
        spec = agent.parse_arrow_path("<-people.person.place_of_birth<-Jack Holt")
        self.assertIsNotNone(spec)
        self.assertEqual(spec["q_entity"], "")
        self.assertEqual(spec["direction"], "backward")
        self.assertEqual(spec["relations"], ["people.person.place_of_birth"])
        self.assertEqual(spec["endpoint"], "Jack Holt")
        self.assertTrue(spec["missing_q_entity"])

    def test_materialize_open_relation_prefix_caps_by_score(self) -> None:
        spec = agent.parse_arrow_path("Gozo->location.administrative_division.country->Malta->travel.travel_destination.tourist_attractions")
        forward = {
            "Gozo": [("location.administrative_division.country", "Malta")],
            "Malta": [
                ("travel.travel_destination.tourist_attractions", "Azure Window"),
                ("travel.travel_destination.tourist_attractions", "Ggantija"),
                ("travel.travel_destination.tourist_attractions", "Comino"),
            ],
        }
        triple_scores = {
            ("Malta", "travel.travel_destination.tourist_attractions", "Azure Window"): 0.8,
            ("Malta", "travel.travel_destination.tourist_attractions", "Ggantija"): 0.95,
            ("Malta", "travel.travel_destination.tourist_attractions", "Comino"): 0.3,
        }
        rows = agent.top_materialized_relation_prefix_paths([spec], forward, {}, triple_scores, {}, 2)
        self.assertEqual([agent.compact_reasoning_path_text(row) for row in rows], [
            "Gozo->location.administrative_division.country->Malta->travel.travel_destination.tourist_attractions->Ggantija",
            "Gozo->location.administrative_division.country->Malta->travel.travel_destination.tourist_attractions->Azure Window",
        ])

    def test_materialize_single_hop_open_relation_prefix_caps_by_score(self) -> None:
        spec = agent.parse_arrow_path("Coalition Provisional Authority->common.topic.webpage")
        forward = {
            "Coalition Provisional Authority": [
                ("common.topic.webpage", "CPA archived page"),
                ("common.topic.webpage", "Coalition official page"),
                ("common.topic.webpage", "Low score page"),
            ],
        }
        triple_scores = {
            ("Coalition Provisional Authority", "common.topic.webpage", "CPA archived page"): 0.3,
            ("Coalition Provisional Authority", "common.topic.webpage", "Coalition official page"): 0.9,
            ("Coalition Provisional Authority", "common.topic.webpage", "Low score page"): 0.1,
        }
        rows = agent.top_materialized_relation_prefix_paths([spec], forward, {}, triple_scores, {}, 2)
        self.assertEqual([agent.compact_reasoning_path_text(row) for row in rows], [
            "Coalition Provisional Authority->common.topic.webpage->Coalition official page",
            "Coalition Provisional Authority->common.topic.webpage->CPA archived page",
        ])

    def test_materialize_closed_hybrid_intent_uses_graph_path(self) -> None:
        spec = agent.parse_arrow_path("A->kg.r1->B->kg.r2->kg.r3->D")
        forward = {"A": [("kg.r1", "B")], "B": [("kg.r2", "C")], "C": [("kg.r3", "D")]}
        rows = agent.top_materialized_relation_prefix_paths([spec], forward, {}, {("C", "kg.r3", "D"): 0.9}, {}, 3, include_closed=True)
        self.assertEqual(
            [agent.compact_reasoning_path_text(row) for row in rows],
            ["A->kg.r1->B->kg.r2->C->kg.r3->D"],
        )

    def test_expand_validation_accepts_longest_materialized_prefix(self) -> None:
        parsed = {"status": "expand", "results": [{"answer": "D", "paths": ["A->kg.r1->B->kg.r2->kg.r3->D"], "evidence": "need more"}]}
        spec = agent.parse_arrow_path(parsed["results"][0]["paths"][0])
        forward = {"A": [("kg.r1", "B")], "B": [("kg.r2", "C")]}
        materialized = agent.top_materialized_relation_prefix_paths([spec], forward, {}, {}, {}, 3, include_closed=True)
        normalized, report = agent.normalize_controller_result_paths(parsed, materialized, materialized)
        self.assertIsNotNone(normalized)
        self.assertEqual(
            normalized["results"][0]["validated_paths"],
            ["A->kg.r1->B->kg.r2->C"],
        )
        self.assertEqual(report["accepted_result_count"], 1)

    def test_expand_validation_accepts_walkable_relation_when_endpoint_is_wrong(self) -> None:
        parsed = {"status": "expand", "results": [{"answer": "Missing", "paths": ["Q->kg.rel->Missing"], "evidence": "need more"}]}
        spec = agent.parse_arrow_path(parsed["results"][0]["paths"][0])
        materialized = agent.top_materialized_relation_prefix_paths([spec], {"Q": [("kg.rel", "Actual")]}, {}, {}, {}, 3, include_closed=True)
        normalized, report = agent.normalize_controller_result_paths(parsed, materialized, materialized)
        self.assertIsNotNone(normalized)
        self.assertEqual(normalized["results"][0]["validated_paths"], ["Q->kg.rel->Actual"])
        self.assertEqual(report["accepted_result_count"], 1)

    def test_expand_validation_keeps_only_same_direction_mixed_prefix(self) -> None:
        raw_path = "A->kg.r1->B<-kg.r2<-C"
        parsed = {"status": "expand", "results": [{"answer": "C", "paths": [raw_path], "evidence": "need more"}]}
        specs = agent.compact_specs_from_parsed(parsed, allow_loose_segments=False)
        materialized = agent.top_materialized_relation_prefix_paths(
            specs,
            {"A": [("kg.r1", "B")]},
            {"B": [("kg.r2", "C")]},
            {},
            {},
            3,
            include_closed=True,
        )
        normalized, report = agent.normalize_controller_result_paths(parsed, materialized, materialized)
        self.assertIsNotNone(normalized)
        self.assertEqual(
            normalized["results"][0]["validated_paths"],
            ["A->kg.r1->B"],
        )
        seeds = agent.choose_seed_paths(
            normalized,
            [],
            materialized,
            3,
            "q?",
            None,
            "relation_without_prefix",
            {},
            1,
        )
        self.assertEqual([agent.compact_reasoning_path_text(row) for row in seeds], ["A->kg.r1->B"])
        self.assertEqual(report["accepted_result_count"], 1)

    def test_expand_rejects_entity_only_seed(self) -> None:
        parsed = {"status": "expand", "results": [{"answer": "Stan Kroenke", "paths": ["Stan Kroenke"], "evidence": "need more"}]}
        normalized, report = agent.normalize_controller_result_paths(parsed, [])
        self.assertIsNotNone(normalized)
        self.assertEqual(normalized["results"], [])
        self.assertFalse(report["path_validation_retryable"])
        self.assertIn("path_parse_failed", report["rejection_reasons"])

    def test_hidden_endpoint_materializes_for_any_status(self) -> None:
        raw_path = "Q->kg.rel->[HIDDEN]"
        spec = agent.parse_arrow_path(raw_path)
        self.assertIsNotNone(spec)
        self.assertTrue(spec["open_relation_prefix"])
        self.assertEqual(spec["endpoint"], "")
        materialized = agent.top_materialized_relation_prefix_paths(
            [spec],
            {"Q": [("kg.rel", "Visible"), ("kg.rel", "m.0cvt")]},
            {},
            {},
            {},
            3,
            include_closed=True,
        )
        self.assertEqual([agent.compact_reasoning_path_text(row) for row in materialized], ["Q->kg.rel->Visible"])
        for status in ["answerable", "expand"]:
            with self.subTest(status=status):
                parsed = {"status": status, "results": [{"answer": "Visible", "paths": [raw_path], "evidence": "hidden siblings"}]}
                normalized, report = agent.normalize_controller_result_paths(parsed, materialized, materialized)
                self.assertIsNotNone(normalized)
                self.assertEqual(normalized["results"][0]["validated_paths"], ["Q->kg.rel->Visible"])
                self.assertEqual(report["accepted_result_count"], 1)
                self.assertEqual(report["rejected_paths"], [])

    def test_open_relation_prefix_controller_validation_uses_materialized_paths(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [
                {
                    "answer": "Ggantija",
                    "paths": ["Gozo->location.administrative_division.country->Malta->travel.travel_destination.tourist_attractions"],
                    "evidence": "ok",
                }
            ],
        }
        spec = agent.parse_arrow_path(parsed["results"][0]["paths"][0])
        forward = {
            "Gozo": [("location.administrative_division.country", "Malta")],
            "Malta": [("travel.travel_destination.tourist_attractions", "Ggantija")],
        }
        materialized = agent.top_materialized_relation_prefix_paths([spec], forward, {}, {}, {}, 3)
        normalized, report = agent.normalize_controller_result_paths(parsed, materialized, materialized)
        self.assertIsNotNone(normalized)
        self.assertEqual(normalized["results"][0]["paths"], parsed["results"][0]["paths"])
        self.assertEqual(
            normalized["results"][0]["validated_paths"],
            ["Gozo->location.administrative_division.country->Malta->travel.travel_destination.tourist_attractions->Ggantija"],
        )
        self.assertEqual(report["accepted_result_count"], 1)

    def test_mixed_direction_split_accepts_compact_relation_chain_segments(self) -> None:
        raw_path = (
            "Benito Ramirez->film.film_character.portrayed_in_films"
            "->film.performance.film->One for the Money"
            "<-film.film.starring<-Stephanie Plum"
            "<-film.performance.character<-Katherine Heigl"
        )
        segments = agent.split_mixed_direction_path(raw_path)
        self.assertEqual(
            segments,
            [
                "Benito Ramirez->film.film_character.portrayed_in_films->film.performance.film->One for the Money",
                "One for the Money<-film.film.starring<-Stephanie Plum<-film.performance.character<-Katherine Heigl",
            ],
        )

    def test_mixed_direction_validation_accepts_compact_segments_that_match_graph(self) -> None:
        raw_path = (
            "Benito Ramirez->film.film_character.portrayed_in_films"
            "->film.performance.film->One for the Money"
            "<-film.film.starring<-Stephanie Plum"
            "<-film.performance.character<-Katherine Heigl"
        )
        parsed = {"status": "answerable", "results": [{"answer": "Katherine Heigl", "paths": [raw_path], "evidence": "ok"}]}
        explored = [
            {
                "q_entity": "Benito Ramirez",
                "direction": "forward",
                "nodes": ["Benito Ramirez", "m.cvt1", "One for the Money"],
                "relations": ["film.film_character.portrayed_in_films", "film.performance.film"],
            },
            {
                "q_entity": "One for the Money",
                "direction": "backward",
                "nodes": ["Katherine Heigl", "Stephanie Plum", "One for the Money"],
                "relations": ["film.performance.character", "film.film.starring"],
            },
        ]
        normalized, report = agent.normalize_controller_result_paths(parsed, explored)
        self.assertIsNotNone(normalized)
        self.assertEqual(normalized["results"][0]["paths"], [raw_path])
        self.assertEqual(
            normalized["results"][0]["validated_paths"],
            [
                "Benito Ramirez->film.film_character.portrayed_in_films->m.cvt1->film.performance.film->One for the Money",
                "One for the Money<-film.film.starring<-Stephanie Plum<-film.performance.character<-Katherine Heigl",
            ],
        )
        self.assertEqual(report["accepted_result_count"], 1)

    def test_loose_arrow_mismatch_validation_accepts_matching_direction_candidate(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [
                {
                    "answer": "Montgomery",
                    "paths": ["Confederate States of America<-location.country.capital->Montgomery"],
                    "evidence": "ok",
                }
            ],
        }
        explored = [
            {
                "q_entity": "Confederate States of America",
                "direction": "forward",
                "nodes": ["Confederate States of America", "Montgomery"],
                "relations": ["location.country.capital"],
            }
        ]
        normalized, report = agent.normalize_controller_result_paths(parsed, explored)
        self.assertIsNotNone(normalized)
        self.assertEqual(normalized["results"][0]["paths"], ["Confederate States of America<-location.country.capital->Montgomery"])
        self.assertEqual(normalized["results"][0]["validated_paths"], ["Confederate States of America->location.country.capital->Montgomery"])
        self.assertEqual(report["accepted_result_count"], 1)

    def test_answerable_arrow_mismatch_keeps_all_matching_direction_candidates(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [{"answer": "B", "paths": ["A->rel.example<-B"], "evidence": "ok"}],
        }
        explored = [
            {"q_entity": "A", "direction": "forward", "nodes": ["A", "B"], "relations": ["rel.example"]},
            {"q_entity": "A", "direction": "backward", "nodes": ["B", "A"], "relations": ["rel.example"]},
        ]
        normalized, report = agent.normalize_controller_result_paths(parsed, explored)
        self.assertIsNotNone(normalized)
        self.assertEqual(normalized["results"][0]["paths"], ["A->rel.example<-B"])
        self.assertEqual(normalized["results"][0]["validated_paths"], ["A->rel.example->B", "A<-rel.example<-B"])
        self.assertEqual(report["accepted_result_count"], 1)

    def test_expand_keeps_arrow_mismatch_for_seed_fallback_without_retry(self) -> None:
        parsed = {
            "status": "expand",
            "results": [{"answer": "B", "paths": ["A->rel.example<-B"], "evidence": "bad for expansion"}],
        }
        explored = [{"q_entity": "A", "direction": "forward", "nodes": ["A", "B"], "relations": ["rel.example"]}]
        normalized, report = agent.normalize_controller_result_paths(parsed, explored)
        self.assertIsNotNone(normalized)
        self.assertEqual(normalized["results"], [])
        self.assertFalse(report["path_validation_retryable"])
        self.assertEqual(report["path_validation_status"], "path_validation_failed")

    def test_answerable_keeps_longest_walkable_prefix(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [{"answer": "candidate", "paths": ["A->rel.one->rel.two->rel.three->Z"], "evidence": "partial"}],
        }
        explored = [{"q_entity": "A", "direction": "forward", "nodes": ["A", "B"], "relations": ["rel.one"]}]
        normalized, report = agent.normalize_controller_result_paths(parsed, explored)
        self.assertIsNotNone(normalized)
        self.assertEqual(normalized["results"][0]["validated_paths"], ["A->rel.one->B"])
        self.assertEqual(report["accepted_result_count"], 1)

    def test_answerable_node_mention_matches_explored_graph(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [{"answer": "Stan Kroenke", "paths": ["Stan Kroenke"], "evidence": "node mention"}],
        }
        explored = [
            {
                "q_entity": "Arsenal F.C.",
                "direction": "backward",
                "nodes": ["Stan Kroenke", "Arsenal F.C."],
                "relations": ["sports.professional_sports_team.owner_s"],
            }
        ]
        normalized, report = agent.normalize_controller_result_paths(parsed, explored)
        self.assertIsNotNone(normalized)
        self.assertEqual(normalized["results"][0]["paths"], ["Stan Kroenke"])
        self.assertEqual(normalized["results"][0]["validated_paths"], ["Arsenal F.C.<-sports.professional_sports_team.owner_s<-Stan Kroenke"])
        self.assertEqual(report["accepted_result_count"], 1)

    def test_final_evidence_context_preserves_cvt_nodes(self) -> None:
        context = agent.render_flat_evidence_context([
            {
                "q_entity": "Benito Ramirez",
                "direction": "forward",
                "nodes": ["Benito Ramirez", "m.cvt1", "One for the Money"],
                "relations": ["film.film_character.portrayed_in_films", "film.performance.film"],
            },
            {
                "q_entity": "m.cvt2",
                "direction": "forward",
                "nodes": ["m.cvt2", "Some Entity"],
                "relations": ["example.relation"],
            },
        ])
        self.assertEqual(
            context,
            "Benito Ramirez->film.film_character.portrayed_in_films->m.cvt1->film.performance.film->One for the Money\n"
            "m.cvt2->example.relation->Some Entity",
        )

    def test_missing_q_entity_suffix_validation_uses_endpoint_and_relation(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [{"answer": "Jack Holt", "paths": ["<-people.person.place_of_birth<-Jack Holt"], "evidence": "ok"}],
        }
        explored = [
            {
                "q_entity": "New York City",
                "direction": "backward",
                "nodes": ["Jack Holt", "New York City"],
                "relations": ["people.person.place_of_birth"],
            }
        ]
        normalized, report = agent.normalize_controller_result_paths(parsed, explored)
        self.assertIsNotNone(normalized)
        self.assertEqual(normalized["results"][0]["paths"], ["<-people.person.place_of_birth<-Jack Holt"])
        self.assertEqual(normalized["results"][0]["validated_paths"], ["New York City<-people.person.place_of_birth<-Jack Holt"])
        self.assertEqual(report["accepted_result_count"], 1)

    def test_suffix_from_intermediate_canonicalizes_to_full_path(self) -> None:
        parsed = {
            "status": "answerable",
            "results": [{"answer": "Z", "paths": ["Y->kg.r2->Z"], "evidence": "ok"}],
        }
        explored = [
            {
                "q_entity": "X",
                "direction": "forward",
                "nodes": ["X", "Y", "Z"],
                "relations": ["kg.r1", "kg.r2"],
            }
        ]
        normalized, report = agent.normalize_controller_result_paths(parsed, explored)
        self.assertIsNotNone(normalized)
        self.assertEqual(normalized["results"][0]["validated_paths"], ["X->kg.r1->Y->kg.r2->Z"])
        self.assertEqual(normalized["results"][0]["validated_path_records"], explored)
        self.assertEqual(agent.validated_records_from_parsed(normalized), explored)
        self.assertEqual(report["accepted_result_count"], 1)

    def test_loose_parser_skips_entity_noise_and_keeps_later_edges(self) -> None:
        groups = agent.candidate_path_segment_groups(
            "National Anthem->type.type.properties->National anthem of->Brabançonne"
            "<-music.composition.composer->François van Campenhout"
        )
        self.assertEqual(
            groups,
            [
                [
                    "National Anthem->type.type.properties->National anthem of",
                ],
                [
                    "Brabançonne->music.composition.composer->François van Campenhout",
                    "Brabançonne<-music.composition.composer<-François van Campenhout",
                ],
            ],
        )

    def test_mid_node_does_not_make_compact_relation_chain(self) -> None:
        spec = agent.parse_arrow_path(
            "William O. Schaefer Elementary School->education.educational_institution.students_graduates->m.0w17_7x->education.education.student->Angelina Jolie"
        )
        self.assertIsNotNone(spec)
        self.assertFalse(spec["compact_relation_chain"])
        self.assertEqual(
            spec["triples"],
            [
                ("William O. Schaefer Elementary School", "education.educational_institution.students_graduates", "m.0w17_7x"),
                ("m.0w17_7x", "education.education.student", "Angelina Jolie"),
            ],
        )

    def test_initial_prompt_uses_kg_prefix_tree_format(self) -> None:
        prompt = agent.build_reasoning_prompt("q?", "Topic Entity: A\n->r1->B", max_frontiers=2, stage="initial_controller")
        system = prompt[0]["content"]
        current_user = prompt[-1]["content"]
        example_user = prompt[1]["content"]
        self.assertIn("provided KG Prefix Tree", system)
        self.assertIn("KG Prefix Tree:\nTopic Entity: A", current_user)
        self.assertIn("KG Prefix Tree:\nTopic Entity: Jamaican dollar", example_user)
        self.assertNotIn("Frontier Tree:\nTopic Entity: A", current_user)

    def test_expansion_prompt_uses_frontier_tree_format(self) -> None:
        prompt = agent.build_reasoning_prompt(
            "q?",
            "Prefix 1: A->r1->B\nFrontier: B\n->r2->C",
            max_frontiers=2,
            stage="expansion_2",
        )
        system = prompt[0]["content"]
        current_user = prompt[-1]["content"]
        example_user = prompt[1]["content"]
        example_assistant = prompt[2]["content"]
        self.assertIn("provided Frontier Tree", system)
        self.assertIn("Frontier Tree:\nPrefix 1: A->r1->B", current_user)
        self.assertIn("Frontier Tree:\nPrefix 1: Jamaican dollar", example_user)
        self.assertIn(
            "Jamaican dollar->finance.currency.countries_used->Jamaica->location.country.currency_used->Jamaican dollar",
            example_assistant,
        )
        self.assertIn("The `Prefix i:` path is the already selected path to that frontier", system)
        self.assertIn("Do not include the literal `Prefix i:` label in JSON paths", system)
        self.assertIn("Example visible paths: `Q->r0->X->r1->Y1`", system)
        self.assertNotIn("Example visible paths: `Prefix:", system)
        self.assertIn("Sunni Islam", prompt[3]["content"])
        self.assertNotIn("KG Prefix Tree:\nPrefix 1: A->r1->B", current_user)

    def test_first_hop_and_next_hop_selection_modes_are_separate(self) -> None:
        captured_first: list[str] = []
        captured_next: list[str] = []
        originals = {
            "select_first_hop_entries": agent.select_first_hop_entries,
            "materialize_first_hop": agent.materialize_first_hop,
            "expand_and_select_hop": agent.expand_and_select_hop,
            "run_controller_on_tree": agent.run_controller_on_tree,
            "render_tree_guarded": agent.render_tree_guarded,
            "render_extension_windows_guarded": agent.render_extension_windows_guarded,
            "build_final_context": agent.build_final_context,
        }

        def fake_select(*args, **kwargs):
            captured_first.append(args[6])
            return [{"q_entity": "Q", "direction": "forward", "relation": "r1"}], []

        def fake_materialize(*args, **kwargs):
            return [{"direction": "forward", "nodes": ["Q", "A"], "relations": ["r1"], "rerank_score": 1.0}]

        def fake_expand(*args, **kwargs):
            captured_next.append(args[10])
            base = args[1]
            if base and len(agent.agent_relations(base[0])) == 1:
                return [{"direction": "forward", "nodes": ["Q", "A", "B"], "relations": ["r1", "r2"], "rerank_score": 1.0}], []
            return [{"direction": "forward", "nodes": ["Q", "A", "B", "C"], "relations": ["r1", "r2", "r3"], "rerank_score": 1.0}], []

        controller_calls = {"count": 0}

        def fake_controller(tree_text, sample, args, client, calls, stage):
            controller_calls["count"] += 1
            if controller_calls["count"] == 1:
                parsed = {"status": "expand", "results": [{"answer": "B", "paths": ["Q->r1->A->r2->B"], "evidence": ""}]}
            else:
                parsed = {"status": "answerable", "results": [{"answer": "B", "paths": ["Q->r1->A->r2->B"], "evidence": ""}]}
            return {"stage": stage, "attempt_count": 0, "attempt_errors": [], "parsed": parsed}, parsed

        try:
            agent.select_first_hop_entries = fake_select
            agent.materialize_first_hop = fake_materialize
            agent.expand_and_select_hop = fake_expand
            agent.run_controller_on_tree = fake_controller
            agent.render_tree_guarded = lambda *args, **kwargs: ("tree", False, 4, 4)
            agent.render_extension_windows_guarded = lambda *args, **kwargs: ("tree", False, 4, 4)
            agent.build_final_context = lambda *args, **kwargs: ("context", 1, False)
            args = argparse.Namespace(
                first_hop_top_k=10,
                second_hop_top_k=5,
                max_depth=4,
                dataset_name="RoG-webqsp",
                first_hop_selection_mode="union",
                next_hop_selection_mode="intersection",
                reranker_batch_size=1,
                leaf_preview_limit=10,
                matched_path_limit=20,
                context_char_budget=10000,
                max_expansion_seeds=3,
                dry_run=True,
            )
            sample = {"id": "s1", "question": "q?", "q_entity": ["Q"], "a_entity": ["B"], "answer": ["B"], "graph": [["Q", "r1", "A"], ["A", "r2", "B"]]}
            simple_row = {"id": "s1", "ground": [{"hop": 2}]}
            score_row = {"relation_scores": {}, "triple_scores": {}, "triple_score_items": []}
            agent.process_sample(sample, simple_row, score_row, object(), "", {}, args, None)
        finally:
            for name, value in originals.items():
                setattr(agent, name, value)

        self.assertEqual(captured_first, ["union"])
        self.assertTrue(captured_next)
        self.assertTrue(all(mode == "intersection" for mode in captured_next))

    def test_one_hop_lookahead_skips_only_initial_second_hop(self) -> None:
        originals = {
            "select_first_hop_entries": agent.select_first_hop_entries,
            "materialize_first_hop": agent.materialize_first_hop,
            "expand_and_select_hop": agent.expand_and_select_hop,
            "run_controller_on_tree": agent.run_controller_on_tree,
            "render_tree_guarded": agent.render_tree_guarded,
            "build_final_context": agent.build_final_context,
        }
        expansion_calls = 0

        def fake_select(*args, **kwargs):
            return [{"q_entity": "Q", "direction": "forward", "relation": "r1"}], []

        def fake_materialize(*args, **kwargs):
            return [{"direction": "forward", "nodes": ["Q", "A"], "relations": ["r1"], "rerank_score": 1.0}]

        def fake_expand(*args, **kwargs):
            nonlocal expansion_calls
            expansion_calls += 1
            return [], []

        def fake_controller(tree_text, sample, args, client, calls, stage):
            parsed = {"status": "answerable", "results": [{"answer": "A", "paths": ["Q->r1->A"], "evidence": ""}]}
            return {"stage": stage, "parsed": parsed}, parsed

        try:
            agent.select_first_hop_entries = fake_select
            agent.materialize_first_hop = fake_materialize
            agent.expand_and_select_hop = fake_expand
            agent.run_controller_on_tree = fake_controller
            agent.render_tree_guarded = lambda *args, **kwargs: ("tree", False, 4, 4)
            agent.build_final_context = lambda *args, **kwargs: ("context", 1, False)
            args = argparse.Namespace(
                first_hop_top_k=10,
                second_hop_top_k=5,
                initial_lookahead_hops=1,
                max_depth=4,
                dataset_name="RoG-webqsp",
                first_hop_selection_mode="relation_only",
                next_hop_selection_mode="relation_only",
                reranker_batch_size=1,
                matched_path_limit=20,
                context_char_budget=10000,
                max_expansion_seeds=3,
                dry_run=True,
            )
            sample = {
                "id": "s1",
                "question": "q?",
                "q_entity": ["Q"],
                "answer": ["A"],
                "graph": [["Q", "r1", "A"]],
            }
            row = agent.process_sample(
                sample,
                {"id": "s1", "ground": [{"hop": 1}]},
                {"relation_scores": {}, "triple_scores": {}, "triple_score_items": []},
                object(),
                "",
                {},
                args,
                None,
            )
        finally:
            for name, value in originals.items():
                setattr(agent, name, value)

        self.assertEqual(expansion_calls, 0)
        self.assertEqual(row["initial_lookahead_hops"], 1)
        self.assertEqual(row["second_hop_path_count"], 0)
        self.assertEqual(row["initial_path_count"], 1)

    def test_repeated_expand_hidden_stops_without_looping(self) -> None:
        originals = {
            "select_first_hop_entries": agent.select_first_hop_entries,
            "materialize_first_hop": agent.materialize_first_hop,
            "expand_and_select_hop": agent.expand_and_select_hop,
            "run_controller_on_tree": agent.run_controller_on_tree,
            "render_tree_guarded": agent.render_tree_guarded,
            "render_extension_windows_guarded": agent.render_extension_windows_guarded,
            "build_final_context": agent.build_final_context,
        }

        def fake_select(*args, **kwargs):
            return [{"q_entity": "Q", "direction": "forward", "relation": "r1"}], []

        def fake_materialize(*args, **kwargs):
            return [{"direction": "forward", "nodes": ["Q", "A"], "relations": ["r1"], "rerank_score": 1.0}]

        def fake_expand(*args, **kwargs):
            return [{"direction": "forward", "nodes": ["Q", "A", "B"], "relations": ["r1", "r2"], "rerank_score": 1.0}], []

        controller_stages: list[str] = []

        def fake_controller(tree_text, sample, args, client, calls, stage):
            controller_stages.append(stage)
            if len(controller_stages) <= 2:
                parsed = {"status": "expand_hidden", "results": [{"answer": "[HIDDEN]", "paths": ["Q->r1->A"], "evidence": ""}]}
            else:
                parsed = {"status": "answerable", "results": [{"answer": "B", "paths": ["Q->r1->A->r2->B"], "evidence": ""}]}
            return {"stage": stage, "attempt_count": 0, "attempt_errors": [], "parsed": parsed}, parsed

        try:
            agent.select_first_hop_entries = fake_select
            agent.materialize_first_hop = fake_materialize
            agent.expand_and_select_hop = fake_expand
            agent.run_controller_on_tree = fake_controller
            agent.render_tree_guarded = lambda *args, **kwargs: ("tree", False, 4, 4)
            agent.render_extension_windows_guarded = lambda *args, **kwargs: ("tree", False, 4, 4)
            agent.build_final_context = lambda *args, **kwargs: ("context", 1, False)
            args = argparse.Namespace(
                first_hop_top_k=10,
                second_hop_top_k=5,
                max_depth=4,
                dataset_name="RoG-webqsp",
                first_hop_selection_mode="union",
                next_hop_selection_mode="union",
                reranker_batch_size=1,
                matched_path_limit=20,
                context_char_budget=10000,
                max_expansion_seeds=3,
                dry_run=True,
            )
            sample = {"id": "s1", "question": "q?", "q_entity": ["Q"], "answer": ["B"], "graph": [["Q", "r1", "A"], ["A", "r2", "B"]]}
            simple_row = {"id": "s1", "ground": [{"hop": 2}]}
            score_row = {"relation_scores": {}, "triple_scores": {}, "triple_score_items": []}
            row = agent.process_sample(sample, simple_row, score_row, object(), "", {}, args, None)
        finally:
            for name, value in originals.items():
                setattr(agent, name, value)

        self.assertEqual(controller_stages, ["initial_controller", "full_nodes_controller_1"])
        self.assertEqual(row["expand_hidden_repeat_count"], 1)
        self.assertIn("repeated_expand_hidden_skip", [item["mode"] for item in row["expansion_rounds"]])
        self.assertEqual(row["controller_stop_reason"], "repeated_expand_hidden")

    def test_pruned_recovery_runs_before_max_depth_stop(self) -> None:
        originals = {
            "run_controller_on_tree": agent.run_controller_on_tree,
            "render_tree_guarded": agent.render_tree_guarded,
            "render_extension_windows_guarded": agent.render_extension_windows_guarded,
            "build_final_context": agent.build_final_context,
        }
        stages: list[str] = []

        def fake_controller(tree_text, sample, args, client, calls, stage):
            stages.append(stage)
            if stage == "initial_controller":
                return {"stage": stage}, {"status": "pruned", "results": []}
            return {"stage": stage}, {"status": "answerable", "results": [{"answer": "X", "paths": ["Q->r2->X"], "evidence": ""}]}

        try:
            agent.run_controller_on_tree = fake_controller
            agent.render_tree_guarded = lambda *args, **kwargs: ("tree", False, 4, 4)
            agent.render_extension_windows_guarded = lambda *args, **kwargs: ("tree", False, 4, 4)
            agent.build_final_context = lambda *args, **kwargs: ("Q->r2->X", 1, False)
            args = argparse.Namespace(
                first_hop_top_k=1,
                second_hop_top_k=5,
                max_depth=2,
                dataset_name="RoG-webqsp",
                first_hop_selection_mode="relation_only",
                next_hop_selection_mode="union",
                reranker_batch_size=1,
                matched_path_limit=20,
                context_char_budget=10000,
                max_expansion_seeds=3,
                dry_run=True,
            )
            sample = {
                "id": "s1",
                "question": "q?",
                "q_entity": ["Q"],
                "answer": ["X"],
                "graph": [["Q", "r1", "A"], ["A", "r_old", "B"], ["Q", "r2", "X"]],
            }
            score_row = {
                "relation_scores": {"r1": 2.0, "r2": 1.0, "r_old": 0.5},
                "triple_scores": {("Q", "r1", "A"): 2.0, ("A", "r_old", "B"): 0.5, ("Q", "r2", "X"): 1.0},
                "triple_score_items": [],
            }
            row = agent.process_sample(sample, {"id": "s1", "ground": [{"hop": 2}]}, score_row, object(), "", {}, args, None)
        finally:
            for name, value in originals.items():
                setattr(agent, name, value)

        self.assertEqual(stages, ["initial_controller", "first_hop_recovery"])
        self.assertTrue(row["first_hop_recovery_used"])
        self.assertEqual(row["controller_stop_reason"], "answerable")

    def test_expand_expands_once_per_round(self) -> None:
        originals = {
            "select_first_hop_entries": agent.select_first_hop_entries,
            "materialize_first_hop": agent.materialize_first_hop,
            "choose_seed_paths": agent.choose_seed_paths,
            "expand_and_select_hop": agent.expand_and_select_hop,
            "run_controller_on_tree": agent.run_controller_on_tree,
            "render_tree_guarded": agent.render_tree_guarded,
            "render_extension_windows_guarded": agent.render_extension_windows_guarded,
            "build_final_context": agent.build_final_context,
        }

        expand_calls: list[int] = []
        controller_stages: list[str] = []

        def fake_select(*args, **kwargs):
            return [{"q_entity": "Q", "direction": "forward", "relation": "r1"}], []

        def fake_materialize(*args, **kwargs):
            return [{"direction": "forward", "nodes": ["Q", "A"], "relations": ["r1"], "rerank_score": 1.0}]

        def fake_choose(*args, **kwargs):
            return [{"direction": "forward", "nodes": ["Q", "A", "B"], "relations": ["r1", "r2"], "rerank_score": 1.0}]

        def fake_expand(question, base_paths, *args, **kwargs):
            expand_calls.append(len(base_paths))
            return [{"direction": "forward", "nodes": ["Q", "A", "B", "C"], "relations": ["r1", "r2", "r3"], "rerank_score": 1.0}], []

        def fake_controller(tree_text, sample, args, client, calls, stage):
            controller_stages.append(stage)
            if stage == "initial_controller":
                parsed = {"status": "expand", "results": [{"answer": "B", "paths": ["Q->r1->A->r2->B"], "evidence": ""}]}
            else:
                parsed = {"status": "answerable", "results": [{"answer": "C", "paths": ["Q->r1->A->r2->B->r3->C"], "evidence": ""}]}
            return {"stage": stage, "attempt_count": 0, "attempt_errors": [], "parsed": parsed}, parsed

        try:
            agent.select_first_hop_entries = fake_select
            agent.materialize_first_hop = fake_materialize
            agent.choose_seed_paths = fake_choose
            agent.expand_and_select_hop = fake_expand
            agent.run_controller_on_tree = fake_controller
            agent.render_tree_guarded = lambda *args, **kwargs: ("tree", False, 4, 4)
            agent.render_extension_windows_guarded = lambda *args, **kwargs: ("tree", False, 4, 4)
            agent.build_final_context = lambda *args, **kwargs: ("context", 1, False)
            args = argparse.Namespace(
                first_hop_top_k=10,
                second_hop_top_k=5,
                max_depth=4,
                dataset_name="RoG-webqsp",
                first_hop_selection_mode="union",
                next_hop_selection_mode="union",
                reranker_batch_size=1,
                matched_path_limit=20,
                context_char_budget=10000,
                max_expansion_seeds=3,
                dry_run=True,
            )
            sample = {"id": "s1", "question": "q?", "q_entity": ["Q"], "answer": ["C"], "graph": [["Q", "r1", "A"], ["A", "r2", "B"], ["B", "r3", "C"]]}
            simple_row = {"id": "s1", "ground": [{"hop": 3}]}
            score_row = {"relation_scores": {}, "triple_scores": {}, "triple_score_items": []}
            row = agent.process_sample(sample, simple_row, score_row, object(), "", {}, args, None)
        finally:
            for name, value in originals.items():
                setattr(agent, name, value)

        self.assertEqual(expand_calls, [1, 1])
        self.assertEqual(controller_stages, ["initial_controller", "expansion_1"])
        self.assertEqual(row["expansion_round_count"], 1)
        self.assertEqual(row["expansion_rounds"][0]["new_path_count"], 1)
        self.assertNotIn("selected_second_window_hop", [item["mode"] for item in row["expansion_rounds"]])

    def test_answerable_final_not_available_uses_fallback_prompt(self) -> None:
        originals = {
            "select_first_hop_entries": agent.select_first_hop_entries,
            "materialize_first_hop": agent.materialize_first_hop,
            "expand_and_select_hop": agent.expand_and_select_hop,
            "run_controller_on_tree": agent.run_controller_on_tree,
            "call_llm_until_parsed": agent.call_llm_until_parsed,
            "render_tree_guarded": agent.render_tree_guarded,
            "build_final_context": agent.build_final_context,
        }
        final_stages: list[str] = []

        def fake_select(*args, **kwargs):
            return [{"q_entity": "Q", "direction": "forward", "relation": "r"}], []

        def fake_materialize(*args, **kwargs):
            return [{"direction": "forward", "nodes": ["Q", "A"], "relations": ["r"], "rerank_score": 1.0}]

        def fake_expand(*args, **kwargs):
            return [], []

        def fake_controller(*args, **kwargs):
            return {"stage": kwargs.get("stage", "initial_controller"), "attempt_count": 1}, {
                "status": "answerable",
                "results": [{"answer": "A", "paths": ["Q->r->A"], "evidence": ""}],
            }

        def fake_call_llm_until_parsed(client, messages, args, stage, allowed_statuses, calls):
            final_stages.append(stage)
            if stage == "final_answer":
                return "raw-final", {"status": "not_available", "results": []}, {"json_invalid_count": 0, "json_max_fallback": False}
            return "raw-fallback", {"status": "answerable", "results": [{"answer": "A", "paths": [], "reasoning_steps": ["Choose A."]}]}, {"json_invalid_count": 0, "json_max_fallback": False}

        try:
            agent.select_first_hop_entries = fake_select
            agent.materialize_first_hop = fake_materialize
            agent.expand_and_select_hop = fake_expand
            agent.run_controller_on_tree = fake_controller
            agent.call_llm_until_parsed = fake_call_llm_until_parsed
            agent.render_tree_guarded = lambda *args, **kwargs: ("tree", False, 4, 4)
            agent.build_final_context = lambda *args, **kwargs: ("context", 1, False)
            args = argparse.Namespace(
                first_hop_top_k=10,
                second_hop_top_k=5,
                max_depth=2,
                dataset_name="RoG-webqsp",
                first_hop_selection_mode="union",
                next_hop_selection_mode="union",
                reranker_batch_size=1,
                matched_path_limit=20,
                context_char_budget=10000,
                max_expansion_seeds=3,
                dry_run=False,
            )
            sample = {"id": "s1", "question": "q?", "q_entity": ["Q"], "answer": ["A"], "graph": [["Q", "r", "A"]]}
            simple_row = {"id": "s1", "ground": [{"hop": 1}]}
            score_row = {"relation_scores": {}, "triple_scores": {}, "triple_score_items": []}
            row = agent.process_sample(sample, simple_row, score_row, object(), "", {}, args, None)
        finally:
            for name, value in originals.items():
                setattr(agent, name, value)

        self.assertEqual(final_stages, ["final_answer", "fallback_answer"])
        self.assertTrue(row["fallback_used"])
        self.assertEqual(row["fallback_trigger"], "final_not_available")
        self.assertEqual(row["initial_prediction"], ["A"])
        self.assertEqual(row["initial_source"], "controller_answerable")
        self.assertEqual(row["final_prediction"], ["A"])
        self.assertEqual(row["final_source"], "final_fallback")
        self.assertEqual([trace["stage"] for trace in row["final_sr_trace"]], ["final_answer", "fallback_answer"])
        self.assertEqual(row["final_sr_trace"][-1]["raw"], "raw-fallback")

    def test_terminal_no_expandable_seed_knowledge_answer_is_initial_and_final(self) -> None:
        originals = {
            "select_first_hop_entries": agent.select_first_hop_entries,
            "materialize_first_hop": agent.materialize_first_hop,
            "expand_and_select_hop": agent.expand_and_select_hop,
            "run_controller_on_tree": agent.run_controller_on_tree,
            "call_llm_until_parsed": agent.call_llm_until_parsed,
            "render_tree_guarded": agent.render_tree_guarded,
        }
        answer_stages: list[str] = []

        def fake_controller(tree_text, sample, args, client, calls, stage):
            return {"stage": stage}, {"status": "pruned", "results": []}

        def fake_answer(client, messages, args, stage, allowed_statuses, calls):
            answer_stages.append(stage)
            self.assertEqual(stage, "terminal_knowledge_answer")
            self.assertIn("Visible Paths:", messages[-1]["content"])
            self.assertNotIn("Top reranked triples:", messages[-1]["content"])
            return "raw-terminal", {"status": "answerable", "results": [{"answer": "A", "paths": [], "reasoning_steps": ["terminal"]}]}, {"json_invalid_count": 0, "json_max_fallback": False}

        try:
            agent.select_first_hop_entries = lambda *args, **kwargs: ([], [])
            agent.materialize_first_hop = lambda *args, **kwargs: []
            agent.expand_and_select_hop = lambda *args, **kwargs: ([], [])
            agent.run_controller_on_tree = fake_controller
            agent.call_llm_until_parsed = fake_answer
            agent.render_tree_guarded = lambda *args, **kwargs: ("empty", False, 5, 5)
            args = argparse.Namespace(
                first_hop_top_k=10,
                second_hop_top_k=5,
                max_depth=2,
                dataset_name="RoG-webqsp",
                first_hop_selection_mode="union",
                next_hop_selection_mode="union",
                reranker_batch_size=1,
                matched_path_limit=20,
                context_char_budget=10000,
                max_expansion_seeds=3,
                terminal_knowledge_samples=3,
                terminal_knowledge_temperature=0.3,
                dry_run=False,
            )
            sample = {"id": "s1", "question": "q?", "q_entity": ["Q"], "answer": ["A"], "graph": []}
            simple_row = {"id": "s1", "ground": []}
            score_row = {"relation_scores": {}, "triple_scores": {}, "triple_score_items": [{"head": "Q", "relation": "r", "tail": "A", "score": 1.0}]}
            row = agent.process_sample(sample, simple_row, score_row, object(), "", {}, args, None)
        finally:
            for name, value in originals.items():
                setattr(agent, name, value)

        self.assertEqual(answer_stages, ["terminal_knowledge_answer", "terminal_knowledge_answer", "terminal_knowledge_answer"])
        self.assertEqual(row["controller_stop_reason"], "no_expandable_seed")
        self.assertEqual(row["initial_prediction"], ["A"])
        self.assertEqual(row["final_prediction"], ["A"])
        self.assertEqual(row["initial_source"], "terminal_knowledge_answer")
        self.assertEqual(row["final_source"], "terminal_knowledge_answer")
        self.assertEqual(row["controller_trace"][-1]["stage"], "terminal_knowledge_answer")
        self.assertEqual(row["final_sr_trace"], [])
        self.assertFalse(row["fallback_used"])
        self.assertEqual(row["fallback_trigger"], "")

    def test_final_answer_prompt_uses_concrete_path_strings(self) -> None:
        originals = {
            "select_first_hop_entries": agent.select_first_hop_entries,
            "materialize_first_hop": agent.materialize_first_hop,
            "expand_and_select_hop": agent.expand_and_select_hop,
            "run_controller_on_tree": agent.run_controller_on_tree,
            "call_llm_until_parsed": agent.call_llm_until_parsed,
            "render_tree_guarded": agent.render_tree_guarded,
        }
        final_user_messages: list[str] = []

        def fake_select(*args, **kwargs):
            return [{"q_entity": "Q", "direction": "forward", "relation": "r"}], []

        def fake_materialize(*args, **kwargs):
            return [{"q_entity": "Q", "direction": "forward", "nodes": ["Q", "A"], "relations": ["r"], "rerank_score": 1.0}]

        def fake_controller(*args, **kwargs):
            return {"stage": "initial_controller"}, {
                "status": "answerable",
                "results": [{"answer": "A", "paths": ["Q->r->A"], "evidence": ""}],
            }

        def fake_call_llm_until_parsed(client, messages, args, stage, allowed_statuses, calls):
            if stage == "final_answer":
                final_user_messages.append(messages[-1]["content"])
            return "raw", {"status": "answerable", "results": [{"answer": "A", "paths": ["Q->r->A"], "reasoning_steps": ["ok"]}]}, {"json_invalid_count": 0, "json_max_fallback": False}

        try:
            agent.select_first_hop_entries = fake_select
            agent.materialize_first_hop = fake_materialize
            agent.expand_and_select_hop = lambda *args, **kwargs: ([], [])
            agent.run_controller_on_tree = fake_controller
            agent.call_llm_until_parsed = fake_call_llm_until_parsed
            agent.render_tree_guarded = lambda *args, **kwargs: ("Topic Entity: Q\n->r->A", False, 22, 22)
            args = argparse.Namespace(
                first_hop_top_k=10,
                second_hop_top_k=5,
                max_depth=2,
                dataset_name="RoG-webqsp",
                first_hop_selection_mode="union",
                next_hop_selection_mode="union",
                reranker_batch_size=1,
                matched_path_limit=20,
                context_char_budget=10000,
                max_expansion_seeds=3,
                dry_run=False,
            )
            sample = {"id": "s1", "question": "q?", "q_entity": ["Q"], "answer": ["A"], "graph": [["Q", "r", "A"]]}
            agent.process_sample(sample, {"id": "s1", "ground": [{"hop": 1}]}, {"relation_scores": {}, "triple_scores": {}, "triple_score_items": []}, object(), "", {}, args, None)
        finally:
            for name, value in originals.items():
                setattr(agent, name, value)

        self.assertTrue(final_user_messages)
        self.assertIn("Selected Evidence Paths:\nQ->r->A", final_user_messages[-1])
        self.assertNotIn("Selected Evidence:\nSelected Evidence Paths:", final_user_messages[-1])
        self.assertNotIn("Selected Evidence:\nTopic Entity:", final_user_messages[-1])

    def test_expand_path_validation_does_not_retry_controller(self) -> None:
        original_run = agent.run_controller_on_tree
        original_sleep = agent.time.sleep
        calls: list[dict[str, object]] = []
        stages: list[str] = []

        def fake_controller(tree_text, sample, args, client, call_records, stage):
            stages.append(stage)
            call_records.append({"stage": stage, "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, "parse_status": "accepted"})
            parsed = {"status": "expand", "results": [{"answer": "A", "paths": ["Q->bad->Missing"], "evidence": "bad"}]}
            return {"stage": stage, "status": "expand"}, parsed

        try:
            agent.run_controller_on_tree = fake_controller
            agent.time.sleep = lambda *_args, **_kwargs: None
            args = argparse.Namespace(max_expansion_seeds=3)
            trace, parsed, report = agent.run_controller_on_tree_with_path_validation(
                "tree",
                {"question": "q?"},
                args,
                None,
                calls,
                "initial_controller",
                [{"direction": "forward", "nodes": ["Q", "A"], "relations": ["r"]}],
            )
        finally:
            agent.run_controller_on_tree = original_run
            agent.time.sleep = original_sleep

        self.assertEqual(stages, ["initial_controller"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(parsed["status"], "expand")
        self.assertEqual(parsed["results"], [])
        self.assertFalse(report["path_validation_retryable"])
        self.assertEqual(trace["path_validation_attempt"], 1)

    def test_call_llm_until_parsed_fails_json_without_retry(self) -> None:
        original_chat = agent.chat_or_empty
        original_sleep = agent.time.sleep
        calls: list[dict[str, object]] = []

        def fake_chat(client, messages, args, stage, attempt_calls):
            attempt_calls.append({"stage": stage, "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
            return "not json"

        try:
            agent.chat_or_empty = fake_chat
            agent.time.sleep = lambda *_args, **_kwargs: None
            raw, parsed, report = agent.call_llm_until_parsed(None, [], argparse.Namespace(dry_run=False), "controller", agent.ALLOWED_STATUS, calls)
        finally:
            agent.chat_or_empty = original_chat
            agent.time.sleep = original_sleep

        self.assertEqual(raw, "not json")
        self.assertEqual(parsed["status"], "json_invalid")
        self.assertEqual(report["json_invalid_count"], 1)
        self.assertTrue(report["json_max_fallback"])
        self.assertEqual(report["last_parse_failure"]["reason"], "json_decode_error")
        self.assertIn("not json", report["last_parse_failure"]["raw"])
        self.assertNotIn("invalid_attempts", report)
        self.assertEqual(calls, [])

    def test_call_llm_until_parsed_recovers_truncated_results(self) -> None:
        original_chat = agent.chat_or_empty
        calls: list[dict[str, object]] = []

        def fake_chat(client, messages, args, stage, attempt_calls):
            attempt_calls.append({"stage": stage, "usage": {"prompt_tokens": 1, "completion_tokens": 8, "total_tokens": 9}})
            return """{
  "status": "answerable",
  "results": [
    {
      "answer": "A",
      "paths": ["Q->r->A"],
      "reasoning_steps": ["complete object"]
    },
    {
      "answer": "B",
      "paths": ["Q->r->B"],
      "reasoning_steps": ["truncated"""

        try:
            agent.chat_or_empty = fake_chat
            raw, parsed, report = agent.call_llm_until_parsed(None, [], argparse.Namespace(dry_run=False), "controller", agent.ALLOWED_STATUS, calls)
        finally:
            agent.chat_or_empty = original_chat

        self.assertIn('"status": "answerable"', raw)
        self.assertEqual(parsed["status"], "answerable")
        self.assertEqual(len(parsed["results"]), 1)
        self.assertEqual(parsed["results"][0]["answer"], "A")
        self.assertEqual(parsed["results"][0]["paths"], ["Q->r->A"])
        self.assertTrue(report["partial_json_recovered"])
        self.assertEqual(report["json_invalid_count"], 0)
        self.assertEqual(calls[0]["parse_status"], "partial_json_recovered")

    def test_call_llm_until_parsed_records_single_json_failure(self) -> None:
        original_chat = agent.chat_or_empty
        original_sleep = agent.time.sleep
        calls: list[dict[str, object]] = []

        def fake_chat(client, messages, args, stage, attempt_calls):
            attempt_calls.append({"stage": stage, "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
            return "{bad json"

        try:
            agent.chat_or_empty = fake_chat
            agent.time.sleep = lambda *_args, **_kwargs: None
            _raw, parsed, report = agent.call_llm_until_parsed(None, [], argparse.Namespace(dry_run=False), "controller", agent.ALLOWED_STATUS, calls)
        finally:
            agent.chat_or_empty = original_chat
            agent.time.sleep = original_sleep

        self.assertEqual(parsed, {"status": "json_invalid", "results": []})
        self.assertEqual(report["json_invalid_count"], 1)
        self.assertTrue(report["json_max_fallback"])
        self.assertEqual(report["fallback_trigger"], "json_max_retries")
        self.assertEqual(report["last_parse_failure"]["reason"], "json_decode_error")
        self.assertIn("{bad json", report["last_parse_failure"]["raw"])
        self.assertNotIn("invalid_attempts", report)
        self.assertEqual(calls, [])

    def test_llm_calls_keep_usage_and_summary_uses_it(self) -> None:
        calls = [
            {"stage": "controller", "elapsed_seconds": 1.5, "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}},
            {"stage": "final", "elapsed_seconds": 2.0, "usage": {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12}},
        ]
        summary = agent.llm_call_summary(calls)
        self.assertEqual(summary["llm_call_count"], 2)
        self.assertEqual(summary["llm_prompt_tokens"], 17)
        self.assertEqual(summary["llm_completion_tokens"], 8)
        self.assertEqual(summary["llm_total_tokens"], 25)
        self.assertNotIn("llm_stage_times", summary)


if __name__ == "__main__":
    unittest.main()
