from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from tqdm import tqdm

from common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_MODEL,
    DEFAULT_EMBED_MODEL,
    EmbeddingModel,
    MAX_HOP_BY_DATASET,
    PATH_RETRIEVAL_QUERY_PROMPT_NAME,
    PATH_RERANK_PROMPT_NAME,
    RELATION_RETRIEVAL_QUERY_PROMPT_NAME,
    RELATION_RERANK_PROMPT_NAME,
    RerankerModel,
    append_jsonl,
    dataset_slug,
    graph_triplets,
    is_mid_or_cvt_node,
    iterate_jsonl,
    load_relation_text_map,
    model_dir_name,
    normalize_answer_field,
    path_document_text,
    relation_document_text,
    relation_verbalized_text,
    semantic_node_text,
    subgraph_split_root,
    write_json,
)
from build_subgraph_path_index_simple import simple_index_root, simple_index_rows_path
from eval.evaluate_results_corrected import (
    DATE_QUESTION_KEYWORDS,
    eval_hit,
    eval_hit_any,
    normalize_answers as corrected_normalize_answers,
    normalize_predictions as corrected_normalize_predictions,
)

DEFAULT_CONTEXT_CHAR_BUDGET = int(20480 * 2 * 0.7)
LEAF_PREVIEW_LIMIT = 5
FALLBACK_TRIPLE_LIMIT = 150
FALLBACK_RERANK_CANDIDATE_LIMIT = 10000
FINAL_ALTERNATIVE_PATH_LIMIT = 0
EMPTY_INTERSECTION_FALLBACK = "union"
MAX_HIDDEN_EXPAND_ROUNDS = 3
ALLOWED_STATUS = {"answerable", "expand", "expand_hidden", "pruned"}
FINAL_ALLOWED_STATUS = {"answerable", "not_available"}
INTERNAL_FALLBACK_STATUS = {"json_invalid", "path_invalid"}
UNSCORED_PATH_RERANK_SCORE = float("-inf")


# -----------------------------
# CLI / paths
# -----------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True, choices=["RoG-webqsp", "RoG-cwq"])
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--reranker-model", default=DEFAULT_RERANK_MODEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reranker-device", default=None)
    parser.add_argument("--reranker-batch-size", type=int, default=DEFAULT_RERANK_BATCH_SIZE)
    parser.add_argument(
        "--runtime-score-model",
        default="",
        help=(
            "Optional runtime path scorer model. If unset, --reranker-model is loaded and used for path scoring. "
            "This does not change which local score files are read."
        ),
    )
    parser.add_argument(
        "--runtime-score-model-type",
        default="auto",
        choices=["auto", "reranker", "embedding"],
        help="Runtime scorer type for path scoring and missing in-memory relation/triple scores.",
    )
    parser.add_argument("--runtime-score-device", default=None)
    parser.add_argument("--relation-text-strategy", default="relation_without_prefix")
    parser.add_argument("--relation-map-path", default="")
    parser.add_argument("--subgraph-jsonl", default="")
    parser.add_argument("--rerank-scores-jsonl", default="")
    parser.add_argument("--embedding-scores-jsonl", default="")
    parser.add_argument("--simple-index-jsonl", default="")
    parser.add_argument("--sample-ids", default="")
    parser.add_argument("--sample-ids-file", default="")

    parser.add_argument("--first-hop-top-k", type=int, default=10)
    parser.add_argument("--second-hop-top-k", type=int, default=5)
    parser.add_argument(
        "--initial-lookahead-hops",
        type=int,
        choices=[1, 2],
        default=2,
        help=(
            "Number of hops exposed in the initial prefix tree. One-hop ablations still allow the Agent "
            "to expand later, isolating two-hop lookahead without disabling multi-hop reasoning."
        ),
    )
    parser.add_argument(
        "--top-k-policy",
        default="fixed",
        choices=["fixed", "score_gap"],
        help=(
            "fixed preserves the configured per-group top-k. score_gap chooses a per-group k from the "
            "question-conditioned score distribution; it never reads gold answers or answer-path labels."
        ),
    )
    parser.add_argument(
        "--first-hop-min-k",
        type=int,
        default=0,
        help="Optional lower bound for score_gap first-hop k; the configured --first-hop-top-k is always the recall-safe minimum.",
    )
    parser.add_argument(
        "--first-hop-max-k",
        type=int,
        default=0,
        help="Upper bound for score_gap first-hop k; 0 derives ceil(1.5 * --first-hop-top-k).",
    )
    parser.add_argument(
        "--second-hop-min-k",
        type=int,
        default=0,
        help="Optional lower bound for score_gap later-hop k; the configured --second-hop-top-k is always the recall-safe minimum.",
    )
    parser.add_argument(
        "--second-hop-max-k",
        type=int,
        default=0,
        help="Upper bound for score_gap later-hop k; 0 derives ceil(1.5 * --second-hop-top-k).",
    )
    parser.add_argument(
        "--adaptive-score-gap-ratio",
        type=float,
        default=0.15,
        help=(
            "Minimum adjacent score gap divided by the local score range required to move away from the "
            "configured top-k under score_gap."
        ),
    )
    parser.add_argument(
        "--first-hop-score-gap-ratio",
        type=float,
        default=-1.0,
        help="First-hop score-gap ratio; negative values reuse --adaptive-score-gap-ratio.",
    )
    parser.add_argument(
        "--second-hop-score-gap-ratio",
        type=float,
        default=-1.0,
        help="Second/later-hop score-gap ratio; negative values reuse --adaptive-score-gap-ratio.",
    )
    parser.add_argument(
        "--adaptive-disable-at-first-hop-k",
        type=int,
        default=15,
        help=(
            "Apply the high-budget score-gap guard when --first-hop-top-k is at least this value; "
            "0 disables the guard."
        ),
    )
    parser.add_argument(
        "--adaptive-high-budget-mode",
        choices=["fixed_all", "fixed_first"],
        default="fixed_all",
        help=(
            "At the high-budget guard, fixed_all disables adaptive expansion at every hop (safe default); "
            "fixed_first keeps second/later hops adaptive for controlled ablation."
        ),
    )
    parser.add_argument("--max-depth", type=int, default=-1)
    parser.add_argument("--max-expansion-seeds", type=int, default=3)
    parser.add_argument(
        "--controller-expansion-policy",
        default="legacy",
        choices=["retry_expandable", "legacy"],
        help=(
            "legacy is the conservative, validated default. retry_expandable explores additional scored shallow "
            "seeds after closed or empty selections and is intended for targeted ablations."
        ),
    )
    parser.add_argument(
        "--controller-max-rounds",
        type=int,
        default=0,
        help="Maximum controller expansion rounds; 0 uses max_depth + 4.",
    )
    parser.add_argument("--matched-path-limit", type=int, default=100)
    parser.add_argument(
        "--final-alternative-path-limit",
        type=int,
        default=FINAL_ALTERNATIVE_PATH_LIMIT,
        help="Number of already explored high-scoring paths added to the final verifier as alternative evidence.",
    )
    parser.add_argument(
        "--final-answer-policy",
        default="evidence_guard",
        choices=["evidence_guard", "reconcile", "replace"],
        help=(
            "evidence_guard keeps a non-empty final answer unchanged, but restores KG-evidence-backed initial "
            "answers when the final stage returns no answer. replace is final-only; reconcile unions initial and final."
        ),
    )
    parser.add_argument(
        "--kg-endpoint-fallback-limit",
        type=int,
        default=3,
        help=(
            "When evidence_guard still has an empty answer, return up to this many endpoints from the "
            "already selected KG evidence paths; 0 disables the fallback."
        ),
    )
    parser.add_argument(
        "--context-char-budget",
        type=int,
        default=DEFAULT_CONTEXT_CHAR_BUDGET,
        help="Character budget for each rendered prefix-tree/context block. This is a simple conservative guard, not tokenization.",
    )
    parser.add_argument(
        "--prefix-tree-compression",
        default="compressed",
        choices=["compressed", "uncompressed"],
        help="Render controller tree contexts with prefix-tree compression, or render one independent block per path for ablation.",
    )

    parser.add_argument(
        "--first-hop-selection-mode",
        default="union",
        choices=["intersection", "union", "path_only", "relation_only"],
    )
    parser.add_argument(
        "--next-hop-selection-mode",
        default="union",
        choices=["intersection", "union", "path_only", "relation_only"],
    )
    parser.add_argument(
        "--next-hop-grouping",
        default="relation_prefix",
        choices=["relation_prefix", "frontier"],
        help="Group next-hop candidate relations by relation prefix only, or by relation prefix plus the current frontier endpoint.",
    )

    parser.add_argument("--output-dir", default="")
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument("--openai-api-base", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:30000/v1"))
    parser.add_argument("--openai-api-key", default="")
    parser.add_argument("--openai-api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--model-name", default=os.environ.get("OPENAI_MODEL", "Qwen/Qwen3-8B"))
    parser.add_argument(
        "--llm-provider",
        default="auto",
        choices=["auto", "openai", "deepseek", "qwen_vllm", "qwen_dashscope"],
        help="Provider-specific request options. auto infers from base URL and model name.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--request-seed",
        type=int,
        default=-1,
        help="Base seed sent to OpenAI-compatible requests; negative disables explicit request seeding.",
    )
    parser.add_argument("--experiment-id", default="")
    parser.add_argument("--server-config-tag", default="")
    parser.add_argument("--terminal-knowledge-samples", type=int, default=3)
    parser.add_argument("--terminal-knowledge-temperature", type=float, default=0.3)
    parser.add_argument(
        "--icl-example-count",
        type=int,
        default=0,
        help="Number of ICL examples to include consistently in controller, final-answer, and terminal-knowledge prompts.",
    )
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument(
        "--response-format",
        default="auto",
        choices=["auto", "none", "json_object", "json_schema"],
        help="auto uses json_schema for OpenAI, json_object for DeepSeek/DashScope, and none for Qwen vLLM.",
    )
    parser.add_argument(
        "--llm-thinking-mode",
        default="default",
        choices=["default", "enabled", "disabled"],
    )
    parser.add_argument("--reasoning-effort", default="high")
    return parser.parse_args()


def output_paths(args: argparse.Namespace) -> dict[str, Path]:
    root = Path(args.output_dir) if args.output_dir else (
        simple_index_root(args.data_root, args.dataset_name, args.reranker_model)
        / "agent_prefix_reasoning_arrow_tree"
    )
    return {
        "root": root,
        "rows": root / f"{dataset_slug(args.dataset_name)}_{args.split}_agent_prefix_reasoning.jsonl",
        "predictions_full": root / "predictions_full.jsonl",
        "summary": root / "summary.json",
        "meta": root / "meta.json",
        "agent_source_snapshot": root / "agent_source_snapshot.py",
    }


def load_sample_id_filter(args: argparse.Namespace) -> set[str]:
    ids: list[str] = []
    if args.sample_ids:
        ids.extend(x.strip() for x in args.sample_ids.split(",") if x.strip())
    if args.sample_ids_file:
        text = Path(args.sample_ids_file).read_text(encoding="utf-8").strip()
        if text:
            if text.startswith("["):
                ids.extend(str(x).strip() for x in json.loads(text) if str(x).strip())
            else:
                ids.extend(x.strip() for x in text.splitlines() if x.strip())
    return set(ids)


def load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["id"]): row for row in iterate_jsonl(path)}


def load_completed_output_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    for row in iterate_jsonl(path):
        sample_id = str(row.get("id", ""))
        if sample_id:
            rows[sample_id] = row
    return rows


def load_resume_rows(rows_path: Path, predictions_path: Path) -> dict[str, dict[str, Any]]:
    prediction_rows = load_completed_output_rows(predictions_path)
    full_rows = load_completed_output_rows(rows_path)
    for sample_id in full_rows.keys() - prediction_rows.keys():
        append_jsonl(predictions_path, predictions_full_row(full_rows[sample_id]))
    return {**prediction_rows, **full_rows}


def prepare_source_snapshot(snapshot_path: Path, source_path: Path, force: bool) -> None:
    source_bytes = source_path.read_bytes()
    if snapshot_path.exists() and not force and snapshot_path.read_bytes() != source_bytes:
        raise SystemExit(
            f"Refusing to resume {snapshot_path.parent}: agent source differs from its immutable snapshot. "
            "Use a new output directory or --force."
        )
    snapshot_path.write_bytes(source_bytes)


def git_source_state(source_path: Path) -> dict[str, str]:
    repo = source_path.parent.parent
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--", str(source_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    return {
        "git_commit": head.stdout.strip() if head.returncode == 0 else "",
        "git_source_status": status.stdout.strip() if status.returncode == 0 else "",
    }


def accumulate_summary_row(
    row: dict[str, Any],
    llm_stage_totals: dict[str, dict[str, Any]],
    rerank_stage_totals: dict[str, dict[str, Any]],
    tree_render_stage_totals: dict[str, dict[str, Any]],
    final_vs_initial_counts: dict[str, int],
) -> dict[str, Any]:
    first_selection = row.get("first_hop_selection_stats") or {}
    second_selection = row.get("second_hop_selection_stats") or {}
    extension_selection = row.get("extension_selection_stats") or {}
    stats = {
        "initial_hit": as_float(row.get("initial_hit", 0.0)),
        "final_hit": as_float(row.get("final_hit", 0.0)),
        "fallback_count": int(bool(row.get("fallback_used"))),
        "recovery_count": int(bool(row.get("first_hop_recovery_used"))),
        "json_invalid_count": int(row.get("json_invalid_count") or 0),
        "json_max_fallback_count": int(row.get("json_max_fallback_count") or 0),
        "path_invalid_count": int(row.get("path_invalid_count") or 0),
        "path_parse_failed_count": int(row.get("path_parse_failed_count") or 0),
        "elapsed_seconds": as_float(row.get("elapsed_seconds", 0.0)),
        "llm_call_count": int(row.get("llm_call_count") or 0),
        "llm_elapsed_seconds": as_float(row.get("llm_elapsed_seconds", 0.0)),
        "llm_prompt_tokens": int(row.get("llm_prompt_tokens") or 0),
        "llm_completion_tokens": int(row.get("llm_completion_tokens") or 0),
        "llm_total_tokens": int(row.get("llm_total_tokens") or 0),
        "context_truncated_count": int(row.get("context_truncated_count") or 0),
        "tree_raw_chars": int(row.get("tree_raw_chars") or 0),
        "tree_rendered_chars": int(row.get("tree_rendered_chars") or 0),
        "rerank_total_call_count": int(row.get("rerank_total_call_count") or 0),
        "rerank_total_candidate_count": int(row.get("rerank_total_candidate_count") or 0),
        "rerank_total_elapsed_seconds": as_float(row.get("rerank_total_elapsed_seconds", 0.0)),
        "rerank_total_short_circuit_count": int(row.get("rerank_total_short_circuit_count") or 0),
        "embedding_relation_score_count": int(row.get("embedding_relation_score_count") or 0),
        "embedding_path_score_count": int(row.get("embedding_path_score_count") or 0),
        "runtime_relation_score_added_count": int(row.get("runtime_relation_score_added_count") or 0),
        "runtime_path_score_added_count": int(row.get("runtime_path_score_added_count") or 0),
        "first_hop_effective_top_k_mean": as_float(first_selection.get("effective_top_k_mean", 0.0)),
        "second_hop_effective_top_k_mean": as_float(second_selection.get("effective_top_k_mean", 0.0)),
        "extension_effective_top_k_mean": as_float(extension_selection.get("effective_top_k_mean", 0.0)),
        "adaptive_channel_changed_count": (
            int(first_selection.get("adaptive_channel_changed_count") or 0)
            + int(second_selection.get("adaptive_channel_changed_count") or 0)
            + int(extension_selection.get("adaptive_channel_changed_count") or 0)
        ),
        "adaptive_sample_count": int(str(row.get("top_k_policy", "fixed")) != "fixed"),
        "initial_hit_at_1": as_float(row.get("initial_hit_at_1", row.get("initial_hit", 0.0))),
        "final_hit_at_1": as_float(row.get("final_hit_at_1", row.get("final_hit", 0.0))),
        "initial_prediction_count": len(row.get("initial_prediction") or []),
        "final_prediction_before_reconciliation_count": len((
            row.get("final_prediction_before_reconciliation")
            if "final_prediction_before_reconciliation" in row
            else row.get("final_prediction")
        ) or []),
        "final_prediction_count": len(row.get("final_prediction") or []),
        "final_reconciliation_count": int(bool((row.get("final_reconciliation") or {}).get("applied"))),
        "final_reconciliation_added_answer_count": int((row.get("final_reconciliation") or {}).get("added_initial_answer_count") or 0),
        "final_specificity_reorder_count": int((row.get("final_reconciliation") or {}).get("specificity_reorder_count") or 0),
        "final_empty_guard_count": int(
            (row.get("final_reconciliation") or {}).get("mode")
            in {"initial_guard", "initial_evidence_guard", "kg_endpoint_guard"}
        ),
        "final_kg_endpoint_guard_count": int(
            (row.get("final_reconciliation") or {}).get("mode") == "kg_endpoint_guard"
        ),
        "controller_seed_retry_count": int(row.get("controller_seed_retry_count") or 0),
        "controller_stop_reason": str(row.get("controller_stop_reason", "")),
        "initial_source": str(row.get("initial_source", "")),
        "final_source": str(row.get("final_source", "")),
        "controller_status": str((row.get("controller_result") or {}).get("status", row.get("controller_status", ""))),
        "final_status": str((row.get("final_sr_result") or {}).get("status", row.get("final_status", ""))),
        "hop": str(row.get("hop", "")),
    }
    final_vs_initial_counts[str(row.get("final_vs_initial", "same"))] += 1
    for item in row.get("llm_calls", []) or []:
        stage = str(item.get("stage", ""))
        usage = item.get("usage") or {}
        acc = llm_stage_totals.setdefault(
            stage,
            {
                "call_count": 0,
                "elapsed_seconds": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
        )
        acc["call_count"] += 1
        acc["elapsed_seconds"] += as_float(item.get("elapsed_seconds", 0.0))
        prompt_tokens = int(usage.get("prompt_tokens") or item.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or item.get("completion_tokens") or 0)
        acc["prompt_tokens"] += prompt_tokens
        acc["completion_tokens"] += completion_tokens
        acc["total_tokens"] += int(usage.get("total_tokens") or item.get("total_tokens") or prompt_tokens + completion_tokens)
    for stage, stage_stats in (row.get("rerank_stage_stats") or {}).items():
        acc = rerank_stage_totals.setdefault(stage, rerank_stats_template())
        acc["rerank_call_count"] += int(stage_stats.get("rerank_call_count", 0))
        acc["rerank_candidate_count"] += int(stage_stats.get("rerank_candidate_count", 0))
        acc["rerank_elapsed_seconds"] += as_float(stage_stats.get("rerank_elapsed_seconds", 0.0))
        acc["rerank_short_circuit_count"] += int(stage_stats.get("rerank_short_circuit_count", 0))
    for stage, stage_stats in (row.get("tree_render_stage_stats") or {}).items():
        acc = tree_render_stage_totals.setdefault(stage, tree_render_stats_template())
        merge_tree_render_stats(acc, stage_stats)
    return stats


# -----------------------------
# Small utilities
# -----------------------------

def as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def rerank_stats_template() -> dict[str, Any]:
    return {
        "rerank_call_count": 0,
        "rerank_candidate_count": 0,
        "rerank_elapsed_seconds": 0.0,
        "rerank_short_circuit_count": 0,
    }


def tree_render_stats_template() -> dict[str, Any]:
    return {
        "raw_tree_chars": 0,
        "rendered_tree_chars": 0,
        "tree_render_count": 0,
        "tree_compression_ratio": 0.0,
    }


def tree_compression_ratio(raw_tree_chars: int, rendered_tree_chars: int) -> float:
    return float(rendered_tree_chars) / float(raw_tree_chars) if raw_tree_chars > 0 else 0.0


def add_tree_render_stats(stats: dict[str, Any], raw_tree_chars: int, rendered_tree_chars: int) -> None:
    stats["raw_tree_chars"] = int(stats.get("raw_tree_chars", 0)) + max(0, int(raw_tree_chars))
    stats["rendered_tree_chars"] = int(stats.get("rendered_tree_chars", 0)) + max(0, int(rendered_tree_chars))
    stats["tree_render_count"] = int(stats.get("tree_render_count", 0)) + 1
    stats["tree_compression_ratio"] = tree_compression_ratio(
        int(stats.get("raw_tree_chars", 0)),
        int(stats.get("rendered_tree_chars", 0)),
    )


def merge_tree_render_stats(dst: dict[str, Any], src: dict[str, Any]) -> None:
    dst["raw_tree_chars"] = int(dst.get("raw_tree_chars", 0)) + int(src.get("raw_tree_chars", 0) or 0)
    dst["rendered_tree_chars"] = int(dst.get("rendered_tree_chars", 0)) + int(src.get("rendered_tree_chars", 0) or 0)
    dst["tree_render_count"] = int(dst.get("tree_render_count", 0)) + int(src.get("tree_render_count", 0) or 0)
    dst["tree_compression_ratio"] = tree_compression_ratio(
        int(dst.get("raw_tree_chars", 0)),
        int(dst.get("rendered_tree_chars", 0)),
    )


def tree_render_totals(stage_stats: dict[str, dict[str, Any]]) -> dict[str, Any]:
    totals = tree_render_stats_template()
    for stats in stage_stats.values():
        merge_tree_render_stats(totals, stats)
    return totals


def add_rerank_call(stats: dict[str, Any], candidate_count: int, elapsed_seconds: float) -> None:
    stats["rerank_call_count"] = int(stats.get("rerank_call_count", 0)) + 1
    stats["rerank_candidate_count"] = int(stats.get("rerank_candidate_count", 0)) + int(candidate_count)
    stats["rerank_elapsed_seconds"] = as_float(stats.get("rerank_elapsed_seconds", 0.0)) + float(elapsed_seconds)


def add_rerank_short_circuit(stats: dict[str, Any]) -> None:
    stats["rerank_short_circuit_count"] = int(stats.get("rerank_short_circuit_count", 0)) + 1


def unique_in_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = str(item)
        if s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def normalize_for_match(text: Any) -> str:
    s = str(text).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def is_hidden_endpoint(value: Any) -> bool:
    return "[HIDDEN]" in str(value)


def contains_hidden_endpoint(value: Any) -> bool:
    return is_hidden_endpoint(value)


def relation_score_map(items: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items or []:
        if isinstance(item, Sequence) and not isinstance(item, str) and len(item) >= 3:
            out[str(item[0])] = as_float(item[2])
    return out


def triple_score_map(items: Any) -> dict[tuple[str, str, str], float]:
    out: dict[tuple[str, str, str], float] = {}
    for item in items or []:
        if isinstance(item, Sequence) and not isinstance(item, str) and len(item) >= 5:
            out[(str(item[0]), str(item[1]), str(item[2]))] = as_float(item[4])
    return out


def triple_score_items(items: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in items or []:
        if isinstance(item, Sequence) and not isinstance(item, str) and len(item) >= 5:
            rows.append({"head": str(item[0]), "relation": str(item[1]), "tail": str(item[2]), "score": as_float(item[4])})
    return rows


def score_row_payload(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "relation_scores": relation_score_map(row.get("relation_scores", [])),
        "triple_scores": triple_score_map(row.get("triple_scores", [])),
        "triple_score_items": triple_score_items(row.get("triple_scores", [])),
    }


def embedding_score_row_payload(score_row: dict[str, Any], embedding_row: dict[str, Any] | None) -> dict[str, Any]:
    if not embedding_row:
        payload = score_row_payload(score_row)
        payload["score_source"] = "rerank_scores"
        return payload
    relation_items = list(score_row.get("relation_scores") or [])
    triple_items_raw = list(score_row.get("triple_scores") or [])
    relation_scores: dict[str, float] = {}
    triple_scores: dict[tuple[str, str, str], float] = {}

    for item in embedding_row.get("relation_scores", []) or []:
        if not (isinstance(item, Sequence) and not isinstance(item, str) and len(item) >= 2):
            continue
        index = int(item[0])
        if index < 0 or index >= len(relation_items):
            continue
        relation_item = relation_items[index]
        if isinstance(relation_item, Sequence) and not isinstance(relation_item, str) and relation_item:
            relation_scores[str(relation_item[0])] = as_float(item[1])

    for item in embedding_row.get("path_scores", []) or []:
        if not (isinstance(item, Sequence) and not isinstance(item, str) and len(item) >= 2):
            continue
        index = int(item[0])
        if index < 0 or index >= len(triple_items_raw):
            continue
        triple_item = triple_items_raw[index]
        if isinstance(triple_item, Sequence) and not isinstance(triple_item, str) and len(triple_item) >= 3:
            triple_scores[(str(triple_item[0]), str(triple_item[1]), str(triple_item[2]))] = as_float(item[1])

    triple_items = [
        {"head": head, "relation": rel, "tail": tail, "score": score}
        for (head, rel, tail), score in triple_scores.items()
    ]
    return {
        "relation_scores": relation_scores,
        "triple_scores": triple_scores,
        "triple_score_items": triple_items,
        "score_source": "embedding_scores",
        "embedding_relation_score_count": len(relation_scores),
        "embedding_path_score_count": len(triple_scores),
    }


def one_hop_question_triples(
    q_entities: Iterable[str],
    forward_adj: dict[str, list[tuple[str, str]]],
    backward_adj: dict[str, list[tuple[str, str]]],
) -> list[tuple[str, str, str]]:
    triples: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for q in q_entities:
        q_text = str(q)
        for rel, tail in forward_adj.get(q_text, []):
            triple = (q_text, str(rel), str(tail))
            if triple not in seen:
                seen.add(triple)
                triples.append(triple)
        for rel, head in backward_adj.get(q_text, []):
            triple = (str(head), str(rel), q_text)
            if triple not in seen:
                seen.add(triple)
                triples.append(triple)
    return triples


def sample_stats_from_simple_row(simple_row: dict[str, Any]) -> dict[str, Any]:
    ground = simple_row.get("ground", []) or []
    return {
        "ground_all": len(ground),
        "max_hop": max((int(row.get("hop", 0) or 0) for row in ground), default=0),
    }


# -----------------------------
# Path construction and scoring
# -----------------------------

def graph_adjacency(sample: dict[str, Any]) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[tuple[str, str]]]]:
    forward: dict[str, list[tuple[str, str]]] = defaultdict(list)
    backward: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for head, relation, tail in graph_triplets(sample["graph"]):
        h, r, t = str(head), str(relation), str(tail)
        forward[h].append((r, t))
        backward[t].append((r, h))
    return forward, backward


class RuntimeScoreModel:
    def __init__(
        self,
        model: RerankerModel | EmbeddingModel,
        model_type: str,
        batch_size: int,
    ) -> None:
        self.model = model
        self.model_type = model_type
        self.batch_size = int(batch_size)

    def score(self, query: str, documents: list[str], rerank_prompt_name: str, embedding_prompt_name: str) -> list[float]:
        if not documents:
            return []
        if self.model_type == "embedding":
            embedder = self.model
            query_embeddings = embedder.encode([query], batch_size=1, prompt_name=embedding_prompt_name, batch_profile="query")
            document_embeddings = embedder.encode(documents, batch_size=self.batch_size, batch_profile="doc")
            scores = embedder.similarity(query_embeddings, document_embeddings)
            return [as_float(x) for x in scores.reshape(-1).tolist()]
        reranker = self.model
        return [as_float(x) for x in reranker.score(query, documents, rerank_prompt_name, self.batch_size)]


def infer_runtime_score_model_type(model_name: str, requested: str) -> str:
    if requested != "auto":
        return requested
    text = str(model_name).lower()
    if "embedding" in text or "embed" in text:
        return "embedding"
    return "reranker"


def build_runtime_score_model(args: argparse.Namespace, reranker: RerankerModel | None = None) -> RuntimeScoreModel | None:
    if not args.runtime_score_model:
        return None
    model_name = args.runtime_score_model
    model_type = infer_runtime_score_model_type(model_name, args.runtime_score_model_type)
    batch_size = int(args.reranker_batch_size)
    if model_type == "reranker" and reranker is not None and model_name == args.reranker_model:
        return RuntimeScoreModel(reranker, model_type, batch_size)
    device = args.runtime_score_device or args.reranker_device or args.device
    if model_type == "embedding":
        return RuntimeScoreModel(EmbeddingModel(model_name, device=device, batch_size=batch_size), model_type, batch_size)
    return RuntimeScoreModel(RerankerModel(model_name, device=device, batch_size=batch_size), model_type, batch_size)


def complete_runtime_scores(
    question: str,
    q_entities: list[str],
    forward_adj: dict[str, list[tuple[str, str]]],
    backward_adj: dict[str, list[tuple[str, str]]],
    score_row: dict[str, Any],
    scorer: RuntimeScoreModel,
    relation_text_strategy: str,
    relation_map: dict[str, str],
) -> dict[str, Any]:
    relation_scores = dict(score_row.get("relation_scores") or {})
    triple_scores = dict(score_row.get("triple_scores") or {})
    triple_items = list(score_row.get("triple_score_items") or [])

    relations = sorted({rel for edges in forward_adj.values() for rel, _node in edges})
    missing_relations = [rel for rel in relations if rel not in relation_scores]
    if missing_relations:
        docs = [
            relation_document_text(rel, strategy=relation_text_strategy, relation_map=relation_map)
            for rel in missing_relations
        ]
        scores = scorer.score(question, docs, RELATION_RERANK_PROMPT_NAME, RELATION_RETRIEVAL_QUERY_PROMPT_NAME)
        relation_scores.update({rel: as_float(score) for rel, score in zip(missing_relations, scores, strict=True)})

    one_hop_triples = one_hop_question_triples(q_entities, forward_adj, backward_adj)
    missing_triples = [triple for triple in one_hop_triples if triple not in triple_scores]
    if missing_triples:
        grouped: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for head, rel, tail in missing_triples:
            doc = canonical_path_rerank_text([head, tail], [rel], relation_text_strategy, relation_map)
            grouped[doc].append((head, rel, tail))
        docs = list(grouped)
        scores = scorer.score(question, docs, PATH_RERANK_PROMPT_NAME, PATH_RETRIEVAL_QUERY_PROMPT_NAME)
        for doc, score in zip(docs, scores, strict=True):
            for triple in grouped[doc]:
                triple_scores[triple] = as_float(score)

    item_keys = {(str(item.get("head", "")), str(item.get("relation", "")), str(item.get("tail", ""))) for item in triple_items}
    for head, rel, tail in one_hop_triples:
        key = (head, rel, tail)
        if key in item_keys or key not in triple_scores:
            continue
        triple_items.append({"head": head, "relation": rel, "tail": tail, "score": as_float(triple_scores[key])})

    return {
        **score_row,
        "relation_scores": relation_scores,
        "triple_scores": triple_scores,
        "triple_score_items": triple_items,
    }


def path_key(row: dict[str, Any]) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    return (
        str(row.get("direction", "")),
        tuple(str(x) for x in row.get("nodes", [])),
        tuple(str(x) for x in row.get("relations", [])),
    )


def dedupe_paths(paths: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()
    out: list[dict[str, Any]] = []
    for row in paths:
        key = path_key(row)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def agent_relations(record: dict[str, Any]) -> list[str]:
    rels = [str(x) for x in record.get("relations", [])]
    return list(reversed(rels)) if str(record.get("direction")) == "backward" else rels


def compact_nodes(record: dict[str, Any]) -> list[str]:
    nodes = [str(x) for x in record.get("nodes", [])]
    return list(reversed(nodes)) if str(record.get("direction")) == "backward" else nodes


def q_side_entity(record: dict[str, Any]) -> str:
    return compact_nodes(record)[0]


def seed_endpoint(record: dict[str, Any]) -> str:
    return compact_nodes(record)[-1]


def compact_reasoning_path_text(row: dict[str, Any]) -> str:
    arrow = "->" if str(row.get("direction")) == "forward" else "<-"
    nodes = compact_nodes(row)
    rels = agent_relations(row)
    if not nodes:
        return ""
    text = nodes[0]
    for rel, node in zip(rels, nodes[1:], strict=True):
        text += f"{arrow}{rel}{arrow}{node}"
    return text


def path_extends(seed: dict[str, Any], row: dict[str, Any]) -> bool:
    if str(seed.get("direction")) != str(row.get("direction")):
        return False
    seed_nodes = [str(x) for x in seed.get("nodes", [])]
    row_nodes = [str(x) for x in row.get("nodes", [])]
    seed_rels = [str(x) for x in seed.get("relations", [])]
    row_rels = [str(x) for x in row.get("relations", [])]
    if len(row_rels) <= len(seed_rels):
        return False
    if str(seed.get("direction")) == "forward":
        return row_nodes[: len(seed_nodes)] == seed_nodes and row_rels[: len(seed_rels)] == seed_rels
    return row_nodes[-len(seed_nodes) :] == seed_nodes and row_rels[-len(seed_rels) :] == seed_rels


def canonical_path_rerank_text(
    nodes: list[str],
    relations: list[str],
    relation_text_strategy: str,
    relation_map: dict[str, str],
) -> str:
    node_path = [str(x) for x in nodes]
    rels = [str(x) for x in relations]
    if not node_path:
        return ""
    if len(node_path) != len(rels) + 1:
        return path_document_text(node_path, rels, relation_strategy=relation_text_strategy, path_strategy="interleaved_arrow", relation_map=relation_map)

    pieces = [semantic_node_text(node_path[0])]
    pending_relations: list[str] = []
    for idx, rel in enumerate(rels):
        pending_relations.append(relation_verbalized_text(rel, strategy=relation_text_strategy, relation_map=relation_map))
        next_node = node_path[idx + 1]
        is_internal = 0 < idx + 1 < len(node_path) - 1
        if is_internal and is_mid_or_cvt_node(next_node):
            continue
        pieces.append(" then ".join(pending_relations))
        pieces.append(semantic_node_text(next_node))
        pending_relations = []
    return "->".join(pieces)


def score_path_records(
    question: str,
    records: list[dict[str, Any]],
    scorer: RerankerModel | RuntimeScoreModel,
    relation_text_strategy: str,
    relation_map: dict[str, str],
    batch_size: int,
    stage_stats: dict[str, Any] | None = None,
) -> None:
    if not records:
        return
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        doc = canonical_path_rerank_text(
            [str(x) for x in row["nodes"]],
            [str(x) for x in row["relations"]],
            relation_text_strategy,
            relation_map,
        )
        grouped[doc].append(row)

    cache = getattr(scorer, "_path_score_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        try:
            setattr(scorer, "_path_score_cache", cache)
        except AttributeError:
            pass
    docs = [doc for doc in grouped if doc not in cache]
    started = time.perf_counter()
    if isinstance(scorer, RuntimeScoreModel):
        scores = scorer.score(question, docs, PATH_RERANK_PROMPT_NAME, PATH_RETRIEVAL_QUERY_PROMPT_NAME) if docs else []
    else:
        scores = scorer.score(question, docs, PATH_RERANK_PROMPT_NAME, batch_size=batch_size) if docs else []
    elapsed = time.perf_counter() - started
    if stage_stats is not None and docs:
        add_rerank_call(stage_stats, len(docs), elapsed)
    for doc, score in zip(docs, scores, strict=True):
        cache[doc] = as_float(score)
    for doc, rows in grouped.items():
        score = as_float(cache.get(doc, UNSCORED_PATH_RERANK_SCORE))
        for row in rows:
            row["path_text"] = doc
            row["path_score_key"] = doc
            row["rerank_score"] = score
            row["path_rerank_pending"] = False


def ensure_path_scores(
    question: str,
    records: list[dict[str, Any]],
    reranker: RerankerModel | RuntimeScoreModel,
    relation_text_strategy: str,
    relation_map: dict[str, str],
    batch_size: int,
    stage_stats: dict[str, Any] | None = None,
) -> None:
    pending = [
        row
        for row in records
        if row.get("path_rerank_pending") or as_float(row.get("rerank_score"), UNSCORED_PATH_RERANK_SCORE) == UNSCORED_PATH_RERANK_SCORE
    ]
    if pending:
        score_path_records(question, pending, reranker, relation_text_strategy, relation_map, batch_size, stage_stats)


def combine_ranked_relations(
    path_top: list[Any],
    relation_top: list[Any],
    selection_mode: str,
    empty_intersection_fallback: str,
    top_k: int | None,
) -> tuple[list[Any], str]:
    def cap(items: list[Any]) -> list[Any]:
        return items if top_k is None else items[:max(int(top_k), 0)]

    def ranked_union() -> list[Any]:
        if top_k is not None and top_k <= 0:
            return []
        out: list[Any] = []
        seen: set[Any] = set()
        for i in range(max(len(path_top), len(relation_top))):
            for ranked in (path_top, relation_top):
                if i >= len(ranked) or ranked[i] in seen:
                    continue
                seen.add(ranked[i])
                out.append(ranked[i])
                if top_k is not None and len(out) >= top_k:
                    return out
        return out

    if selection_mode == "path_only":
        return cap(path_top), "path_only"
    if selection_mode == "relation_only":
        return cap(relation_top), "relation_only"
    if selection_mode == "union":
        return ranked_union(), "union"
    rel_set = set(relation_top)
    selected = cap([r for r in path_top if r in rel_set])
    if selected or empty_intersection_fallback == "none":
        return selected, "intersection"
    if empty_intersection_fallback == "union":
        return ranked_union(), "intersection_empty_union_fallback"
    return cap(path_top), "intersection_empty_path_top_fallback"


def adaptive_k_bounds(target_k: int, min_k: int = 0, max_k: int = 0) -> tuple[int, int]:
    target = max(1, int(target_k))
    lower = max(target, int(min_k)) if int(min_k) > 0 else target
    upper = max(1, int(max_k)) if int(max_k) > 0 else max(target, math.ceil(1.5 * target))
    return min(lower, upper), max(lower, upper)


def effective_top_k_policies(
    configured_policy: str,
    first_hop_top_k: int,
    disable_at_first_hop_k: int = 15,
    high_budget_mode: str = "fixed_all",
) -> tuple[str, str, str]:
    policy = str(configured_policy or "fixed")
    cutoff = max(0, int(disable_at_first_hop_k))
    if policy != "fixed" and cutoff > 0 and int(first_hop_top_k) >= cutoff:
        later_policy = policy if str(high_budget_mode) == "fixed_first" else "fixed"
        return "fixed", later_policy, "high_first_hop_budget"
    return policy, policy, ""


def top_k_policies_for_args(args: argparse.Namespace) -> tuple[str, str, str]:
    return effective_top_k_policies(
        str(getattr(args, "top_k_policy", "fixed")),
        int(getattr(args, "first_hop_top_k", 0) or 0),
        int(getattr(args, "adaptive_disable_at_first_hop_k", 15) or 0),
        str(getattr(args, "adaptive_high_budget_mode", "fixed_all") or "fixed_all"),
    )


def top_k_policy_for_args(args: argparse.Namespace) -> tuple[str, str]:
    first_policy, _later_policy, reason = top_k_policies_for_args(args)
    return first_policy, reason


def score_gap_ratios_for_args(args: argparse.Namespace) -> tuple[float, float]:
    shared = as_float(getattr(args, "adaptive_score_gap_ratio", 0.15), 0.15)
    first = as_float(getattr(args, "first_hop_score_gap_ratio", -1.0), -1.0)
    later = as_float(getattr(args, "second_hop_score_gap_ratio", -1.0), -1.0)
    return (shared if first < 0.0 else first, shared if later < 0.0 else later)


def effective_rank_limit(
    ranked_scores: Sequence[float],
    target_k: int,
    policy: str = "fixed",
    min_k: int = 0,
    max_k: int = 0,
    score_gap_ratio: float = 0.15,
) -> tuple[int, dict[str, Any]]:
    scores = [as_float(score) for score in ranked_scores]
    candidate_count = len(scores)
    target = max(0, int(target_k))
    if candidate_count == 0 or target <= 0:
        return 0, {
            "top_k_policy": str(policy),
            "candidate_count": candidate_count,
            "target_k": target,
            "effective_k": 0,
            "min_k": 0,
            "max_k": 0,
            "score_range": 0.0,
            "cut_gap": 0.0,
            "normalized_cut_gap": 0.0,
            "adaptive_changed": False,
        }

    if policy == "fixed" or candidate_count <= target:
        limit = min(candidate_count, target)
        score_range = max(scores) - min(scores) if scores else 0.0
        return limit, {
            "top_k_policy": str(policy),
            "candidate_count": candidate_count,
            "target_k": target,
            "effective_k": limit,
            "min_k": min(candidate_count, target),
            "max_k": min(candidate_count, target),
            "score_range": score_range,
            "cut_gap": 0.0,
            "normalized_cut_gap": 0.0,
            "adaptive_changed": False,
        }

    lower, upper = adaptive_k_bounds(target, min_k, max_k)
    lower = min(candidate_count, lower)
    upper = min(candidate_count, max(target, upper))
    score_range = max(scores[:upper]) - min(scores[:upper]) if upper > 1 else 0.0
    gaps = [(scores[index - 1] - scores[index], index) for index in range(lower, upper)]
    positive_gaps = [gap for gap, _index in gaps if gap > 0.0]
    median_gap = statistics.median(positive_gaps) if positive_gaps else 0.0
    best_gap, best_cut = max(
        gaps,
        key=lambda item: (
            item[0] / max(score_range, 1e-12),
            item[0] / max(median_gap, 1e-12) if median_gap > 0.0 else 0.0,
            item[1],
        ),
        default=(0.0, target),
    )
    normalized_gap = best_gap / max(score_range, 1e-12) if score_range > 0.0 else 0.0
    limit = best_cut if normalized_gap >= max(0.0, as_float(score_gap_ratio)) else min(candidate_count, target)
    limit = max(lower, min(upper, int(limit)))
    return limit, {
        "top_k_policy": str(policy),
        "candidate_count": candidate_count,
        "target_k": target,
        "effective_k": limit,
        "min_k": lower,
        "max_k": upper,
        "score_range": score_range,
        "cut_gap": best_gap,
        "normalized_cut_gap": normalized_gap,
        "median_positive_gap": median_gap,
        "adaptive_changed": limit != min(candidate_count, target),
    }


def top_relation_entries_for_q_entity(
    q_entity: str,
    forward_adj: dict[str, list[tuple[str, str]]],
    backward_adj: dict[str, list[tuple[str, str]]],
    triple_scores: dict[tuple[str, str, str], float],
    relation_scores: dict[str, float],
    top_k: int,
    selection_mode: str,
    empty_intersection_fallback: str,
    exclude_relations: Iterable[Any] | None = None,
    top_k_policy: str = "fixed",
    min_k: int = 0,
    max_k: int = 0,
    score_gap_ratio: float = 0.15,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    excluded_relations: set[str] = set()
    excluded_keys: set[tuple[str, str, str]] = set()
    for item in exclude_relations or []:
        if isinstance(item, (tuple, list)) and len(item) == 3:
            excluded_keys.add((str(item[0]), str(item[1]), str(item[2])))
        else:
            excluded_relations.add(str(item))
    triples: list[tuple[str, str, str, float]] = []
    for rel, tail in forward_adj.get(str(q_entity), []):
        if rel not in excluded_relations and (str(q_entity), "forward", str(rel)) not in excluded_keys:
            triples.append(("forward", rel, tail, as_float(triple_scores.get((str(q_entity), rel, tail), 0.0))))
    for rel, head in backward_adj.get(str(q_entity), []):
        if rel not in excluded_relations and (str(q_entity), "backward", str(rel)) not in excluded_keys:
            triples.append(("backward", rel, head, as_float(triple_scores.get((head, rel, str(q_entity)), 0.0))))

    path_best: dict[tuple[str, str], float] = {}
    for direction, rel, _node, score in triples:
        key = (direction, rel)
        path_best[key] = max(path_best.get(key, float("-inf")), score)

    relation_ranked = [
        key
        for key, _score in sorted(
            ((key, relation_scores.get(key[1], 0.0)) for key in path_best),
            key=lambda x: (-as_float(x[1]), -as_float(path_best.get(x[0], 0.0)), x[0][0], x[0][1]),
        )
    ]
    path_ranked = [key for key, _score in sorted(path_best.items(), key=lambda x: (-as_float(x[1]), x[0][0], x[0][1]))]
    relation_limit, relation_policy_stats = effective_rank_limit(
        [relation_scores.get(key[1], 0.0) for key in relation_ranked],
        top_k,
        top_k_policy,
        min_k,
        max_k,
        score_gap_ratio,
    )
    path_limit, path_policy_stats = effective_rank_limit(
        [path_best[key] for key in path_ranked],
        top_k,
        top_k_policy,
        min_k,
        max_k,
        score_gap_ratio,
    )
    relation_top = relation_ranked[:relation_limit]
    path_top = path_ranked[:path_limit]
    small_group = len(path_best) <= top_k
    if small_group:
        selected, source = relation_ranked, f"{selection_mode}_small_group_skip"
        path_top = path_ranked
        relation_top = relation_ranked
    else:
        selected, source = combine_ranked_relations(
            path_top,
            relation_top,
            selection_mode,
            empty_intersection_fallback,
            max(path_limit, relation_limit),
        )
        if top_k_policy != "fixed":
            source = f"{source}_{top_k_policy}"

    entries: list[dict[str, Any]] = []
    for direction, rel in selected:
        score = path_best[(direction, rel)]
        entries.append({
            "q_entity": str(q_entity),
            "direction": direction,
            "relation": rel,
            "path_score": as_float(score),
            "direction_path_score": as_float(score),
            "relation_score": as_float(relation_scores.get(rel, 0.0)),
            "score": max(as_float(score), as_float(relation_scores.get(rel, 0.0))),
            "selection_source": source,
        })

    return entries, {
        "q_entity": str(q_entity),
        "first_hop_path_count": len(triples),
        "path_relation_topk": [f"{direction}:{rel}" for direction, rel in path_top],
        "relation_topk": [f"{direction}:{rel}" for direction, rel in relation_top],
        "selected_relations": [f"{direction}:{rel}" for direction, rel in selected],
        "selected_direction_relations": [{"direction": direction, "relation": rel} for direction, rel in selected],
        "selected_first_hop_entry_count": len(entries),
        "selection_source": source,
        "rerank_skipped": small_group,
        "rerank_skip_reason": "candidate_relation_count_le_topk" if small_group else "",
        "path_top_k_policy": path_policy_stats,
        "relation_top_k_policy": relation_policy_stats,
        "effective_top_k": len(selected),
    }


def select_first_hop_entries(
    q_entities: list[str],
    forward_adj: dict[str, list[tuple[str, str]]],
    backward_adj: dict[str, list[tuple[str, str]]],
    triple_scores: dict[tuple[str, str, str], float],
    relation_scores: dict[str, float],
    top_k: int,
    selection_mode: str,
    empty_intersection_fallback: str,
    exclude_relations: Iterable[Any] | None = None,
    top_k_policy: str = "fixed",
    min_k: int = 0,
    max_k: int = 0,
    score_gap_ratio: float = 0.15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entries: list[dict[str, Any]] = []
    stats: list[dict[str, Any]] = []
    for q in q_entities:
        e, s = top_relation_entries_for_q_entity(
            q,
            forward_adj,
            backward_adj,
            triple_scores,
            relation_scores,
            top_k,
            selection_mode,
            empty_intersection_fallback,
            exclude_relations,
            top_k_policy,
            min_k,
            max_k,
            score_gap_ratio,
        )
        entries.extend(e)
        stats.append(s)
    return entries, stats


def one_hop_records(
    q_entity: str,
    direction: str,
    selected_relations: set[str],
    forward_adj: dict[str, list[tuple[str, str]]],
    backward_adj: dict[str, list[tuple[str, str]]],
    triple_scores: dict[tuple[str, str, str], float],
    relation_scores: dict[str, float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if direction == "forward":
        for rel, tail in forward_adj.get(str(q_entity), []):
            if rel not in selected_relations:
                continue
            score = as_float(triple_scores.get((str(q_entity), rel, tail), 0.0))
            rows.append({
                "q_entity": str(q_entity),
                "direction": "forward",
                "hop": 1,
                "nodes": [str(q_entity), str(tail)],
                "relations": [str(rel)],
                "rerank_score": score,
                "relation_score": as_float(relation_scores.get(rel, 0.0)),
            })
    else:
        for rel, head in backward_adj.get(str(q_entity), []):
            if rel not in selected_relations:
                continue
            score = as_float(triple_scores.get((head, rel, str(q_entity)), 0.0))
            rows.append({
                "q_entity": str(q_entity),
                "direction": "backward",
                "hop": 1,
                "nodes": [str(head), str(q_entity)],
                "relations": [str(rel)],
                "rerank_score": score,
                "relation_score": as_float(relation_scores.get(rel, 0.0)),
            })
    return rows


def expand_one(record: dict[str, Any], forward_adj: dict[str, list[tuple[str, str]]], backward_adj: dict[str, list[tuple[str, str]]]) -> list[dict[str, Any]]:
    direction = str(record["direction"])
    nodes = [str(x) for x in record["nodes"]]
    rels = [str(x) for x in record["relations"]]
    visited = set(nodes)
    rows: list[dict[str, Any]] = []

    def child_row(child_nodes: list[str], child_relations: list[str]) -> dict[str, Any]:
        row = {
            key: value
            for key, value in record.items()
            if key not in {"nodes", "relations", "hop", "path_text", "rerank_score", "path_rerank_pending"}
        }
        row.update({
            "hop": len(child_relations),
            "nodes": child_nodes,
            "relations": child_relations,
            "rerank_score": UNSCORED_PATH_RERANK_SCORE,
            "path_rerank_pending": True,
        })
        return row

    if direction == "forward":
        for rel, tail in forward_adj.get(nodes[-1], []):
            if tail in visited:
                continue
            rows.append(child_row([*nodes, str(tail)], [*rels, str(rel)]))
    else:
        for rel, head in backward_adj.get(nodes[0], []):
            if head in visited:
                continue
            rows.append(child_row([str(head), *nodes], [str(rel), *rels]))
    return rows


def select_context_paths(paths: list[dict[str, Any]], limit: int = 0) -> list[dict[str, Any]]:
    rows = sorted(
        dedupe_paths(paths),
        key=lambda r: (-as_float(r.get("rerank_score", 0.0)), int(r.get("hop", len(agent_relations(r))) or 0), compact_reasoning_path_text(r)),
    )
    return rows[:limit] if limit > 0 else rows


def relation_average_score(row: dict[str, Any], relation_scores: dict[str, float] | None) -> float:
    rels = agent_relations(row)
    if not rels:
        return 0.0
    scores = relation_scores or {}
    return sum(as_float(scores.get(rel, 0.0)) for rel in rels) / len(rels)


def select_relation_scored_context_paths(
    paths: list[dict[str, Any]],
    relation_scores: dict[str, float] | None,
    limit: int = 0,
) -> list[dict[str, Any]]:
    rows = sorted(
        dedupe_paths(paths),
        key=lambda r: (-relation_average_score(r, relation_scores), int(r.get("hop", len(agent_relations(r))) or 0), compact_reasoning_path_text(r)),
    )
    return rows[:limit] if limit > 0 else rows


def select_scored_context_paths(
    question: str,
    paths: list[dict[str, Any]],
    limit: int,
    reranker: RerankerModel | RuntimeScoreModel | None,
    relation_text_strategy: str,
    relation_map: dict[str, str],
    batch_size: int,
    stage_stats: dict[str, Any] | None = None,
    rerank_candidate_limit: int = 0,
    selection_mode: str = "path_only",
    relation_scores: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    rows = dedupe_paths(paths)
    if selection_mode == "relation_only":
        if rerank_candidate_limit > 0 and len(rows) > rerank_candidate_limit:
            rows = select_relation_scored_context_paths(rows, relation_scores, rerank_candidate_limit)
        return select_relation_scored_context_paths(rows, relation_scores, limit)
    if reranker is not None and rerank_candidate_limit > 0 and len(rows) > rerank_candidate_limit:
        rows = select_context_paths(rows, rerank_candidate_limit)
    if reranker is not None:
        ensure_path_scores(question, rows, reranker, relation_text_strategy, relation_map, batch_size, stage_stats)
    return select_context_paths(rows, limit)


def max_record_hop(paths: Iterable[dict[str, Any]]) -> int:
    return max((len(agent_relations(row)) for row in paths), default=0)


def expansion_seed_key(row: dict[str, Any]) -> tuple[str, str, str, tuple[str, ...]]:
    return (
        str(row.get("direction", "")),
        q_side_entity(row),
        seed_endpoint(row),
        tuple(agent_relations(row)),
    )


def representative_expansion_seeds(paths: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[tuple[str, str, str, tuple[str, ...]], dict[str, Any]] = {}
    for row in dedupe_paths(paths):
        key = expansion_seed_key(row)
        current = best.get(key)
        if current is None or (
            as_float(row.get("rerank_score", row.get("score", 0.0))) > as_float(current.get("rerank_score", current.get("score", 0.0)))
        ):
            best[key] = row
    return sorted(best.values(), key=lambda r: (-as_float(r.get("rerank_score", r.get("score", 0.0))), compact_reasoning_path_text(r)))


def expand_and_select_hop(
    question: str,
    base_paths: list[dict[str, Any]],
    forward_adj: dict[str, list[tuple[str, str]]],
    backward_adj: dict[str, list[tuple[str, str]]],
    reranker: RerankerModel | RuntimeScoreModel | None,
    relation_text_strategy: str,
    relation_map: dict[str, str],
    relation_scores: dict[str, float],
    batch_size: int,
    top_k: int,
    selection_mode: str,
    empty_intersection_fallback: str,
    stage_stats: dict[str, Any] | None = None,
    grouping: str = "relation_prefix",
    top_k_policy: str = "fixed",
    min_k: int = 0,
    max_k: int = 0,
    score_gap_ratio: float = 0.15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    for path in representative_expansion_seeds(base_paths):
        candidates.extend(expand_one(path, forward_adj, backward_adj))
    candidates = dedupe_paths(candidates)
    if not candidates:
        return [], []

    groups: dict[tuple[str, str, tuple[str, ...], str], list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        rels = tuple(agent_relations(row))
        nodes = compact_nodes(row)
        frontier = nodes[-2] if grouping == "frontier" and len(nodes) >= 2 else ""
        groups[(q_side_entity(row), str(row["direction"]), rels[:-1], frontier)].append(row)

    if selection_mode != "relation_only" and reranker is not None:
        rows_to_score: list[dict[str, Any]] = []
        for rows in groups.values():
            adjacent = {agent_relations(r)[-1] for r in rows}
            if len(adjacent) > top_k:
                rows_to_score.extend(rows)
        ensure_path_scores(question, dedupe_paths(rows_to_score), reranker, relation_text_strategy, relation_map, batch_size, stage_stats)

    selected: list[dict[str, Any]] = []
    stats: list[dict[str, Any]] = []
    for (q, direction, prefix, frontier), rows in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2], x[0][3])):
        adjacent = set(agent_relations(r)[-1] for r in rows)
        relation_ranked = [r for r, _ in sorted(((r, relation_scores.get(r, 0.0)) for r in adjacent), key=lambda x: (-as_float(x[1]), str(x[0])))]
        relation_limit, relation_policy_stats = effective_rank_limit(
            [relation_scores.get(rel, 0.0) for rel in relation_ranked],
            top_k,
            top_k_policy,
            min_k,
            max_k,
            score_gap_ratio,
        )
        relation_top = relation_ranked[:relation_limit]
        rerank_skip_reason = ""
        if len(adjacent) <= top_k:
            if stage_stats is not None:
                add_rerank_short_circuit(stage_stats)
            ordered = sorted(rows, key=lambda r: compact_reasoning_path_text(r))
            path_top = unique_in_order(agent_relations(r)[-1] for r in ordered)
            relation_top = relation_ranked
            selected_rels, source = relation_ranked, f"{selection_mode}_small_group_skip"
            rerank_skip_reason = "candidate_relation_count_le_topk"
            path_policy_stats = {
                **relation_policy_stats,
                "effective_k": len(path_top),
                "adaptive_changed": False,
            }
        elif selection_mode == "relation_only":
            if stage_stats is not None:
                add_rerank_short_circuit(stage_stats)
            ordered = sorted(rows, key=lambda r: compact_reasoning_path_text(r))
            path_top = []
            path_policy_stats = {
                "top_k_policy": top_k_policy,
                "candidate_count": len(adjacent),
                "target_k": top_k,
                "effective_k": 0,
                "min_k": 0,
                "max_k": 0,
                "score_range": 0.0,
                "cut_gap": 0.0,
                "normalized_cut_gap": 0.0,
                "adaptive_changed": False,
            }
            selected_rels, source = combine_ranked_relations(path_top, relation_top, selection_mode, empty_intersection_fallback, relation_limit)
            rerank_skip_reason = "relation_only"
        else:
            ordered = sorted(rows, key=lambda r: (-as_float(r.get("rerank_score", 0.0)), compact_reasoning_path_text(r)))
            path_ranked = unique_in_order(agent_relations(r)[-1] for r in ordered)
            path_best = {
                rel: max(as_float(row.get("rerank_score", 0.0)) for row in ordered if agent_relations(row)[-1] == rel)
                for rel in path_ranked
            }
            path_limit, path_policy_stats = effective_rank_limit(
                [path_best[rel] for rel in path_ranked],
                top_k,
                top_k_policy,
                min_k,
                max_k,
                score_gap_ratio,
            )
            path_top = path_ranked[:path_limit]
            selected_rels, source = combine_ranked_relations(
                path_top,
                relation_top,
                selection_mode,
                empty_intersection_fallback,
                max(path_limit, relation_limit),
            )
        if top_k_policy != "fixed" and not source.endswith(f"_{top_k_policy}"):
            source = f"{source}_{top_k_policy}"
        by_rel: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in ordered:
            rel = agent_relations(row)[-1]
            if rel in selected_rels:
                by_rel[rel].append(row)
        kept: list[dict[str, Any]] = []
        for rel in selected_rels:
            kept.extend(by_rel[rel])
        selected.extend(kept)
        hop = len(prefix) + 1
        stats.append({
            "q_entity": q,
            "direction": direction,
            "prefix": list(prefix),
            "frontier": frontier,
            "next_hop_grouping": grouping,
            "hop": hop,
            "path_count": len(rows),
            "path_relation_topk": path_top,
            "relation_topk": relation_top,
            "selected_relations": selected_rels,
            "selected_path_count": len(kept),
            "selection_source": source,
            "rerank_skipped": bool(rerank_skip_reason),
            "rerank_skip_reason": rerank_skip_reason,
            "path_top_k_policy": path_policy_stats,
            "relation_top_k_policy": relation_policy_stats,
            "effective_top_k": len(selected_rels),
        })
    return dedupe_paths(selected), stats


# -----------------------------
# Arrow prefix-tree rendering
# -----------------------------

class PrefixTreeNode:
    __slots__ = ("direction", "relation", "targets", "target_scores", "children", "score")

    def __init__(self, direction: str = "", relation: str = "") -> None:
        self.direction = direction
        self.relation = relation
        self.targets: set[str] = set()
        self.target_scores: dict[str, float] = {}
        self.children: dict[tuple[str, str], "PrefixTreeNode"] = {}
        self.score = float("-inf")


def add_sequence(root: PrefixTreeNode, direction: str, relations: list[str], nodes: list[str], score: float) -> None:
    cur = root
    for i, rel in enumerate(relations):
        key = (direction, rel)
        if key not in cur.children:
            cur.children[key] = PrefixTreeNode(direction, rel)
        child = cur.children[key]
        child.score = max(child.score, score)
        target = str(nodes[i + 1])
        if not is_mid_or_cvt_node(target):
            child.targets.add(target)
            child.target_scores[target] = max(child.target_scores.get(target, float("-inf")), score)
        cur = child


def build_prefix_tree(paths: list[dict[str, Any]], seed: dict[str, Any] | None = None) -> PrefixTreeNode:
    root = PrefixTreeNode()
    for row in paths:
        direction = str(row["direction"])
        rels = agent_relations(row)
        nodes = compact_nodes(row)
        score = as_float(row.get("rerank_score", row.get("score", 0.0)))
        if seed is not None:
            seed_hop = len(agent_relations(seed))
            rels = rels[seed_hop:]
            nodes = nodes[seed_hop:]
        if rels and len(nodes) == len(rels) + 1:
            add_sequence(root, direction, rels, nodes, score)
    return root


def sorted_targets(node: PrefixTreeNode, limit: int, full: bool) -> tuple[list[str], int]:
    targets = sorted(node.targets, key=lambda x: (-as_float(node.target_scores.get(x, 0.0)), x))
    if full or limit <= 0:
        return targets, 0
    return targets[:limit], max(0, len(targets) - limit)


def render_prefix_tree_node(
    node: PrefixTreeNode,
    leaf_limit: int,
    full: bool,
    depth: int = 0,
) -> list[str]:
    lines: list[str] = []
    children = sorted(node.children.values(), key=lambda x: (-as_float(x.score), x.direction, x.relation))
    for child in children:
        arrow = "->" if child.direction == "forward" else "<-"
        relation = str(child.relation)
        targets, extra = sorted_targets(child, leaf_limit, full)
        indent = "  " * depth
        if targets:
            suffix = f"; +{extra}" if extra else ""
            lines.append(f"{indent}{arrow}{relation}{arrow}{'; '.join(targets)}{suffix}")
        elif child.children:
            lines.append(f"{indent}{arrow}{relation}")
        else:
            continue
        lines.extend(render_prefix_tree_node(child, leaf_limit, full, depth + 1))
    return lines


def render_tree_for_q_entities(
    q_entities: Iterable[str],
    paths: list[dict[str, Any]],
    leaf_limit: int,
    full: bool = False,
) -> str:
    blocks: list[str] = []
    for q in q_entities:
        scoped = [row for row in paths if q_side_entity(row) == str(q)]
        if not scoped:
            continue
        root = build_prefix_tree(scoped)
        lines = [f"Topic Entity: {q}"]
        lines.extend(render_prefix_tree_node(root, leaf_limit, full))
        if len(lines) > 1:
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def render_uncompressed_tree_for_q_entities(
    q_entities: Iterable[str],
    paths: list[dict[str, Any]],
    leaf_limit: int = 0,
    full: bool = True,
) -> str:
    blocks: list[str] = []
    for q in q_entities:
        scoped = [row for row in select_context_paths(paths, 0) if q_side_entity(row) == str(q)]
        for row in scoped:
            root = build_prefix_tree([row])
            lines = [f"Topic Entity: {q}"]
            lines.extend(render_prefix_tree_node(root, leaf_limit, full))
            if len(lines) > 1:
                blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def render_extension_windows(
    seed_paths: list[dict[str, Any]],
    new_paths: list[dict[str, Any]],
    leaf_limit: int,
    full: bool = False,
) -> str:
    blocks: list[str] = []
    for idx, seed in enumerate(select_context_paths(seed_paths, 0), start=1):
        scoped = [row for row in new_paths if path_extends(seed, row)]
        if not scoped:
            continue
        root = build_prefix_tree(scoped, seed=seed)
        lines = [
            f"Prefix {idx}: {compact_reasoning_path_text(seed)}",
            f"Frontier: {seed_endpoint(seed)}",
        ]
        lines.extend(render_prefix_tree_node(root, leaf_limit, full))
        if len(lines) > 2:
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def render_uncompressed_extension_windows(
    seed_paths: list[dict[str, Any]],
    new_paths: list[dict[str, Any]],
    leaf_limit: int = 0,
    full: bool = True,
) -> str:
    blocks: list[str] = []
    block_idx = 1
    for seed in select_context_paths(seed_paths, 0):
        scoped = [row for row in select_context_paths(new_paths, 0) if path_extends(seed, row)]
        for row in scoped:
            root = build_prefix_tree([row], seed=seed)
            lines = [
                f"Prefix {block_idx}: {compact_reasoning_path_text(seed)}",
                f"Frontier: {seed_endpoint(seed)}",
            ]
            lines.extend(render_prefix_tree_node(root, leaf_limit, full))
            if len(lines) > 2:
                blocks.append("\n".join(lines))
                block_idx += 1
    return "\n\n".join(blocks)


def context_char_budget(args: argparse.Namespace) -> int:
    return max(1024, int(args.context_char_budget))


def unique_int_options(values: Iterable[int]) -> list[int]:
    out: list[int] = []
    for value in values:
        value = int(value)
        if value >= 0 and value not in out:
            out.append(value)
    return out


def trim_text_to_budget(text: str, budget: int) -> str:
    if len(text) <= budget:
        return text
    lines: list[str] = []
    used = 0
    marker = "\n[TRUNCATED_BY_CONTEXT_GUARD]"
    for line in text.splitlines():
        add = len(line) + 1
        if used + add + len(marker) > budget:
            break
        lines.append(line)
        used += add
    return "\n".join(lines).rstrip() + marker


def proportional_limit(item_count: int, rendered_chars: int, budget: int) -> int:
    if item_count <= 0 or rendered_chars <= budget:
        return 0
    return max(1, int(item_count * budget / max(1, rendered_chars) * 0.8))


def render_tree_guarded(
    q_entities: Iterable[str],
    paths: list[dict[str, Any]],
    args: argparse.Namespace,
    full: bool = False,
    path_limit: int = 0,
    question: str = "",
    reranker: RerankerModel | RuntimeScoreModel | None = None,
    relation_text_strategy: str = "",
    relation_map: dict[str, str] | None = None,
    stage_stats: dict[str, Any] | None = None,
) -> tuple[str, bool, int, int]:
    if reranker is not None and question:
        ensure_path_scores(question, paths, reranker, relation_text_strategy, relation_map or {}, args.reranker_batch_size, stage_stats)
    budget = context_char_budget(args)
    raw_text = render_uncompressed_tree_for_q_entities(q_entities, paths, leaf_limit=0, full=True)
    if str(getattr(args, "prefix_tree_compression", "compressed")) == "uncompressed":
        text = raw_text if len(raw_text) <= budget else trim_text_to_budget(raw_text, budget)
        return text, len(raw_text) > budget, len(raw_text), len(text)
    leaf_options = unique_int_options([LEAF_PREVIEW_LIMIT, 3, 1])
    limit_options = unique_int_options([path_limit, args.matched_path_limit, 80, 50, 25, 10]) if path_limit > 0 else unique_int_options([0, args.matched_path_limit, 80, 50, 25, 10])
    full_options = [full, False] if full else [False]
    original = render_tree_for_q_entities(q_entities, paths, LEAF_PREVIEW_LIMIT, full=full)
    dynamic_limit = proportional_limit(len(paths), len(original), budget)
    if dynamic_limit:
        limit_options = unique_int_options([dynamic_limit, *limit_options])

    for use_full in full_options:
        for limit in limit_options:
            if limit > 0 and reranker is not None and question:
                scoped = select_scored_context_paths(question, paths, limit, reranker, relation_text_strategy, relation_map or {}, args.reranker_batch_size, stage_stats)
            else:
                scoped = select_context_paths(paths, limit) if limit > 0 else paths
            for leaf_limit in leaf_options:
                text = render_tree_for_q_entities(q_entities, scoped, leaf_limit, full=use_full)
                if len(text) <= budget:
                    return text, len(original) > budget, len(raw_text), len(text)
    text = trim_text_to_budget(original, budget)
    return text, True, len(raw_text), len(text)


def render_extension_windows_guarded(
    seed_paths: list[dict[str, Any]],
    new_paths: list[dict[str, Any]],
    args: argparse.Namespace,
    full: bool = False,
    question: str = "",
    reranker: RerankerModel | RuntimeScoreModel | None = None,
    relation_text_strategy: str = "",
    relation_map: dict[str, str] | None = None,
    stage_stats: dict[str, Any] | None = None,
) -> tuple[str, bool, int, int]:
    if reranker is not None and question:
        ensure_path_scores(question, new_paths, reranker, relation_text_strategy, relation_map or {}, args.reranker_batch_size, stage_stats)
    budget = context_char_budget(args)
    raw_text = render_uncompressed_extension_windows(seed_paths, new_paths, leaf_limit=0, full=True)
    if str(getattr(args, "prefix_tree_compression", "compressed")) == "uncompressed":
        text = raw_text if len(raw_text) <= budget else trim_text_to_budget(raw_text, budget)
        return text, len(raw_text) > budget, len(raw_text), len(text)
    leaf_options = unique_int_options([LEAF_PREVIEW_LIMIT, 3, 1])
    limit_options = unique_int_options([0, args.matched_path_limit, 80, 50, 25, 10])
    original = render_extension_windows(seed_paths, new_paths, LEAF_PREVIEW_LIMIT, full=full)
    dynamic_limit = proportional_limit(len(new_paths), len(original), budget)
    if dynamic_limit:
        limit_options = unique_int_options([dynamic_limit, *limit_options])
    for limit in limit_options:
        if limit > 0 and reranker is not None and question:
            scoped = select_scored_context_paths(question, new_paths, limit, reranker, relation_text_strategy, relation_map or {}, args.reranker_batch_size, stage_stats)
        else:
            scoped = select_context_paths(new_paths, limit) if limit > 0 else new_paths
        for leaf_limit in leaf_options:
            text = render_extension_windows(seed_paths, scoped, leaf_limit, full=full)
            if len(text) <= budget:
                return text, len(original) > budget, len(raw_text), len(text)
    text = trim_text_to_budget(original, budget)
    return text, True, len(raw_text), len(text)


def render_top_triple_paths(triples: list[dict[str, Any]], limit: int, q_entities: Iterable[str] = ()) -> list[str]:
    rows = sorted(triples, key=lambda x: (-as_float(x.get("score", 0.0)), str(x.get("head", "")), str(x.get("relation", "")), str(x.get("tail", ""))))[:limit]
    q_nodes = unique_in_order(str(x) for x in q_entities if str(x))
    q_set = set(q_nodes)
    lines: list[str] = []
    for row in rows:
        head = str(row.get("head", ""))
        relation = str(row.get("relation", ""))
        tail = str(row.get("tail", ""))
        if not head or not relation or not tail:
            continue
        if tail in q_set and head not in q_set:
            lines.append(f"{tail}<-{relation}<-{head}")
        else:
            lines.append(f"{head}->{relation}->{tail}")
    return unique_in_order(lines)


# -----------------------------
# LLM prompts / JSON parsing
# -----------------------------

CONTROLLER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "status": {"type": "string", "enum": ["answerable", "expand", "expand_hidden", "pruned"]},
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "answer": {"type": "string"},
                    "paths": {"type": "array", "items": {"type": "string"}},
                    "evidence": {"type": "string"},
                },
                "required": ["answer", "paths", "evidence"],
            },
        },
    },
    "required": ["status", "results"],
}


FINAL_SR_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "status": {"type": "string", "enum": ["answerable", "not_available"]},
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "answer": {"type": "string"},
                    "paths": {"type": "array", "items": {"type": "string"}},
                    "reasoning_steps": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["answer", "paths", "reasoning_steps"],
            },
        },
    },
    "required": ["status", "results"],
}

TERMINAL_JSON_SCHEMA = """{
  "status": "answerable | not_available",
  "results": [
    {
      "answer": "entities",
      "paths": ["topic_entity->relation_1->relation_2->answer_entity_or_sibling_entities"],
      "reasoning_steps": ["step-by-step constraint checks and reasoning over evidence paths"]
    }
  ]
}"""


kg_prefix_example_reasoning_user = """Question:
What currency is used in the country where the Jamaican dollar is used as money?

KG Prefix Tree:
Topic Entity: Jamaican dollar
<-location.country.currency_used<-Jamaica
  <-location.administrative_division.country<-Clarendon Parish; Hanover Parish; Portland Parish; +11
->finance.currency.countries_used->Jamaica
  ->location.country.official_language->Jamaican English

Question:
What currency is used in the country where the Jamaican dollar is used as money?"""


kg_prefix_example_assistant = """{
  "status": "answerable",
  "results": [
    {
      "answer": "Jamaican dollar",
      "paths": [
        "Jamaican dollar->finance.currency.countries_used->Jamaica",
        "Jamaican dollar<-location.country.currency_used<-Jamaica"
      ],
      "evidence": "The first path identifies Jamaica as a country where Jamaican dollar is used. The second path directly answers that the currency used in Jamaica is Jamaican dollar."
    }
  ]
}"""

sunni_kg_prefix_example_reasoning_user = """Question:
Which religion has Mecca as a holy place and is also practiced in Afghanistan?

KG Prefix Tree:
Topic Entity: Mecca
<-religion.religion.sacred_sites<-Sunni Islam; Islam
Topic Entity: Afghanistan
->location.statistical_region.religions
  ->location.religion_percentage.religion->Sunni Islam

Question:
Which religion has Mecca as a holy place and is also practiced in Afghanistan?"""


sunni_kg_prefix_example_assistant = """{
  "status": "answerable",
  "results": [
    {
      "answer": "Sunni Islam",
      "paths": [
        "Mecca<-religion.religion.sacred_sites<-Sunni Islam",
        "Afghanistan->location.statistical_region.religions->location.religion_percentage.religion->Sunni Islam"
      ],
      "evidence": "The first path shows Sunni Islam has Mecca as a sacred site. The second path shows Afghanistan has a religion percentage node whose religion is Sunni Islam. The specific shared answer is entity name 'Sunni Islam', not the broader 'Islam'."
    }
  ]
}"""

example_reasoning_user = """Question:
What currency is used in the country where the Jamaican dollar is used as money?

Frontier Tree:
Prefix 1: Jamaican dollar->finance.currency.countries_used->Jamaica
Frontier: Jamaica
->location.country.official_language->Jamaican English
->location.country.currency_used->Jamaican dollar

Question:
What currency is used in the country where the Jamaican dollar is used as money?"""


example_assistant = """{
  "status": "answerable",
  "results": [
    {
      "answer": "Jamaican dollar",
      "paths": [
        "Jamaican dollar->finance.currency.countries_used->Jamaica->location.country.currency_used->Jamaican dollar"
      ],
      "evidence": "The prefix identifies Jamaica as a country where Jamaican dollar is used. Appending the frontier child relation shows that the currency used in Jamaica is Jamaican dollar."
    }
  ]
}"""

frontier_example_reasoning_user_2 = """Question:
Which religion has Mecca as a holy place and is also practiced in Afghanistan?

Frontier Tree:
Prefix 1: Afghanistan->location.statistical_region.religions->m.0493b56
Frontier: m.0493b56
->location.religion_percentage.religion->Sunni Islam

Question:
Which religion has Mecca as a holy place and is also practiced in Afghanistan?"""


frontier_example_assistant_2 = """{
  "status": "answerable",
  "results": [
    {
      "answer": "Sunni Islam",
      "paths": [
        "Afghanistan->location.statistical_region.religions->m.0493b56->location.religion_percentage.religion->Sunni Islam"
      ],
      "evidence": "The prefix reaches an Afghanistan religion-percentage node. Appending the frontier child relation shows that Sunni Islam is practiced in Afghanistan."
    }
  ]
}"""

KG_Prefix_Tree_tree = """KG Prefix Tree:
Topic Entity: X
->r1->Y1; Y2
  ->r2->Z1
<-r3<-A1; A2; +N

Prefix Tree format:
- Each `Topic Entity: X` line starts an independent tree block. Do not merge paths across different blocks.
- Indentation means shared relation-prefix expansion. Each child line expands the entity set reached by its nearest less-indented parent line.
- `;` separates visible sibling entities under the same relation prefix.
- `+N` marks the number of hidden siblings.
- `->r1->Y1; Y2` means: from the root entity `X`, follow relation `r1` forward to reach sibling entities `Y1`, `Y2`. Example visible paths: `X->r1->Y1`, `X->r1->Y2`.
- `  ->r2->Z1` means: from the parent line `->r1->Y1; Y2`, follow relation `r2` forward to reach sibling entities `Z1`. Example visible paths: `X->r1->r2->Z1`. **Note:** Due to aggregation, the exact intermediate entity per path is unknown.
- `<-r3<-A1; A2; +N` means: visible sibling entities `A1`, `A2` reach the entity set of the parent line through relation `r3`. Example visible paths: `X<-r3<-A1`, `X<-r3<-A2`."""

Frontier_tree = """Prefix 1: Q->r0->X
Frontier: X
->r1->Y1; Y2; +N
  ->r2->Z1

Prefix Tree format:
- Each `Frontier: X` line starts an independent tree block. Do not merge paths across different `Frontier:` blocks.
- The `Prefix i:` path is the already selected path to that frontier. Any returned path using children under that `Frontier: X` must concatenate the prefix path and the suffix expanded from that frontier. Do not include the literal `Prefix i:` label in JSON paths.
- Indentation means shared relation-prefix expansion. Each child line expands the entity set reached by its nearest less-indented parent line.
- `;` separates visible sibling entities under the same relation prefix.
- `+N` marks the number of hidden siblings.
- `->r1->Y1; Y2; +N` means: from the frontier entity `X`, follow relation `r1` forward to reach sibling entities `Y1`, `Y2`. Example visible paths: `Q->r0->X->r1->Y1`, `Q->r0->X->r1->Y2`.
- `  ->r2->Z1` means: from the parent line `->r1->Y1; Y2`, follow relation `r2` forward to reach sibling entities `Z1`. Example visible paths: `Q->r0->X->r1->r2->Z1`. **Note:** Due to aggregation, the exact intermediate entity per path is unknown."""

def build_reasoning_prompt(question: str, tree_text: str, max_frontiers: int = 3, stage: str | None = None, example_count: int = 2) -> list[dict[str, str]]:
    use_frontier_tree = bool(stage and stage.startswith("expansion_"))
    tree_name = "Frontier Tree" if use_frontier_tree else "KG Prefix Tree"
    tree_format = Frontier_tree if use_frontier_tree else KG_Prefix_Tree_tree
    demo_user = example_reasoning_user if use_frontier_tree else kg_prefix_example_reasoning_user
    demo_assistant = example_assistant if use_frontier_tree else kg_prefix_example_assistant
    extra_user = frontier_example_reasoning_user_2 if use_frontier_tree else sunni_kg_prefix_example_reasoning_user
    extra_assistant = frontier_example_assistant_2 if use_frontier_tree else sunni_kg_prefix_example_assistant
    system_prompt = f"""You are a KG multi-hop QA reasoner. Answer the question using the provided {tree_name}.

Rules:
- Use visible {tree_name} evidence first.
- Mark `answerable` only after checking every explicit question constraint against the visible paths.
- If a join, temporal, ordinal, numeric, superlative, or multi-answer constraint is unresolved, request expansion instead of guessing.
- High-confidence factual knowledge may complete one simple missing terminal attribute after the visible path identifies the required entity. It must not replace an unresolved multi-hop join or comparison.
- When using KG evidence, copy entity names, relation IDs, and path fragments exactly from the provided evidence; do not rewrite or normalize them.
- Do not mix `->` and `<-` in a single path. Use separate paths if direction changes.
- Return entity answers only, not explanatory sentences, relation names, or intermediate nodes that do not match the requested answer type.
- Return valid JSON only.

{tree_format}

Output JSON schema:
{{
  "status": "answerable | expand | expand_hidden | pruned",
  "results": [
    {{
      "answer": "entities",
      "paths": ["topic_entity->relation_1->relation_2->answer_entity_or_sibling_entities"],
      "evidence": "brief path reasoning evidence"
    }}
  ]
}}

Decision rules:
- `answerable`: the tree supplies an answer satisfying all question constraints, or a visible path identifies the required entity and only one simple terminal attribute is completed with high-confidence factual knowledge. If using factual knowledge beyond the visible tree, start `evidence` with `model_confident_completion:`. Use one result per answer and include all supported sibling answers for multi-answer questions.
- `expand`: the tree is insufficient, and the visible reasoning path plus high-confidence factual knowledge is still not enough to answer. Request expansion. `answer` is the visible frontier entity to expand. Return at most {max_frontiers} frontier paths; `answer` must be the entity of one returned path.
- `expand_hidden`: a useful relation prefix contains `+N` and the hidden siblings may contain the answer. Set `answer` to `"[HIDDEN]"` and end the path with `[HIDDEN]`.
- `pruned`: no useful relation prefix reasoning path found. Return `{{"status":"pruned","results":[]}}`."""

    current_user = f"""Question:
{question}

{tree_name}:
{tree_text if tree_text else "empty"}

Question:
{question}"""
    messages = [{"role": "system", "content": system_prompt}]
    if int(example_count) >= 1:
        messages.extend([
            {"role": "user", "content": demo_user},
            {"role": "assistant", "content": demo_assistant},
        ])
    if int(example_count) >= 2:
        messages.extend([
            {"role": "user", "content": extra_user},
            {"role": "assistant", "content": extra_assistant},
        ])
    messages.append({"role": "user", "content": current_user})
    return messages


final_answer_system = """You are a KG multi-hop QA reasoner. Answer the question using the selected evidence and proposed answers.

Rules:
- Act as a conservative verifier and recall-preserving refiner.
- Proposed Answers are candidates only. Keep every proposed answer that satisfies the question and is supported by a selected path; do not discard it merely because another path is incomplete.
- Use Alternative High-Scoring Evidence Paths to recover valid answers or constraints missed by the proposed paths.
- Use selected evidence first; if selected evidence is incomplete, but the evidence path makes the question answerable with high-confidence factual knowledge, prefer answering over `not_available`.
- When using KG evidence, copy entity names, relation IDs, and path fragments exactly from the provided evidence; do not rewrite or normalize them.
- Do not mix `->` and `<-` in a single path. Use separate paths if direction changes.
- Return entity answers only, not prose, relation names, or an intermediate entity of the wrong answer type.
- For multi-answer questions, return one result per supported entity and preserve all supported answers.
- Order answers by confidence: direct constraint-satisfying KG evidence first, then high-confidence model completion.
- Return valid JSON only.

Output JSON schema:
""" + TERMINAL_JSON_SCHEMA + """

Decision rules:
- `answerable`: the evidence supplies the answer, or the evidence path makes the question answerable with high-confidence factual knowledge. If using factual knowledge beyond selected evidence, make the first `reasoning_steps` item start with `model_confident_completion:`. Use one result per answer and include all supported sibling answers for multi-answer questions.
- `not_available`: no proposed answer or alternative evidence path can reliably satisfy the question, and highly confident model knowledge cannot complete it. Return '{"status":"not_available","results":[]}'.
- First identify the question constraints internally, then verify which candidate entities in the selected evidence paths satisfy all constraints.
- If a path contains several related entities, select the entities matching the asked answer type and constraints.
- For temporal, ordinal, numeric, or superlative constraints, compare candidates using only the selected evidence."""


final_example_user = """Question:
What group that was based in Montgomery fought in the Battle of Vicksburg?

Selected Evidence Paths:
Siege of Vicksburg->base.americancivilwar.battle.military_units_involved_in_this_conflict->17th Louisiana Infantry Regiment->military.military_unit.armed_force->Confederate States Army
Confederate States Army->military.armed_force.military_combatant->Confederate States of America->location.country.capital->Montgomery

Proposed Answers:
1. answer: Confederate States Army
   paths: Siege of Vicksburg->base.americancivilwar.battle.military_units_involved_in_this_conflict->17th Louisiana Infantry Regiment->military.military_unit.armed_force->Confederate States Army; Confederate States Army->military.armed_force.military_combatant->Confederate States of America->location.country.capital->Montgomery
   evidence: The first path shows that the 17th Louisiana Infantry Regiment fought in the Siege of Vicksburg and belonged to the Confederate States Army. The second path connects Confederate States Army to Confederate States of America, whose capital was Montgomery.

Question:
What group that was based in Montgomery fought in the Battle of Vicksburg?"""


final_example_assistant = """{
  "status": "answerable",
  "results": [
    {
      "answer": "Confederate States of America",
      "paths": [
        "Siege of Vicksburg->base.americancivilwar.battle.military_units_involved_in_this_conflict->17th Louisiana Infantry Regiment->military.military_unit.armed_force->Confederate States Army",
        "Confederate States Army->military.armed_force.military_combatant->Confederate States of America->location.country.capital->Montgomery"
      ],
      "reasoning_steps": [
        "The question asks for the group associated with the Battle of Vicksburg and constrained by being based in Montgomery.",
        "The evidence path first reaches Confederate States Army from the Battle of Vicksburg.",
        "The next evidence path connects Confederate States Army to Confederate States of America, and Confederate States of America has capital Montgomery.",
        "Because the Montgomery constraint is directly satisfied by Confederate States of America in the evidence path, the final answer is Confederate States of America rather than the proposed intermediate answer."
      ]
    }
  ]
}"""


sunni_final_example_user = """Question:
Which religion has Mecca as a holy place and is also practiced in Afghanistan?

Selected Evidence Paths:
Mecca<-religion.religion.sacred_sites<-Sunni Islam; Islam
Afghanistan->location.statistical_region.religions->m.0493b56->location.religion_percentage.religion->Sunni Islam

Proposed Answers:
1. answer: Sunni Islam
   paths: Mecca<-religion.religion.sacred_sites<-Sunni Islam; Afghanistan->location.statistical_region.religions->m.0493b56->location.religion_percentage.religion->Sunni Islam
   evidence: The first path shows Sunni Islam has Mecca as a sacred site. The second path shows Afghanistan has a religion percentage node whose religion is Sunni Islam. The specific shared answer is entity name 'Sunni Islam', not the broader 'Islam'.

Question:
Which religion has Mecca as a holy place and is also practiced in Afghanistan?"""


sunni_final_example_assistant = """{
  "status": "answerable",
  "results": [
    {
      "answer": "Sunni Islam",
      "paths": [
        "Mecca<-religion.religion.sacred_sites<-Sunni Islam",
        "Afghanistan->location.statistical_region.religions->m.0493b56->location.religion_percentage.religion->Sunni Islam"
      ],
      "reasoning_steps": [
        "The question asks for the religion that satisfies both constraints: sacred site Mecca and observed in Afghanistan.",
        "The selected evidence path from Mecca supports Sunni Islam as a religion with Mecca as a sacred site.",
        "The selected evidence path from Afghanistan reaches Sunni Islam through the religions relation chain.",
        "Because Sunni Islam satisfies both evidence constraints and is more specific than Islam, the answer is Sunni Islam."
      ]
    }
  ]
}"""


def build_final_answer_prompt(question: str, path_context: str, possible_answers: str, example_count: int = 2) -> list[dict[str, str]]:
    current_user = "\n\n".join(
        part
        for part in [
            f"Question:\n{question}" if question else "",
            path_context,
            f"Proposed Answers:\n{possible_answers}" if possible_answers else "",
            f"Question:\n{question}" if question else "",
        ]
        if part
    )
    messages = [{"role": "system", "content": final_answer_system}]
    if int(example_count) >= 1:
        messages.extend([
            {"role": "user", "content": sunni_final_example_user},
            {"role": "assistant", "content": sunni_final_example_assistant},
        ])
    if int(example_count) >= 2:
        messages.extend([
            {"role": "user", "content": final_example_user},
            {"role": "assistant", "content": final_example_assistant},
        ])
    messages.append({"role": "user", "content": current_user})
    return messages


terminal_knowledge_system = """You are a KG multi-hop QA reasoner. Answer the question using the visible paths first. If they support the needed intermediate entity but miss the final attribute, you may complete the answer using only high-confidence factual knowledge.

Rules:
- Return valid JSON only.
- Returned paths must be visible paths or visible prefixes.
- If using model knowledge, the first reasoning step must start with "model_confident_completion:".
- Use "not_available" only when no reliable answer can be determined.

Output JSON schema:
""" + TERMINAL_JSON_SCHEMA


terminal_knowledge_example_user = f"""Question:
The country with the National Anthem Argentine National Anthem use what currency?

Visible Paths:
Argentine National Anthem->government.national_anthem.national_anthem_of->Argentina

Question:
The country with the National Anthem Argentine National Anthem use what currency?"""


terminal_knowledge_example_assistant = """{
  "status": "answerable",
  "results": [
    {
      "answer": "Argentine peso",
      "paths": [
        "Argentine National Anthem->government.national_anthem.national_anthem_of->Argentina"
      ],
      "reasoning_steps": [
        "model_confident_completion: The visible path identifies Argentina as the country with the Argentine National Anthem.",
        "The question asks for the currency used by that country.",
        "I am very confident that Argentina uses the Argentine peso."
      ]
    }
  ]
}"""


terminal_knowledge_example_user_2 = f"""Question:
What type of currency is used in the country with national anthem Swiss Psalm?

Visible Paths:
Swiss Psalm->government.national_anthem.national_anthem_of->Switzerland

Question:
What type of currency is used in the country with national anthem Swiss Psalm?"""


terminal_knowledge_example_assistant_2 = """{
  "status": "answerable",
  "results": [
    {
      "answer": "Swiss franc",
      "paths": [
        "Swiss Psalm->government.national_anthem.national_anthem_of->Switzerland"
      ],
      "reasoning_steps": [
        "model_confident_completion: The visible path identifies Switzerland as the country with national anthem Swiss Psalm.",
        "The question asks for Switzerland's currency.",
        "I am very confident that Switzerland uses the Swiss franc."
      ]
    }
  ]
}"""

def build_terminal_knowledge_prompt(question: str, path_context: str, example_count: int = 2) -> list[dict[str, str]]:
    current_user = "\n\n".join(
        part
        for part in [
            f"Question:\n{question}" if question else "",
            f"Visible Paths:\n{path_context.strip() if path_context and path_context.strip() else 'empty'}",
            f"Question:\n{question}" if question else "",
        ]
        if part
    )
    messages = [{"role": "system", "content": terminal_knowledge_system}]
    if int(example_count) >= 1:
        messages.extend([
            {"role": "user", "content": terminal_knowledge_example_user},
            {"role": "assistant", "content": terminal_knowledge_example_assistant},
        ])
    if int(example_count) >= 2:
        messages.extend([
            {"role": "user", "content": terminal_knowledge_example_user_2},
            {"role": "assistant", "content": terminal_knowledge_example_assistant_2},
        ])
    messages.append({"role": "user", "content": current_user})
    return messages


def parse_llm_payload(raw: str, allowed_statuses: set[str]) -> dict[str, Any] | None:
    text = str(raw).strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    status = str(parsed.get("status", ""))
    if status not in allowed_statuses:
        return None
    results = parsed.get("results", [])
    if not isinstance(results, list):
        return None
    for item in results:
        if not isinstance(item, dict):
            continue
        paths = item.get("paths", [])
        if not isinstance(paths, list):
            return None
    return {"status": status, "results": results}


def parse_partial_llm_payload(raw: str, allowed_statuses: set[str]) -> dict[str, Any] | None:
    text = str(raw).strip()
    if not text:
        return None
    status_match = re.search(r'"status"\s*:\s*"([^"]+)"', text)
    if not status_match:
        return None
    status = status_match.group(1)
    if status not in allowed_statuses:
        return None
    results_match = re.search(r'"results"\s*:\s*\[', text)
    if not results_match:
        return None
    start = results_match.end()
    results: list[dict[str, Any]] = []
    in_string = False
    escape = False
    depth = 0
    obj_start: int | None = None
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            if depth == 0:
                obj_start = idx
            depth += 1
            continue
        if ch == "}":
            if depth <= 0:
                continue
            depth -= 1
            if depth == 0 and obj_start is not None:
                try:
                    item = json.loads(text[obj_start:idx + 1])
                except json.JSONDecodeError:
                    obj_start = None
                    continue
                obj_start = None
                if not isinstance(item, dict):
                    continue
                paths = item.get("paths", [])
                if not isinstance(paths, list):
                    continue
                results.append(item)
    if not results and status == "answerable":
        return None
    return {"status": status, "results": results}


def llm_parse_failure(raw: str, allowed_statuses: set[str]) -> dict[str, Any]:
    text = str(raw).strip()
    if not text:
        return {"reason": "empty_response", "raw": ""}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return {"reason": "json_decode_error", "error": str(exc), "raw": format_parse_failure_raw(raw)}
    if not isinstance(parsed, dict):
        return {"reason": "json_not_object", "parsed": parsed, "raw": format_parse_failure_raw(raw)}
    status = str(parsed.get("status", ""))
    if status not in allowed_statuses:
        return {"reason": "invalid_status", "status": status, "parsed": parsed, "raw": format_parse_failure_raw(raw)}
    results = parsed.get("results", [])
    if not isinstance(results, list):
        return {"reason": "invalid_results_schema", "parsed": parsed, "raw": format_parse_failure_raw(raw)}
    for item in results:
        if isinstance(item, dict) and not isinstance(item.get("paths", []), list):
            return {"reason": "invalid_paths_schema", "parsed": parsed, "raw": format_parse_failure_raw(raw)}
    return {"reason": "unknown_parse_failure", "parsed": parsed, "raw": format_parse_failure_raw(raw)}


def format_parse_failure_raw(raw: str, limit: int = 12000) -> str:
    text = str(raw)
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n...[truncated {len(text) - limit} chars]"


def split_answer_values(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        values: list[str] = []
        for item in value:
            values.extend(split_answer_values(item))
        return unique_in_order(values)

    parts: list[str] = []
    for chunk in re.split(r"[;；\n]+", str(value)):
        text = chunk.strip()
        if not text:
            continue
        parts.append(text)
    cleaned = []
    for part in parts:
        text = re.sub(r"^(?:served as|serves as|was|were|is|are)\s+(?:an?\s+|the\s+)?", "", part.strip(), flags=re.IGNORECASE)
        text = re.sub(r"\s+\+\d+$", "", text).strip()
        if text:
            cleaned.append(text)
    return unique_in_order(cleaned)


def path_endpoint_values(paths: list[str]) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for path in paths:
        spec = parse_arrow_path(path)
        if not spec:
            continue
        endpoint = str(spec.get("endpoint", "")).strip()
        if not endpoint or is_hidden_endpoint(endpoint):
            continue
        for value in visible_node_values(endpoint):
            key = (value, path)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(key)
    return candidates


def path_endpoint_value_groups(paths: list[str]) -> list[list[str]]:
    groups: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for path in paths:
        spec = parse_arrow_path(path)
        if not spec:
            continue
        endpoint = str(spec.get("endpoint", "")).strip()
        if not endpoint or is_hidden_endpoint(endpoint):
            continue
        values = unique_in_order(visible_node_values(endpoint))
        if not values:
            continue
        key = tuple(values)
        if key in seen:
            continue
        seen.add(key)
        groups.append(values)
    return groups


def path_entities_from_arrow_paths(paths: list[str]) -> list[str]:
    entities: list[str] = []
    for path in paths:
        spec = parse_arrow_path(path)
        if not spec:
            continue
        entities.extend(path_entity_values(spec.get("nodes", []) or []))
    return unique_in_order(entities)


def canonicalize_answer_from_paths(answer: str, paths: list[str]) -> dict[str, Any]:
    return canonicalize_answer_from_path_entities(answer, path_entities_from_arrow_paths(paths))


def split_joined_answer_with_path_context(answer: str, paths: list[str]) -> list[str]:
    text = str(answer).strip()
    if "," not in text or not paths:
        return [text] if text else []

    endpoint_groups = path_endpoint_value_groups(paths)
    path_entities = unique_in_order(entity for group in endpoint_groups for entity in group)
    if len(path_entities) < 2:
        return [text] if text else []

    chunks: list[str] = []
    for chunk in re.split(r",|\band\b", text):
        value = chunk.strip()
        if value:
            chunks.append(value)
    chunks = unique_in_order(chunks)
    if len(chunks) < 2:
        return [text] if text else []

    def resolve_all(parts: list[str], entities: list[str]) -> list[str]:
        resolved_items: list[str] = []
        for part in parts:
            match = canonicalize_answer_from_path_entities(part, entities)
            if match["canonicalization_reason"] not in {"exact_path_entity", "unique_containment"}:
                return []
            resolved_items.append(str(match["canonical_answer"]))
        return unique_in_order(resolved_items)

    for group in endpoint_groups:
        resolved = resolve_all(chunks, group)
        if len(resolved) >= 2:
            return resolved

    resolved = resolve_all(chunks, path_entities)
    if len(resolved) >= 2 and (len(chunks) > 2 or re.match(r"^(?:near|in|at|from|of)\\b", chunks[-1], flags=re.IGNORECASE)):
        return resolved
    return [text] if text else []


def result_items(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in parsed.get("results", []) or []:
        if not isinstance(item, dict):
            continue
        paths = [str(x).strip() for x in item.get("paths", []) or [] if str(x).strip()]
        evidence = str(item.get("evidence", "")).strip()
        answers = split_answer_values(item.get("answer", ""))
        if len(answers) == 1:
            answers = split_joined_answer_with_path_context(answers[0], paths)
        if not answers and str(parsed.get("status")) == "answerable":
            endpoint_items = path_endpoint_values(paths)
            if endpoint_items:
                for answer, path in endpoint_items:
                    out.append({"answer": answer, "paths": [path], "evidence": evidence})
                continue
        if not answers:
            continue
        for answer in answers:
            canonical = canonicalize_answer_from_paths(answer, paths)
            out.append({
                "answer": str(canonical.get("canonical_answer", answer)),
                "paths": paths,
                "evidence": evidence,
            })
    return out


def canonicalize_parsed_result_answers(parsed: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        return parsed
    out = dict(parsed)
    canonical_results: list[Any] = []
    for item in parsed.get("results", []) or []:
        if not isinstance(item, dict):
            canonical_results.append(item)
            continue
        next_item = dict(item)
        paths = [str(x).strip() for x in item.get("paths", []) or [] if str(x).strip()]
        answers = split_answer_values(item.get("answer", ""))
        if len(answers) == 1:
            canonical = canonicalize_answer_from_paths(answers[0], paths)
            next_item.update(canonical)
            next_item["answer"] = str(canonical.get("canonical_answer", answers[0]))
        canonical_results.append(next_item)
    out["results"] = canonical_results
    return out


def result_summary_text(parsed: dict[str, Any]) -> str:
    rows: list[str] = []
    for idx, item in enumerate(result_items(parsed), start=1):
        paths = item.get("paths", []) or []
        evidence = str(item.get("evidence") or "").strip()
        lines = [f"{idx}. answer: {item['answer']}"]
        if paths:
            lines.append(f"   paths: {'; '.join(paths)}")
        if evidence:
            lines.append(f"   evidence: {evidence}")
        rows.append(
            "\n".join(lines)
        )
    return "\n".join(rows)


def final_predictions(parsed: dict[str, Any]) -> list[str]:
    status = str(parsed.get("status"))
    if status == "not_available":
        return []
    if status != "answerable":
        return []
    return unique_in_order(item["answer"] for item in result_items(parsed) if item["answer"] and not is_hidden_endpoint(item["answer"]))


def final_schema_items(parsed: dict[str, Any], source_name: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for raw_item in parsed.get("results", []) or []:
        if not isinstance(raw_item, dict):
            continue
        normalized_items = result_items({"status": parsed.get("status"), "results": [raw_item]})
        reasoning_steps = [
            str(step).strip()
            for step in raw_item.get("reasoning_steps", []) or []
            if str(step).strip()
        ]
        if not reasoning_steps:
            evidence = str(raw_item.get("evidence", "")).strip()
            reasoning_steps = [evidence] if evidence else [
                f"Retained from the {source_name} answer stage."
            ]
        for item in normalized_items:
            answer = str(item.get("answer", "")).strip()
            if not answer or is_hidden_endpoint(answer):
                continue
            out.append({
                "answer": answer,
                "paths": [str(path) for path in item.get("paths", []) or [] if str(path).strip()],
                "reasoning_steps": list(reasoning_steps),
            })
    return out


def clean_final_result(parsed: dict[str, Any], source_name: str = "final") -> dict[str, Any]:
    status = str(parsed.get("status", ""))
    if status != "answerable":
        return {"status": status, "results": []}
    results = final_schema_items(parsed, source_name)
    return {"status": "answerable", "results": results} if results else {"status": "not_available", "results": []}


def merge_answerable_results(
    primary: dict[str, Any],
    secondary: dict[str, Any],
) -> tuple[dict[str, Any], int, int]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    added_secondary = 0
    specificity_reorder_count = 0
    for source_name, parsed in (("final", primary), ("initial", secondary)):
        if str(parsed.get("status", "")) != "answerable":
            continue
        for item in final_schema_items(parsed, source_name):
            answer = str(item.get("answer", "")).strip()
            key = normalize_for_match(answer) or answer.lower()
            if not key or key in seen or is_hidden_endpoint(answer):
                continue
            seen.add(key)
            next_item = {
                "answer": answer,
                "paths": list(item.get("paths", []) or []),
                "reasoning_steps": list(item.get("reasoning_steps", []) or []),
            }
            insert_at = len(merged)
            for idx, existing in enumerate(merged):
                existing_answer = str(existing.get("answer", "")).strip()
                existing_key = normalize_for_match(existing_answer) or existing_answer.lower()
                if (
                    len(key.split()) > len(existing_key.split())
                    and contains_token_sequence(answer, existing_answer)
                ):
                    insert_at = idx
                    specificity_reorder_count += 1
                    break
            merged.insert(insert_at, next_item)
            if source_name == "initial":
                added_secondary += 1
    if not merged:
        return {"status": "not_available", "results": []}, 0, 0
    return {"status": "answerable", "results": merged}, added_secondary, specificity_reorder_count


def evidence_supported_initial_items(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    if str(parsed.get("status", "")) != "answerable":
        return []
    supported: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_item in parsed.get("results", []) or []:
        if not isinstance(raw_item, dict):
            continue
        supported_nodes = {
            normalize_for_match(node)
            for record in raw_item.get("validated_path_records", []) or []
            if isinstance(record, dict)
            for node in record.get("nodes", []) or []
            if normalize_for_match(node)
        }
        supported_endpoints = {
            normalize_for_match(endpoint)
            for path in raw_item.get("validated_paths", []) or []
            for endpoint, _path in path_endpoint_values([str(path)])
            if normalize_for_match(endpoint)
        }
        if not supported_nodes and not supported_endpoints:
            continue
        reasoning_steps = [
            str(step).strip()
            for step in raw_item.get("reasoning_steps", []) or []
            if str(step).strip()
        ]
        if not reasoning_steps:
            evidence = str(raw_item.get("evidence", "")).strip()
            reasoning_steps = [evidence] if evidence else ["Restored from validated KG evidence."]
        for item in result_items({"status": "answerable", "results": [raw_item]}):
            answer = str(item.get("answer", "")).strip()
            key = normalize_for_match(answer)
            if not key or key in seen or key not in supported_nodes | supported_endpoints:
                continue
            seen.add(key)
            supported.append({
                "answer": answer,
                "paths": [str(path) for path in item.get("paths", []) or [] if str(path).strip()],
                "reasoning_steps": list(reasoning_steps),
            })
    return supported


def kg_endpoint_fallback_result(
    paths: Iterable[dict[str, Any]],
    excluded_entities: Iterable[str] = (),
    limit: int = 3,
) -> dict[str, Any]:
    if limit <= 0:
        return {"status": "not_available", "results": []}
    excluded = {normalize_for_match(entity) for entity in excluded_entities}
    seen: set[str] = set()
    results: list[dict[str, Any]] = []
    for path in paths:
        nodes = compact_nodes(path)
        if not nodes:
            continue
        answer = str(nodes[-1]).strip()
        key = normalize_for_match(answer)
        if (
            not key
            or key in excluded
            or key in seen
            or is_hidden_endpoint(answer)
            or is_mid_or_cvt_node(answer)
        ):
            continue
        seen.add(key)
        results.append({
            "answer": answer,
            "paths": [compact_reasoning_path_text(path)],
            "reasoning_steps": ["Recovered from the endpoint of selected KG evidence."],
        })
        if len(results) >= limit:
            break
    return {"status": "answerable", "results": results} if results else {
        "status": "not_available",
        "results": [],
    }


def reconcile_final_answer(
    initial: dict[str, Any],
    final: dict[str, Any],
    policy: str = "evidence_guard",
    kg_fallback: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    initial_predictions = final_predictions(initial)
    final_predictions_before = final_predictions(final)
    cleaned_final = clean_final_result(final, "final")
    report = {
        "policy": policy,
        "applied": False,
        "mode": "replace",
        "initial_answer_count": len(initial_predictions),
        "final_answer_before_count": len(final_predictions_before),
        "final_answer_count": len(final_predictions_before),
        "added_initial_answer_count": 0,
        "specificity_reorder_count": 0,
    }
    if policy == "evidence_guard":
        if final_predictions_before:
            return cleaned_final, report
        supported = evidence_supported_initial_items(initial)
        if supported:
            guarded = {"status": "answerable", "results": supported}
            mode = "initial_evidence_guard"
        else:
            guarded = clean_final_result(
                kg_fallback or {"status": "not_available", "results": []},
                "KG endpoint fallback",
            )
            if not final_predictions(guarded):
                return cleaned_final, report
            mode = "kg_endpoint_guard"
        report["applied"] = True
        report["mode"] = mode
        report["added_initial_answer_count"] = len(supported)
        report["final_answer_count"] = len(final_predictions(guarded))
        return guarded, report
    if policy != "reconcile" or not initial_predictions:
        return cleaned_final, report

    merged, added_count, specificity_reorder_count = merge_answerable_results(final, initial)
    if not final_predictions_before:
        report["applied"] = True
        report["mode"] = "initial_guard"
    elif added_count:
        report["applied"] = True
        report["mode"] = "final_first_union"
    else:
        return cleaned_final, report
    report["added_initial_answer_count"] = added_count
    report["specificity_reorder_count"] = specificity_reorder_count
    report["final_answer_count"] = len(final_predictions(merged))
    return merged, report


def aggregate_answerable_results(parsed_results: list[dict[str, Any]]) -> dict[str, Any]:
    answer_counts: Counter[str] = Counter()
    answer_first_seen: dict[str, int] = {}
    answer_item: dict[str, dict[str, Any]] = {}
    for parsed in parsed_results:
        if str(parsed.get("status", "")) != "answerable":
            continue
        for item in final_schema_items(parsed, "terminal knowledge"):
            answer = str(item.get("answer", "")).strip()
            key = normalize_for_match(answer) or answer.lower()
            if not key or key == "not available":
                continue
            answer_counts[key] += 1
            answer_first_seen.setdefault(key, len(answer_first_seen))
            answer_item.setdefault(key, item)
    if not answer_counts:
        return {"status": "not_available", "results": []}

    results: list[dict[str, Any]] = []
    for key, _count in sorted(answer_counts.items(), key=lambda kv: (-kv[1], answer_first_seen[kv[0]])):
        item = dict(answer_item[key])
        item["answer_vote_count"] = int(answer_counts[key])
        results.append(item)
    return {"status": "answerable", "results": results}


def looks_like_relation_token(value: str) -> bool:
    text = str(value).strip()
    return bool(text and "." in text and not re.search(r"\s|;", text) and not is_mid_or_cvt_node(text))


def parse_hybrid_relation_chain(
    text: str,
    atoms: list[str],
    arrows: list[str],
    direction_arrow: str,
    direction: str,
) -> dict[str, Any] | None:
    if not all(arrow == direction_arrow for arrow in arrows):
        return None

    start_node = atoms[0]
    nodes = [start_node]
    relations: list[str] = []
    triples: list[tuple[str, str, str]] = []
    node_constraints = {0: start_node}
    current = start_node
    idx = 1
    open_relation_prefix = False

    while idx < len(atoms):
        relation = atoms[idx]
        if not looks_like_relation_token(relation):
            return None
        relations.append(relation)
        if idx + 1 >= len(atoms):
            open_relation_prefix = True
            break

        next_atom = atoms[idx + 1]
        if looks_like_relation_token(next_atom):
            idx += 1
            continue

        hop = len(relations)
        node_constraints[hop] = next_atom
        if hop == len(nodes):
            triples.append((current, relation, next_atom) if direction_arrow == "->" else (next_atom, relation, current))
        nodes.append(next_atom)
        current = next_atom
        idx += 2

    if not relations:
        return None
    endpoint = "" if open_relation_prefix else nodes[-1]
    hidden_endpoint = contains_hidden_endpoint(endpoint)
    if hidden_endpoint and len(nodes) > 1:
        nodes = nodes[:-1]
        triples = triples[: max(0, len(nodes) - 1)]
        node_constraints = {idx: node for idx, node in node_constraints.items() if idx < len(nodes)}
    return {
        "path_text": text,
        "q_entity": start_node,
        "direction": direction,
        "relations": relations,
        "endpoint": "" if hidden_endpoint else endpoint,
        "nodes": nodes,
        "triples": triples,
        "compact_relation_chain": True,
        "hybrid_relation_chain": True,
        "mixed_direction": False,
        "open_relation_prefix": open_relation_prefix or hidden_endpoint,
        "node_constraints": node_constraints,
    }


def parse_arrow_path(path_text: str) -> dict[str, Any] | None:
    text = str(path_text).strip()
    if not text:
        return None
    parts = [p.strip() for p in re.split(r"(->|<-)", text) if p.strip()]
    if parts and parts[0] in {"->", "<-"}:
        if len(parts) == 4 and parts[0] == parts[2] and looks_like_relation_token(parts[1]) and parts[3]:
            direction_arrow = parts[0]
            endpoint = parts[3]
            hidden_endpoint = contains_hidden_endpoint(endpoint)
            return {
                "path_text": text,
                "q_entity": "",
                "direction": "forward" if direction_arrow == "->" else "backward",
                "relations": [parts[1]],
                "endpoint": "" if hidden_endpoint else endpoint,
                "nodes": [] if hidden_endpoint else [endpoint],
                "triples": [],
                "compact_relation_chain": False,
                "mixed_direction": False,
                "open_relation_prefix": hidden_endpoint,
                "missing_q_entity": True,
            }
        return None
    if len(parts) < 3:
        return None
    arrows = parts[1::2]
    atoms = parts[0::2]
    if not atoms or not atoms[0] or not arrows or arrows[0] not in {"->", "<-"}:
        return None
    direction_arrow = arrows[0]
    direction = "forward" if direction_arrow == "->" else "backward"
    start_node = atoms[0]
    has_hybrid_relation_run = any(
        looks_like_relation_token(atoms[idx]) and looks_like_relation_token(atoms[idx + 1])
        for idx in range(1, len(atoms) - 1)
    )
    if has_hybrid_relation_run:
        return parse_hybrid_relation_chain(text, atoms, arrows, direction_arrow, direction)

    # Accept compact LLM output like A->r1->r2->B; prompts still request full entity paths.
    compact_chain = (
        len(atoms) >= 4
        and all(arrow == direction_arrow for arrow in arrows)
        and all(looks_like_relation_token(atom) for atom in atoms[1:-1])
    )
    if compact_chain:
        endpoint = atoms[-1]
        if not endpoint:
            return None
        hidden_endpoint = contains_hidden_endpoint(endpoint)
        return {
            "path_text": text,
            "q_entity": start_node,
            "direction": direction,
            "relations": [str(atom) for atom in atoms[1:-1]],
            "endpoint": "" if hidden_endpoint else endpoint,
            "nodes": [start_node] if hidden_endpoint else [start_node, endpoint],
            "triples": [],
            "compact_relation_chain": True,
            "hybrid_relation_chain": False,
            "mixed_direction": False,
            "open_relation_prefix": hidden_endpoint,
            "node_constraints": {0: start_node} if hidden_endpoint else {0: start_node, len(atoms) - 2: endpoint},
        }

    open_compact_chain = (
        len(atoms) >= 2
        and all(arrow == direction_arrow for arrow in arrows)
        and all(looks_like_relation_token(atom) for atom in atoms[1:])
    )
    if open_compact_chain:
        return {
            "path_text": text,
            "q_entity": start_node,
            "direction": direction,
            "relations": [str(atom) for atom in atoms[1:]],
            "endpoint": "",
            "nodes": [start_node],
            "triples": [],
            "compact_relation_chain": True,
            "hybrid_relation_chain": False,
            "mixed_direction": False,
            "open_relation_prefix": True,
            "node_constraints": {0: start_node},
        }

    open_relation_prefix = len(parts) % 4 == 3
    if len(parts) % 4 not in {1, 3}:
        return None
    relations: list[str] = []
    nodes = [start_node]
    triples: list[tuple[str, str, str]] = []
    current = start_node
    mixed_direction = any(arrow != direction_arrow for arrow in arrows)
    complete_len = len(parts) - 2 if open_relation_prefix else len(parts)
    for idx in range(1, complete_len, 4):
        left_arrow = parts[idx]
        relation = parts[idx + 1]
        right_arrow = parts[idx + 2]
        next_node = parts[idx + 3]
        if left_arrow != right_arrow or not relation or not next_node:
            return None
        relations.append(relation)
        nodes.append(next_node)
        if left_arrow == "->":
            triples.append((current, relation, next_node))
        else:
            triples.append((next_node, relation, current))
        current = next_node
    if open_relation_prefix:
        left_arrow = parts[-2]
        relation = parts[-1]
        if left_arrow != direction_arrow or not relation or mixed_direction:
            return None
        relations.append(relation)
    endpoint = nodes[-1] if nodes else ""
    hidden_endpoint = contains_hidden_endpoint(endpoint)
    if hidden_endpoint and len(nodes) > 1:
        nodes = nodes[:-1]
        triples = triples[: max(0, len(nodes) - 1)]
    return {
        "path_text": text,
        "q_entity": start_node,
        "direction": direction,
        "relations": relations,
        "endpoint": "" if open_relation_prefix or hidden_endpoint else endpoint,
        "nodes": nodes,
        "triples": triples,
        "compact_relation_chain": False,
        "hybrid_relation_chain": False,
        "mixed_direction": mixed_direction,
        "open_relation_prefix": open_relation_prefix or hidden_endpoint,
        "node_constraints": {idx: node for idx, node in enumerate(nodes)},
    }

def compact_specs_from_parsed(parsed: dict[str, Any], allow_loose_segments: bool = True) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for item in result_items(parsed):
        for raw_path in item.get("paths", []) or []:
            spec = parse_arrow_path(raw_path)
            if spec and spec["relations"] and not spec.get("mixed_direction"):
                specs.append(spec)
                continue
            if allow_loose_segments:
                segment_groups = candidate_path_segment_groups(raw_path)
            else:
                segments = split_mixed_direction_path(raw_path)
                prefix_direction = ""
                if segments:
                    first_spec = parse_arrow_path(segments[0])
                    prefix_direction = str((first_spec or {}).get("direction", ""))
                segment_groups = [
                    [segment] for segment in segments or []
                    if str((parse_arrow_path(segment) or {}).get("direction", "")) == prefix_direction
                ] or None
            for segments in segment_groups or []:
                for segment in segments:
                    spec = parse_arrow_path(segment)
                    if spec and spec["relations"] and not spec.get("mixed_direction"):
                        specs.append(spec)
    return specs


def relation_prefix_match(row: dict[str, Any], wanted: Sequence[str], exact_hop: bool) -> bool:
    rels = tuple(agent_relations(row))
    w = tuple(str(x) for x in wanted if str(x))
    if exact_hop and len(rels) != len(w):
        return False
    return rels[: len(w)] == w


def node_prefix_match(row: dict[str, Any], wanted_nodes: Sequence[str]) -> bool:
    nodes = compact_nodes(row)
    wanted = [str(x).strip() for x in wanted_nodes if str(x).strip()]
    if not wanted or len(wanted) > len(nodes):
        return False
    for row_node, wanted_node in zip(nodes, wanted, strict=False):
        if not endpoint_matches(row_node, wanted_node):
            return False
    return True


def match_compact_paths(records: list[dict[str, Any]], specs: list[dict[str, Any]], exact_hop: bool = True) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in records:
        for spec in specs:
            rels = spec.get("relations", [])
            if not rels:
                continue
            if str(row.get("direction")) != str(spec.get("direction", "")):
                continue
            spec_q_entity = str(spec.get("q_entity", ""))
            if spec_q_entity and q_side_entity(row) != spec_q_entity:
                continue
            if not relation_prefix_match(row, rels, exact_hop):
                continue
            if spec.get("open_relation_prefix") and spec_q_entity and not node_prefix_match(row, spec.get("nodes", []) or []):
                continue
            endpoint = spec.get("endpoint", "")
            if endpoint and not endpoint_matches(seed_endpoint(row), str(endpoint)):
                continue
            out.append(row)
    return dedupe_paths(out)


def materialize_full_node_paths(
    specs: list[dict[str, Any]],
    forward_adj: dict[str, list[tuple[str, str]]],
    backward_adj: dict[str, list[tuple[str, str]]],
    triple_scores: dict[tuple[str, str, str], float],
    relation_scores: dict[str, float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    def add_rows(frontier: list[tuple[list[str], list[str], float]], spec: dict[str, Any], requested_hop: int) -> None:
        direction = str(spec.get("direction", ""))
        q_entity = str(spec.get("q_entity", ""))
        for nodes, path_rels, score in frontier:
            if not path_rels:
                continue
            endpoint = nodes[-1]
            if is_mid_or_cvt_node(endpoint) or not visible_node_values(endpoint):
                continue
            if direction == "forward":
                record_nodes = nodes
                record_rels = path_rels
            else:
                record_nodes = list(reversed(nodes))
                record_rels = list(reversed(path_rels))
            rows.append({
                "q_entity": q_entity,
                "direction": direction,
                "hop": len(path_rels),
                "nodes": record_nodes,
                "relations": record_rels,
                "rerank_score": score,
                "relation_score": max((as_float(relation_scores.get(rel, 0.0)) for rel in path_rels), default=0.0),
                "full_nodes_materialized": True,
                "materialized_prefix_hop": len(path_rels),
                "materialized_requested_hop": requested_hop,
            })

    for spec in specs:
        direction = str(spec.get("direction", ""))
        q_entity = str(spec.get("q_entity", ""))
        rels = [str(rel) for rel in spec.get("relations", []) or [] if str(rel)]
        wanted_endpoint = str(spec.get("endpoint", "")).strip()
        if direction not in {"forward", "backward"} or not q_entity or not rels:
            continue

        frontier: list[tuple[list[str], list[str], float]] = [([q_entity], [], 0.0)]
        best_frontier: list[tuple[list[str], list[str], float]] = []
        for hop_idx, rel in enumerate(rels):
            next_frontier: list[tuple[list[str], list[str], float]] = []
            for nodes, path_rels, score in frontier:
                current = nodes[-1]
                edges = forward_adj.get(current, []) if direction == "forward" else backward_adj.get(current, [])
                for edge_rel, next_node in edges:
                    if str(edge_rel) != rel or str(next_node) in nodes:
                        continue
                    if direction == "forward":
                        triple = (current, rel, str(next_node))
                    else:
                        triple = (str(next_node), rel, current)
                    next_frontier.append((
                        [*nodes, str(next_node)],
                        [*path_rels, rel],
                        max(score, as_float(triple_scores.get(triple, 0.0))),
                    ))
            if not next_frontier:
                break
            frontier = next_frontier
            best_frontier = next_frontier

        if not best_frontier:
            continue
        endpoint_matches_frontier = [
            item for item in best_frontier
            if wanted_endpoint and endpoint_matches(item[0][-1], wanted_endpoint)
        ]
        add_rows(endpoint_matches_frontier or best_frontier, spec, len(rels))
    return dedupe_paths(rows)


def top_materialized_relation_prefix_paths(
    specs: list[dict[str, Any]],
    forward_adj: dict[str, list[tuple[str, str]]],
    backward_adj: dict[str, list[tuple[str, str]]],
    triple_scores: dict[tuple[str, str, str], float],
    relation_scores: dict[str, float],
    limit: int,
    include_closed: bool = False,
) -> list[dict[str, Any]]:
    specs = [
        spec for spec in specs
        if spec.get("relations") and (include_closed or spec.get("open_relation_prefix"))
    ]
    if not specs:
        return []
    rows = materialize_full_node_paths(specs, forward_adj, backward_adj, triple_scores, relation_scores)
    rows = sorted(
        rows,
        key=lambda row: (
            -as_float(row.get("rerank_score", row.get("score", 0.0))),
            -as_float(row.get("relation_score", 0.0)),
            compact_reasoning_path_text(row),
        ),
    )
    return rows[: max(0, int(limit))]


def render_full_tree_unbounded(q_entities: Iterable[str], paths: list[dict[str, Any]], args: argparse.Namespace | None = None) -> tuple[str, bool, int, int]:
    raw_text = render_uncompressed_tree_for_q_entities(q_entities, paths, leaf_limit=0, full=True)
    if args is not None and str(getattr(args, "prefix_tree_compression", "compressed")) == "uncompressed":
        return raw_text, False, len(raw_text), len(raw_text)
    text = render_tree_for_q_entities(q_entities, paths, leaf_limit=0, full=True)
    return text, False, len(raw_text), len(text)


def record_triples(row: dict[str, Any]) -> list[tuple[str, str, str]]:
    nodes = [str(x) for x in row.get("nodes", [])]
    rels = [str(x) for x in row.get("relations", [])]
    if len(nodes) != len(rels) + 1:
        return []
    return [(nodes[idx], rel, nodes[idx + 1]) for idx, rel in enumerate(rels)]


def visible_node_values(node: str) -> list[str]:
    text = str(node).strip()
    if not text or is_hidden_endpoint(text):
        return []
    return split_answer_values(text) or [text]


def matching_explored_triples(
    triple: tuple[str, str, str],
    explored_triples: set[tuple[str, str, str]],
) -> list[tuple[str, str, str]]:
    heads = visible_node_values(triple[0])
    tails = visible_node_values(triple[2])
    relation = str(triple[1])
    return [(head, relation, tail) for head in heads for tail in tails if (head, relation, tail) in explored_triples]


def path_entity_values(nodes: Iterable[Any]) -> list[str]:
    values: list[str] = []
    for node in nodes:
        values.extend(visible_node_values(str(node)))
    return unique_in_order(values)


def contains_token_sequence(container: str, needle: str) -> bool:
    container_tokens = normalize_for_match(container).split()
    needle_tokens = normalize_for_match(needle).split()
    if not container_tokens or not needle_tokens or len(needle_tokens) > len(container_tokens):
        return False
    return any(container_tokens[idx: idx + len(needle_tokens)] == needle_tokens for idx in range(len(container_tokens) - len(needle_tokens) + 1))


def canonicalize_answer_from_path_entities(answer: str, path_entities: Iterable[str]) -> dict[str, Any]:
    raw_answer = str(answer).strip()
    normalized_answer = normalize_for_match(raw_answer)
    base = {
        "answer_canonicalized": False,
        "canonicalization_reason": "no_match",
        "raw_answer": raw_answer,
        "canonical_answer": raw_answer,
        "candidate_entities": [],
    }
    if not raw_answer or not normalized_answer:
        return base

    entities: list[str] = []
    for entity in path_entities:
        entity_text = str(entity).strip()
        if not entity_text or is_hidden_endpoint(entity_text):
            continue
        entities.append(entity_text)
    entities = unique_in_order(entities)

    exact = [entity for entity in entities if normalize_for_match(entity) == normalized_answer]
    if exact:
        canonical = exact[0]
        return {
            **base,
            "answer_canonicalized": canonical != raw_answer,
            "canonicalization_reason": "exact_path_entity",
            "canonical_answer": canonical,
            "candidate_entities": [canonical],
        }

    candidates = [
        entity
        for entity in entities
        if contains_token_sequence(entity, raw_answer) or contains_token_sequence(raw_answer, entity)
    ]
    candidates = unique_in_order(candidates)
    if len(candidates) == 1:
        canonical = candidates[0]
        return {
            **base,
            "answer_canonicalized": canonical != raw_answer,
            "canonicalization_reason": "unique_containment",
            "canonical_answer": canonical,
            "candidate_entities": candidates,
        }
    if len(candidates) > 1:
        return {**base, "canonicalization_reason": "ambiguous", "candidate_entities": candidates}
    return base


def endpoint_matches(row_endpoint: str, wanted_endpoint: str) -> bool:
    wanted_values = visible_node_values(wanted_endpoint)
    if not wanted_values:
        return True
    row_values = visible_node_values(row_endpoint)
    wanted_norm = {normalize_for_match(value) for value in wanted_values}
    row_norm = {normalize_for_match(value) for value in row_values}
    return bool(wanted_norm & row_norm)


def match_evidence_spec_to_explored(spec: dict[str, Any], explored_paths: list[dict[str, Any]], exact_hop: bool = True) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    rels = spec.get("relations", []) or []
    if not rels:
        return []
    for row in explored_paths:
        if str(row.get("direction")) != str(spec.get("direction", "")):
            continue
        spec_q_entity = str(spec.get("q_entity", ""))
        if spec_q_entity and q_side_entity(row) != spec_q_entity:
            continue
        if not relation_prefix_match(row, rels, exact_hop=exact_hop):
            continue
        if spec.get("open_relation_prefix") and spec_q_entity and not node_prefix_match(row, spec.get("nodes", []) or []):
            continue
        endpoint = str(spec.get("endpoint", "")).strip()
        if endpoint and not endpoint_matches(seed_endpoint(row), endpoint):
            continue
        matches.append(row)
    return dedupe_paths(matches)


def match_suffix_from_intermediate(spec: dict[str, Any], explored_paths: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rels = [str(rel) for rel in spec.get("relations", []) or [] if str(rel)]
    nodes = [str(node) for node in spec.get("nodes", []) or [] if str(node)]
    if not rels or not nodes:
        return []
    start_node = nodes[0]
    endpoint = str(spec.get("endpoint", "")).strip()
    matches: list[dict[str, Any]] = []
    for row in explored_paths:
        if str(row.get("direction")) != str(spec.get("direction", "")):
            continue
        row_nodes = compact_nodes(row)
        row_rels = agent_relations(row)
        for node_idx, row_node in enumerate(row_nodes):
            if not endpoint_matches(row_node, start_node):
                continue
            if row_rels[node_idx: node_idx + len(rels)] != rels:
                continue
            end_idx = node_idx + len(rels)
            if end_idx >= len(row_nodes):
                continue
            if endpoint and not endpoint_matches(row_nodes[end_idx], endpoint):
                continue
            matches.append(row)
    return dedupe_paths(matches)


def prefix_spec(spec: dict[str, Any], relation_count: int) -> dict[str, Any]:
    rels = list(spec.get("relations", []) or [])[:relation_count]
    original_rel_count = len(spec.get("relations", []) or [])
    nodes = [str(node) for node in spec.get("nodes", []) or []]
    out = dict(spec)
    out["relations"] = rels
    out["triples"] = list(spec.get("triples", []) or [])[:relation_count]
    if spec.get("compact_relation_chain") and relation_count < original_rel_count:
        out["nodes"] = nodes[:1]
        out["endpoint"] = ""
        out["open_relation_prefix"] = True
    elif len(nodes) >= relation_count + 1:
        out["nodes"] = nodes[: relation_count + 1]
        out["endpoint"] = "" if is_hidden_endpoint(nodes[relation_count]) else nodes[relation_count]
        out["open_relation_prefix"] = False
    else:
        out["nodes"] = nodes[:1]
        out["endpoint"] = ""
        out["open_relation_prefix"] = True
    out["partial_prefix"] = relation_count < original_rel_count
    return out


def match_mention_to_explored(raw_path: str, explored_paths: list[dict[str, Any]]) -> list[dict[str, Any]]:
    text = str(raw_path).strip()
    if not text or "->" in text or "<-" in text:
        return []
    matches: list[dict[str, Any]] = []
    if looks_like_relation_token(text):
        for row in explored_paths:
            if text in agent_relations(row):
                matches.append(row)
    else:
        for row in explored_paths:
            if any(endpoint_matches(node, text) for node in compact_nodes(row)):
                matches.append(row)
    return dedupe_paths(matches)


def validate_evidence_path(
    raw_path: str,
    explored_paths: list[dict[str, Any]],
    explored_triples: set[tuple[str, str, str]],
    materialized_paths: list[dict[str, Any]] | None = None,
    allow_partial_prefix: bool = False,
    allow_mentions: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    spec = parse_arrow_path(raw_path)
    if not spec:
        if allow_mentions:
            mention_matches = match_mention_to_explored(raw_path, explored_paths)
            if mention_matches:
                return {
                    "path": raw_path,
                    "mention": str(raw_path).strip(),
                    "matched_paths": mention_matches,
                    "matched_path_texts": [compact_reasoning_path_text(row) for row in mention_matches],
                    "endpoints": unique_in_order(value for row in mention_matches for value in visible_node_values(seed_endpoint(row))),
                    "entities": unique_in_order(value for row in mention_matches for value in path_entity_values(compact_nodes(row))),
                }, None
        return None, {"path": raw_path, "reason": "path_parse_failed"}

    if spec.get("mixed_direction"):
        matched_triples: list[tuple[str, str, str]] = []
        missing: list[str] = []
        for triple in spec.get("triples", []) or []:
            triples = matching_explored_triples(triple, explored_triples)
            if triples:
                matched_triples.extend(triples)
            else:
                missing.append(f"{triple[0]} | {triple[1]} | {triple[2]}")
        if spec.get("triples") and not missing:
            endpoint = str(spec.get("endpoint", "")).strip()
            return {
                "path": raw_path,
                "spec": spec,
                "matched_triples": matched_triples,
                "endpoints": visible_node_values(endpoint),
                "entities": path_entity_values(spec.get("nodes", []) or []),
            }, None
        return None, {"path": raw_path, "reason": "path_triple_not_explored", "missing_triples": missing}

    match_pool = explored_paths
    if materialized_paths:
        match_pool = dedupe_paths([*explored_paths, *materialized_paths])
    matches = match_evidence_spec_to_explored(spec, match_pool)
    if not matches:
        matches = match_suffix_from_intermediate(spec, match_pool)
    matched_spec = spec
    if not matches and allow_partial_prefix:
        rels = list(spec.get("relations", []) or [])
        for count in range(len(rels), 0, -1):
            candidate_spec = prefix_spec(spec, count)
            candidate_spec["nodes"] = [str(spec.get("q_entity", ""))]
            candidate_spec["endpoint"] = ""
            candidate_spec["open_relation_prefix"] = True
            matches = match_evidence_spec_to_explored(candidate_spec, match_pool)
            if not matches:
                matches = match_suffix_from_intermediate(candidate_spec, match_pool)
            if matches:
                matched_spec = candidate_spec
                break
    if matches:
        endpoints = unique_in_order(value for row in matches for value in visible_node_values(seed_endpoint(row)))
        entities = unique_in_order(value for row in matches for value in path_entity_values(compact_nodes(row)))
        matched_path_texts = [compact_reasoning_path_text(row) for row in matches]
        return {
            "path": raw_path,
            "spec": matched_spec,
            "matched_paths": matches,
            "matched_path_texts": matched_path_texts,
            "endpoints": endpoints,
            "entities": entities,
        }, None

    missing: list[str] = []
    matched_triples: list[tuple[str, str, str]] = []
    for triple in spec.get("triples", []) or []:
        triples = matching_explored_triples(triple, explored_triples)
        if triples:
            matched_triples.extend(triples)
        else:
            missing.append(f"{triple[0]} | {triple[1]} | {triple[2]}")
    if spec.get("triples") and not missing:
        endpoint = str(spec.get("endpoint", "")).strip()
        return {
            "path": raw_path,
            "spec": spec,
            "matched_triples": matched_triples,
            "endpoints": visible_node_values(endpoint),
            "entities": path_entity_values(spec.get("nodes", []) or []),
        }, None

    reason = "path_relation_chain_not_explored" if spec.get("compact_relation_chain") else "path_triple_not_explored"
    return None, {"path": raw_path, "reason": reason, "missing_triples": missing}


def split_mixed_direction_path(raw_path: str) -> list[str] | None:
    text = str(raw_path).strip()
    parts = [piece.strip() for piece in re.split(r"(->|<-)", text) if piece.strip()]
    if len(parts) < 3 or len(parts) % 2 != 1:
        return None
    arrows = parts[1::2]
    atoms = parts[0::2]
    if any(arrow not in {"->", "<-"} for arrow in arrows) or any(not atom for atom in atoms):
        return None
    if len(set(arrows)) == 1:
        spec = parse_arrow_path(text)
        if not spec:
            return None
        return [text]

    segments: list[str] = []
    group_start = 0
    while group_start < len(arrows):
        group_end = group_start
        direction = arrows[group_start]
        while group_end + 1 < len(arrows) and arrows[group_end + 1] == direction:
            group_end += 1

        segment_text = atoms[group_start]
        for arrow_idx in range(group_start, group_end + 1):
            segment_text += f"{arrows[arrow_idx]}{atoms[arrow_idx + 1]}"
        if looks_like_relation_token(atoms[group_start]):
            return None
        spec = parse_arrow_path(segment_text)
        if not spec:
            return None
        if spec.get("open_relation_prefix") and group_end + 1 < len(arrows):
            return None
        segments.append(segment_text)
        group_start = group_end + 1

    return segments


def build_arrow_path_segment(start_node: str, arrow: str, relations: Sequence[str], endpoint: str | None) -> str:
    text = str(start_node).strip()
    for relation in relations:
        text += f"{arrow}{relation}"
    if endpoint is not None:
        text += f"{arrow}{endpoint}"
    return text


def loose_path_segment_groups(raw_path: str) -> list[list[str]] | None:
    text = str(raw_path).strip()
    if not text:
        return None
    parts = [piece.strip() for piece in re.split(r"(->|<-)", text) if piece.strip()]
    if len(parts) < 3:
        return None
    if parts[0] in {"->", "<-"}:
        return [[text]] if parse_arrow_path(text) else None
    if len(parts) % 2 != 1:
        return None
    atoms = parts[0::2]
    arrows = parts[1::2]
    if any(arrow not in {"->", "<-"} for arrow in arrows) or any(not atom for atom in atoms):
        return None

    groups: list[list[str]] = []
    atom_idx = 0
    while atom_idx < len(atoms) - 1:
        start_node = atoms[atom_idx]
        if looks_like_relation_token(start_node):
            return None
        rel_idx = atom_idx + 1
        relations: list[str] = []
        while rel_idx < len(atoms) and looks_like_relation_token(atoms[rel_idx]):
            relations.append(atoms[rel_idx])
            rel_idx += 1
        if not relations:
            atom_idx += 1
            continue
        involved_arrows = arrows[atom_idx:rel_idx]
        if rel_idx >= len(atoms):
            segment = build_arrow_path_segment(start_node, involved_arrows[0], relations, None)
            if not parse_arrow_path(segment):
                return None
            groups.append([segment])
            break

        endpoint = atoms[rel_idx]
        if not endpoint or looks_like_relation_token(endpoint):
            return None
        if len(set(involved_arrows)) == 1:
            candidates = [build_arrow_path_segment(start_node, involved_arrows[0], relations, endpoint)]
        else:
            candidates = [
                build_arrow_path_segment(start_node, "->", relations, endpoint),
                build_arrow_path_segment(start_node, "<-", relations, endpoint),
            ]
        candidates = [candidate for candidate in candidates if parse_arrow_path(candidate)]
        if not candidates:
            return None
        groups.append(candidates)
        atom_idx = rel_idx
    return groups or None


def candidate_path_segment_groups(raw_path: str) -> list[list[str]] | None:
    segments = split_mixed_direction_path(raw_path)
    if segments:
        return [[segment] for segment in segments]
    return loose_path_segment_groups(raw_path)


def validate_answerable_paths(
    raw_path: str,
    explored_paths: list[dict[str, Any]],
    explored_triples: set[tuple[str, str, str]],
    materialized_paths: list[dict[str, Any]] | None,
) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    segment_groups = candidate_path_segment_groups(raw_path)
    if segment_groups is None:
        segment_groups = [[raw_path]]
    accepted_texts: list[str] = []
    accepted_records: list[dict[str, Any]] = []
    rejection_reasons: list[str] = []
    for segments in segment_groups:
        for segment in segments:
            accepted, rejected = validate_evidence_path(
                segment,
                explored_paths,
                explored_triples,
                materialized_paths,
                allow_partial_prefix=True,
                allow_mentions=True,
            )
            if accepted is not None:
                accepted_texts.extend(accepted.get("matched_path_texts") or [segment])
                accepted_records.extend(accepted.get("matched_paths") or [])
            else:
                rejection_reasons.append(str((rejected or {}).get("reason", "path_validation_failed")))
    return unique_in_order(accepted_texts), dedupe_paths(accepted_records), rejection_reasons


def validate_expansion_path(
    raw_path: str,
    status: str,
    explored_paths: list[dict[str, Any]],
    explored_triples: set[tuple[str, str, str]],
    materialized_paths: list[dict[str, Any]] | None,
) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    if parse_arrow_path(raw_path) is None and split_mixed_direction_path(raw_path) is None:
        return [], [], ["path_parse_failed"]
    spec = parse_arrow_path(raw_path)
    prefix_direction = ""
    if spec and not spec.get("mixed_direction"):
        segment_groups = [[raw_path]]
        prefix_direction = str(spec.get("direction", ""))
    else:
        segments = split_mixed_direction_path(raw_path)
        if not segments:
            return [], [], ["path_parse_failed"]
        first_spec = parse_arrow_path(segments[0])
        prefix_direction = str((first_spec or {}).get("direction", ""))
        segment_groups = [[segment] for segment in segments]
    accepted_texts: list[str] = []
    accepted_records: list[dict[str, Any]] = []
    rejection_reasons: list[str] = []
    for segments in segment_groups:
        for segment in segments:
            spec = parse_arrow_path(segment)
            if not spec or spec.get("mixed_direction") or spec.get("missing_q_entity") or not spec.get("q_entity") or not spec.get("relations"):
                rejection_reasons.append("path_parse_failed")
                continue
            if str(spec.get("direction", "")) != prefix_direction:
                rejection_reasons.append("path_direction_changed")
                continue
            accepted, rejected = validate_evidence_path(segment, explored_paths, explored_triples, materialized_paths, allow_partial_prefix=True)
            if accepted is None:
                rejection_reasons.append(str((rejected or {}).get("reason", "path_validation_failed")))
                continue
            accepted_texts.extend(accepted.get("matched_path_texts") or [segment])
            accepted_records.extend(accepted.get("matched_paths") or [])
    return unique_in_order(accepted_texts), dedupe_paths(accepted_records), [] if accepted_texts else rejection_reasons


def validate_controller_paths(
    status: str,
    raw_paths: list[str],
    explored_paths: list[dict[str, Any]],
    explored_triples: set[tuple[str, str, str]],
    materialized_paths: list[dict[str, Any]] | None,
) -> tuple[list[str], list[dict[str, Any]], list[str], list[str]]:
    accepted_paths: list[str] = []
    accepted_records: list[dict[str, Any]] = []
    rejected_paths: list[str] = []
    rejection_reasons: list[str] = []
    for raw_path in raw_paths:
        if status == "answerable":
            path_texts, path_records, reasons = validate_answerable_paths(raw_path, explored_paths, explored_triples, materialized_paths)
        else:
            path_texts, path_records, reasons = validate_expansion_path(raw_path, status, explored_paths, explored_triples, materialized_paths)
        if path_texts:
            accepted_paths.extend(path_texts)
            accepted_records.extend(path_records)
        else:
            rejected_paths.append(raw_path)
        rejection_reasons.extend(reasons)
    return unique_in_order(accepted_paths), dedupe_paths(accepted_records), rejected_paths, rejection_reasons


def normalize_controller_result_paths(
    parsed: dict[str, Any],
    explored_paths: list[dict[str, Any]],
    materialized_paths: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    status = str(parsed.get("status", ""))
    results = parsed.get("results", [])
    explored_triples = {
        triple
        for row in explored_paths
        for triple in record_triples(row)
    }
    report: dict[str, Any] = {
        "path_validation_status": "accepted",
        "path_validation_retryable": False,
        "accepted_result_count": 0,
        "accepted_path_count": 0,
        "rejected_result_count": 0,
        "rejected_path_count": 0,
        "rejected_paths": [],
        "rejection_reasons": [],
    }

    if status == "pruned" and not results:
        return {"status": status, "results": []}, report
    if not isinstance(results, list):
        report["path_validation_status"] = "path_validation_failed"
        report["path_validation_retryable"] = True
        report["rejection_reasons"].append("invalid_results_schema")
        return None, report

    accepted_results: list[dict[str, Any]] = []
    rejected_paths: list[str] = []
    rejection_reasons: list[str] = []

    for item in results:
        if not isinstance(item, dict):
            continue
        raw_paths = [str(path).strip() for path in item.get("paths", []) or [] if str(path).strip()]
        accepted_paths, accepted_records, item_rejected_paths, item_rejection_reasons = validate_controller_paths(status, raw_paths, explored_paths, explored_triples, materialized_paths)
        rejected_paths.extend(item_rejected_paths)
        rejection_reasons.extend(item_rejection_reasons)
        if status != "answerable" and not accepted_paths:
            report["rejected_result_count"] += 1
            continue
        next_item = dict(item)
        next_item["paths"] = raw_paths
        if accepted_paths:
            next_item["validated_paths"] = accepted_paths
        elif status == "answerable":
            next_item["path_validation_failed"] = bool(raw_paths)
        if accepted_records:
            next_item["validated_path_records"] = accepted_records
        accepted_results.append(next_item)

    report["accepted_result_count"] = len(accepted_results)
    report["accepted_path_count"] = sum(len(item.get("validated_paths") or []) for item in accepted_results)
    report["rejected_path_count"] = len(rejected_paths)
    report["rejected_paths"] = rejected_paths
    report["rejection_reasons"] = rejection_reasons
    if rejected_paths:
        report["path_validation_status"] = "partial" if report["accepted_path_count"] else "path_validation_failed"
    if status == "answerable":
        report["path_validation_retryable"] = False
        return {"status": status, "results": accepted_results}, report
    if status in {"expand", "expand_hidden", "pruned"}:
        report["path_validation_retryable"] = False
        return {"status": status, "results": accepted_results}, report
    if not accepted_results and status != "pruned":
        report["path_validation_status"] = "path_validation_failed"
        report["path_validation_retryable"] = True
        return None, report
    return {"status": status, "results": accepted_results}, report


def choose_seed_paths(
    parsed: dict[str, Any],
    frontier_paths: list[dict[str, Any]],
    explored_paths: list[dict[str, Any]],
    limit: int,
    question: str,
    reranker: RerankerModel | RuntimeScoreModel | None,
    relation_text_strategy: str,
    relation_map: dict[str, str],
    batch_size: int,
    stage_stats: dict[str, Any] | None = None,
    materialized_paths: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    validated_records = validated_records_from_parsed(parsed)
    specs = compact_specs_from_parsed(parsed, allow_loose_segments=False)
    if parsed.get("status") == "pruned":
        return []
    pools = [frontier_paths, explored_paths]
    if materialized_paths:
        pools.insert(0, materialized_paths)
    if not specs:
        return select_scored_context_paths(question, validated_records, limit, reranker, relation_text_strategy, relation_map, batch_size, stage_stats)
    for pool in pools:
        matches = match_compact_paths(pool, specs, exact_hop=True)
        combined = dedupe_paths(validated_records + matches)
        if combined:
            return select_scored_context_paths(question, combined, limit, reranker, relation_text_strategy, relation_map, batch_size, stage_stats)
    for pool in pools:
        matches = match_compact_paths(pool, specs, exact_hop=False)
        combined = dedupe_paths(validated_records + matches)
        if combined:
            return select_scored_context_paths(question, combined, limit, reranker, relation_text_strategy, relation_map, batch_size, stage_stats)
    return select_scored_context_paths(question, validated_records, limit, reranker, relation_text_strategy, relation_map, batch_size, stage_stats)


def expandable_seed_paths(
    rows: Iterable[dict[str, Any]],
    max_depth: int,
    expanded_seed_keys: set[str],
    limit: int = 0,
    forward_adj: dict[str, list[tuple[str, str]]] | None = None,
    backward_adj: dict[str, list[tuple[str, str]]] | None = None,
) -> list[dict[str, Any]]:
    selected = [
        row
        for row in rows
        if len(agent_relations(row)) < max_depth
        and compact_reasoning_path_text(row) not in expanded_seed_keys
        and (
            forward_adj is None
            or backward_adj is None
            or bool(expand_one(row, forward_adj, backward_adj))
        )
    ]
    return selected[:limit] if limit > 0 else selected


def controller_round_limit_reached(
    policy: str,
    round_idx: int,
    max_rounds: int,
    explored_paths: list[dict[str, Any]],
    max_depth: int,
) -> bool:
    return round_idx >= max_rounds or (
        policy == "legacy" and max_record_hop(explored_paths) >= max_depth
    )


# -----------------------------
# OpenAI-compatible client
# -----------------------------

def infer_llm_provider(api_base: str, model_name: str, provider: str) -> str:
    if provider != "auto":
        return provider
    text = f"{api_base} {model_name}".lower()
    if "deepseek" in text:
        return "deepseek"
    if "dashscope" in text or "aliyuncs" in text:
        return "qwen_dashscope"
    if "qwen" in text:
        return "qwen_vllm"
    return "openai"


def effective_response_format(provider: str, requested: str) -> str:
    if requested != "auto":
        return requested
    if provider == "openai":
        return "json_schema"
    if provider in {"deepseek", "qwen_dashscope"}:
        return "json_object"
    return "none"


def response_format_payload(response_format: str, schema: dict[str, Any]) -> dict[str, Any] | None:
    if response_format == "json_object":
        return {"type": "json_object"}
    if response_format == "json_schema":
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "kgqa_controller",
                "strict": True,
                "schema": schema,
            },
        }
    return None


def extra_body_payload(provider: str, thinking_mode: str) -> dict[str, Any] | None:
    if thinking_mode == "default":
        return None
    enabled = thinking_mode == "enabled"
    if provider == "deepseek":
        return {"thinking": {"type": thinking_mode}}
    if provider == "qwen_vllm":
        return {"chat_template_kwargs": {"enable_thinking": enabled}}
    if provider == "qwen_dashscope":
        return {"enable_thinking": enabled}
    return None


def response_schema_for_stage(stage: str) -> dict[str, Any]:
    return FINAL_SR_SCHEMA if stage.startswith(("final_answer", "fallback_answer", "terminal_knowledge_answer")) else CONTROLLER_SCHEMA


def build_chat_kwargs(messages: list[dict[str, str]], args: argparse.Namespace, stage: str) -> dict[str, Any]:
    provider = getattr(args, "effective_llm_provider", infer_llm_provider(args.openai_api_base, args.model_name, args.llm_provider))
    response_format = getattr(args, "effective_response_format", effective_response_format(provider, args.response_format))
    temperature = args.temperature
    if stage == "terminal_knowledge_answer":
        temperature = float(getattr(args, "terminal_knowledge_temperature", temperature))

    kwargs: dict[str, Any] = {
        "model": args.model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": args.max_tokens,
    }

    rf = response_format_payload(response_format, response_schema_for_stage(stage))
    if rf is not None:
        kwargs["response_format"] = rf

    extra_body = extra_body_payload(provider, args.llm_thinking_mode)
    if extra_body is not None:
        kwargs["extra_body"] = extra_body

    if provider == "deepseek" and args.llm_thinking_mode == "enabled":
        kwargs["reasoning_effort"] = args.reasoning_effort

    return kwargs


def message_chars(messages: list[dict[str, str]]) -> int:
    return sum(len(str(message.get("content", ""))) for message in messages)


def compact_prompt_for_trace(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    for message in reversed(messages):
        if message.get("role") == "user":
            return [{"role": "user", "content": str(message.get("content", ""))}]
    return []


def api_error_body(error: APIStatusError, limit: int = 4000) -> str:
    try:
        text = error.response.text
    except Exception:
        text = str(error)
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n...[truncated {len(text) - limit} chars]"


def chat_or_empty(client: OpenAI | None, messages: list[dict[str, str]], args: argparse.Namespace, stage: str, calls: list[dict[str, Any]]) -> str:
    if args.dry_run or client is None:
        return ""

    prompt_chars = message_chars(messages)
    retry_count = 0
    retry_sleeps = [2, 5, 10, 30, 60]
    while True:
        started = time.monotonic()
        try:
            request_kwargs = build_chat_kwargs(messages, args, stage)
            request_seed = int(getattr(args, "request_seed", -1) or -1)
            if request_seed >= 0:
                request_kwargs["seed"] = request_seed + int(
                    getattr(args, "_request_seed_offset", len(calls)) or 0
                )
            response = client.chat.completions.create(**request_kwargs)
            break
        except APITimeoutError:
            sleep_s = retry_sleeps[min(retry_count, len(retry_sleeps) - 1)]
            retry_count += 1
            elapsed = time.monotonic() - started
            print(f"[LLM_TIMEOUT] retry stage={stage} attempt={retry_count} elapsed={elapsed:.1f}s sleep={sleep_s}s", flush=True)
            time.sleep(sleep_s)
        except APIConnectionError as exc:
            print(f"[LLM_CONNECTION_ABORT] stage={stage} error={exc}", flush=True)
            raise
        except APIStatusError as exc:
            status_code = int(getattr(exc, "status_code", 0) or 0)
            body = api_error_body(exc)
            print(
                f"[LLM_STATUS_ABORT] stage={stage} status={status_code} body_begin\n"
                f"{body}\n"
                f"[LLM_STATUS_ABORT] stage={stage} status={status_code} body_end",
                flush=True,
            )
            raise
    payload = response.model_dump()
    choice = response.choices[0]
    content = str(choice.message.content or "").strip()
    usage = payload.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or prompt_tokens + completion_tokens)
    calls.append({
        "stage": stage,
        "prompt_chars": prompt_chars,
        "finish_reason": choice.finish_reason or "",
        "model": payload.get("model", args.model_name),
        "provider": getattr(args, "effective_llm_provider", ""),
        "response_format": getattr(args, "effective_response_format", ""),
        "request_seed": request_kwargs.get("seed"),
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
        "elapsed_seconds": time.monotonic() - started,
    })
    return content


def llm_call_summary(calls: list[dict[str, Any]]) -> dict[str, Any]:
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    elapsed = 0.0
    for call in calls:
        usage = call.get("usage") or {}
        call_prompt_tokens = int(usage.get("prompt_tokens") or call.get("prompt_tokens") or 0)
        call_completion_tokens = int(usage.get("completion_tokens") or call.get("completion_tokens") or 0)
        call_total_tokens = int(usage.get("total_tokens") or call.get("total_tokens") or call_prompt_tokens + call_completion_tokens)
        call_elapsed = as_float(call.get("elapsed_seconds", 0.0))
        prompt_tokens += call_prompt_tokens
        completion_tokens += call_completion_tokens
        total_tokens += call_total_tokens
        elapsed += call_elapsed
    return {
        "llm_call_count": len(calls),
        "llm_elapsed_seconds": elapsed,
        "llm_prompt_tokens": prompt_tokens,
        "llm_completion_tokens": completion_tokens,
        "llm_total_tokens": total_tokens,
    }


# -----------------------------
# Finalization and evaluation helpers
# -----------------------------

def corrected_prediction_hits(
    prediction: list[str],
    answers: list[str],
    question: str = "",
) -> tuple[float, float]:
    predictions = corrected_normalize_predictions(prediction)
    normalized_answers = corrected_normalize_answers(answers, question)
    double_check = any(keyword in question.lower() for keyword in DATE_QUESTION_KEYWORDS)
    return (
        eval_hit(predictions, normalized_answers, double_check),
        eval_hit_any(predictions, normalized_answers, double_check),
    )


def prediction_hit(prediction: list[str], answers: list[str], question: str = "") -> float:
    """Backward-compatible HitAny using the corrected evaluator's exact semantics."""
    return corrected_prediction_hits(prediction, answers, question)[1]


def validated_records_from_parsed(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in parsed.get("results", []) or []:
        if not isinstance(item, dict):
            continue
        records = item.get("validated_path_records") or []
        if isinstance(records, list):
            rows.extend(row for row in records if isinstance(row, dict))
    return dedupe_paths(rows)


def render_flat_evidence_context(paths: list[dict[str, Any]]) -> str:
    order: list[tuple[str, Any]] = []
    groups: dict[tuple[str, tuple[str, ...], tuple[str, ...]], list[str]] = {}
    fallback_lines: set[str] = set()
    for row in paths:
        arrow = "->" if str(row.get("direction")) == "forward" else "<-"
        nodes = compact_nodes(row)
        rels = agent_relations(row)
        if rels and len(nodes) == len(rels) + 1:
            key = (arrow, tuple(nodes[:-1]), tuple(rels))
            if key not in groups:
                groups[key] = []
                order.append(("group", key))
            tail = nodes[-1]
            if tail and tail not in groups[key]:
                groups[key].append(tail)
            continue
        text = compact_reasoning_path_text(row)
        if text and text not in fallback_lines:
            fallback_lines.add(text)
            order.append(("line", text))

    lines: list[str] = []
    for kind, value in order:
        if kind == "line":
            lines.append(str(value))
            continue
        arrow, prefix_nodes, rels = value
        tails = groups.get(value, [])
        if not prefix_nodes or not tails:
            continue
        text = prefix_nodes[0]
        for rel, node in zip(rels[:-1], prefix_nodes[1:], strict=True):
            text += f"{arrow}{rel}{arrow}{node}"
        text += f"{arrow}{rels[-1]}{arrow}{'; '.join(tails)}"
        lines.append(text)
    return "\n".join(unique_in_order(lines))


def build_final_context(
    explored_paths: list[dict[str, Any]],
    parsed: dict[str, Any],
    args: argparse.Namespace,
    q_entities: list[str],
    question: str,
    reranker: RerankerModel | RuntimeScoreModel | None,
    relation_text_strategy: str,
    relation_map: dict[str, str],
    forward_adj: dict[str, list[dict[str, Any]]] | None = None,
    backward_adj: dict[str, list[dict[str, Any]]] | None = None,
    relation_scores: dict[str, float] | None = None,
    max_depth: int = 0,
    grouping: str = "relation_prefix",
    stage_stats: dict[str, Any] | None = None,
) -> tuple[str, int, bool]:
    matches = validated_records_from_parsed(parsed)
    specs = compact_specs_from_parsed(parsed)
    if specs:
        loose_matches = match_compact_paths(explored_paths, specs, exact_hop=True)
        if not loose_matches:
            loose_matches = match_compact_paths(explored_paths, specs, exact_hop=False)
        matches = dedupe_paths(matches + loose_matches)
    matches = select_scored_context_paths(question, matches, args.matched_path_limit, reranker, relation_text_strategy, relation_map, args.reranker_batch_size, stage_stats)
    context_parts = []
    selected_evidence = render_flat_evidence_context(matches)
    if selected_evidence:
        context_parts.append("Selected Evidence Paths:\n" + selected_evidence)
    if matches and forward_adj is not None and backward_adj is not None and relation_scores is not None:
        expandable = [row for row in matches if not max_depth or len(agent_relations(row)) < max_depth]
        if args.next_hop_selection_mode == "relation_only":
            expansion_seeds = select_relation_scored_context_paths(expandable, relation_scores, 3)
        else:
            expansion_seeds = select_scored_context_paths(
                question,
                expandable,
                3,
                reranker,
                relation_text_strategy,
                relation_map,
                args.reranker_batch_size,
                stage_stats,
                selection_mode=args.next_hop_selection_mode,
                relation_scores=relation_scores,
            )
        if expansion_seeds:
            expanded, _stats = expand_and_select_hop(
                question,
                expansion_seeds,
                forward_adj,
                backward_adj,
                reranker,
                relation_text_strategy,
                relation_map,
                relation_scores,
                args.reranker_batch_size,
                args.second_hop_top_k,
                args.next_hop_selection_mode,
                EMPTY_INTERSECTION_FALLBACK,
                stage_stats=stage_stats,
                grouping=grouping,
                top_k_policy=top_k_policies_for_args(args)[1],
                min_k=int(getattr(args, "second_hop_min_k", 0) or 0),
                max_k=int(getattr(args, "second_hop_max_k", 0) or 0),
                score_gap_ratio=score_gap_ratios_for_args(args)[1],
            )
            if expanded:
                expansion_tree = render_extension_windows(expansion_seeds, dedupe_paths(expanded), LEAF_PREVIEW_LIMIT)
                if expansion_tree:
                    context_parts.append("One-hop Evidence Expansion:\n" + expansion_tree)
    alternative_limit = max(0, int(getattr(args, "final_alternative_path_limit", FINAL_ALTERNATIVE_PATH_LIMIT) or 0))
    if alternative_limit:
        match_keys = {path_key(row) for row in matches}
        alternative_pool = [row for row in explored_paths if path_key(row) not in match_keys]
        if str(getattr(args, "next_hop_selection_mode", "union")) == "relation_only":
            alternatives = select_relation_scored_context_paths(alternative_pool, relation_scores, alternative_limit)
        else:
            alternatives = select_context_paths(alternative_pool, alternative_limit)
        alternative_evidence = render_flat_evidence_context(alternatives)
        if alternative_evidence:
            context_parts.append("Alternative High-Scoring Evidence Paths:\n" + alternative_evidence)
    path_context = "\n\n".join(part for part in context_parts if part)
    truncated = False
    budget = context_char_budget(args)
    if len(path_context) > budget:
        path_context = trim_text_to_budget(path_context, budget)
        truncated = True
    return path_context, len(matches), truncated


def rerank_totals(stage_stats: dict[str, dict[str, Any]]) -> dict[str, Any]:
    totals = rerank_stats_template()
    for stats in stage_stats.values():
        totals["rerank_call_count"] += int(stats.get("rerank_call_count", 0))
        totals["rerank_candidate_count"] += int(stats.get("rerank_candidate_count", 0))
        totals["rerank_elapsed_seconds"] += as_float(stats.get("rerank_elapsed_seconds", 0.0))
        totals["rerank_short_circuit_count"] += int(stats.get("rerank_short_circuit_count", 0))
    return {
        "rerank_total_call_count": totals["rerank_call_count"],
        "rerank_total_candidate_count": totals["rerank_candidate_count"],
        "rerank_total_elapsed_seconds": totals["rerank_elapsed_seconds"],
        "rerank_total_short_circuit_count": totals["rerank_short_circuit_count"],
    }


def selection_stats_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    source_counts = Counter(str(row.get("selection_source", "")) for row in rows if row.get("selection_source"))
    path_count = sum(int(row.get("path_count") or row.get("first_hop_path_count") or 0) for row in rows)
    selected_relation_count = sum(len(row.get("selected_relations") or []) for row in rows)
    selected_path_count = sum(int(row.get("selected_path_count") or row.get("selected_first_hop_entry_count") or 0) for row in rows)
    effective_ks = [int(row.get("effective_top_k") or 0) for row in rows]
    changed_count = sum(
        int(bool((row.get(channel) or {}).get("adaptive_changed")))
        for row in rows
        for channel in ("path_top_k_policy", "relation_top_k_policy")
    )
    return {
        "group_count": len(rows),
        "path_count": path_count,
        "selected_relation_count": selected_relation_count,
        "selected_path_count": selected_path_count,
        "effective_top_k_min": min(effective_ks, default=0),
        "effective_top_k_max": max(effective_ks, default=0),
        "effective_top_k_mean": sum(effective_ks) / len(effective_ks) if effective_ks else 0.0,
        "adaptive_channel_changed_count": changed_count,
        "rerank_skipped_count": sum(1 for row in rows if row.get("rerank_skipped")),
        "selection_source_counts": dict(source_counts),
    }


def uses_relation_only_path_scoring(args: argparse.Namespace) -> bool:
    return (
        str(getattr(args, "first_hop_selection_mode", "")) == "relation_only"
        and str(getattr(args, "next_hop_selection_mode", "")) == "relation_only"
    )


def compare_final_vs_initial(initial_hit: float, final_hit: float) -> str:
    if final_hit > initial_hit:
        return "better"
    if final_hit < initial_hit:
        return "worse"
    return "same"


def predictions_full_row(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "id", "question", "ground_truth", "hop",
        "controller_stop_reason", "controller_expansion_policy", "controller_seed_retry_count",
        "controller_status", "final_status",
        "controller_initial_prediction",
        "initial_prediction", "final_prediction",
        "final_prediction_before_reconciliation", "final_status_before_reconciliation", "final_reconciliation",
        "initial_source", "final_source",
        "initial_hit", "final_hit", "initial_hit_at_1", "final_hit_at_1", "final_vs_initial",
        "initial_path_count", "explored_path_count", "frontier_path_count", "matched_path_count",
        "first_hop_relation_count", "second_hop_path_count", "expansion_round_count",
        "question_entity_count", "top_k_policy", "top_k_policy_configured", "top_k_policy_guard_reason",
        "first_hop_top_k_policy", "later_hop_top_k_policy",
        "first_hop_score_gap_ratio", "later_hop_score_gap_ratio",
        "first_hop_selection_stats", "second_hop_selection_stats", "extension_selection_stats",
        "fallback_used", "fallback_trigger", "first_hop_recovery_used", "elapsed_seconds",
        "json_invalid_count", "json_max_fallback_count",
        "path_invalid_count", "path_parse_failed_count", "failed_paths",
        "tree_raw_chars", "tree_rendered_chars", "tree_compression_ratio", "tree_render_stage_stats",
        "context_truncated", "context_truncated_count",
        "llm_call_count", "llm_elapsed_seconds", "llm_prompt_tokens", "llm_completion_tokens", "llm_total_tokens",
        "llm_calls", "expansion_rounds",
        "rerank_stage_stats", "rerank_total_call_count", "rerank_total_candidate_count", "rerank_total_elapsed_seconds", "rerank_total_short_circuit_count",
        "embedding_relation_score_count", "embedding_path_score_count",
        "runtime_relation_score_added_count", "runtime_path_score_added_count",
    ]
    out = {k: row.get(k) for k in keys}
    out["controller_status"] = (row.get("controller_result") or {}).get("status", "")
    out["final_status"] = (row.get("final_sr_result") or {}).get("status", "")
    return out


# -----------------------------
# Per-sample controller
# -----------------------------

def materialize_first_hop(
    q_entities: list[str],
    selected_entries: list[dict[str, Any]],
    forward_adj: dict[str, list[tuple[str, str]]],
    backward_adj: dict[str, list[tuple[str, str]]],
    triple_scores: dict[tuple[str, str, str], float],
    relation_scores: dict[str, float],
) -> list[dict[str, Any]]:
    paths: list[dict[str, Any]] = []
    for q in q_entities:
        for direction in ["forward", "backward"]:
            rels = {str(e["relation"]) for e in selected_entries if e["q_entity"] == q and e["direction"] == direction}
            paths.extend(one_hop_records(q, direction, rels, forward_adj, backward_adj, triple_scores, relation_scores))
    return dedupe_paths(paths)


def build_first_hop_recovery(
    sample: dict[str, Any],
    q_entities: list[str],
    previous_entries: list[dict[str, Any]],
    forward_adj: dict[str, list[tuple[str, str]]],
    backward_adj: dict[str, list[tuple[str, str]]],
    triple_scores: dict[tuple[str, str, str], float],
    relation_scores: dict[str, float],
    reranker: RerankerModel | RuntimeScoreModel | None,
    relation_text_strategy: str,
    relation_map: dict[str, str],
    args: argparse.Namespace,
    stage_stats: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    excluded = {
        (str(e.get("q_entity", "")), str(e.get("direction", "")), str(e.get("relation", "")))
        for e in previous_entries
        if e.get("q_entity") and e.get("direction") and e.get("relation")
    }
    grouping = str(getattr(args, "next_hop_grouping", "relation_prefix") or "relation_prefix")
    entries, first_stats = select_first_hop_entries(
        q_entities,
        forward_adj,
        backward_adj,
        triple_scores,
        relation_scores,
        args.first_hop_top_k,
        args.first_hop_selection_mode,
        EMPTY_INTERSECTION_FALLBACK,
        excluded,
        top_k_policies_for_args(args)[0],
        int(getattr(args, "first_hop_min_k", 0) or 0),
        int(getattr(args, "first_hop_max_k", 0) or 0),
        score_gap_ratios_for_args(args)[0],
    )
    first = materialize_first_hop(q_entities, entries, forward_adj, backward_adj, triple_scores, relation_scores)
    second, second_stats = expand_and_select_hop(
        sample["question"],
        first,
        forward_adj,
        backward_adj,
        reranker,
        relation_text_strategy,
        relation_map,
        relation_scores,
        args.reranker_batch_size,
        args.second_hop_top_k,
        args.next_hop_selection_mode,
        EMPTY_INTERSECTION_FALLBACK,
        stage_stats=stage_stats,
        grouping=grouping,
        top_k_policy=top_k_policies_for_args(args)[1],
        min_k=int(getattr(args, "second_hop_min_k", 0) or 0),
        max_k=int(getattr(args, "second_hop_max_k", 0) or 0),
        score_gap_ratio=score_gap_ratios_for_args(args)[1],
    )
    paths = dedupe_paths([*first, *second])
    return paths, (second or first), [*first_stats, *second_stats]


def call_llm_until_parsed(
    client: OpenAI | None,
    messages: list[dict[str, str]],
    args: argparse.Namespace,
    stage: str,
    allowed_statuses: set[str],
    calls: list[dict[str, Any]],
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    if args.dry_run:
        return "", {"status": "dry_run", "results": []}, {"json_invalid_count": 0, "json_max_fallback": False}

    attempt_calls: list[dict[str, Any]] = []
    args._request_seed_offset = len(calls)
    raw = chat_or_empty(client, messages, args, stage, attempt_calls)
    parsed = parse_llm_payload(raw, allowed_statuses)
    if parsed is not None:
        for call in attempt_calls:
            call["parse_status"] = "accepted"
        calls.extend(attempt_calls)
        return raw, parsed, {"json_invalid_count": 0, "json_max_fallback": False}

    failure = llm_parse_failure(raw, allowed_statuses)
    recovered = parse_partial_llm_payload(raw, allowed_statuses)
    if recovered is not None:
        for call in attempt_calls:
            call["parse_status"] = "partial_json_recovered"
        calls.extend(attempt_calls)
        print(
            f"[LLM_PARTIAL_JSON_RECOVERED] stage={stage} results={len(recovered.get('results') or [])}",
            flush=True,
        )
        return raw, recovered, {
            "json_invalid_count": 0,
            "json_max_fallback": False,
            "partial_json_recovered": True,
            "last_parse_failure": failure,
        }
    print(f"[LLM_PARSE_FALLBACK] stage={stage} reason={failure.get('reason', '')}", flush=True)
    for call in attempt_calls:
        call["parse_status"] = "json_invalid"
    return raw, {"status": "json_invalid", "results": []}, {
        "json_invalid_count": 1,
        "json_max_fallback": True,
        "fallback_trigger": "json_max_retries",
        "last_parse_failure": failure,
        "failed_calls": attempt_calls,
    }


def run_controller_on_tree(tree_text: str, sample: dict[str, Any], args: argparse.Namespace, client: OpenAI | None, calls: list[dict[str, Any]], stage: str) -> tuple[dict[str, Any], dict[str, Any]]:
    prompt = build_reasoning_prompt(
        sample["question"],
        tree_text,
        max_frontiers=args.max_expansion_seeds,
        stage=stage,
        example_count=int(getattr(args, "icl_example_count", 0) or 0),
    )
    raw, parsed, parse_report = call_llm_until_parsed(client, prompt, args, stage, ALLOWED_STATUS, calls)
    calls.extend(parse_report.pop("failed_calls", []) or [])
    trace = {"stage": stage, "prompt": compact_prompt_for_trace(prompt), "raw": raw, "status": parsed.get("status", ""), "json_parse": parse_report}
    return trace, parsed


def run_controller_on_tree_with_path_validation(
    tree_text: str,
    sample: dict[str, Any],
    args: argparse.Namespace,
    client: OpenAI | None,
    calls: list[dict[str, Any]],
    stage: str,
    explored_paths: list[dict[str, Any]],
    forward_adj: dict[str, list[tuple[str, str]]] | None = None,
    backward_adj: dict[str, list[tuple[str, str]]] | None = None,
    triple_scores: dict[tuple[str, str, str], float] | None = None,
    relation_scores: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    accepted_calls: list[dict[str, Any]] = []
    trace, parsed = run_controller_on_tree(tree_text, sample, args, client, accepted_calls, stage)
    parse_report = trace.get("json_parse") or {}
    json_invalid_count = int(parse_report.get("json_invalid_count") or 0)
    json_max_fallback = bool(parse_report.get("json_max_fallback"))
    if parsed.get("status") == "json_invalid":
        calls.extend(accepted_calls)
        trace["path_validation_status"] = "json_invalid_fallback"
        report = {
            "path_validation_status": "json_invalid_fallback",
            "path_validation_retryable": False,
            "fallback_triggered": True,
            "fallback_trigger": "json_max_retries",
            "json_invalid_count": json_invalid_count,
            "json_max_fallback": True,
            "rejected_paths": [],
            "rejection_reasons": ["json_invalid"],
        }
        return trace, {"status": "json_invalid", "results": []}, report

    materialized_paths = top_materialized_relation_prefix_paths(
        compact_specs_from_parsed(parsed, allow_loose_segments=str(parsed.get("status", "")) == "answerable"),
        forward_adj or {},
        backward_adj or {},
        triple_scores or {},
        relation_scores or {},
        int(getattr(args, "max_expansion_seeds", 3)),
        include_closed=str(parsed.get("status", "")) != "answerable",
    )
    validation_pool = dedupe_paths([*explored_paths, *materialized_paths])
    validated, validation_report = normalize_controller_result_paths(parsed, validation_pool, materialized_paths)
    if validated is None:
        validated = {"status": str(parsed.get("status", "")), "results": []}
    validation_report["materialized_path_count"] = len(materialized_paths)
    validation_report["json_invalid_count"] = json_invalid_count
    validation_report["json_max_fallback"] = json_max_fallback
    if materialized_paths:
        validation_report["materialized_path_records"] = materialized_paths
        validation_report["materialized_paths"] = [compact_reasoning_path_text(row) for row in materialized_paths]
    trace["path_validation"] = validation_report
    trace["path_validation_attempt"] = 1
    trace["path_validation_status"] = validation_report.get("path_validation_status", "accepted")
    trace["path_validation_retryable"] = False
    calls.extend(accepted_calls)
    return trace, validated, validation_report


def process_sample(
    sample: dict[str, Any],
    simple_row: dict[str, Any],
    score_row: dict[str, Any],
    reranker: RerankerModel | None,
    relation_text_strategy: str,
    relation_map: dict[str, str],
    args: argparse.Namespace,
    client: OpenAI | None,
    runtime_scorer: RuntimeScoreModel | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    calls: list[dict[str, Any]] = []
    rerank_stage_stats: dict[str, dict[str, Any]] = defaultdict(rerank_stats_template)
    path_scorer: RerankerModel | RuntimeScoreModel | None = runtime_scorer if runtime_scorer is not None else reranker
    if path_scorer is None and not uses_relation_only_path_scoring(args):
        raise ValueError("process_sample requires a runtime_scorer or reranker for path scoring")
    try:
        setattr(path_scorer, "_path_score_cache", {})
    except AttributeError:
        pass
    forward_adj, backward_adj = graph_adjacency(sample)
    q_entities = [str(x) for x in sample.get("q_entity", [])]
    max_depth = int(args.max_depth) if args.max_depth > 0 else int(MAX_HOP_BY_DATASET.get(args.dataset_name, 4))
    grouping = str(getattr(args, "next_hop_grouping", "relation_prefix") or "relation_prefix")
    if runtime_scorer is not None:
        before_relation_count = len(score_row.get("relation_scores") or {})
        before_path_count = len(score_row.get("triple_scores") or {})
        score_source = str(score_row.get("score_source", "rerank_scores"))
        score_row = complete_runtime_scores(
            sample["question"],
            q_entities,
            forward_adj,
            backward_adj,
            score_row,
            runtime_scorer,
            relation_text_strategy,
            relation_map,
        )
        score_row["score_source"] = score_source
        score_row["runtime_relation_score_added_count"] = max(0, len(score_row.get("relation_scores") or {}) - before_relation_count)
        score_row["runtime_path_score_added_count"] = max(0, len(score_row.get("triple_scores") or {}) - before_path_count)
    relation_scores = score_row["relation_scores"]
    triple_scores = score_row["triple_scores"]
    triple_items = score_row.get("triple_score_items", [])
    first_hop_top_k_policy, later_hop_top_k_policy, top_k_policy_guard_reason = top_k_policies_for_args(args)
    first_hop_gap_ratio, later_hop_gap_ratio = score_gap_ratios_for_args(args)
    effective_top_k_policy = (
        first_hop_top_k_policy
        if first_hop_top_k_policy == later_hop_top_k_policy
        else f"first={first_hop_top_k_policy},later={later_hop_top_k_policy}"
    )

    first_entries, first_stats = select_first_hop_entries(
        q_entities,
        forward_adj,
        backward_adj,
        triple_scores,
        relation_scores,
        args.first_hop_top_k,
        args.first_hop_selection_mode,
        EMPTY_INTERSECTION_FALLBACK,
        top_k_policy=first_hop_top_k_policy,
        min_k=int(getattr(args, "first_hop_min_k", 0) or 0),
        max_k=int(getattr(args, "first_hop_max_k", 0) or 0),
        score_gap_ratio=first_hop_gap_ratio,
    )
    first_hop = materialize_first_hop(q_entities, first_entries, forward_adj, backward_adj, triple_scores, relation_scores)
    initial_lookahead_hops = int(getattr(args, "initial_lookahead_hops", 2) or 2)
    if initial_lookahead_hops >= 2:
        second_hop, second_stats = expand_and_select_hop(
            sample["question"],
            first_hop,
            forward_adj,
            backward_adj,
            path_scorer,
            relation_text_strategy,
            relation_map,
            relation_scores,
            args.reranker_batch_size,
            args.second_hop_top_k,
            args.next_hop_selection_mode,
            EMPTY_INTERSECTION_FALLBACK,
            grouping=grouping,
            stage_stats=rerank_stage_stats["initial_second_hop"],
            top_k_policy=later_hop_top_k_policy,
            min_k=int(getattr(args, "second_hop_min_k", 0) or 0),
            max_k=int(getattr(args, "second_hop_max_k", 0) or 0),
            score_gap_ratio=later_hop_gap_ratio,
        )
    else:
        second_hop, second_stats = [], []
    initial_paths = dedupe_paths([*first_hop, *second_hop])
    frontier_paths = second_hop or first_hop
    explored_paths = list(initial_paths)
    context_truncated_count = 0
    tree_render_stage_stats: dict[str, dict[str, Any]] = defaultdict(tree_render_stats_template)

    def record_tree_render(stage: str, raw_tree_chars: int, rendered_tree_chars: int) -> None:
        add_tree_render_stats(tree_render_stage_stats[stage], raw_tree_chars, rendered_tree_chars)

    initial_tree, truncated, raw_tree_chars, rendered_tree_chars = render_tree_guarded(q_entities, initial_paths, args, question=sample["question"], reranker=path_scorer, relation_text_strategy=relation_text_strategy, relation_map=relation_map, stage_stats=rerank_stage_stats["initial_context"])
    record_tree_render("initial_controller", raw_tree_chars, rendered_tree_chars)
    context_truncated_count += int(truncated)
    trace, active, initial_validation_report = run_controller_on_tree_with_path_validation(
        initial_tree,
        sample,
        args,
        client,
        calls,
        "initial_controller",
        explored_paths,
        forward_adj,
        backward_adj,
        triple_scores,
        relation_scores,
    )
    if initial_validation_report.get("materialized_path_records"):
        materialized = list(initial_validation_report.get("materialized_path_records") or [])
        explored_paths = dedupe_paths([*explored_paths, *materialized])
        frontier_paths = materialized or frontier_paths
    trace["context_truncated"] = truncated
    prompts = [trace]
    controller_initial_result = canonicalize_parsed_result_answers(active)
    controller_initial_prediction = final_predictions(controller_initial_result)
    failed_paths: list[str] = []
    path_invalid_count = 0
    path_parse_failed_count = 0
    json_invalid_count = 0
    json_max_fallback_count = 0

    def record_validation_report(report: dict[str, Any]) -> None:
        nonlocal path_invalid_count, path_parse_failed_count, json_invalid_count, json_max_fallback_count
        json_invalid_count += int(report.get("json_invalid_count") or 0)
        json_max_fallback_count += int(bool(report.get("json_max_fallback")))
        rejected_paths = [str(path) for path in report.get("rejected_paths", []) or [] if str(path)]
        reasons = [str(reason) for reason in report.get("rejection_reasons", []) or []]
        failed_paths.extend(rejected_paths)
        path_invalid_count += len(reasons)
        path_parse_failed_count += sum(1 for reason in reasons if reason == "path_parse_failed")

    record_validation_report(initial_validation_report)

    first_hop_recovery_used = False
    recovery_stats: list[dict[str, Any]] = []
    expansion_rounds: list[dict[str, Any]] = []
    extension_stats: list[dict[str, Any]] = []
    expanded_seed_keys: set[str] = set()
    matched_count = 0
    controller_stop_reason = ""
    full_node_request_signatures: set[str] = set()
    expand_hidden_repeat_count = 0
    hidden_round_count = 0
    controller_seed_retry_count = 0

    def fallback_seed_paths(limit: int) -> list[dict[str, Any]]:
        candidates = expandable_seed_paths(
            dedupe_paths([*frontier_paths, *explored_paths]),
            max_depth,
            expanded_seed_keys,
            forward_adj=forward_adj,
            backward_adj=backward_adj,
        )
        ranked = select_scored_context_paths(
            sample["question"],
            candidates,
            0,
            path_scorer,
            relation_text_strategy,
            relation_map,
            args.reranker_batch_size,
            rerank_stage_stats["fallback_seed_selection"],
            selection_mode=args.next_hop_selection_mode,
            relation_scores=relation_scores,
        )
        return ranked[:limit]

    round_idx = 0
    max_controller_rounds = int(getattr(args, "controller_max_rounds", 0) or 0)
    if max_controller_rounds <= 0:
        max_controller_rounds = max_depth + 4
    while True:
        status = str(active.get("status", ""))
        if status == "answerable":
            controller_stop_reason = "answerable"
            break
        if status == "dry_run":
            controller_stop_reason = "dry_run"
            break

        if status == "not_available":
            controller_stop_reason = "not_available"
            break
        if status in INTERNAL_FALLBACK_STATUS:
            controller_stop_reason = str(status)
            break

        if status == "expand_hidden":
            hidden_round_count += 1
            if hidden_round_count > MAX_HIDDEN_EXPAND_ROUNDS:
                controller_stop_reason = "max_hidden_expand_rounds"
                break
            full_node_signature = json.dumps(
                [
                    {
                        "answer": str(item.get("answer", "")),
                        "paths": [str(path) for path in item.get("paths", []) or []],
                    }
                    for item in active.get("results", []) or []
                    if isinstance(item, dict)
                ],
                ensure_ascii=False,
                sort_keys=True,
            )
            if full_node_signature in full_node_request_signatures:
                expand_hidden_repeat_count += 1
                expansion_rounds.append(
                    {
                        "round": round_idx,
                        "mode": "repeated_expand_hidden_skip",
                        "seed_count": 0,
                        "new_path_count": 0,
                        "status": status,
                        "selection_mode": args.next_hop_selection_mode,
                    }
                )
                controller_stop_reason = "repeated_expand_hidden"
                break
            else:
                full_node_request_signatures.add(full_node_signature)
                full_node_paths = materialize_full_node_paths(
                    compact_specs_from_parsed(active, allow_loose_segments=False),
                    forward_adj,
                    backward_adj,
                    triple_scores,
                    relation_scores,
                )
                if not full_node_paths:
                    controller_stop_reason = "empty_full_nodes"
                    break
                explored_paths = dedupe_paths([*explored_paths, *full_node_paths])
                frontier_paths = full_node_paths or frontier_paths
                matched_count = len(full_node_paths)
                stage = f"full_nodes_controller_{round_idx + 1}"
                context, truncated, raw_tree_chars, rendered_tree_chars = render_full_tree_unbounded(q_entities, full_node_paths, args)
                record_tree_render(stage, raw_tree_chars, rendered_tree_chars)
                trace, active, validation_report = run_controller_on_tree_with_path_validation(context, sample, args, client, calls, stage, explored_paths, forward_adj, backward_adj, triple_scores, relation_scores)
                record_validation_report(validation_report)
                if validation_report.get("materialized_path_records"):
                    materialized = list(validation_report.get("materialized_path_records") or [])
                    explored_paths = dedupe_paths([*explored_paths, *materialized])
                    frontier_paths = materialized or frontier_paths
                trace["matched_path_count"] = matched_count
                trace["context_truncated"] = truncated
                prompts.append(trace)
                continue

        pruned = status == "pruned"
        if pruned and not first_hop_recovery_used:
            recovery_paths, recovery_frontier, recovery_stats = build_first_hop_recovery(sample, q_entities, first_entries, forward_adj, backward_adj, triple_scores, relation_scores, path_scorer, relation_text_strategy, relation_map, args, stage_stats=rerank_stage_stats["first_hop_recovery"])
            if recovery_paths:
                first_hop_recovery_used = True
                explored_paths = dedupe_paths([*explored_paths, *recovery_paths])
                frontier_paths = recovery_frontier
                recovery_tree, truncated, raw_tree_chars, rendered_tree_chars = render_tree_guarded(q_entities, recovery_paths, args, question=sample["question"], reranker=path_scorer, relation_text_strategy=relation_text_strategy, relation_map=relation_map, stage_stats=rerank_stage_stats["recovery_context"])
                record_tree_render("first_hop_recovery", raw_tree_chars, rendered_tree_chars)
                context_truncated_count += int(truncated)
                trace, active, validation_report = run_controller_on_tree_with_path_validation(recovery_tree, sample, args, client, calls, "first_hop_recovery", explored_paths, forward_adj, backward_adj, triple_scores, relation_scores)
                record_validation_report(validation_report)
                if validation_report.get("materialized_path_records"):
                    materialized = list(validation_report.get("materialized_path_records") or [])
                    explored_paths = dedupe_paths([*explored_paths, *materialized])
                    frontier_paths = materialized or frontier_paths
                trace["context_truncated"] = truncated
                prompts.append(trace)
                continue

        expansion_policy = str(getattr(args, "controller_expansion_policy", "legacy"))
        legacy_expansion = expansion_policy == "legacy"
        if controller_round_limit_reached(
            expansion_policy,
            round_idx,
            max_controller_rounds,
            explored_paths,
            max_depth,
        ):
            controller_stop_reason = "max_depth_or_rounds"
            break

        materialized_seeds = top_materialized_relation_prefix_paths(
            compact_specs_from_parsed(active, allow_loose_segments=False),
            forward_adj,
            backward_adj,
            triple_scores,
            relation_scores,
            args.max_expansion_seeds,
            include_closed=True,
        )
        seed_selection_source = "controller"
        seeds = choose_seed_paths(active, frontier_paths, explored_paths, args.max_expansion_seeds, sample["question"], path_scorer, relation_text_strategy, relation_map, args.reranker_batch_size, rerank_stage_stats[f"controller_round_{round_idx + 1}_seed_selection"], materialized_seeds)
        if pruned or not seeds:
            seeds = fallback_seed_paths(args.max_expansion_seeds)
            seed_selection_source = "fallback_no_controller_seed"
            if not legacy_expansion:
                controller_seed_retry_count += int(bool(seeds))
        seeds = expandable_seed_paths(
            seeds,
            max_depth,
            expanded_seed_keys,
            forward_adj=forward_adj,
            backward_adj=backward_adj,
        )
        if not seeds and not legacy_expansion:
            seeds = fallback_seed_paths(args.max_expansion_seeds)
            seed_selection_source = "fallback_unexpandable_controller_seed"
            controller_seed_retry_count += int(bool(seeds))
        if not seeds:
            controller_stop_reason = "no_expandable_seed"
            break
        expanded_seed_keys.update(compact_reasoning_path_text(s) for s in seeds)

        round_idx += 1
        round_stage_stats = rerank_stage_stats[f"controller_round_{round_idx}"]
        one_hop_seeds = [s for s in seeds if len(agent_relations(s)) == 1]
        deeper_seeds = [s for s in seeds if len(agent_relations(s)) > 1]
        new_parts: list[dict[str, Any]] = []
        stats_parts: list[dict[str, Any]] = []
        modes: list[str] = []
        selection_mode = args.next_hop_selection_mode
        empty_fallback = EMPTY_INTERSECTION_FALLBACK

        if one_hop_seeds:
            p, st = expand_and_select_hop(
                sample["question"],
                one_hop_seeds,
                forward_adj,
                backward_adj,
                path_scorer,
                relation_text_strategy,
                relation_map,
                relation_scores,
                args.reranker_batch_size,
                args.second_hop_top_k,
                selection_mode,
                empty_fallback,
                stage_stats=round_stage_stats,
                grouping=grouping,
                top_k_policy=later_hop_top_k_policy,
                min_k=int(getattr(args, "second_hop_min_k", 0) or 0),
                max_k=int(getattr(args, "second_hop_max_k", 0) or 0),
                score_gap_ratio=later_hop_gap_ratio,
            )
            modes.append("one_hop_selected_next_relations")
            new_parts.extend(p)
            stats_parts.extend(st)

        if deeper_seeds:
            p1, st1 = expand_and_select_hop(
                sample["question"],
                deeper_seeds,
                forward_adj,
                backward_adj,
                path_scorer,
                relation_text_strategy,
                relation_map,
                relation_scores,
                args.reranker_batch_size,
                args.second_hop_top_k,
                selection_mode,
                empty_fallback,
                stage_stats=round_stage_stats,
                grouping=grouping,
                top_k_policy=later_hop_top_k_policy,
                min_k=int(getattr(args, "second_hop_min_k", 0) or 0),
                max_k=int(getattr(args, "second_hop_max_k", 0) or 0),
                score_gap_ratio=later_hop_gap_ratio,
            )
            new_parts.extend(p1)
            stats_parts.extend(st1)
            modes.append("selected_next_hop")

        new_paths = dedupe_paths(new_parts)
        if not new_paths:
            expansion_rounds.append({
                "round": round_idx,
                "mode": "+".join(modes) or "empty_expansion",
                "seed_count": len(seeds),
                "seed_selection_source": seed_selection_source,
                "new_path_count": 0,
                "status": active.get("status"),
                "selection_mode": selection_mode,
            })
            if legacy_expansion:
                controller_stop_reason = "empty_expansion"
                break
            controller_seed_retry_count += 1
            continue
        extension_stats.extend(stats_parts)
        explored_paths = dedupe_paths([*explored_paths, *new_paths])
        frontier_paths = select_scored_context_paths(sample["question"], new_paths, 0, path_scorer, relation_text_strategy, relation_map, args.reranker_batch_size, rerank_stage_stats[f"controller_round_{round_idx}_frontier"])
        tree, truncated, raw_tree_chars, rendered_tree_chars = render_extension_windows_guarded(seeds, new_paths, args, question=sample["question"], reranker=path_scorer, relation_text_strategy=relation_text_strategy, relation_map=relation_map, stage_stats=rerank_stage_stats[f"controller_round_{round_idx}_context"])
        stage = f"expansion_{round_idx}"
        record_tree_render(stage, raw_tree_chars, rendered_tree_chars)
        context_truncated_count += int(truncated)
        trace, active, validation_report = run_controller_on_tree_with_path_validation(tree, sample, args, client, calls, stage, explored_paths, forward_adj, backward_adj, triple_scores, relation_scores)
        record_validation_report(validation_report)
        if validation_report.get("materialized_path_records"):
            materialized = list(validation_report.get("materialized_path_records") or [])
            explored_paths = dedupe_paths([*explored_paths, *materialized])
            frontier_paths = materialized or frontier_paths
        trace["mode"] = "+".join(modes)
        trace["context_truncated"] = truncated
        prompts.append(trace)
        expansion_rounds.append({
            "round": round_idx,
            "mode": "+".join(modes),
            "seed_count": len(seeds),
            "seed_selection_source": seed_selection_source,
            "new_path_count": len(new_paths),
            "status": active.get("status"),
            "selection_mode": selection_mode,
        })

    controller_result = canonicalize_parsed_result_answers(active)
    controller_prediction = final_predictions(controller_result)
    initial_prediction = list(controller_prediction)
    initial_parsed = controller_result
    initial_source = "controller_answerable" if controller_result.get("status") == "answerable" else ""
    final_prompt: list[dict[str, str]] = []
    final_raw = ""
    final_parsed: dict[str, Any]
    final_parse_report: dict[str, Any] = {}
    final_stage = ""
    final_source = ""
    final_sr_trace: list[dict[str, Any]] = []
    terminal_context_paths: list[dict[str, Any]] = []
    fallback_used = False
    fallback_trigger = ""

    def evidence_path_lines(text: str) -> list[str]:
        lines: list[str] = []
        for raw_line in str(text).splitlines():
            line = raw_line.strip()
            if not line or line.endswith(":") or line.startswith(("Question:", "Proposed Answers:")):
                continue
            if "->" in line or "<-" in line:
                lines.append(line)
        return lines

    def selected_evidence_block(paths: Iterable[str]) -> str:
        lines = unique_in_order(path for path in paths if str(path).strip())
        return "Selected Evidence:\n" + "\n".join(lines) if lines else ""

    def selected_context(stage: str) -> tuple[str, int]:
        nonlocal context_truncated_count
        context_paths = select_scored_context_paths(
            sample["question"],
            explored_paths,
            args.matched_path_limit,
            path_scorer,
            relation_text_strategy,
            relation_map,
            args.reranker_batch_size,
            rerank_stage_stats[stage],
            rerank_candidate_limit=FALLBACK_RERANK_CANDIDATE_LIMIT,
            selection_mode=args.next_hop_selection_mode,
            relation_scores=relation_scores,
        )
        fallback_context = render_flat_evidence_context(context_paths)
        if fallback_context:
            fallback_context = "Selected Evidence:\n" + fallback_context
        truncated = False
        if len(fallback_context) > context_char_budget(args):
            fallback_context = trim_text_to_budget(fallback_context, context_char_budget(args))
            truncated = True
        context_truncated_count += int(truncated)
        return fallback_context, len(context_paths)

    def terminal_knowledge_context() -> tuple[str, int]:
        nonlocal context_truncated_count, terminal_context_paths
        selected = validated_records_from_parsed(active)
        if selected:
            selected = select_scored_context_paths(
                sample["question"],
                selected,
                min(args.matched_path_limit, 50),
                path_scorer,
                relation_text_strategy,
                relation_map,
                args.reranker_batch_size,
                rerank_stage_stats["terminal_selected_context"],
            )
        selected_keys = {compact_reasoning_path_text(path) for path in selected}
        frontier_candidates = [
            path
            for path in frontier_paths
            if compact_reasoning_path_text(path) not in selected_keys
        ]
        frontier_limit = min(max(0, args.matched_path_limit - len(selected)), 50)
        frontier = (
            select_scored_context_paths(
                sample["question"],
                frontier_candidates,
                frontier_limit,
                path_scorer,
                relation_text_strategy,
                relation_map,
                args.reranker_batch_size,
                rerank_stage_stats["terminal_frontier_context"],
            )
            if frontier_limit > 0
            else []
        )
        context_paths = dedupe_paths([*selected, *frontier])
        terminal_context_paths = context_paths
        text = render_flat_evidence_context(context_paths)
        if len(text) > context_char_budget(args):
            text = trim_text_to_budget(text, context_char_budget(args))
            context_truncated_count += 1
        return text, len(context_paths)

    def terminal_fallback_context() -> tuple[str, int]:
        nonlocal context_truncated_count
        parts: list[str] = []
        selected_context_text, selected_count = terminal_knowledge_context()
        if selected_context_text:
            parts.append(selected_context_text)
        explored_context, matched = selected_context("fallback_context")
        if explored_context:
            parts.append("Explored Evidence Paths:\n" + explored_context)
        text = "\n\n".join(parts)
        if len(text) > context_char_budget(args):
            text = trim_text_to_budget(text, context_char_budget(args))
            context_truncated_count += 1
        return text, matched or selected_count

    def call_answer_stage(stage: str, context: str, proposed_answers: str) -> tuple[list[dict[str, str]], str, dict[str, Any], dict[str, Any], str]:
        nonlocal json_invalid_count, json_max_fallback_count
        budget = context_char_budget(args)
        answer_budget = max(1024, budget // 2)
        if len(proposed_answers) > answer_budget:
            proposed_answers = trim_text_to_budget(proposed_answers, answer_budget)
        combined_budget = max(2048, budget)
        if len(context) + len(proposed_answers) > combined_budget:
            context_budget = max(1024, combined_budget - min(len(proposed_answers), answer_budget))
            context = trim_text_to_budget(context, context_budget)
        prompt = build_final_answer_prompt(
            sample["question"],
            context,
            proposed_answers,
            example_count=int(getattr(args, "icl_example_count", 0) or 0),
        )
        raw, parsed, parse_report = call_llm_until_parsed(client, prompt, args, stage, FINAL_ALLOWED_STATUS, calls)
        calls.extend(parse_report.pop("failed_calls", []) or [])
        json_invalid_count += int(parse_report.get("json_invalid_count") or 0)
        json_max_fallback_count += int(bool(parse_report.get("json_max_fallback")))
        status_before_canonicalize = str(parsed.get("status", ""))
        if parsed.get("status") == "json_invalid":
            parsed = {"status": "not_available", "results": []}
        return prompt, raw, canonicalize_parsed_result_answers(parsed), parse_report, status_before_canonicalize

    def append_final_trace(stage: str, prompt: list[dict[str, str]], raw: str, parse_report: dict[str, Any]) -> None:
        final_sr_trace.append({
            "stage": stage,
            "prompt": compact_prompt_for_trace(prompt),
            "raw": raw,
            "json_parse": parse_report,
            "fallback_trigger": fallback_trigger,
        })

    def call_terminal_knowledge_stage(context: str) -> tuple[list[dict[str, str]], str, dict[str, Any], dict[str, Any], str, dict[str, Any]]:
        nonlocal json_invalid_count, json_max_fallback_count
        prompt = build_terminal_knowledge_prompt(sample["question"], context, int(getattr(args, "icl_example_count", 0) or 0))
        samples = max(1, int(getattr(args, "terminal_knowledge_samples", 3) or 1))
        raw_values: list[str] = []
        parsed_values: list[dict[str, Any]] = []
        parse_reports: list[dict[str, Any]] = []
        status_before = "not_available"
        for _ in range(samples):
            raw, parsed, parse_report = call_llm_until_parsed(client, prompt, args, "terminal_knowledge_answer", FINAL_ALLOWED_STATUS, calls)
            calls.extend(parse_report.pop("failed_calls", []) or [])
            json_invalid_count += int(parse_report.get("json_invalid_count") or 0)
            json_max_fallback_count += int(bool(parse_report.get("json_max_fallback")))
            status_before = str(parsed.get("status", ""))
            if parsed.get("status") == "json_invalid":
                parsed = {"status": "not_available", "results": []}
            canonical = canonicalize_parsed_result_answers(parsed)
            raw_values.append(raw)
            parsed_values.append(canonical)
            parse_reports.append(parse_report)
        aggregated_with_votes = aggregate_answerable_results(parsed_values)
        answer_vote_counts = {
            str(item.get("answer", "")): int(item.get("answer_vote_count") or 0)
            for item in aggregated_with_votes.get("results", []) or []
            if isinstance(item, dict) and str(item.get("answer", "")).strip()
        }
        aggregated = clean_final_result(aggregated_with_votes, "terminal knowledge")
        trace = {
            "stage": "terminal_knowledge_answer",
            "prompt": compact_prompt_for_trace(prompt),
            "raw_samples": raw_values,
            "status": aggregated.get("status", ""),
            "json_parse_samples": parse_reports,
            "sample_count": samples,
            "answer_vote_counts": answer_vote_counts,
        }
        return prompt, raw_values[-1] if raw_values else "", aggregated, {"samples": parse_reports}, status_before, trace

    def run_fallback_answer(trigger: str, source: str, context_override: str = "", matched_override: int | None = None) -> None:
        nonlocal final_prompt, final_raw, final_parsed, final_parse_report, final_stage, final_source, fallback_used, fallback_trigger, matched_count
        fallback_used = True
        fallback_trigger = trigger or fallback_trigger or "fallback"
        if context_override:
            context = context_override
            if matched_override is not None:
                matched_count = matched_override
        else:
            context, matched_count = selected_context("fallback_context")
        merged_paths = [
            *evidence_path_lines(context),
            *render_top_triple_paths(triple_items, FALLBACK_TRIPLE_LIMIT, q_entities),
        ]
        if merged_paths:
            context = selected_evidence_block(merged_paths)
        final_prompt, final_raw, final_parsed, final_parse_report, _status_before = call_answer_stage(
            "fallback_answer",
            context,
            result_summary_text(controller_result),
        )
        final_stage = "fallback_answer"
        final_source = source
        append_final_trace(final_stage, final_prompt, final_raw, final_parse_report)

    if active.get("status") == "answerable":
        context, matched_count, truncated = build_final_context(
            explored_paths,
            active,
            args,
            q_entities,
            sample["question"],
            path_scorer,
            relation_text_strategy,
            relation_map,
            forward_adj,
            backward_adj,
            relation_scores,
            max_depth,
            grouping,
            rerank_stage_stats["final_context"],
        )
        context_truncated_count += int(truncated)
        if not context:
            context, matched_count = selected_context("final_context_fallback_all")
        final_stage = "final_answer"
        try:
            final_prompt, final_raw, final_parsed, final_parse_report, final_status_before_canonicalize = call_answer_stage("final_answer", context, result_summary_text(controller_result))
            final_source = "second_answer"
            append_final_trace(final_stage, final_prompt, final_raw, final_parse_report)
            if str(final_parsed.get("status", "")) in {"not_available", "json_invalid"}:
                run_fallback_answer("json_max_retries" if final_status_before_canonicalize == "json_invalid" else "final_not_available", "final_fallback")
        except APIStatusError as exc:
            final_prompt = [{
                "role": "user",
                "content": "[FINAL_ANSWER_API_STATUS_ERROR_FALLBACK_TO_INITIAL]",
            }]
            final_raw = ""
            final_parsed = canonicalize_parsed_result_answers(controller_result)
            final_parse_report = {
                "json_invalid_count": 0,
                "json_max_fallback": False,
                "api_status_error_fallback": True,
                "status_code": int(getattr(exc, "status_code", 0) or 0),
                "fallback_to": "initial_answer",
                "error_body": api_error_body(exc, limit=1000),
            }
            final_source = "initial_answer_on_final_api_status_error"
            fallback_used = True
            fallback_trigger = "final_answer_api_status_error"
            append_final_trace(final_stage, final_prompt, final_raw, final_parse_report)
    elif args.dry_run:
        final_parsed = {"status": "dry_run", "results": []}
        final_source = "dry_run"
    else:
        terminal_trigger = controller_stop_reason or str(active.get("status", "")) or "controller_not_answerable"
        if terminal_trigger in {"no_expandable_seed", "empty_expansion", "max_depth_or_rounds"}:
            context, matched_count = terminal_knowledge_context()
            final_prompt, final_raw, final_parsed, final_parse_report, terminal_status_before_canonicalize, terminal_trace = call_terminal_knowledge_stage(context)
            prompts.append(terminal_trace)
            final_stage = "terminal_knowledge_answer"
            final_source = "terminal_knowledge_answer"
            initial_parsed = final_parsed
            initial_prediction = final_predictions(final_parsed)
            initial_source = "terminal_knowledge_answer"
            if str(final_parsed.get("status", "")) in {"not_available", "json_invalid"}:
                fallback_context, fallback_matched_count = terminal_fallback_context()
                run_fallback_answer(
                    "json_max_retries" if terminal_status_before_canonicalize == "json_invalid" else terminal_trigger,
                    "terminal_fallback",
                    fallback_context,
                    fallback_matched_count,
                )
        else:
            context, matched_count = terminal_fallback_context()
            run_fallback_answer(terminal_trigger, "terminal_fallback", context, matched_count)
            initial_parsed = final_parsed
            initial_prediction = final_predictions(final_parsed)
            initial_source = "terminal_fallback"

    final_prediction_before_reconciliation = final_predictions(final_parsed)
    final_status_before_reconciliation = str(final_parsed.get("status", ""))
    final_parsed, final_reconciliation = reconcile_final_answer(
        initial_parsed,
        final_parsed,
        str(getattr(args, "final_answer_policy", "evidence_guard") or "evidence_guard"),
        kg_endpoint_fallback_result(
            terminal_context_paths,
            q_entities,
            int(getattr(args, "kg_endpoint_fallback_limit", 3) or 0),
        ),
    )
    if final_reconciliation["applied"]:
        if final_reconciliation["mode"] in {"initial_guard", "initial_evidence_guard"}:
            final_source = f"{final_source}+initial_guard" if final_source else "initial_guard"
        elif final_reconciliation["mode"] == "kg_endpoint_guard":
            final_source = f"{final_source}+kg_endpoint_guard" if final_source else "kg_endpoint_guard"
        else:
            final_source = f"{final_source}+initial_union" if final_source else "initial_union"
    initial_prediction = final_predictions(initial_parsed)
    final_prediction = final_predictions(final_parsed)
    ground_truth = normalize_answer_field(sample.get("answer", []))
    initial_hit_at_1, initial_hit = corrected_prediction_hits(
        initial_prediction, ground_truth, sample["question"]
    )
    final_hit_at_1, final_hit = corrected_prediction_hits(
        final_prediction, ground_truth, sample["question"]
    )
    final_vs_initial = compare_final_vs_initial(initial_hit, final_hit)
    simple_stats = sample_stats_from_simple_row(simple_row)
    llm_stats = llm_call_summary(calls)
    tree_stats = tree_render_totals(tree_render_stage_stats)

    return {
        "id": sample["id"],
        "question": sample["question"],
        "ground_truth": ground_truth,
        "question_entities": q_entities,
        "question_entity_count": len(q_entities),
        "hop": simple_stats.get("max_hop"),
        "top_k_policy": effective_top_k_policy,
        "top_k_policy_configured": str(getattr(args, "top_k_policy", "fixed")),
        "top_k_policy_guard_reason": top_k_policy_guard_reason,
        "first_hop_top_k_policy": first_hop_top_k_policy,
        "later_hop_top_k_policy": later_hop_top_k_policy,
        "first_hop_score_gap_ratio": first_hop_gap_ratio,
        "later_hop_score_gap_ratio": later_hop_gap_ratio,
        "controller_trace": prompts,
        "controller_result": controller_result,
        "controller_stop_reason": controller_stop_reason,
        "controller_expansion_policy": str(
            getattr(args, "controller_expansion_policy", "legacy") or "legacy"
        ),
        "controller_seed_retry_count": controller_seed_retry_count,
        "controller_initial_result": controller_initial_result,
        "controller_initial_prediction": controller_initial_prediction,
        "final_sr_result": final_parsed,
        "final_sr_trace": final_sr_trace,
        "context_truncated": bool(context_truncated_count),
        "context_truncated_count": context_truncated_count,
        "initial_prediction": initial_prediction,
        "final_prediction": final_prediction,
        "final_prediction_before_reconciliation": final_prediction_before_reconciliation,
        "final_status_before_reconciliation": final_status_before_reconciliation,
        "final_reconciliation": final_reconciliation,
        "initial_source": initial_source,
        "final_source": final_source,
        "initial_hit": initial_hit,
        "final_hit": final_hit,
        "initial_hit_at_1": initial_hit_at_1,
        "final_hit_at_1": final_hit_at_1,
        "final_vs_initial": final_vs_initial,
        "initial_path_count": len(initial_paths),
        "initial_lookahead_hops": initial_lookahead_hops,
        "explored_path_count": len(explored_paths),
        "frontier_path_count": len(frontier_paths),
        "matched_path_count": matched_count,
        "first_hop_relation_count": len(
            {(e.get("q_entity", ""), e["direction"], e["relation"]) for e in first_entries}
        ),
        "second_hop_path_count": len(second_hop),
        "first_hop_selection_stats": selection_stats_summary(first_stats),
        "second_hop_selection_stats": selection_stats_summary(second_stats),
        "extension_selection_stats": selection_stats_summary(extension_stats),
        "first_hop_recovery_used": first_hop_recovery_used,
        "first_hop_recovery_stats": selection_stats_summary(recovery_stats),
        "expansion_rounds": expansion_rounds,
        "expansion_round_count": len(expansion_rounds),
        "expand_hidden_repeat_count": expand_hidden_repeat_count,
        "fallback_used": fallback_used,
        "fallback_trigger": fallback_trigger,
        "json_invalid_count": json_invalid_count,
        "json_max_fallback_count": json_max_fallback_count,
        "path_invalid_count": path_invalid_count,
        "path_parse_failed_count": path_parse_failed_count,
        "failed_paths": unique_in_order(failed_paths),
        "tree_raw_chars": tree_stats["raw_tree_chars"],
        "tree_rendered_chars": tree_stats["rendered_tree_chars"],
        "tree_compression_ratio": tree_stats["tree_compression_ratio"],
        "tree_render_stage_stats": dict(tree_render_stage_stats),
        "rerank_stage_stats": dict(rerank_stage_stats),
        **rerank_totals(rerank_stage_stats),
        "score_source": score_row.get("score_source", "rerank_scores"),
        "embedding_relation_score_count": int(score_row.get("embedding_relation_score_count", 0) or 0),
        "embedding_path_score_count": int(score_row.get("embedding_path_score_count", 0) or 0),
        "runtime_relation_score_added_count": int(score_row.get("runtime_relation_score_added_count", 0) or 0),
        "runtime_path_score_added_count": int(score_row.get("runtime_path_score_added_count", 0) or 0),
        "llm_calls": calls,
        **llm_stats,
        "elapsed_seconds": time.monotonic() - started,
    }


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    args = parse_args()
    paths = output_paths(args)
    paths["root"].mkdir(parents=True, exist_ok=True)
    if args.force:
        for key in ["rows", "predictions_full", "summary", "meta", "agent_source_snapshot"]:
            if paths[key].exists():
                paths[key].unlink()
    source_path = Path(__file__).resolve()
    prepare_source_snapshot(paths["agent_source_snapshot"], source_path, args.force)

    subgraph_path = Path(args.subgraph_jsonl) if args.subgraph_jsonl else subgraph_split_root(args.data_root, args.dataset_name, args.split, args.reranker_model)
    score_path = Path(args.rerank_scores_jsonl) if args.rerank_scores_jsonl else subgraph_path.parent / f"{args.split}_rerank_scores.jsonl"
    simple_path = Path(args.simple_index_jsonl) if args.simple_index_jsonl else simple_index_rows_path(args.data_root, args.dataset_name, args.split, args.reranker_model)
    embedding_path = Path(args.embedding_scores_jsonl) if args.embedding_scores_jsonl else None

    subgraphs = load_jsonl_by_id(subgraph_path)
    score_rows = load_jsonl_by_id(score_path)
    embedding_score_rows: dict[str, dict[str, Any]] = {}
    if embedding_path is not None:
        embedding_score_rows = load_jsonl_by_id(embedding_path)
    sample_filter = load_sample_id_filter(args)
    completed_rows = load_resume_rows(paths["rows"], paths["predictions_full"])
    if sample_filter:
        completed_rows = {sid: row for sid, row in completed_rows.items() if sid in sample_filter}

    relation_map = {}
    if args.relation_map_path or args.relation_text_strategy in {"relation_mapping", "relation_mapping_v2", "relation_mapping_v3"}:
        relation_map = load_relation_text_map(args.relation_map_path or "relation_mapping_v2")

    runtime_model_type = infer_runtime_score_model_type(args.runtime_score_model, args.runtime_score_model_type) if args.runtime_score_model else ""
    relation_only_path_scoring = uses_relation_only_path_scoring(args)
    needs_default_reranker = (
        not relation_only_path_scoring
        and (
            not args.runtime_score_model
            or (runtime_model_type == "reranker" and args.runtime_score_model == args.reranker_model)
        )
    )
    reranker = (
        RerankerModel(args.reranker_model, device=args.reranker_device or args.device, batch_size=args.reranker_batch_size)
        if needs_default_reranker
        else None
    )
    runtime_scorer = build_runtime_score_model(args, reranker)
    max_depth = int(args.max_depth) if args.max_depth > 0 else int(MAX_HOP_BY_DATASET.get(args.dataset_name, 4))

    provider = infer_llm_provider(args.openai_api_base, args.model_name, args.llm_provider)
    args.effective_llm_provider = provider
    args.effective_response_format = effective_response_format(provider, args.response_format)

    client: OpenAI | None = None
    if not args.dry_run:
        api_key = args.openai_api_key or os.environ.get(args.openai_api_key_env, "")
        if not api_key:
            raise SystemExit(f"Missing API key. Set --openai-api-key or env {args.openai_api_key_env}.")
        client = OpenAI(api_key=api_key, base_url=args.openai_api_base.rstrip("/"), timeout=args.timeout)

    processed = 0
    seen = 0
    initial_hit_sum = 0.0
    final_hit_sum = 0.0
    initial_hit_at_1_sum = 0.0
    final_hit_at_1_sum = 0.0
    final_vs_initial_counts: dict[str, int] = defaultdict(int)
    fallback_count = 0
    recovery_count = 0
    json_invalid_count = 0
    json_max_fallback_count = 0
    path_invalid_count = 0
    path_parse_failed_count = 0
    total_elapsed_seconds = 0.0
    total_llm_call_count = 0
    total_llm_elapsed_seconds = 0.0
    total_llm_prompt_tokens = 0
    total_llm_completion_tokens = 0
    total_llm_tokens = 0
    llm_stage_totals: dict[str, dict[str, Any]] = {}
    rerank_stage_totals: dict[str, dict[str, Any]] = defaultdict(rerank_stats_template)
    tree_render_stage_totals: dict[str, dict[str, Any]] = defaultdict(tree_render_stats_template)
    rerank_total_call_count = 0
    rerank_total_candidate_count = 0
    rerank_total_elapsed_seconds = 0.0
    rerank_total_short_circuit_count = 0
    tree_raw_chars = 0
    tree_rendered_chars = 0
    context_truncated_count = 0
    embedding_relation_score_count = 0
    embedding_path_score_count = 0
    runtime_relation_score_added_count = 0
    runtime_path_score_added_count = 0
    first_hop_effective_top_k_sum = 0.0
    second_hop_effective_top_k_sum = 0.0
    extension_effective_top_k_sum = 0.0
    adaptive_channel_changed_count = 0
    adaptive_sample_count = 0
    initial_prediction_count = 0
    final_prediction_before_reconciliation_count = 0
    final_prediction_count = 0
    final_reconciliation_count = 0
    final_reconciliation_added_answer_count = 0
    final_specificity_reorder_count = 0
    final_empty_guard_count = 0
    final_kg_endpoint_guard_count = 0
    controller_seed_retry_count = 0
    controller_stop_reason_counts: dict[str, int] = defaultdict(int)
    initial_source_counts: dict[str, int] = defaultdict(int)
    final_source_counts: dict[str, int] = defaultdict(int)
    controller_status_counts: dict[str, int] = defaultdict(int)
    final_status_counts: dict[str, int] = defaultdict(int)
    hop_counts: dict[str, int] = defaultdict(int)

    for sid, completed_row in completed_rows.items():
        completed_stats = accumulate_summary_row(
            completed_row,
            llm_stage_totals,
            rerank_stage_totals,
            tree_render_stage_totals,
            final_vs_initial_counts,
        )
        processed += 1
        initial_hit_sum += completed_stats["initial_hit"]
        final_hit_sum += completed_stats["final_hit"]
        initial_hit_at_1_sum += completed_stats["initial_hit_at_1"]
        final_hit_at_1_sum += completed_stats["final_hit_at_1"]
        fallback_count += completed_stats["fallback_count"]
        recovery_count += completed_stats["recovery_count"]
        json_invalid_count += completed_stats["json_invalid_count"]
        json_max_fallback_count += completed_stats["json_max_fallback_count"]
        path_invalid_count += completed_stats["path_invalid_count"]
        path_parse_failed_count += completed_stats["path_parse_failed_count"]
        total_elapsed_seconds += completed_stats["elapsed_seconds"]
        total_llm_call_count += completed_stats["llm_call_count"]
        total_llm_elapsed_seconds += completed_stats["llm_elapsed_seconds"]
        total_llm_prompt_tokens += completed_stats["llm_prompt_tokens"]
        total_llm_completion_tokens += completed_stats["llm_completion_tokens"]
        total_llm_tokens += completed_stats["llm_total_tokens"]
        context_truncated_count += completed_stats["context_truncated_count"]
        tree_raw_chars += completed_stats["tree_raw_chars"]
        tree_rendered_chars += completed_stats["tree_rendered_chars"]
        rerank_total_call_count += completed_stats["rerank_total_call_count"]
        rerank_total_candidate_count += completed_stats["rerank_total_candidate_count"]
        rerank_total_elapsed_seconds += completed_stats["rerank_total_elapsed_seconds"]
        rerank_total_short_circuit_count += completed_stats["rerank_total_short_circuit_count"]
        embedding_relation_score_count += completed_stats["embedding_relation_score_count"]
        embedding_path_score_count += completed_stats["embedding_path_score_count"]
        runtime_relation_score_added_count += completed_stats["runtime_relation_score_added_count"]
        runtime_path_score_added_count += completed_stats["runtime_path_score_added_count"]
        first_hop_effective_top_k_sum += completed_stats["first_hop_effective_top_k_mean"]
        second_hop_effective_top_k_sum += completed_stats["second_hop_effective_top_k_mean"]
        extension_effective_top_k_sum += completed_stats["extension_effective_top_k_mean"]
        adaptive_channel_changed_count += completed_stats["adaptive_channel_changed_count"]
        adaptive_sample_count += completed_stats["adaptive_sample_count"]
        initial_prediction_count += completed_stats["initial_prediction_count"]
        final_prediction_before_reconciliation_count += completed_stats["final_prediction_before_reconciliation_count"]
        final_prediction_count += completed_stats["final_prediction_count"]
        final_reconciliation_count += completed_stats["final_reconciliation_count"]
        final_reconciliation_added_answer_count += completed_stats["final_reconciliation_added_answer_count"]
        final_specificity_reorder_count += completed_stats["final_specificity_reorder_count"]
        final_empty_guard_count += completed_stats["final_empty_guard_count"]
        final_kg_endpoint_guard_count += completed_stats["final_kg_endpoint_guard_count"]
        controller_seed_retry_count += completed_stats["controller_seed_retry_count"]
        controller_stop_reason_counts[completed_stats["controller_stop_reason"]] += 1
        initial_source_counts[completed_stats["initial_source"]] += 1
        final_source_counts[completed_stats["final_source"]] += 1
        controller_status_counts[completed_stats["controller_status"]] += 1
        final_status_counts[completed_stats["final_status"]] += 1
        hop_counts[completed_stats["hop"]] += 1
    for simple_row in tqdm(iterate_jsonl(simple_path), desc=f"arrow-prefix:{args.dataset_name}:{args.split}"):
        sid = str(simple_row["id"])
        if sample_filter and sid not in sample_filter:
            continue
        if args.max_samples > 0 and seen >= args.max_samples:
            break
        seen += 1
        if sid in completed_rows:
            continue
        sample = subgraphs.get(sid)
        score_row_raw = score_rows.get(sid) or {}
        embedding_score_row = embedding_score_rows.get(sid) if embedding_score_rows else None
        if sample is None:
            print(f"[SAMPLE_ERROR] skip sample id={sid} reason=missing_subgraph", flush=True)
            continue
        row = process_sample(
            sample,
            simple_row,
            embedding_score_row_payload(score_row_raw, embedding_score_row),
            reranker,
            args.relation_text_strategy,
            relation_map,
            args,
            client,
            runtime_scorer=runtime_scorer,
        )
        append_jsonl(paths["rows"], row)
        append_jsonl(paths["predictions_full"], predictions_full_row(row))
        row_stats = accumulate_summary_row(
            row,
            llm_stage_totals,
            rerank_stage_totals,
            tree_render_stage_totals,
            final_vs_initial_counts,
        )
        processed += 1
        initial_hit_sum += row_stats["initial_hit"]
        final_hit_sum += row_stats["final_hit"]
        initial_hit_at_1_sum += row_stats["initial_hit_at_1"]
        final_hit_at_1_sum += row_stats["final_hit_at_1"]
        fallback_count += row_stats["fallback_count"]
        recovery_count += row_stats["recovery_count"]
        json_invalid_count += row_stats["json_invalid_count"]
        json_max_fallback_count += row_stats["json_max_fallback_count"]
        path_invalid_count += row_stats["path_invalid_count"]
        path_parse_failed_count += row_stats["path_parse_failed_count"]
        total_elapsed_seconds += row_stats["elapsed_seconds"]
        total_llm_call_count += row_stats["llm_call_count"]
        total_llm_elapsed_seconds += row_stats["llm_elapsed_seconds"]
        total_llm_prompt_tokens += row_stats["llm_prompt_tokens"]
        total_llm_completion_tokens += row_stats["llm_completion_tokens"]
        total_llm_tokens += row_stats["llm_total_tokens"]
        context_truncated_count += row_stats["context_truncated_count"]
        tree_raw_chars += row_stats["tree_raw_chars"]
        tree_rendered_chars += row_stats["tree_rendered_chars"]
        rerank_total_call_count += row_stats["rerank_total_call_count"]
        rerank_total_candidate_count += row_stats["rerank_total_candidate_count"]
        rerank_total_elapsed_seconds += row_stats["rerank_total_elapsed_seconds"]
        rerank_total_short_circuit_count += row_stats["rerank_total_short_circuit_count"]
        embedding_relation_score_count += row_stats["embedding_relation_score_count"]
        embedding_path_score_count += row_stats["embedding_path_score_count"]
        runtime_relation_score_added_count += row_stats["runtime_relation_score_added_count"]
        runtime_path_score_added_count += row_stats["runtime_path_score_added_count"]
        first_hop_effective_top_k_sum += row_stats["first_hop_effective_top_k_mean"]
        second_hop_effective_top_k_sum += row_stats["second_hop_effective_top_k_mean"]
        extension_effective_top_k_sum += row_stats["extension_effective_top_k_mean"]
        adaptive_channel_changed_count += row_stats["adaptive_channel_changed_count"]
        adaptive_sample_count += row_stats["adaptive_sample_count"]
        initial_prediction_count += row_stats["initial_prediction_count"]
        final_prediction_before_reconciliation_count += row_stats["final_prediction_before_reconciliation_count"]
        final_prediction_count += row_stats["final_prediction_count"]
        final_reconciliation_count += row_stats["final_reconciliation_count"]
        final_reconciliation_added_answer_count += row_stats["final_reconciliation_added_answer_count"]
        final_specificity_reorder_count += row_stats["final_specificity_reorder_count"]
        final_empty_guard_count += row_stats["final_empty_guard_count"]
        final_kg_endpoint_guard_count += row_stats["final_kg_endpoint_guard_count"]
        controller_seed_retry_count += row_stats["controller_seed_retry_count"]
        controller_stop_reason_counts[row_stats["controller_stop_reason"]] += 1
        initial_source_counts[row_stats["initial_source"]] += 1
        final_source_counts[row_stats["final_source"]] += 1
        controller_status_counts[row_stats["controller_status"]] += 1
        final_status_counts[row_stats["final_status"]] += 1
        hop_counts[row_stats["hop"]] += 1

    summary = {
        "dataset": args.dataset_name,
        "split": args.split,
        "sample_count": processed,
        "hit_count": final_hit_at_1_sum,
        "hit_rate": final_hit_at_1_sum / processed if processed else 0.0,
        "hit_metric": "corrected_hit_at_1",
        "initial_hit_count": initial_hit_sum,
        "initial_hit_rate": initial_hit_sum / processed if processed else 0.0,
        "final_hit_count": final_hit_sum,
        "final_hit_rate": final_hit_sum / processed if processed else 0.0,
        "initial_hit_at_1_count": initial_hit_at_1_sum,
        "initial_hit_at_1_rate": initial_hit_at_1_sum / processed if processed else 0.0,
        "final_hit_at_1_count": final_hit_at_1_sum,
        "final_hit_at_1_rate": final_hit_at_1_sum / processed if processed else 0.0,
        "initial_hit_any_count": initial_hit_sum,
        "initial_hit_any_rate": initial_hit_sum / processed if processed else 0.0,
        "final_hit_any_count": final_hit_sum,
        "final_hit_any_rate": final_hit_sum / processed if processed else 0.0,
        "final_vs_initial_counts": dict(final_vs_initial_counts),
        "final_better_count": final_vs_initial_counts.get("better", 0),
        "final_worse_count": final_vs_initial_counts.get("worse", 0),
        "final_same_count": final_vs_initial_counts.get("same", 0),
        "final_better_ratio": final_vs_initial_counts.get("better", 0) / processed if processed else 0.0,
        "final_worse_ratio": final_vs_initial_counts.get("worse", 0) / processed if processed else 0.0,
        "final_same_ratio": final_vs_initial_counts.get("same", 0) / processed if processed else 0.0,
        "fallback_count": fallback_count,
        "first_hop_recovery_count": recovery_count,
        "json_invalid_count": json_invalid_count,
        "json_max_fallback_count": json_max_fallback_count,
        "path_invalid_count": path_invalid_count,
        "path_parse_failed_count": path_parse_failed_count,
        "total_elapsed_seconds": total_elapsed_seconds,
        "avg_elapsed_seconds": total_elapsed_seconds / processed if processed else 0.0,
        "llm_call_count": total_llm_call_count,
        "llm_elapsed_seconds": total_llm_elapsed_seconds,
        "llm_prompt_tokens": total_llm_prompt_tokens,
        "llm_completion_tokens": total_llm_completion_tokens,
        "llm_total_tokens": total_llm_tokens,
        "llm_stage_totals": llm_stage_totals,
        "rerank_total_call_count": rerank_total_call_count,
        "rerank_total_candidate_count": rerank_total_candidate_count,
        "rerank_total_elapsed_seconds": rerank_total_elapsed_seconds,
        "rerank_total_short_circuit_count": rerank_total_short_circuit_count,
        "rerank_stage_totals": dict(rerank_stage_totals),
        "embedding_relation_score_count": embedding_relation_score_count,
        "embedding_path_score_count": embedding_path_score_count,
        "runtime_relation_score_added_count": runtime_relation_score_added_count,
        "runtime_path_score_added_count": runtime_path_score_added_count,
        "top_k_policy": (
            top_k_policies_for_args(args)[0]
            if top_k_policies_for_args(args)[0] == top_k_policies_for_args(args)[1]
            else f"first={top_k_policies_for_args(args)[0]},later={top_k_policies_for_args(args)[1]}"
        ),
        "top_k_policy_configured": str(getattr(args, "top_k_policy", "fixed")),
        "top_k_policy_guard_reason": top_k_policies_for_args(args)[2],
        "first_hop_top_k_policy": top_k_policies_for_args(args)[0],
        "later_hop_top_k_policy": top_k_policies_for_args(args)[1],
        "avg_first_hop_effective_top_k": first_hop_effective_top_k_sum / processed if processed else 0.0,
        "avg_second_hop_effective_top_k": second_hop_effective_top_k_sum / processed if processed else 0.0,
        "avg_extension_effective_top_k": extension_effective_top_k_sum / processed if processed else 0.0,
        "adaptive_channel_changed_count": adaptive_channel_changed_count,
        "adaptive_sample_count": adaptive_sample_count,
        "initial_prediction_count": initial_prediction_count,
        "final_prediction_before_reconciliation_count": final_prediction_before_reconciliation_count,
        "final_prediction_count": final_prediction_count,
        "avg_initial_prediction_count": initial_prediction_count / processed if processed else 0.0,
        "avg_final_prediction_before_reconciliation_count": final_prediction_before_reconciliation_count / processed if processed else 0.0,
        "avg_final_prediction_count": final_prediction_count / processed if processed else 0.0,
        "final_reconciliation_count": final_reconciliation_count,
        "final_reconciliation_ratio": final_reconciliation_count / processed if processed else 0.0,
        "final_reconciliation_added_answer_count": final_reconciliation_added_answer_count,
        "final_specificity_reorder_count": final_specificity_reorder_count,
        "final_empty_guard_count": final_empty_guard_count,
        "final_kg_endpoint_guard_count": final_kg_endpoint_guard_count,
        "controller_seed_retry_count": controller_seed_retry_count,
        "controller_stop_reason_counts": dict(controller_stop_reason_counts),
        "controller_expansion_policy": str(
            getattr(args, "controller_expansion_policy", "legacy") or "legacy"
        ),
        "controller_max_rounds_configured": int(getattr(args, "controller_max_rounds", 0) or 0),
        "controller_max_rounds_effective": (
            int(getattr(args, "controller_max_rounds", 0) or 0) or max_depth + 4
        ),
        "initial_source_counts": dict(initial_source_counts),
        "final_source_counts": dict(final_source_counts),
        "controller_status_counts": dict(controller_status_counts),
        "final_status_counts": dict(final_status_counts),
        "hop_counts": dict(hop_counts),
        "tree_raw_chars": tree_raw_chars,
        "tree_rendered_chars": tree_rendered_chars,
        "tree_compression_ratio": tree_compression_ratio(tree_raw_chars, tree_rendered_chars),
        "tree_render_stage_stats": dict(tree_render_stage_totals),
        "context_truncated_count": context_truncated_count,
    }
    write_json(paths["summary"], summary)
    sample_ids_file = str(getattr(args, "sample_ids_file", "") or "")
    corrected_evaluator_path = Path(__file__).resolve().parent / "eval/evaluate_results_corrected.py"
    output_summarizer_path = Path(__file__).resolve().parent / "eval/summarize_agent_prefix_outputs.py"
    source_state = git_source_state(source_path)
    write_json(paths["meta"], {
        "dataset": args.dataset_name,
        "split": args.split,
        "model_name": args.model_name,
        "reranker_model": args.reranker_model,
        "reranker_model_name": model_dir_name(args.reranker_model),
        "score_artifact_model": args.reranker_model,
        "subgraph_jsonl": str(subgraph_path),
        "rerank_scores_jsonl": str(score_path),
        "simple_index_jsonl": str(simple_path),
        "reranker_batch_size": args.reranker_batch_size,
        "embedding_scores_jsonl": str(embedding_path) if embedding_score_rows and embedding_path is not None else "",
        "runtime_score_model": args.runtime_score_model,
        "runtime_score_model_type": infer_runtime_score_model_type(args.runtime_score_model, args.runtime_score_model_type) if args.runtime_score_model else "",
        "path_score_model": args.runtime_score_model or ("" if relation_only_path_scoring else args.reranker_model),
        "path_score_model_type": infer_runtime_score_model_type(args.runtime_score_model, args.runtime_score_model_type) if args.runtime_score_model else ("" if relation_only_path_scoring else "reranker"),
        "relation_only_path_scoring": bool(relation_only_path_scoring),
        "max_depth": max_depth,
        "initial_lookahead_hops": int(getattr(args, "initial_lookahead_hops", 2) or 2),
        "controller_max_rounds_configured": int(getattr(args, "controller_max_rounds", 0) or 0),
        "controller_max_rounds_effective": (
            int(getattr(args, "controller_max_rounds", 0) or 0) or max_depth + 4
        ),
        "controller_expansion_policy": str(
            getattr(args, "controller_expansion_policy", "legacy") or "legacy"
        ),
        "first_hop_top_k": args.first_hop_top_k,
        "second_hop_top_k": args.second_hop_top_k,
        "extension_hop_top_k": args.second_hop_top_k,
        "top_k_policy": (
            top_k_policies_for_args(args)[0]
            if top_k_policies_for_args(args)[0] == top_k_policies_for_args(args)[1]
            else f"first={top_k_policies_for_args(args)[0]},later={top_k_policies_for_args(args)[1]}"
        ),
        "top_k_policy_configured": str(getattr(args, "top_k_policy", "fixed")),
        "top_k_policy_guard_reason": top_k_policies_for_args(args)[2],
        "first_hop_top_k_policy": top_k_policies_for_args(args)[0],
        "later_hop_top_k_policy": top_k_policies_for_args(args)[1],
        "adaptive_disable_at_first_hop_k": int(getattr(args, "adaptive_disable_at_first_hop_k", 15) or 0),
        "adaptive_high_budget_mode": str(
            getattr(args, "adaptive_high_budget_mode", "fixed_all") or "fixed_all"
        ),
        "first_hop_min_k": int(getattr(args, "first_hop_min_k", 0) or 0),
        "first_hop_max_k": int(getattr(args, "first_hop_max_k", 0) or 0),
        "second_hop_min_k": int(getattr(args, "second_hop_min_k", 0) or 0),
        "second_hop_max_k": int(getattr(args, "second_hop_max_k", 0) or 0),
        "adaptive_score_gap_ratio": as_float(getattr(args, "adaptive_score_gap_ratio", 0.15), 0.15),
        "first_hop_score_gap_ratio": score_gap_ratios_for_args(args)[0],
        "second_hop_score_gap_ratio": score_gap_ratios_for_args(args)[1],
        "prefix_tree_compression": args.prefix_tree_compression,
        "leaf_preview_limit": LEAF_PREVIEW_LIMIT,
        "first_hop_selection_mode": args.first_hop_selection_mode,
        "next_hop_selection_mode": args.next_hop_selection_mode,
        "next_hop_grouping": str(getattr(args, "next_hop_grouping", "relation_prefix") or "relation_prefix"),
        "empty_intersection_fallback": EMPTY_INTERSECTION_FALLBACK,
        "matched_path_limit": args.matched_path_limit,
        "final_alternative_path_limit": args.final_alternative_path_limit,
        "final_answer_policy": args.final_answer_policy,
        "kg_endpoint_fallback_limit": int(getattr(args, "kg_endpoint_fallback_limit", 3) or 0),
        "icl_example_count": args.icl_example_count,
        "terminal_knowledge_samples": args.terminal_knowledge_samples,
        "terminal_knowledge_temperature": args.terminal_knowledge_temperature,
        "temperature": args.temperature,
        "request_seed": int(getattr(args, "request_seed", -1) or -1),
        "experiment_id": str(getattr(args, "experiment_id", "") or ""),
        "server_config_tag": str(getattr(args, "server_config_tag", "") or ""),
        "max_tokens": args.max_tokens,
        "fallback_triple_limit": FALLBACK_TRIPLE_LIMIT,
        "fallback_rerank_candidate_limit": FALLBACK_RERANK_CANDIDATE_LIMIT,
        "response_format": args.response_format,
        "effective_response_format": args.effective_response_format,
        "effective_llm_provider": args.effective_llm_provider,
        "llm_context_limit": DEFAULT_CONTEXT_CHAR_BUDGET,
        "context_char_budget": context_char_budget(args),
        "sample_ids": str(getattr(args, "sample_ids", "") or ""),
        "sample_ids_file": sample_ids_file,
        "openai_api_base": str(getattr(args, "openai_api_base", "") or ""),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "agent_source_path": str(source_path),
        "agent_source_snapshot": str(paths["agent_source_snapshot"]),
        **source_state,
        "corrected_evaluator_path": str(corrected_evaluator_path),
        "output_summarizer_path": str(output_summarizer_path),
        "outputs": {k: str(v) for k, v in paths.items()},
    })
    print(f"saved: {paths['predictions_full']}")


if __name__ == "__main__":
    main()
