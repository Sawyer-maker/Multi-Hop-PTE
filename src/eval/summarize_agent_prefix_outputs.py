from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_RERANK_MODEL,
    graph_triplets,
    iterate_jsonl,
    subgraph_split_root,
    write_json,
)
from build_subgraph_path_index_simple import simple_index_rows_path
from eval.evaluate_results_corrected import eval_results as corrected_eval_results


FULL_SUMMARY_COLS = [
    "Model",
    "Dataset",
    "Method",
    "Hit",
    "Hit@1",
    "F1",
    "EM",
    "Prec",
    "Recall",
    "Micro-F1",
    "LLM Calls",
    "Input Tok",
    "Output Tok",
    "Total Tok",
    "Sample Time(s)",
    "LLM Time(s)",
    "Non-LLM Time(s)",
    "N",
    "Tree Raw Chars",
    "Tree Rendered Chars",
    "Tree Compression Ratio",
]

EXPECTED_FULL_ROWS = {"webqsp": 1628, "cwq": 3531}
FULL_METHOD_LABELS = {
    "qwen8b_reranker": "Qwen3-Reranker-8B_reranker",
    "qwen8b_embedding": "Qwen3-Reranker-8B_embedding",
    "qwen3reranker8b_reranker": "Qwen3-Reranker-8B_reranker",
    "qwen3reranker8b_embedding": "Qwen3-Reranker-8B_embedding",
    "jina_reranker": "jina-reranker-v3_reranker",
    "jina_embedding": "jina-reranker-v3_embedding",
    "qwen3reranker06b_reranker": "Qwen3-Reranker-0.6B_reranker",
    "qwen3reranker06b_embedding": "Qwen3-Reranker-0.6B_embedding",
    "qwen3reranker4b_reranker": "Qwen3-Reranker-4B_reranker",
    "qwen3reranker4b_embedding": "Qwen3-Reranker-4B_embedding",
}
ANSWER_STAGES = {"final_answer", "fallback_answer", "terminal_knowledge_answer"}
PRIMARY_GRID_METHOD = "Qwen3-Reranker-8B_reranker"
PRIMARY_GRID_FH = {"8", "10", "12", "15"}
PRIMARY_GRID_SH = {"4", "5"}
PRIMARY_GRID_ICL = {"1", "2"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="")
    parser.add_argument("--dataset-name", default="", choices=["", "RoG-webqsp", "RoG-cwq"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--reranker-model", default=DEFAULT_RERANK_MODEL)
    parser.add_argument("--output", default="")
    parser.add_argument("--roots", nargs="+", default=[])
    parser.add_argument("--output-dir", default="")
    parser.add_argument(
        "--selection-mode",
        choices=["best-only", "final-grid"],
        default="best-only",
        help="With --roots, best-only keeps one best row per dataset/model/prediction set; final-grid also preserves non-primary ablation rows.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def simple_meta_by_id(args: argparse.Namespace, ids: set[str]) -> dict[str, dict[str, Any]]:
    path = simple_index_rows_path(args.data_root, args.dataset_name, args.split, args.reranker_model)
    meta: dict[str, dict[str, Any]] = {}
    for row in iterate_jsonl(path):
        sample_id = str(row.get("id", ""))
        if sample_id not in ids:
            continue
        ground = row.get("ground", []) or []
        meta[sample_id] = {
            "sub": bool(ground),
            "hop": max((int(item.get("hop", 0) or 0) for item in ground), default=0),
        }
        if len(meta) == len(ids):
            break
    return meta


def triplets_by_id(args: argparse.Namespace, ids: set[str]) -> dict[str, list[tuple[str, str, str]]]:
    path = subgraph_split_root(args.data_root, args.dataset_name, args.split, args.reranker_model)
    rows: dict[str, list[tuple[str, str, str]]] = {}
    for row in iterate_jsonl(path):
        sample_id = str(row.get("id", ""))
        if sample_id not in ids:
            continue
        rows[sample_id] = [(str(head), str(relation), str(tail)) for head, relation, tail in graph_triplets(row["graph"])]
        if len(rows) == len(ids):
            break
    return rows


def row_number(row: dict[str, Any], key: str) -> float:
    try:
        return float(row.get(key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def usage_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    elapsed_seconds = sum(row_number(row, "elapsed_seconds") for row in rows)
    llm_elapsed_seconds = sum(row_number(row, "llm_elapsed_seconds") for row in rows)
    return {
        "llm_call_count": int(sum(row_number(row, "llm_call_count") for row in rows)),
        "llm_prompt_tokens": int(sum(row_number(row, "llm_prompt_tokens") for row in rows)),
        "llm_completion_tokens": int(sum(row_number(row, "llm_completion_tokens") for row in rows)),
        "llm_total_tokens": int(sum(row_number(row, "llm_total_tokens") for row in rows)),
        "sample_elapsed_seconds": elapsed_seconds,
        "llm_elapsed_seconds": llm_elapsed_seconds,
        "non_llm_elapsed_seconds": max(0.0, elapsed_seconds - llm_elapsed_seconds),
    }


def run_slice(
    name: str,
    rows: list[dict[str, Any]],
    sample_meta: dict[str, dict[str, Any]],
    triplets: dict[str, list[tuple[str, str, str]]],
    work_root: Path,
) -> dict[str, Any]:
    work_root.mkdir(parents=True, exist_ok=True)
    for stale in work_root.glob(f"{name}__*"):
        stale.unlink()
    predictions = work_root / f"{name}__predictions.jsonl"
    write_jsonl(predictions, rows)
    try:
        corrected = corrected_eval_results(
            predictions,
            sample_meta,
            triplets,
            output_name=f"{name}__corrected_detailed_eval_result.jsonl",
        )
    finally:
        predictions.unlink(missing_ok=True)
    return {
        "sample_count": len(rows),
        "evaluate_results_corrected": corrected,
        "usage": usage_summary(rows),
    }


def evaluate_prediction_rows(
    predictions_path: Path,
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    sample_meta: dict[str, dict[str, Any]],
    triplets: dict[str, list[tuple[str, str, str]]],
    output_path: Path,
    label: str,
) -> dict[str, Any]:
    def row_sub(row: dict[str, Any]) -> bool:
        sample_id = str(row.get("id", ""))
        return bool(sample_meta.get(sample_id, {}).get("sub", row.get("sub", False)))

    slices = {
        "all": rows,
        "sub_true": [row for row in rows if row_sub(row)],
        "sub_false": [row for row in rows if not row_sub(row)],
    }
    work_root = output_path.parent / f"_eval_slices_{label}"
    metrics = {
        name: run_slice(
            name,
            slice_rows,
            {
                str(row["id"]): sample_meta.get(
                    str(row["id"]),
                    {"sub": bool(row.get("sub", False)), "hop": row.get("hop")},
                )
                for row in slice_rows
            },
            {str(row["id"]): triplets.get(str(row["id"]), []) for row in slice_rows},
            work_root,
        )
        for name, slice_rows in slices.items()
    }
    return {
        "predictions": str(predictions_path),
        "sample_count": len(rows),
        "metrics": metrics,
    }


def evaluate_prediction_file(
    predictions_path: Path,
    args: argparse.Namespace,
    sample_meta: dict[str, dict[str, Any]],
    triplets: dict[str, list[tuple[str, str, str]]],
    output_path: Path,
    label: str,
) -> dict[str, Any]:
    return evaluate_prediction_rows(
        predictions_path,
        read_jsonl(predictions_path),
        args,
        sample_meta,
        triplets,
        output_path,
        label,
    )


def split_prediction_values(values: Any) -> list[str]:
    if values is None:
        return []
    items = [values] if isinstance(values, str) else list(values)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        parts: list[str] = []
        for chunk in re.split(r"[;；\n]+", str(item)):
            text = chunk.strip()
            if not text:
                continue
            if re.search(r",\s*(?:and|or)\s+", text, flags=re.IGNORECASE) or text.count(",") >= 2:
                text = re.sub(r",\s*(?:and|or)\s+", ", ", text, flags=re.IGNORECASE)
                parts.extend(x.strip() for x in text.split(","))
            else:
                parts.append(text)
        for part in parts:
            text = re.sub(r"^(?:served as|serves as|was|were|is|are)\s+(?:an?\s+|the\s+)?", "", part.strip(), flags=re.IGNORECASE)
            if text and text not in seen:
                out.append(text)
                seen.add(text)
    return out


def slim_prediction_row(full_row: dict[str, Any], key: str) -> dict[str, Any]:
    stage = "initial" if key == "initial_prediction" else "final"
    row = dict(full_row)
    row["prediction_stage"] = stage
    row["prediction"] = split_prediction_values(full_row.get(key, []))
    row["prediction_source"] = full_row.get(f"{stage}_source", "")
    row["prediction_hit"] = full_row.get(f"{stage}_hit", "")
    row["ground_truth"] = full_row.get("ground_truth", [])
    return row


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def full_run_parts(name: str) -> dict[str, str]:
    match = re.match(
        r"llm(?P<model>8B|32B)_(?P<method>.+)_(?P<dataset>webqsp|cwq)_fh(?P<fh>\d+)_sh(?P<sh>\d+)_icl(?P<icl>\d+)(?:_(?P<compression>compressed|uncompressed))?$",
        name,
    )
    if not match:
        return {}
    parts = match.groupdict()
    parts["compression"] = parts.get("compression") or "compressed"
    parts["method_label"] = FULL_METHOD_LABELS.get(parts["method"], parts["method"])
    return parts


def completed_full_run_dirs(roots: list[Path]) -> list[Path]:
    out: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if (root / "eval_all_metrics.json").exists():
            candidates = [root]
        else:
            candidates = sorted(
                {path.parent for path in root.glob("*/eval_all_metrics.json")}
                | {path.parent for path in root.glob("*/*/eval_all_metrics.json")}
            )
        for run_dir in candidates:
            resolved = run_dir.resolve()
            if resolved in seen:
                continue
            parts = full_run_parts(run_dir.name)
            expected = EXPECTED_FULL_ROWS.get(parts.get("dataset", ""), 0)
            if not parts or not expected:
                continue
            if count_jsonl(run_dir / "predictions_full.jsonl") < expected:
                continue
            if not (run_dir / "eval_all_metrics.json").stat().st_size:
                continue
            seen.add(resolved)
            out.append(run_dir)
    return out


def is_sub_true(row: dict[str, Any]) -> bool:
    if "sub" in row:
        return bool(row.get("sub"))
    try:
        return int(row.get("hop") or 0) > 0
    except (TypeError, ValueError):
        return False


def full_rows_for_slice(rows: list[dict[str, Any]], slice_name: str) -> list[dict[str, Any]]:
    if slice_name == "all":
        return rows
    return [row for row in rows if is_sub_true(row)]


def call_usage(call: dict[str, Any]) -> tuple[int, int, int, float]:
    usage = call.get("usage") or {}
    prompt = int(usage.get("prompt_tokens") or call.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or call.get("completion_tokens") or 0)
    total = int(usage.get("total_tokens") or call.get("total_tokens") or prompt + completion)
    elapsed = float(call.get("elapsed_seconds") or 0.0)
    return prompt, completion, total, elapsed


def is_controller_stage(stage: str) -> bool:
    return (
        stage == "initial_controller"
        or stage == "first_hop_recovery"
        or stage.startswith("expansion_")
        or stage.startswith("full_nodes_controller_")
    )


def selected_calls(row: dict[str, Any], pred_set: str) -> list[dict[str, Any]]:
    calls = [call for call in (row.get("llm_calls") or []) if isinstance(call, dict)]
    if pred_set == "final":
        return calls

    initial_source = str(row.get("initial_source", ""))
    selected = [call for call in calls if is_controller_stage(str(call.get("stage", "")))]
    if initial_source == "terminal_knowledge_answer":
        selected.extend(call for call in calls if str(call.get("stage", "")) == "terminal_knowledge_answer")
    elif initial_source in {"terminal_fallback", "final_fallback"}:
        selected.extend(call for call in calls if str(call.get("stage", "")) == "fallback_answer")
    return selected


def usage_for_rows(rows: list[dict[str, Any]], pred_set: str) -> dict[str, float]:
    call_count = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    llm_elapsed = 0.0
    sample_elapsed = sum(float(row.get("elapsed_seconds") or 0.0) for row in rows)
    for row in rows:
        calls = selected_calls(row, pred_set)
        call_count += len(calls)
        for call in calls:
            prompt, completion, total, elapsed = call_usage(call)
            prompt_tokens += prompt
            completion_tokens += completion
            total_tokens += total
            llm_elapsed += elapsed
    return {
        "llm_call_count": float(call_count),
        "llm_prompt_tokens": float(prompt_tokens),
        "llm_completion_tokens": float(completion_tokens),
        "llm_total_tokens": float(total_tokens),
        "sample_elapsed_seconds": sample_elapsed,
        "llm_elapsed_seconds": llm_elapsed,
        "non_llm_elapsed_seconds": max(0.0, sample_elapsed - llm_elapsed),
    }


def tree_stats_for_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    raw = sum(float(row.get("tree_raw_chars") or 0.0) for row in rows)
    rendered = sum(float(row.get("tree_rendered_chars") or 0.0) for row in rows)
    return {
        "tree_raw_chars": raw,
        "tree_rendered_chars": rendered,
        "tree_compression_ratio": (rendered / raw) if raw else 0.0,
    }


def metric_value(metrics: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in metrics:
            return metrics.get(name)
    return ""


def per_sample(value: float, n: int) -> float:
    return float(value) / float(n) if n else 0.0


def rounded(value: float) -> float:
    return round(float(value), 4)


def extract_row(
    parts: dict[str, str],
    pred_set: str,
    metrics: dict[str, Any],
    usage: dict[str, float],
    tree_stats: dict[str, float],
    n: int,
) -> dict[str, Any]:
    erc = metrics.get("evaluate_results_corrected", {})
    method = "_".join(
        [
            parts.get("method_label", ""),
            f"fh{parts.get('fh', '')}",
            f"sh{parts.get('sh', '')}",
            f"icl{parts.get('icl', '')}",
            parts.get("compression", "compressed"),
            pred_set,
        ]
    )
    return {
        "Model": parts.get("model", ""),
        "Dataset": parts.get("dataset", ""),
        "Method": method,
        "Hit": metric_value(erc, "hit_any", "hit"),
        "Hit@1": metric_value(erc, "hit_at_1", "hit@1", "hit"),
        "F1": metric_value(erc, "f1"),
        "EM": metric_value(erc, "exact_match", "em"),
        "Prec": metric_value(erc, "precision"),
        "Recall": metric_value(erc, "recall"),
        "Micro-F1": metric_value(erc, "micro_f1"),
        "LLM Calls": rounded(per_sample(usage["llm_call_count"], n)),
        "Input Tok": rounded(per_sample(usage["llm_prompt_tokens"], n)),
        "Output Tok": rounded(per_sample(usage["llm_completion_tokens"], n)),
        "Total Tok": rounded(per_sample(usage["llm_total_tokens"], n)),
        "Sample Time(s)": rounded(per_sample(usage["sample_elapsed_seconds"], n)),
        "LLM Time(s)": rounded(per_sample(usage["llm_elapsed_seconds"], n)),
        "Non-LLM Time(s)": rounded(per_sample(usage["non_llm_elapsed_seconds"], n)),
        "N": n,
        "Tree Raw Chars": rounded(per_sample(tree_stats["tree_raw_chars"], n)),
        "Tree Rendered Chars": rounded(per_sample(tree_stats["tree_rendered_chars"], n)),
        "Tree Compression Ratio": round(float(tree_stats["tree_compression_ratio"]), 6),
        "_pred_set": pred_set,
        "_method_label": parts.get("method_label", ""),
        "_fh": parts.get("fh", ""),
        "_sh": parts.get("sh", ""),
        "_icl": parts.get("icl", ""),
        "_compression": parts.get("compression", "compressed"),
    }


def public_full_row(row: dict[str, Any]) -> dict[str, Any]:
    return {col: row.get(col, "") for col in FULL_SUMMARY_COLS}


def full_hit1(row: dict[str, Any]) -> float:
    try:
        return float(row.get("Hit@1") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def is_primary_grid(row: dict[str, Any]) -> bool:
    return (
        row.get("_method_label") == PRIMARY_GRID_METHOD
        and row.get("_compression") == "compressed"
        and str(row.get("_fh")) in PRIMARY_GRID_FH
        and str(row.get("_sh")) in PRIMARY_GRID_SH
        and str(row.get("_icl")) in PRIMARY_GRID_ICL
    )


def selected_full_rows(rows: list[dict[str, Any]], selection_mode: str) -> list[dict[str, Any]]:
    best: dict[tuple[str, str, str], dict[str, Any]] = {}
    preserved: list[dict[str, Any]] = []
    for row in rows:
        use_for_best = selection_mode == "best-only" or is_primary_grid(row)
        if not use_for_best:
            preserved.append(row)
            continue
        key = (str(row.get("Dataset", "")), str(row.get("Model", "")), str(row.get("_pred_set", "")))
        if key not in best or full_hit1(row) > full_hit1(best[key]):
            best[key] = row
    ordered_best = [best[key] for key in sorted(best)]
    if selection_mode == "best-only":
        return ordered_best
    return ordered_best + sorted(
        preserved,
        key=lambda row: (
            str(row.get("Dataset", "")),
            str(row.get("Model", "")),
            str(row.get("Method", "")),
        ),
    )


def write_full_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FULL_SUMMARY_COLS)
        writer.writeheader()
        for row in rows:
            writer.writerow(public_full_row(row))


def collect_full_rows(roots: list[Path]) -> dict[str, list[dict[str, Any]]]:
    rows_by_slice: dict[str, list[dict[str, Any]]] = {"all": [], "subset=true": []}
    for run_dir in completed_full_run_dirs(roots):
        parts = full_run_parts(run_dir.name)
        full_rows = read_jsonl(run_dir / "predictions_full.jsonl")
        metrics_json = read_json(run_dir / "eval_all_metrics.json")
        prediction_sets = metrics_json.get("prediction_sets") or {}
        for slice_name, metric_key in [("all", "all"), ("subset=true", "sub_true")]:
            slice_rows = full_rows_for_slice(full_rows, slice_name)
            tree_stats = tree_stats_for_rows(slice_rows)
            for pred_set in ["initial", "final"]:
                metrics = (((prediction_sets.get(pred_set) or {}).get("metrics") or {}).get(metric_key) or {})
                if not metrics:
                    continue
                n = int((metrics.get("evaluate_results_corrected") or {}).get("total_count") or len(slice_rows))
                usage = usage_for_rows(slice_rows, pred_set)
                rows_by_slice[slice_name].append(extract_row(parts, pred_set, metrics, usage, tree_stats, n))
    for slice_name in rows_by_slice:
        rows_by_slice[slice_name].sort(
            key=lambda row: (
                str(row.get("Dataset", "")),
                str(row.get("Model", "")),
                str(row.get("Method", "")),
            )
        )
    return rows_by_slice


def write_full_summary_outputs(args: argparse.Namespace) -> None:
    roots = [Path(root).resolve() for root in args.roots]
    output_dir = Path(args.output_dir).resolve() if args.output_dir else roots[0]
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_slice = collect_full_rows(roots)

    all_rows = rows_by_slice["all"]
    subset_rows = rows_by_slice["subset=true"]
    selected_all = selected_full_rows(all_rows, args.selection_mode)
    selected_subset = selected_full_rows(subset_rows, args.selection_mode)
    write_full_csv(output_dir / "all.csv", all_rows)
    write_full_csv(output_dir / "subset=true.csv", subset_rows)
    write_full_csv(output_dir / "selected_best_hit1_all.csv", selected_all)
    write_full_csv(output_dir / "selected_best_hit1_subset=true.csv", selected_subset)

    summary = {
        "roots": [str(root) for root in roots],
        "selection_mode": args.selection_mode,
        "row_counts": {
            "all": len(all_rows),
            "subset=true": len(subset_rows),
            "selected_best_hit1_all": len(selected_all),
            "selected_best_hit1_subset=true": len(selected_subset),
        },
        "outputs": {
            "all": str(output_dir / "all.csv"),
            "subset=true": str(output_dir / "subset=true.csv"),
            "selected_best_hit1_all": str(output_dir / "selected_best_hit1_all.csv"),
            "selected_best_hit1_subset=true": str(output_dir / "selected_best_hit1_subset=true.csv"),
        },
    }
    write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    args = parse_args()
    if args.roots:
        write_full_summary_outputs(args)
        return
    if not args.predictions:
        raise SystemExit("--predictions is required unless --roots is provided")
    predictions_path = Path(args.predictions)
    output_path = Path(args.output) if args.output else predictions_path.with_name("eval_all_metrics.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(predictions_path)
    ids = {str(row.get("id", "")) for row in rows if str(row.get("id", ""))}
    meta = simple_meta_by_id(args, ids)
    triplets = triplets_by_id(args, ids)

    initial_path = output_path.parent / "predictions_initial.jsonl"
    initial_rows = [slim_prediction_row(row, "initial_prediction") for row in rows]
    final_rows = [slim_prediction_row(row, "final_prediction") for row in rows]
    write_jsonl(initial_path, initial_rows)
    (output_path.parent / "predictions_final.jsonl").unlink(missing_ok=True)

    evaluated_sets: dict[str, dict[str, Any]] = {
        "initial": evaluate_prediction_file(initial_path, args, meta, triplets, output_path, "initial"),
        "final": evaluate_prediction_rows(predictions_path, final_rows, args, meta, triplets, output_path, "final"),
    }

    report = {
        "predictions_full": str(predictions_path),
        "dataset": args.dataset_name,
        "split": args.split,
        "prediction_sets": evaluated_sets,
    }
    write_json(output_path, report)
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
