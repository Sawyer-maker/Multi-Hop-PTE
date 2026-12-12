"""Prepare a RoG test split, run Multi-Hop PTE, and report the final answers' metrics."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODES = {"relation": "relation_only", "path": "path_only", "union": "union"}
RECOVERY = {"r2p": "path", "r2u": "union"}


def run(script, **options):
    command = [sys.executable, str(ROOT / "src" / script)]
    for key, value in options.items():
        if value is True:
            command.append("--" + key.replace("_", "-"))
            continue
        if value is not None:
            command.extend(["--" + key.replace("_", "-"), str(value)])
    subprocess.run(command, check=True)


def combine(relation_path, recovery_path, output_path):
    """Use the independent second run only if the Relation controller stopped short."""
    def read(path):
        with path.open() as source:
            return {row["id"]: row for row in map(json.loads, source)}

    relation, recovery = read(relation_path), read(recovery_path)
    if relation.keys() != recovery.keys():
        raise ValueError("Relation and recovery must cover the same question IDs")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as output:
        for qid, first in relation.items():
            row = first
            if first["controller_status"] != "answerable":
                row = recovery[qid].copy()
                row["controller_status"] = first["controller_status"]
                row["controller_stop_reason"] = first["controller_stop_reason"]
                row["final_source"] = "controlled_recovery:" + row["final_source"]
                row["llm_calls"] = first["llm_calls"] + row["llm_calls"]
                for key in ("llm_call_count", "llm_prompt_tokens", "llm_completion_tokens",
                            "llm_total_tokens", "llm_elapsed_seconds", "elapsed_seconds"):
                    row[key] += first[key]
            print(json.dumps(row, ensure_ascii=False), file=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["webqsp", "cwq"], default="webqsp")
    parser.add_argument("--model", choices=["8B", "32B"], default="8B")
    parser.add_argument("--strategy", choices=[*MODES, *RECOVERY], default="relation")
    parser.add_argument("--limit", type=int, default=1, help="First N test questions. Use 0 for the full test set.")
    parser.add_argument("--stage", choices=["all", "prepare", "run"], default="all")
    parser.add_argument("--scoring", choices=["sglang", "local"], default="sglang")
    parser.add_argument("--reranker", choices=["0.6B", "8B"], default="8B")
    parser.add_argument("--embedding", choices=["0.6B", "8B"], help="Rank retained graph items by embedding similarity.")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")

    if args.scoring == "sglang":
        os.environ.setdefault("PTE_RERANK_URL", "http://127.0.0.1:30002/v1/rerank")
        os.environ.setdefault("PTE_EMBED_URL", "http://127.0.0.1:30001/v1/embeddings")
    else:
        os.environ.pop("PTE_RERANK_URL", None)
        os.environ.pop("PTE_EMBED_URL", None)
    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")

    config = json.loads((ROOT / "configs/recorded_relation_runs.json").read_text())
    name = f"{args.dataset}_{args.model.lower()}"
    params = {**config["shared"], **config["runs"][name]}
    params["reranker_model"] = f"Qwen/Qwen3-Reranker-{args.reranker}"
    embed = f"Qwen/Qwen3-Embedding-{args.embedding}" if args.embedding else None

    scope = f"first-{args.limit}" if args.limit else "full"
    work = args.work_dir.resolve() / args.scoring / scope
    data = work / "data"
    graph = data / "subgraph_dataset" / Path(params["reranker_model"]).name / args.dataset
    index = graph / "test_subgraph_path_index_simple_meta.json"
    inputs = dict(data_root=data, dataset_name=params["dataset_name"], split="test", reranker_model=params["reranker_model"])
    prepare = dict(**inputs, reranker_batch_size=params["reranker_batch_size"], max_samples=args.limit)
    embedding_scores = graph / "Embedding" / f"test_rerank_{Path(embed).name}_scores.jsonl" if embed else None

    def embedding_ready():
        if not embed:
            return True
        stats = embedding_scores.with_name(embedding_scores.stem + "_stats.json")
        return embedding_scores.exists() and stats.exists() and "embedding_scores_jsonl" in json.loads(stats.read_text())

    if args.stage != "run":
        if not (graph / "test_meta.json").exists():
            run("build_subgraph_dataset.py", **prepare)
        if not index.exists():
            run("build_subgraph_path_index_simple.py", **prepare, force=True)
        if not embedding_ready():
            run("build_subgraph_dataset.py", **prepare, embed_model=embed, embed_only=True)
        if args.stage == "prepare":
            print(f"Prepared {graph}")
            return

    if not index.exists() or not embedding_ready():
        parser.error("Run --stage prepare with the same dataset, scoring models and limit first.")
    output = work / f"reranker-{args.reranker}"
    if embed:
        output /= f"embedding-{args.embedding}"
        params["embedding_scores_jsonl"] = embedding_scores
    runs = output / name
    strategies = ["relation", RECOVERY[args.strategy]] if args.strategy in RECOVERY else [args.strategy]
    for strategy in strategies:
        options = params.copy()
        options["first_hop_selection_mode"] = options["next_hop_selection_mode"] = MODES[strategy]
        if strategy != "relation":
            options["reranker_batch_size"] = 64
            options["runtime_score_model"] = embed
        run("run_agent_prefix_reasoning.py", **options, data_root=data, output_dir=runs / strategy,
            max_samples=args.limit, openai_api_base=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:30000/v1"))

    output = runs / args.strategy
    if args.strategy in RECOVERY:
        combine(runs / "relation/predictions_full.jsonl",
                runs / RECOVERY[args.strategy] / "predictions_full.jsonl", output / "predictions_full.jsonl")
    report = output / "eval_all_metrics.json"
    run("eval/summarize_agent_prefix_outputs.py", **inputs, predictions=output / "predictions_full.jsonl", output=report)
    metrics = json.loads(report.read_text())["prediction_sets"]["final"]["metrics"]
    expected = json.loads((graph / "test_meta.json").read_text())["row_count"]
    if metrics["all"]["sample_count"] != expected:
        raise ValueError(f"Expected predictions for {expected} prepared questions")
    print("Split     N     Hit (%)   Hit@1 (%)      F1 (%)      EM (%)")
    for label, key in [("all", "all"), ("subset", "sub_true")]:
        count = metrics[key]["sample_count"]
        scores = metrics[key]["evaluate_results_corrected"]
        values = ("hit_any", "hit_at_1", "f1", "exact_match")
        print(f"{label:<7}{count:4d}" + ("".join(f"{scores[k]:12.4f}" for k in values) if count else ""))


if __name__ == "__main__":
    main()
