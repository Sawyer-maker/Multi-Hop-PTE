from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_RERANK_MODEL,
    PATH_RETRIEVAL_QUERY_PROMPT_NAME,
    RELATION_RETRIEVAL_QUERY_PROMPT_NAME,
    EmbeddingModel,
    PATH_RERANK_PROMPT_NAME,
    RELATION_RERANK_PROMPT_NAME,
    RerankerModel,
    append_jsonl,
    dedupe_graph_triplets,
    default_batch_size_for_model,
    is_mid_or_cvt_node,
    iterate_jsonl,
    load_relation_text_map,
    model_dir_name,
    normalize_question,
    path_document_text,
    project_path_str,
    relation_document_text,
    stable_unique_texts,
    subgraph_split_root,
    write_json,
)


GRAPH_RECORD_SCHEMA = [
    "head",
    "relation",
    "tail",
    "original_relation_candidate_count",
    "cvt_flag",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", default="RoG-webqsp,RoG-cwq")
    parser.add_argument("--split", default="test")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--embed-model", help="Optionally score the retained graph with an embedding model.")
    parser.add_argument("--reranker-model", default=DEFAULT_RERANK_MODEL)
    parser.add_argument("--reranker-device", default=None)
    parser.add_argument("--reranker-batch-size", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--relation-text-strategy", default="research_v2_prefix_clean")
    parser.add_argument("--relation-map-path", default="")
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--embed-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--keep-all-triples",
        action="store_true",
        help="Keep every triple per (head, tail) pair instead of only the top-1 by reranker score.",
    )
    parser.add_argument(
        "--output-name",
        default="",
        help="Override the subgraph_dataset output directory name (default: derived from --reranker-model).",
    )
    return parser.parse_args()


def resolve_output_model_name(args: argparse.Namespace) -> str:
    return args.output_name or args.reranker_model


def cvt_flag(head: str, tail: str) -> int:
    head_is_cvt = is_mid_or_cvt_node(head)
    tail_is_cvt = is_mid_or_cvt_node(tail)
    if head_is_cvt and tail_is_cvt:
        return 2
    if head_is_cvt:
        return 1
    if tail_is_cvt:
        return 3
    return -1


def normalize_source_sample(sample: dict[str, Any]) -> dict[str, Any]:
    raw_graph = sample["graph"]
    graph = dedupe_graph_triplets(raw_graph)
    return {
        "id": str(sample["id"]).strip(),
        "question": normalize_question(sample["question"]),
        "q_entity": stable_unique_texts(sample["q_entity"]),
        "a_entity": stable_unique_texts(sample["a_entity"]),
        "answer": stable_unique_texts(sample["answer"]),
        "choices": sample["choices"],
        "graph": graph,
        "raw_graph_triple_count": len(raw_graph),
        "dedup_graph_triple_count": len(graph),
    }


def source_rows(dataset_name: str, split: str):
    seen_ids = set()
    for sample in load_dataset(f"rmanluo/{dataset_name}", split=split):
        sample_id = str(sample["id"]).strip()
        if sample_id not in seen_ids:
            seen_ids.add(sample_id)
            yield normalize_source_sample(sample)


def score_documents(reranker: RerankerModel, question: str, documents: list[str], prompt_name: str) -> list[float]:
    documents = list(documents)
    if not documents:
        return []
    return [float(score) for score in reranker.score(question, documents, prompt_name)]


def update_score_summary(acc: dict[str, Any], scores: list[float]) -> None:
    for score in scores:
        value = float(score)
        acc["count"] += 1
        acc["sum"] += value
        acc["sum_sq"] += value * value
        acc["min"] = value if acc["min"] is None else min(float(acc["min"]), value)
        acc["max"] = value if acc["max"] is None else max(float(acc["max"]), value)
        acc["unique_values"].add(value)


def score_summary_payload(acc: dict[str, Any]) -> dict[str, Any]:
    count = int(acc["count"])
    total = float(acc["sum"])
    mean = total / count if count else 0.0
    variance = float(acc["sum_sq"]) / count - mean * mean if count else 0.0
    return {
        "count": count,
        "min": float(acc["min"]) if acc["min"] is not None else 0.0,
        "max": float(acc["max"]) if acc["max"] is not None else 0.0,
        "mean": mean,
        "std": float(np.sqrt(max(0.0, variance))),
        "unique_count": len(acc["unique_values"]),
    }


def new_score_accumulator() -> dict[str, Any]:
    return {"count": 0, "sum": 0.0, "sum_sq": 0.0, "min": None, "max": None, "unique_values": set()}


def completed_sample_ids(sample_stats_path: Path) -> set[str]:
    if not sample_stats_path.exists():
        return set()
    payload = json.loads(sample_stats_path.read_text(encoding="utf-8"))
    return set((payload.get("samples") or {}).keys())


def load_score_accumulators(score_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    relation_acc = new_score_accumulator()
    triple_acc = new_score_accumulator()
    for row in iterate_jsonl(score_path):
        update_score_summary(relation_acc, [float(item[2]) for item in row["relation_scores"]])
        update_score_summary(triple_acc, [float(item[4]) for item in row["triple_scores"]])
    return relation_acc, triple_acc


def graph_count_stats(rows: list[list[Any]]) -> dict[str, Any]:
    nodes: list[str] = []
    relations: list[str] = []
    cvt_nodes: set[str] = set()
    for head, relation, tail, *_ in rows:
        nodes.extend([head, tail])
        relations.append(relation)
        if is_mid_or_cvt_node(head):
            cvt_nodes.add(head)
        if is_mid_or_cvt_node(tail):
            cvt_nodes.add(tail)
    unique_nodes = set(nodes)
    cvt_ratio = len(cvt_nodes) / len(unique_nodes) if unique_nodes else 0.0
    return {
        "triple_count": len(rows),
        "node_mention_count": len(nodes),
        "unique_node_count": len(unique_nodes),
        "unique_relation_count": len(set(relations)),
        "cvt_node_count": len(cvt_nodes),
        "cvt_node_ratio_pct": round(cvt_ratio * 100, 2),
    }


def process_sample(
    sample: dict[str, Any],
    reranker: RerankerModel,
    relation_text_strategy: str,
    relation_map: dict[str, str],
    keep_all_triples: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    total_start = time.perf_counter()
    question = sample["question"]
    raw_graph = sample["graph"]
    stage_times: dict[str, float] = {}

    t0 = time.perf_counter()
    triple_items = [
        (
            head,
            relation,
            tail,
            path_document_text(
                [head, tail],
                [relation],
                relation_strategy="research_v2_no_prefix_raw",
                path_strategy="spaced_arrow",
                relation_map=relation_map,
            ),
        )
        for head, relation, tail in raw_graph
    ]
    triple_score_values = score_documents(reranker, question, [item[3] for item in triple_items], PATH_RERANK_PROMPT_NAME)
    triple_score_by_key = {
        (head, relation, tail): float(score)
        for (head, relation, tail, _), score in zip(triple_items, triple_score_values, strict=True)
    }
    triple_text_by_key = {
        (head, relation, tail): text
        for head, relation, tail, text in triple_items
    }
    stage_times["triple_path_score_s"] = time.perf_counter() - t0

    graph_rows: list[list[Any]] = []
    t0 = time.perf_counter()
    head_tail_candidates: dict[tuple[str, str], list[tuple[str, str, str]]] = defaultdict(list)
    for head, relation, tail in raw_graph:
        head_tail_candidates[(head, tail)].append((head, relation, tail))
    for candidates in head_tail_candidates.values():
        if keep_all_triples:
            selected_triples = candidates
        else:
            selected_triples = [max(candidates, key=lambda item: triple_score_by_key[item])]
        candidate_count = len(candidates)
        for head, relation, tail in selected_triples:
            graph_rows.append([head, relation, tail, candidate_count, cvt_flag(head, tail)])
    stage_times["head_tail_triple_select_s"] = time.perf_counter() - t0

    kept_triples = [(str(row[0]), str(row[1]), str(row[2])) for row in graph_rows]
    triple_scores = sorted(
        [
            [
                head,
                relation,
                tail,
                triple_text_by_key[(head, relation, tail)],
                float(triple_score_by_key[(head, relation, tail)]),
            ]
            for head, relation, tail in kept_triples
        ],
        key=lambda item: (-float(item[4]), str(item[3]), str(item[0]), str(item[1]), str(item[2])),
    )

    t0 = time.perf_counter()
    relation_items = sorted(
        {
            (
                str(row[1]),
                relation_document_text(str(row[1]), strategy=relation_text_strategy, relation_map=relation_map),
            )
            for row in graph_rows
        },
        key=lambda item: (item[1], item[0]),
    )
    relation_score_values = score_documents(reranker, question, [item[1] for item in relation_items], RELATION_RERANK_PROMPT_NAME)
    relation_scores = sorted(
        [
            [relation, text, float(score)]
            for (relation, text), score in zip(relation_items, relation_score_values, strict=True)
        ],
        key=lambda item: (-float(item[2]), str(item[1]), str(item[0])),
    )
    stage_times["relation_score_s"] = time.perf_counter() - t0

    subgraph_row = {
        "id": sample["id"],
        "question": question,
        "q_entity": sample["q_entity"],
        "a_entity": sample["a_entity"],
        "answer": sample["answer"],
        "choices": sample["choices"],
        "graph": graph_rows,
        "raw_subgraph_triple_count": len(raw_graph),
        "dedup_subgraph_triple_count": len(graph_rows),
    }
    score_row = {
        "id": sample["id"],
        "question": question,
        "question_entities": sample["q_entity"],
        "answers": sample["answer"],
        "answer_entities": sample["a_entity"],
        "relation_scores": relation_scores,
        "triple_scores": triple_scores,
    }
    sample_stats = {
        "relation_text_count": len(relation_items),
        "raw_triple_text_count": len(triple_items),
        "triple_text_count": len(triple_scores),
        "stage_times_s": {k: round(v, 2) for k, v in stage_times.items()},
        "total_time_s": round(time.perf_counter() - total_start, 2),
        "before_dedupe": graph_count_stats([[h, r, t] for h, r, t in raw_graph]),
        "after_dedupe": graph_count_stats(graph_rows),
    }
    return subgraph_row, score_row, sample_stats


def process_split(args: argparse.Namespace, dataset_name: str, split: str, reranker: RerankerModel, relation_map: dict[str, str]) -> None:
    subgraph_path = subgraph_split_root(args.data_root, dataset_name, split, resolve_output_model_name(args))
    output_dir = subgraph_path.parent
    score_path = output_dir / f"{split}_rerank_scores.jsonl"
    score_stats_path = output_dir / f"{split}_rerank_scores_stats.json"
    sample_stats_path = output_dir / f"{split}_sample_stats.json"
    meta_path = output_dir / f"{split}_meta.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.force:
        for path in [subgraph_path, score_path, score_stats_path, sample_stats_path, meta_path]:
            if path.exists():
                path.unlink()

    completed_ids = completed_sample_ids(sample_stats_path)
    relation_acc, triple_acc = load_score_accumulators(score_path)
    sample_stats_payload = (
        json.loads(sample_stats_path.read_text(encoding="utf-8"))
        if sample_stats_path.exists()
        else {"dataset": dataset_name, "split": split, "samples": {}}
    )
    processed_this_run = 0

    iterator = enumerate(source_rows(dataset_name, split))
    for sample_index, sample in tqdm(iterator, desc=f"subgraph:{dataset_name}:{split}"):
        if args.max_samples > 0 and sample_index >= args.max_samples:
            break
        sample_id = str(sample["id"])
        if sample_id in completed_ids:
            continue
        subgraph_row, score_row, sample_stats = process_sample(
            sample,
            reranker,
            args.relation_text_strategy,
            relation_map,
            args.keep_all_triples,
        )
        append_jsonl(subgraph_path, subgraph_row)
        append_jsonl(score_path, score_row)
        sample_stats_payload["samples"][sample_id] = sample_stats
        sample_stats_payload["processed_count"] = len(sample_stats_payload["samples"])
        write_json(sample_stats_path, sample_stats_payload)
        update_score_summary(relation_acc, [float(item[2]) for item in score_row["relation_scores"]])
        update_score_summary(triple_acc, [float(item[4]) for item in score_row["triple_scores"]])
        processed_this_run += 1
        write_json(
            score_stats_path,
            {
                "dataset": dataset_name,
                "split": split,
                "relation_scores": score_summary_payload(relation_acc),
                "triple_scores": score_summary_payload(triple_acc),
            },
        )

    samples_list = list(sample_stats_payload["samples"].values())
    total_before = {
        "triple_count": sum(s["before_dedupe"]["triple_count"] for s in samples_list),
        "node_mention_count": sum(s["before_dedupe"]["node_mention_count"] for s in samples_list),
        "unique_node_count": sum(s["before_dedupe"]["unique_node_count"] for s in samples_list),
        "unique_relation_count": sum(s["before_dedupe"]["unique_relation_count"] for s in samples_list),
        "cvt_node_count": sum(s["before_dedupe"]["cvt_node_count"] for s in samples_list),
    }
    total_before["cvt_node_ratio_pct"] = round(
        total_before["cvt_node_count"] / total_before["unique_node_count"] * 100, 2
    ) if total_before["unique_node_count"] > 0 else 0.0

    total_after = {
        "triple_count": sum(s["after_dedupe"]["triple_count"] for s in samples_list),
        "node_mention_count": sum(s["after_dedupe"]["node_mention_count"] for s in samples_list),
        "unique_node_count": sum(s["after_dedupe"]["unique_node_count"] for s in samples_list),
        "unique_relation_count": sum(s["after_dedupe"]["unique_relation_count"] for s in samples_list),
        "cvt_node_count": sum(s["after_dedupe"]["cvt_node_count"] for s in samples_list),
    }
    total_after["cvt_node_ratio_pct"] = round(
        total_after["cvt_node_count"] / total_after["unique_node_count"] * 100, 2
    ) if total_after["unique_node_count"] > 0 else 0.0

    total_stage_times = {
        "triple_path_score_s": round(
            sum(s["stage_times_s"].get("triple_path_score_s", 0) for s in samples_list), 2
        ),
        "head_tail_triple_select_s": round(
            sum(s["stage_times_s"].get("head_tail_triple_select_s", 0) for s in samples_list), 2
        ),
        "relation_score_s": round(
            sum(s["stage_times_s"].get("relation_score_s", 0) for s in samples_list), 2
        ),
    }

    sample_stats_payload["total_stats"] = {
        "raw_triple_count": total_before["triple_count"],
        "dedup_triple_count": total_after["triple_count"],
        "relation_text_count": sum(s["relation_text_count"] for s in samples_list),
        "triple_text_count": sum(s["triple_text_count"] for s in samples_list),
        "total_time_s": round(sum(s["total_time_s"] for s in samples_list), 2),
        "stage_times_s": total_stage_times,
        "before_dedupe": total_before,
        "after_dedupe": total_after,
    }

    ordered_payload = {
        "dataset": sample_stats_payload["dataset"],
        "split": sample_stats_payload["split"],
        "samples": sample_stats_payload["samples"],
        "processed_count": sample_stats_payload["processed_count"],
        "total_stats": sample_stats_payload["total_stats"],
    }
    sample_stats_payload = ordered_payload
    write_json(sample_stats_path, sample_stats_payload)

    relation_summary = score_summary_payload(relation_acc)
    triple_summary = score_summary_payload(triple_acc)
    write_json(
        score_stats_path,
        {
            "dataset": dataset_name,
            "split": split,
            "relation_scores": relation_summary,
            "triple_scores": triple_summary,
        },
    )
    write_json(
        meta_path,
        {
            "dataset": dataset_name,
            "split": split,
            "row_count": len(sample_stats_payload["samples"]),
            "processed_this_run": processed_this_run,
            "reranker_model": args.reranker_model,
            "reranker_model_name": model_dir_name(args.reranker_model),
            "output_name": resolve_output_model_name(args),
            "keep_all_triples": bool(args.keep_all_triples),
            "relation_text_strategy": args.relation_text_strategy,
            "triple_relation_text_strategy": "research_v2_no_prefix_raw",
            "relation_map_path": args.relation_map_path,
            "graph_record_schema": GRAPH_RECORD_SCHEMA,
            "subgraph_jsonl": project_path_str(subgraph_path),
            "rerank_scores_jsonl": project_path_str(score_path),
            "rerank_score_stats_json": project_path_str(score_stats_path),
            "sample_stats_json": project_path_str(sample_stats_path),
        },
    )
    print(f"saved: {subgraph_path}")


def embedding_output_paths(args: argparse.Namespace, dataset_name: str, split: str) -> dict[str, Path]:
    root = subgraph_split_root(args.data_root, dataset_name, split, resolve_output_model_name(args)).parent / "Embedding"
    prefix = f"{split}_rerank_{model_dir_name(args.embed_model)}"
    return {
        "root": root,
        "scores": root / f"{prefix}_scores.jsonl",
        "stats": root / f"{prefix}_scores_stats.json",
        "sample_stats": root / f"{prefix}_sample_stats.json",
    }


def load_embedding_score_accumulators(score_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    path_acc = new_score_accumulator()
    relation_acc = new_score_accumulator()
    if not score_path.exists():
        return path_acc, relation_acc
    for row in iterate_jsonl(score_path):
        update_score_summary(path_acc, [float(item[1]) for item in row.get("path_scores", [])])
        update_score_summary(relation_acc, [float(item[1]) for item in row.get("relation_scores", [])])
    return path_acc, relation_acc


def score_embeddings(
    embedder: EmbeddingModel,
    question: str,
    documents: list[str],
    prompt_name: str,
    batch_size: int,
) -> list[float]:
    if not documents:
        return []
    query = embedder.encode([question], prompt_name=prompt_name, batch_profile="query")
    document_embeddings = embedder.encode(documents, batch_size=batch_size, batch_profile="doc")
    return [float(score) for score in embedder.similarity(query, document_embeddings)[0]]


def score_path_embeddings(embedder: EmbeddingModel, question: str, path_texts: list[str], batch_size: int) -> list[float]:
    return score_embeddings(embedder, question, path_texts, PATH_RETRIEVAL_QUERY_PROMPT_NAME, batch_size)


def score_relation_embeddings(embedder: EmbeddingModel, question: str, relation_texts: list[str], batch_size: int) -> list[float]:
    return score_embeddings(embedder, question, relation_texts, RELATION_RETRIEVAL_QUERY_PROMPT_NAME, batch_size)


def process_embedding_split(args: argparse.Namespace, dataset_name: str, split: str, embedder: EmbeddingModel) -> None:
    score_path = subgraph_split_root(args.data_root, dataset_name, split, resolve_output_model_name(args)).parent / f"{split}_rerank_scores.jsonl"
    if not score_path.exists():
        raise FileNotFoundError(f"missing rerank score file: {project_path_str(score_path)}")
    paths = embedding_output_paths(args, dataset_name, split)
    paths["root"].mkdir(parents=True, exist_ok=True)
    if args.force:
        for key in ["scores", "stats", "sample_stats"]:
            if paths[key].exists():
                paths[key].unlink()

    completed_ids = completed_sample_ids(paths["sample_stats"])
    path_score_acc, relation_score_acc = load_embedding_score_accumulators(paths["scores"])
    sample_stats_payload = (
        json.loads(paths["sample_stats"].read_text(encoding="utf-8"))
        if paths["sample_stats"].exists()
        else {"dataset": dataset_name, "split": split, "samples": {}}
    )
    processed_this_run = 0

    for sample_index, row in enumerate(tqdm(iterate_jsonl(score_path), desc=f"path-embed:{dataset_name}:{split}")):
        if args.max_samples > 0 and sample_index >= args.max_samples:
            break
        sample_id = str(row["id"])
        if sample_id in completed_ids:
            continue
        path_texts = [str(item[3]) for item in row["triple_scores"]]
        relation_texts = [str(item[1]) for item in row["relation_scores"]]
        t0 = time.perf_counter()
        path_scores = score_path_embeddings(embedder, str(row["question"]), path_texts, args.batch_size)
        path_score_elapsed = time.perf_counter() - t0
        t0 = time.perf_counter()
        relation_scores = score_relation_embeddings(embedder, str(row["question"]), relation_texts, args.batch_size)
        relation_score_elapsed = time.perf_counter() - t0
        t0 = time.perf_counter()
        ranked_paths = sorted([[index, float(score)] for index, score in enumerate(path_scores)], key=lambda item: (-item[1], item[0]))
        path_sort_elapsed = time.perf_counter() - t0
        t0 = time.perf_counter()
        ranked_relations = sorted([[index, float(score)] for index, score in enumerate(relation_scores)], key=lambda item: (-item[1], item[0]))
        relation_sort_elapsed = time.perf_counter() - t0
        elapsed = path_score_elapsed + relation_score_elapsed + path_sort_elapsed + relation_sort_elapsed
        append_jsonl(
            paths["scores"],
            {
                "id": sample_id,
                "question": row["question"],
                "path_scores": ranked_paths,
                "relation_scores": ranked_relations,
            },
        )
        update_score_summary(path_score_acc, path_scores)
        update_score_summary(relation_score_acc, relation_scores)
        sample_stats_payload["samples"][sample_id] = {
            "path_text_count": len(path_texts),
            "relation_text_count": len(relation_texts),
            "embedding_batch_size": int(args.batch_size),
            "stage_times_s": {
                "path_embedding_score_s": round(path_score_elapsed, 2),
                "relation_embedding_score_s": round(relation_score_elapsed, 2),
                "path_score_sort_s": round(path_sort_elapsed, 4),
                "relation_score_sort_s": round(relation_sort_elapsed, 4),
                "embedding_score_s": round(elapsed, 2),
            },
            "total_time_s": round(elapsed, 2),
        }
        sample_stats_payload["processed_count"] = len(sample_stats_payload["samples"])
        write_json(paths["sample_stats"], sample_stats_payload)
        write_json(
            paths["stats"],
            {
                "dataset": dataset_name,
                "split": split,
                "embed_model": args.embed_model,
                "embed_model_name": model_dir_name(args.embed_model),
                "embedding_batch_size": int(args.batch_size),
                "source_rerank_scores_jsonl": project_path_str(score_path),
                "path_embedding_scores": score_summary_payload(path_score_acc),
                "relation_embedding_scores": score_summary_payload(relation_score_acc),
            },
        )
        processed_this_run += 1

    samples_list = list(sample_stats_payload["samples"].values())
    sample_stats_payload["processed_this_run"] = processed_this_run
    sample_stats_payload["total_stats"] = {
        "path_text_count": sum(int(s.get("path_text_count", 0)) for s in samples_list),
        "relation_text_count": sum(int(s.get("relation_text_count", 0)) for s in samples_list),
        "embedding_batch_size": int(args.batch_size),
        "total_time_s": round(sum(float(s.get("total_time_s", 0.0)) for s in samples_list), 2),
        "stage_times_s": {
            "path_embedding_score_s": round(
                sum(float((s.get("stage_times_s") or {}).get("path_embedding_score_s", 0.0)) for s in samples_list),
                2,
            ),
            "relation_embedding_score_s": round(
                sum(float((s.get("stage_times_s") or {}).get("relation_embedding_score_s", 0.0)) for s in samples_list),
                2,
            ),
            "path_score_sort_s": round(
                sum(float((s.get("stage_times_s") or {}).get("path_score_sort_s", 0.0)) for s in samples_list),
                4,
            ),
            "relation_score_sort_s": round(
                sum(float((s.get("stage_times_s") or {}).get("relation_score_sort_s", 0.0)) for s in samples_list),
                4,
            ),
            "embedding_score_s": round(
                sum(float((s.get("stage_times_s") or {}).get("embedding_score_s", 0.0)) for s in samples_list),
                2,
            )
        },
    }
    write_json(paths["sample_stats"], sample_stats_payload)
    write_json(
        paths["stats"],
        {
            "dataset": dataset_name,
            "split": split,
            "embed_model": args.embed_model,
            "embed_model_name": model_dir_name(args.embed_model),
            "embedding_batch_size": int(args.batch_size),
            "source_rerank_scores_jsonl": project_path_str(score_path),
            "path_embedding_scores": score_summary_payload(path_score_acc),
            "relation_embedding_scores": score_summary_payload(relation_score_acc),
            "embedding_scores_jsonl": project_path_str(paths["scores"]),
            "sample_stats_json": project_path_str(paths["sample_stats"]),
        },
    )
    print(f"saved: {paths['scores']}")


def main() -> None:
    args = parse_args()
    if args.embed_only and not args.embed_model:
        raise SystemExit("--embed-only requires --embed-model")
    args.reranker_batch_size = default_batch_size_for_model(args.reranker_model, args.reranker_batch_size)
    dataset_names = [name.strip() for name in args.dataset_name.split(",") if name.strip()]
    splits = [split.strip() for split in args.split.split(",") if split.strip()]
    relation_strategy_names = {args.relation_text_strategy}
    needs_relation_map = bool(
        args.relation_map_path
        or relation_strategy_names
        & {
            "relation_mapping_v2",
            "relation_mapping_v3",
            "relation_mapping",
            "research_v2_no_prefix_raw",
            "research_v2_prefix_raw",
            "research_v2_no_prefix_clean",
            "research_v2_prefix_clean",
        }
    )
    if needs_relation_map:
        if args.relation_map_path:
            relation_map_source = args.relation_map_path
        elif "relation_mapping_v3" in relation_strategy_names:
            relation_map_source = "relation_mapping_v3"
        else:
            relation_map_source = "relation_mapping_v2"
        relation_map = load_relation_text_map(relation_map_source)
    else:
        relation_map = {}
    if not args.embed_only:
        reranker = RerankerModel(
            args.reranker_model,
            device=args.reranker_device or args.device,
            batch_size=args.reranker_batch_size,
        )
        for dataset_name in dataset_names:
            for split in splits:
                process_split(args, dataset_name, split, reranker, relation_map)

        del reranker

    if not args.embed_model:
        return
    args.batch_size = default_batch_size_for_model(args.embed_model, args.batch_size)
    embedder = EmbeddingModel(args.embed_model, device=args.device, batch_size=args.batch_size)
    for dataset_name in dataset_names:
        for split in splits:
            process_embedding_split(args, dataset_name, split, embedder)


if __name__ == "__main__":
    main()
