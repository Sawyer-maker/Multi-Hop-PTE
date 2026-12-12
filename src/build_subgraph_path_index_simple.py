from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

from common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_MODEL,
    MAX_HOP_BY_DATASET,
    PATH_RERANK_PROMPT_NAME,
    RerankerModel,
    append_jsonl,
    dataset_slug,
    graph_triplets,
    interleave_nodes_and_relations,
    iterate_jsonl,
    load_relation_text_map,
    model_dir_name,
    path_document_text,
    project_path_str,
    subgraph_split_root,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True, choices=["RoG-webqsp", "RoG-cwq"])
    parser.add_argument("--split", required=True, choices=["train", "test"])
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--reranker-model", default=DEFAULT_RERANK_MODEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reranker-device", default=None)
    parser.add_argument("--reranker-batch-size", type=int, default=DEFAULT_RERANK_BATCH_SIZE)
    parser.add_argument("--relation-text-strategy", default="research_v2_no_prefix_raw")
    parser.add_argument("--relation-map-path", default="")
    parser.add_argument("--max-hop", type=int, default=-1)
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def simple_index_root(
    root: str | Path,
    dataset_name: str,
    reranker_model: str | Path,
) -> Path:
    return (
        Path(root)
        / "subgraph_dataset"
        / model_dir_name(reranker_model)
        / dataset_slug(dataset_name)
    )


def simple_index_rows_path(
    root: str | Path,
    dataset_name: str,
    split: str,
    reranker_model: str | Path,
) -> Path:
    return simple_index_root(root, dataset_name, reranker_model) / f"{split}_subgraph_path_index_simple.jsonl"


def output_paths(args: argparse.Namespace) -> dict[str, Path]:
    root = simple_index_root(args.data_root, args.dataset_name, args.reranker_model)
    prefix = f"{args.split}_subgraph_path_index_simple"
    return {
        "root": root,
        "rows": root / f"{prefix}.jsonl",
        "candidates": root / f"{prefix}_candidate_answer_paths.jsonl",
        "stats": root / f"{prefix}_sample_stats.json",
        "meta": root / f"{prefix}_meta.json",
    }


def pair_key(question_entity: str, answer_entity: str) -> str:
    return f"{question_entity} => {answer_entity}"


def enumerate_path_records(sample: dict[str, Any], max_hop: int) -> list[dict[str, Any]]:
    a_entities = set(sample["a_entity"])
    forward_adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
    backward_adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for head, relation, tail in graph_triplets(sample["graph"]):
        forward_adj[head].append((relation, tail))
        backward_adj[tail].append((relation, head))

    records: list[dict[str, Any]] = []
    for q_entity in sample["q_entity"]:
        stack: list[tuple[str, list[str], list[str], set[str]]] = [(q_entity, [q_entity], [], {q_entity})]
        while stack:
            node, nodes, relations, visited = stack.pop()
            if len(relations) >= max_hop:
                continue
            for relation, tail in forward_adj.get(node, []):
                if tail in visited:
                    continue
                next_nodes = nodes + [tail]
                next_relations = relations + [relation]
                is_candidate = tail in a_entities
                records.append(
                    {
                        "path": interleave_nodes_and_relations(next_nodes, next_relations),
                        "nodes": next_nodes,
                        "relations": next_relations,
                        "direction": "forward",
                        "hop": len(next_relations),
                        "question_entity": q_entity,
                        "answer_entity": tail if is_candidate else "",
                        "pair_key": pair_key(q_entity, tail) if is_candidate else "",
                        "is_candidate_answer": is_candidate,
                    }
                )
                stack.append((tail, next_nodes, next_relations, visited | {tail}))

        stack = [(q_entity, [q_entity], [], {q_entity})]
        while stack:
            node, nodes_to_question, relations_to_question, visited = stack.pop()
            if len(relations_to_question) >= max_hop:
                continue
            for relation, head in backward_adj.get(node, []):
                if head in visited:
                    continue
                next_nodes = [head] + nodes_to_question
                next_relations = [relation] + relations_to_question
                is_candidate = head in a_entities
                records.append(
                    {
                        "path": interleave_nodes_and_relations(next_nodes, next_relations),
                        "nodes": next_nodes,
                        "relations": next_relations,
                        "direction": "backward",
                        "hop": len(next_relations),
                        "question_entity": q_entity,
                        "answer_entity": head if is_candidate else "",
                        "pair_key": pair_key(q_entity, head) if is_candidate else "",
                        "is_candidate_answer": is_candidate,
                    }
                )
                stack.append((head, next_nodes, next_relations, visited | {head}))
    return records


def path_text(
    record: dict[str, Any],
    relation_text_strategy: str,
    relation_map: dict[str, str],
) -> str:
    return path_document_text(
        record["nodes"],
        record["relations"],
        relation_strategy=relation_text_strategy,
        path_strategy="spaced_arrow",
        relation_map=relation_map,
    )


def score_records(
    question: str,
    records: list[dict[str, Any]],
    reranker: RerankerModel,
    relation_text_strategy: str,
    relation_map: dict[str, str],
    batch_size: int,
) -> None:
    if not records:
        return
    texts = [path_text(record, relation_text_strategy, relation_map) for record in records]
    scores = reranker.score(question, texts, PATH_RERANK_PROMPT_NAME, batch_size=batch_size)
    for record, text, score in zip(records, texts, scores, strict=True):
        record["path_text"] = text
        record["rerank_score"] = float(score)


def candidate_answer_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        if not record["is_candidate_answer"]:
            continue
        rows.append(
            {
                "direction": record["direction"],
                "hop": int(record["hop"]),
                "path": record["path"],
                "nodes": record["nodes"],
                "relations": record["relations"],
                "question_entity": record["question_entity"],
                "answer_entity": record["answer_entity"],
                "pair_key": record["pair_key"],
                "path_text": record.get("path_text", ""),
                "rerank_score": float(record.get("rerank_score", 0.0)),
            }
        )
    return rows


def compact_candidate_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "direction": record["direction"],
        "hop": int(record["hop"]),
        "path": record["path"],
        "path_text": record.get("path_text", ""),
        "rerank_score": float(record.get("rerank_score", 0.0)),
    }


def select_ground(candidate_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for record in candidate_records:
        key = (record["question_entity"], record["answer_entity"])
        current = best.get(key)
        record_key = (
            float(record["rerank_score"]),
            -int(record["hop"]),
            1 if record["direction"] == "forward" else 0,
            " ".join(str(item) for item in record["path"]),
        )
        current_key = (
            float(current["rerank_score"]),
            -int(current["hop"]),
            1 if current["direction"] == "forward" else 0,
            " ".join(str(item) for item in current["path"]),
        ) if current is not None else None
        if current is None or record_key > current_key:
            best[key] = record
    return sorted(
        best.values(),
        key=lambda item: (item["question_entity"], item["answer_entity"], int(item["hop"]), -float(item["rerank_score"])),
    )


def remove_outputs(paths: dict[str, Path]) -> None:
    for key in ["rows", "candidates", "stats", "meta"]:
        path = paths[key]
        if path.exists():
            path.unlink()


def process_sample(
    sample: dict[str, Any],
    max_hop: int,
    reranker: RerankerModel,
    relation_text_strategy: str,
    relation_map: dict[str, str],
    rerank_batch_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    start = time.perf_counter()
    records = enumerate_path_records(sample, max_hop)
    candidates = [record for record in records if record["is_candidate_answer"]]
    score_records(sample["question"], candidates, reranker, relation_text_strategy, relation_map, rerank_batch_size)
    candidate_rows = candidate_answer_records(candidates)
    ground = select_ground(candidate_rows)
    compact_candidate_rows = [compact_candidate_record(record) for record in candidate_rows]
    compact_ground = [compact_candidate_record(record) for record in ground]
    row = {
        "id": sample["id"],
        "question": sample["question"],
        "q_entity": sample["q_entity"],
        "a_entity": sample["a_entity"],
        "answer": sample["answer"],
        "choices": sample["choices"],
        "candidate_answer_paths": compact_candidate_rows,
        "ground": compact_ground,
    }
    stats = {
        "path_all": len(records),
        "candidate_answer_path_all": len(candidate_rows),
        "ground_all": len(ground),
        "max_hop": max_hop,
        "total_time_s": round(time.perf_counter() - start, 3),
    }
    return row, compact_candidate_rows, stats


def main() -> None:
    args = parse_args()
    max_hop = int(args.max_hop) if int(args.max_hop) > 0 else int(MAX_HOP_BY_DATASET[args.dataset_name])
    paths = output_paths(args)
    paths["root"].mkdir(parents=True, exist_ok=True)
    if args.force:
        remove_outputs(paths)
    elif paths["rows"].exists():
        raise SystemExit(f"{paths['rows']} exists. Use a fresh data root or --force to rebuild the index.")

    input_path = subgraph_split_root(
        args.data_root,
        args.dataset_name,
        args.split,
        args.reranker_model,
    )
    reranker = RerankerModel(
        args.reranker_model,
        device=args.reranker_device or args.device,
        batch_size=args.reranker_batch_size,
    )
    relation_map = (
        load_relation_text_map(
            args.relation_map_path
            or ("relation_mapping_v3" if args.relation_text_strategy == "relation_mapping_v3" else "relation_mapping_v2")
        )
        if args.relation_text_strategy in {
            "relation_mapping_v2",
            "relation_mapping_v3",
            "relation_mapping",
            "research_v2_no_prefix_raw",
            "research_v2_prefix_raw",
            "research_v2_no_prefix_clean",
            "research_v2_prefix_clean",
        }
        or args.relation_map_path
        else {}
    )

    stats_payload: dict[str, Any] = {"dataset": args.dataset_name, "split": args.split, "samples": {}}
    for sample_index, sample in enumerate(tqdm(iterate_jsonl(input_path), desc=f"simple-path-index:{args.dataset_name}:{args.split}")):
        if args.max_samples > 0 and sample_index >= args.max_samples:
            break
        row, candidate_rows, sample_stats = process_sample(
            sample,
            max_hop,
            reranker,
            args.relation_text_strategy,
            relation_map,
            args.reranker_batch_size,
        )
        append_jsonl(paths["rows"], row)
        for candidate_row in candidate_rows:
            append_jsonl(paths["candidates"], {"id": sample["id"], **candidate_row})
        stats_payload["samples"][str(sample["id"])] = sample_stats
        stats_payload["processed_count"] = len(stats_payload["samples"])
        stats_payload["total_stats"] = {
            "path_all": sum(int(item["path_all"]) for item in stats_payload["samples"].values()),
            "candidate_answer_path_all": sum(int(item["candidate_answer_path_all"]) for item in stats_payload["samples"].values()),
            "ground_all": sum(int(item["ground_all"]) for item in stats_payload["samples"].values()),
            "total_time_s": round(sum(float(item["total_time_s"]) for item in stats_payload["samples"].values()), 3),
        }
        write_json(paths["stats"], stats_payload)

    write_json(
        paths["meta"],
        {
            "dataset": args.dataset_name,
            "split": args.split,
            "max_hop": max_hop,
            "reranker_model": args.reranker_model,
            "reranker_model_name": model_dir_name(args.reranker_model),
            "relation_text_strategy": args.relation_text_strategy,
            "relation_map_path": args.relation_map_path,
            "path_rerank_prompt_name": PATH_RERANK_PROMPT_NAME,
            "path_index_jsonl": project_path_str(paths["rows"]),
            "candidate_answer_paths_jsonl": project_path_str(paths["candidates"]),
            "sample_stats_json": project_path_str(paths["stats"]),
        },
    )
    print(f"saved: {paths['rows']}")


if __name__ == "__main__":
    main()
