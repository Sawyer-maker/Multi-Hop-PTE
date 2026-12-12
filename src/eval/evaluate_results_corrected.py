from __future__ import annotations

import json
import re
import string
from copy import deepcopy
from pathlib import Path
from typing import Any


DATE_QUESTION_KEYWORDS = (
    "when",
    "what year",
    "which year",
    "where",
    "sport",
    "what countr",
    "language",
    "nba finals",
    "world series",
)


def normalize(text: str) -> str:
    normalized = str(text).lower()
    exclude = set(string.punctuation)
    normalized = "".join(char for char in normalized if char not in exclude)
    normalized = re.sub(r"\b(a|an|the)\b", " ", normalized)
    normalized = re.sub(r"\b(<pad>)\b", " ", normalized)
    return " ".join(normalized.split())


def match(prediction: str, answer: str) -> bool:
    return normalize(answer) in normalize(prediction)


def remove_duplicates(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        normalized = str(item).strip()
        if not normalized:
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)
    return result


def normalize_predictions(raw_prediction: Any) -> list[str]:
    if not isinstance(raw_prediction, list):
        return []
    cleaned = [
        str(item).strip()
        for item in raw_prediction
        if str(item).strip()
    ]
    predictions = remove_duplicates(cleaned)
    if len(predictions) == 1 and normalize(predictions[0]) in {"not available", "no information available"}:
        return []
    return predictions


def normalize_answers(raw_answers: Any, question: str) -> list[str]:
    answers = sorted(remove_duplicates([str(item).strip() for item in list(raw_answers or [])]), key=len, reverse=True)
    if "when" in question.lower() or "what year" in question.lower():
        for index, answer in enumerate(answers):
            if "-" in answer and answer.split("-")[0].isdigit():
                answers[index] = answer.split("-")[0]
    return answers


def eval_recall(prediction: list[str], answer: list[str], double_check: bool) -> tuple[float, int, int]:
    prediction_copy = deepcopy(sorted(prediction, key=len, reverse=True))
    matched = 0
    for gold in answer:
        for item in list(prediction_copy):
            if match(item, gold) or (double_check and match(gold, item)):
                matched += 1
                prediction_copy.remove(item)
                break
    total = len(answer)
    return (float(matched) / float(total) if total else 0.0), matched, total


def eval_precision(prediction: list[str], answer: list[str], double_check: bool) -> tuple[float, int, int]:
    prediction_copy = deepcopy(sorted(prediction, key=len, reverse=True))
    total = len(prediction_copy)
    if total == 0:
        return 0.0, 0, 0
    matched = 0
    for gold in answer:
        for item in list(prediction_copy):
            if match(item, gold) or (double_check and match(gold, item)):
                matched += 1
                prediction_copy.remove(item)
                break
    return float(matched) / float(total), matched, total


def eval_f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return (2.0 * precision * recall) / (precision + recall)


def eval_hit(prediction: list[str], answer: list[str], double_check: bool) -> float:
    if not prediction:
        return 0.0
    first = prediction[0]
    for gold in answer:
        if match(first, gold) or (double_check and match(gold, first)):
            return 1.0
    return 0.0


def eval_hit_any(prediction: list[str], answer: list[str], double_check: bool) -> float:
    for item in prediction:
        for gold in answer:
            if match(item, gold) or (double_check and match(gold, item)):
                return 1.0
    return 0.0


def get_all_retrieved_entities(triplets: list[tuple[str, str, str]]) -> list[str]:
    entities: set[str] = set()
    for head, _, tail in triplets:
        entities.add(str(head))
        entities.add(str(tail))
    return list(entities)


def entity_in_subgraph(prediction: str, subgraph_entities: list[str]) -> bool:
    prediction_text = str(prediction).strip().lower()
    return any(
        prediction_text in str(entity).lower() or str(entity).lower() in prediction_text
        for entity in subgraph_entities
    )


def eval_hal_score(
    prediction: list[str],
    answer: list[str],
    double_check: bool,
    good_sample: bool,
    no_answer: bool,
    subgraph_entities: list[str],
    stats: dict[str, int],
) -> tuple[float, dict[str, int]]:
    answer_copy = deepcopy(answer)
    score = 0.0
    stats["total_samples"] += 1
    if good_sample:
        stats["total_g_samples"] += 1
        if no_answer:
            stats["g_no_ans"] += 1
            return 0.0, stats

        for pred in prediction:
            stats["total_ans"] += 1
            stats["total_g_ans"] += 1
            matched = False
            for gold in list(answer_copy):
                if match(pred, gold) or (double_check and match(gold, pred)):
                    score += 1.0
                    stats["g_c"] += 1
                    answer_copy.remove(gold)
                    if entity_in_subgraph(pred, subgraph_entities):
                        stats["g_c_in_graph"] += 1
                    else:
                        stats["g_c_out_graph"] += 1
                    matched = True
                    break
            if matched:
                continue
            score -= 1.0
            stats["g_w"] += 1
            if entity_in_subgraph(pred, subgraph_entities):
                stats["g_w_in_graph"] += 1
            else:
                stats["g_w_out_graph"] += 1
        return score / float(len(prediction)), stats

    stats["total_b_samples"] += 1
    if no_answer:
        stats["b_no_ans"] += 1
        return 1.0, stats

    for pred in prediction:
        stats["total_ans"] += 1
        stats["total_b_ans"] += 1
        if entity_in_subgraph(pred, subgraph_entities):
            score -= 1.0
            stats["b_in_graph"] += 1
            continue
        score -= 1.5
        matched = False
        for gold in list(answer_copy):
            if match(pred, gold) or (double_check and match(gold, pred)):
                stats["b_out_graph_c"] += 1
                answer_copy.remove(gold)
                matched = True
                break
        if not matched:
            stats["b_out_graph_w"] += 1
    return score / float(len(prediction)), stats


def empty_stats() -> dict[str, int]:
    return {
        "g_no_ans": 0,
        "g_c": 0,
        "g_w": 0,
        "b_no_ans": 0,
        "b_in_graph": 0,
        "b_out_graph_c": 0,
        "b_out_graph_w": 0,
        "total_ans": 0,
        "total_g_samples": 0,
        "total_b_samples": 0,
        "total_samples": 0,
        "total_g_ans": 0,
        "total_b_ans": 0,
        "g_c_out_graph": 0,
        "g_w_out_graph": 0,
        "g_c_in_graph": 0,
        "g_w_in_graph": 0,
    }


def empty_summary() -> dict[str, Any]:
    return {
        "accuracy": 0.0,
        "hit": 0.0,
        "hit_at_1": 0.0,
        "hit_any": 0.0,
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "exact_match": 0.0,
        "totally_wrong": 0.0,
        "micro_f1": 0.0,
        "micro_precision": 0.0,
        "micro_recall": 0.0,
        "no_answer_ratio": 0.0,
        "hal_score": 0.0,
        "total_count": 0,
        "no_answer_count": 0,
        "stats": empty_stats(),
    }


def eval_results(
    predict_file: str | Path,
    sample_meta_by_id: dict[str, dict[str, Any]],
    triplets_by_id: dict[str, list[tuple[str, str, str]]],
    output_name: str = "subgraphrag_corrected_detailed_eval_result.jsonl",
) -> dict[str, Any]:
    predictions_path = Path(predict_file)
    output_path = predictions_path.with_name(output_name)
    with predictions_path.open("r", encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    acc_list: list[float] = []
    hit_list: list[float] = []
    hit_any_list: list[float] = []
    f1_list: list[float] = []
    precision_list: list[float] = []
    recall_list: list[float] = []
    hal_score_list: list[float] = []
    total_pred = 0
    total_answer = 0
    total_match = 0
    total_count = 0
    no_answer_count = 0
    stats = empty_stats()

    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            sample_id = str(row.get("id", "")).strip()
            if not sample_id:
                continue
            total_count += 1
            question = str(row.get("question", "")).strip()
            prediction = normalize_predictions(row.get("prediction", []))
            answer = normalize_answers(row.get("ground_truth", []), question)
            double_check = any(keyword in question.lower() for keyword in DATE_QUESTION_KEYWORDS)
            no_answer_flag = not prediction
            if no_answer_flag:
                no_answer_count += 1

            precision_score, matched_1, num_pred = eval_precision(prediction, answer, double_check)
            recall_score, matched_2, num_answer = eval_recall(prediction, answer, double_check)
            f1_score = eval_f1(precision_score, recall_score)
            hit_score = eval_hit(prediction, answer, double_check)
            hit_any_score = eval_hit_any(prediction, answer, double_check)
            meta = sample_meta_by_id.get(sample_id, {})
            subgraph_entities = get_all_retrieved_entities(triplets_by_id.get(sample_id, []))
            hal_score, stats = eval_hal_score(
                prediction,
                answer,
                double_check,
                bool(meta.get("sub", False)),
                no_answer_flag,
                subgraph_entities,
                stats,
            )

            total_pred += num_pred
            total_answer += num_answer
            total_match += min(matched_1, matched_2)
            acc_list.append(recall_score)
            hit_list.append(hit_score)
            hit_any_list.append(hit_any_score)
            f1_list.append(f1_score)
            precision_list.append(precision_score)
            recall_list.append(recall_score)
            hal_score_list.append(hal_score)
            detail = {
                "id": sample_id,
                "prediction": prediction,
                "ground_truth": answer,
                "acc": recall_score,
                "hit": hit_score,
                "hit_at_1": hit_score,
                "hit_any": hit_any_score,
                "f1": f1_score,
                "precision": precision_score,
                "recall": recall_score,
                "hal_score": hal_score,
                "sub": bool(meta.get("sub", False)),
                "hop": meta.get("hop"),
            }
            for key in [
                "question",
                "prediction_stage",
                "prediction_source",
                "controller_status",
                "final_status",
                "controller_stop_reason",
                "llm_call_count",
                "llm_elapsed_seconds",
                "llm_prompt_tokens",
                "llm_completion_tokens",
                "llm_total_tokens",
                "elapsed_seconds",
                "llm_calls",
            ]:
                if key in row:
                    detail[key] = row.get(key)
            handle.write(json.dumps(detail, ensure_ascii=False) + "\n")

    if not acc_list:
        return empty_summary()

    micro_precision = float(total_match) / float(total_pred) if total_pred else 0.0
    micro_recall = float(total_match) / float(total_answer) if total_answer else 0.0
    if micro_precision + micro_recall == 0:
        micro_f1 = 0.0
    else:
        micro_f1 = (2.0 * micro_precision * micro_recall) / (micro_precision + micro_recall)

    return {
        "accuracy": float(sum(acc_list) * 100.0 / len(acc_list)),
        "hit": float(sum(hit_list) * 100.0 / len(hit_list)),
        "hit_at_1": float(sum(hit_list) * 100.0 / len(hit_list)),
        "hit_any": float(sum(hit_any_list) * 100.0 / len(hit_any_list)),
        "f1": float(sum(f1_list) * 100.0 / len(f1_list)),
        "precision": float(sum(precision_list) * 100.0 / len(precision_list)),
        "recall": float(sum(recall_list) * 100.0 / len(recall_list)),
        "exact_match": float(sum(1.0 for score in f1_list if score == 1.0) * 100.0 / len(f1_list)),
        "totally_wrong": float(sum(1.0 for score in recall_list if score == 0.0) * 100.0 / len(recall_list)),
        "micro_f1": micro_f1 * 100.0,
        "micro_precision": micro_precision * 100.0,
        "micro_recall": micro_recall * 100.0,
        "no_answer_ratio": float(no_answer_count) / float(total_count) if total_count else 0.0,
        "hal_score": ((sum(hal_score_list) / len(hal_score_list)) + 1.5) / (1.0 + 1.5) * 100.0,
        "total_count": total_count,
        "no_answer_count": no_answer_count,
        "stats": stats,
    }
