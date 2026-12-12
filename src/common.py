from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import numpy as np
import requests

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_DIR / "data"
DEFAULT_EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_RERANK_MODEL = "Qwen/Qwen3-Reranker-8B"
MAX_HOP_BY_DATASET = {"RoG-webqsp": 2, "RoG-cwq": 4}
PATH_RETRIEVAL_QUERY_PROMPT_NAME = "kbqa_path_retrieval_query"
RELATION_RETRIEVAL_QUERY_PROMPT_NAME = "kbqa_relation_retrieval_query"

EMBEDDING_PROMPTS = {
    PATH_RETRIEVAL_QUERY_PROMPT_NAME: (
        "Given a multi-hop knowledge graph question, retrieve reasoning paths or path prefixes whose interleaved entity and relation chain can support the required reasoning toward the answer."
    ),
    RELATION_RETRIEVAL_QUERY_PROMPT_NAME: (
        "Given a multi-hop knowledge graph question, retrieve relations whose semantics match a useful reasoning step for answering the question."
    ),
}
PATH_RERANK_PROMPT_NAME = "kbqa_path_rerank"

RELATION_RERANK_PROMPT_NAME = "kbqa_relation_rerank"

RERANK_PROMPTS = {
    PATH_RERANK_PROMPT_NAME: (
        "Given a multi-hop knowledge graph question and a candidate reasoning path or path prefix written as alternating entities and relations, judge whether it provides useful evidence or an intermediate reasoning step toward answering the question."
    ),
    RELATION_RERANK_PROMPT_NAME: (
        "Given a multi-hop knowledge graph question and a candidate relation, judge whether the relation matches a useful reasoning step in the question."
    ),
}
RELATION_SEPARATOR = "->"
DEFAULT_EMBED_BATCH_SIZE = 3500
DEFAULT_RERANK_BATCH_SIZE = 768
MODEL_SIZE_BATCH_SIZES = {
    "0.6b": 4096,
    "4b": 1024,
    "8b": 512,
}


def default_batch_size_for_model(model_name_or_path: str | Path, batch_size: int | None = None) -> int:
    if batch_size is not None and int(batch_size) > 0:
        return int(batch_size)
    name = model_dir_name(model_name_or_path).lower()
    for marker, value in MODEL_SIZE_BATCH_SIZES.items():
        if marker in name:
            return value
    return DEFAULT_EMBED_BATCH_SIZE


def encode_with_batch_retry(
    run_fn: Callable[[list[str], int], np.ndarray],
    texts: list[str],
    batch_size: int,
    device: str | None = None,
) -> list[np.ndarray]:
    if not texts:
        return []

    bs = max(1, min(int(batch_size), len(texts)))
    out = []
    i = 0
    success_count = 0

    while i < len(texts):
        chunk = texts[i:i + bs]
        try:
            out.append(np.asarray(run_fn(chunk, bs)))
            i += len(chunk)
            success_count += 1
            remaining = len(texts) - i
            if remaining > 0:
                if bs < 8192 and success_count >= 2:
                    bs = max(bs + 1, int(bs * 1.5))
                    success_count = 0
                elif bs >= 8192 and success_count >= 3:
                    bs = max(bs + 1, int(bs * 1.15))
                    success_count = 0
                bs = max(1, min(bs, remaining))
        except RuntimeError as e:
            msg = str(e).lower()
            if "out of memory" not in msg and "cuda out of memory" not in msg:
                raise
            if bs == 1:
                raise
            if device and device.startswith("cuda"):
                import torch
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
            bs = max(1, bs // 2)
            success_count = 0

    return out


def scoring_url(variable: str, model: str) -> str | None:
    url = os.getenv(variable)
    if url:
        response = requests.get(url.rsplit("/", 1)[0] + "/models", timeout=30)
        response.raise_for_status()
        served = [entry["id"] for entry in response.json()["data"]]
        if model not in served:
            raise ValueError(f"Expected {model} at {url}, found {served}")
    return url


def request_scores(url: str, model: str, texts: list[str], batch_size: int, *, query=None, instruct=None) -> list:
    """Restore input order because /v1/rerank returns the best document first."""
    values = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        if query is not None:
            body = {"model": model, "query": query, "instruct": instruct,
                    "documents": chunk, "return_documents": False}
        else:
            body = {"model": model, "input": chunk, "encoding_format": "float"}
        response = requests.post(url, json=body, timeout=600)
        response.raise_for_status()
        if query is not None:
            rows, key = response.json(), "score"
        else:
            rows, key = response.json()["data"], "embedding"
        by_index = {row["index"]: row[key] for row in rows}
        values.extend(by_index[j] for j in range(len(chunk)))
    return values


class EmbeddingModel:
    def __init__(self, model_name_or_path: str, device: str = "cuda", max_length: int = 2048, batch_size: int = 0):
        self.device = device
        self.name = model_name_or_path
        self.batch_size = default_batch_size_for_model(self.name, batch_size)
        self.url = scoring_url("PTE_EMBED_URL", self.name)
        if self.url:
            return

        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            self.name, device=device, prompts=EMBEDDING_PROMPTS,
            model_kwargs={"attn_implementation": "sdpa"} if device.startswith("cuda") else {},
        )
        self.model.max_seq_length = max_length

    def encode(
        self,
        texts: list[str],
        batch_size: int | None = None,
        prompt_name: str | None = None,
        batch_profile: str = "doc",
    ) -> np.ndarray:
        resolved_batch_size = batch_size or self.batch_size
        if self.url:
            prefix = EMBEDDING_PROMPTS[prompt_name] if prompt_name else ""
            inputs = [prefix + text for text in texts]
            vectors = np.asarray(request_scores(self.url, self.name, inputs, min(resolved_batch_size, 128)), dtype=np.float32)
            return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

        chunks = encode_with_batch_retry(
            run_fn=lambda chunk, bs: self.model.encode(
                chunk,
                prompt_name=prompt_name,
                batch_size=bs,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            texts=texts,
            batch_size=resolved_batch_size,
            device=self.device,
        )
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0), dtype=np.float32)

    def similarity(self, query_embeddings: np.ndarray, document_embeddings: np.ndarray) -> np.ndarray:
        if self.url:
            return query_embeddings @ document_embeddings.T
        return self.model.similarity(query_embeddings, document_embeddings).cpu().numpy()


class RerankerModel:
    def __init__(self, model_name_or_path: str, device: str = "cuda", max_length: int = 2048, batch_size: int = 0):
        self.device = device
        self.name = model_name_or_path
        self.batch_size = default_batch_size_for_model(self.name, batch_size)
        self.url = scoring_url("PTE_RERANK_URL", self.name)
        if self.url:
            return

        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(
            self.name, device=device, prompts=RERANK_PROMPTS, max_length=max_length,
            model_kwargs={"attn_implementation": "sdpa"} if device.startswith("cuda") else {},
        )

    def score(
        self,
        query: str,
        documents: list[str],
        prompt_name: str,
        batch_size: int | None = None,
    ) -> list[float]:
        resolved_batch_size = batch_size or self.batch_size
        if self.url:
            return request_scores(
                self.url, self.name, documents, min(resolved_batch_size, 128),
                query=query, instruct=RERANK_PROMPTS[prompt_name],
            )
        chunks = encode_with_batch_retry(
            run_fn=lambda chunk, bs: self.model.predict(
                [(query, doc) for doc in chunk],
                prompt_name=prompt_name,
                batch_size=bs,
                show_progress_bar=False,
                convert_to_numpy=True,
            ),
            texts=documents,
            batch_size=resolved_batch_size,
            device=self.device,
        )
        return np.concatenate(chunks, axis=0).tolist() if chunks else []


def project_path_str(path: str | Path) -> str:
    path_obj = Path(path)
    if not path_obj.is_absolute():
        return str(path_obj)
    try:
        return str(path_obj.resolve().relative_to(PROJECT_DIR.resolve()))
    except ValueError:
        return str(path_obj)


def model_dir_name(model_name_or_path: str | Path) -> str:
    return Path(str(model_name_or_path).rstrip("/")).name


def subgraph_split_root(
    root: str | Path,
    dataset_name: str,
    split: str,
    reranker_model_name_or_path: str | Path,
) -> Path:
    return (
        Path(root)
        / "subgraph_dataset"
        / model_dir_name(reranker_model_name_or_path)
        / dataset_slug(dataset_name)
        / f"{split}.jsonl"
    )


def iterate_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return
    with open(file_path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    if not raw_line.endswith("\n"):
                        break
                    raise


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def dedupe_graph_triplets(graph_triplets: Iterable[Iterable[Any]]) -> list[list[str]]:
    deduped: list[list[str]] = []
    seen: set[tuple[str, str, str]] = set()
    for triple in graph_triplets:
        parts = [str(item).strip() for item in triple]
        if not all(parts):  # 任意为空则跳过
            continue
        key = tuple(parts)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(parts)
    return deduped


def graph_triplets(graph_rows: Iterable[Any]) -> list[list[str]]:
    return [list(item[:3]) for item in graph_rows if isinstance(item, list)]


def normalize_text_key(text: object) -> str:
    normalized = str(text).strip().lower()
    return re.sub(r"\s+", " ", normalized)


def is_mid_or_cvt_node(node: str) -> bool:
    return bool(
        re.fullmatch(r"(?:m|g)\.[0-9a-z_]+", node)
        or re.fullmatch(r"/(?:m|g)/[0-9a-z_]+", node)
    )


def stable_unique_texts(items: Iterable[Any]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        key = normalize_text_key(text)
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    return result


def normalize_question(question: object) -> str:
    text = re.sub(r"\s+", " ", str(question).strip())
    text = re.sub(r"[\s?？!！。．.]+$", "", text)
    if text:
        text += "?"
    return text


def readable_relation_text(relation: object) -> str:
    text = str(relation)
    last = text.split(".")[-1]
    return re.sub(r"\s+", " ", last.replace("_", " ").replace("/", " ")).strip() or text


def semantic_node_text(node: object) -> str:
    text = str(node)
    return "Compound Value Type" if is_mid_or_cvt_node(text) else text


def load_relation_text_map(path_or_strategy: str) -> dict[str, str]:
    if not path_or_strategy:
        return {}
    if path_or_strategy == "relation_mapping_v2":
        path = PROJECT_DIR / "src" / "all_combined_relations_verbalized_map_research_v2.json"
    elif path_or_strategy == "relation_mapping_v3":
        path = PROJECT_DIR / "src" / "all_combined_relations_verbalized_map_cwq_webqsp_curated_v3.json"
    else:
        path = Path(path_or_strategy)
    return {str(key): str(value) for key, value in read_json(path).items()}


def relation_verbalized_text(relation: object, strategy: str = "default", relation_map: dict[str, str] | None = None) -> str:
    text = str(relation)
    if strategy in {
        "research_v2_no_prefix_raw",
        "research_v2_prefix_raw",
        "research_v2_no_prefix_clean",
        "research_v2_prefix_clean",
    }:
        mapped = (relation_map or {}).get(text)
        verbalized = mapped if mapped else readable_relation_text(text)
        raw_display = text.replace(".", " ").replace("_", " ") if strategy.endswith("_clean") else text
        return f"{verbalized} ({raw_display})"
    if strategy in {"relation_mapping_v2", "relation_mapping_v3", "relation_mapping"}:
        mapped = (relation_map or {}).get(text)
        return mapped if mapped else readable_relation_text(text)
    if strategy in {"relation_without_", "relation_without_prefix", "readable"}:
        return readable_relation_text(text)
    if strategy == "relation_raw":
        return text
    return text.replace(".", " ").replace("_", " ")


def relation_document_text(relation: object, strategy: str = "default", relation_map: dict[str, str] | None = None) -> str:
    relation_text = relation_verbalized_text(relation, strategy=strategy, relation_map=relation_map)
    if strategy == "default":
        return f"Relation: {relation}\nRelation text: {relation_text}"
    return f"Relation: {relation_text}"


def normalize_answer_field(answer: Any) -> list[str]:
    if answer is None:
        return []
    if isinstance(answer, list):
        return [str(item) for item in answer]
    return [str(answer)]


def path_document_text(
    node_path: list[str],
    relations: list[str],
    relation_strategy: str = "relation_without_prefix",
    path_strategy: str = "interleaved_arrow",
    relation_map: dict[str, str] | None = None,
) -> str:
    if not node_path:
        return ""
    pieces = [semantic_node_text(node_path[0])]
    for relation, node in zip(relations, node_path[1:], strict=True):
        relation_text = relation_verbalized_text(relation, strategy=relation_strategy, relation_map=relation_map)
        pieces.extend([relation_text, semantic_node_text(node)])
    return (" -> " if path_strategy == "spaced_arrow" else RELATION_SEPARATOR).join(pieces)


def interleave_nodes_and_relations(node_path: list[str], relations: list[str]) -> list[str]:
    if not node_path:
        return []
    pieces = [node_path[0]]
    for relation, node in zip(relations, node_path[1:], strict=True):
        pieces.extend([relation, node])
    return pieces


def dataset_slug(dataset_name: str) -> str:
    mapping = {
        "RoG-webqsp": "webqsp",
        "RoG-cwq": "cwq",
    }
    return mapping.get(dataset_name, dataset_name.lower().replace("rog-", ""))
