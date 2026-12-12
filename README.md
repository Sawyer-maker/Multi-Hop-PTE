# Multi-Hop PTE

**Efficient Multi-Hop Prefix-Tree Exploration for Knowledge Graph Question Answering with Large Language Models**

Multi-Hop PTE groups paths that share a prefix into a tree. An LLM reads the tree, requests more evidence when needed, and answers the question. The controller checks each proposed path against the graph before expanding it.

**Initial release.** We will publish more code, curated experimental data, and a full reproduction guide soon.

**首批开源。** 我们将尽快整理并开源后续代码、实验数据和完整复现指南。

[Paper results](results/tables/quality.csv) · [Answer index](results/answers/index.csv) · [Submission code ZIP](archive/submission-code.zip)

## Reproduce the reported scores on CPU

Use Python 3.12. No packages, model weights, or GPU are needed for this step.

```bash
git clone https://github.com/liq-Tom-Sawyer/Multi-Hop-PTE.git
cd Multi-Hop-PTE
python evaluate.py
python evaluate.py results/answers/Qwen3-8B/cwq/Relation.jsonl.gz
```

The first command after cloning evaluates WebQSP. The second evaluates CWQ. Both recompute the four metrics from the saved answers and compare them with the stored scores for each question.

| Qwen3-8B · Relation | Questions | Hit (%) | Hit@1 (%) | F1 (%) | EM (%) |
|---|---:|---:|---:|---:|---:|
| WebQSP · all | 1,628 | 83.72 | 80.28 | 68.09 | 51.78 |
| WebQSP · subset | 1,552 | 85.70 | 82.22 | 69.49 | 52.58 |
| CWQ · all | 3,531 | 54.74 | 50.58 | 46.71 | 37.69 |
| CWQ · subset | 2,831 | 64.04 | 58.92 | 54.61 | 43.94 |

**All** covers the complete test split. **Subset** covers questions with at least one indexed path from a topic entity to a gold answer entity. Gold paths determine the evaluation split only. Hit counts any matching prediction, Hit@1 checks the first prediction, F1 averages per-question F1, and EM counts questions with F1 equal to one. See the [evaluation code](src/eval/evaluate_results_corrected.py) for matching and date handling.

## Run one question with SGLang

The default run uses Qwen3-8B and Qwen3-Reranker-8B. It downloads the [RoG-WebQSP](https://huggingface.co/datasets/rmanluo/RoG-webqsp) or [RoG-CWQ](https://huggingface.co/datasets/rmanluo/RoG-cwq) test split, scores its graph, builds a path index, runs the controller, and evaluates the answer. Pre-scored datasets and model weights are excluded.

### 1. Install the client and server in separate environments

Run the following from the repository root. The server needs a compatible NVIDIA GPU and CUDA environment. See the [SGLang installation guide](https://docs.sglang.io/docs/get-started/install) for platform requirements and Docker.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

uv venv --python 3.12 .venv-sglang
uv pip install --python .venv-sglang/bin/python --prerelease=allow 'sglang==0.5.23'
```

### 2. Start the servers

Run each command in a separate terminal from the repository root. Wait for each service to be ready.

```bash
# Terminal 1 · chat on port 30000
source .venv-sglang/bin/activate
CUDA_VISIBLE_DEVICES=0 bash scripts/serve.sh llm
```

```bash
# Terminal 2 · reranking on port 30002
source .venv-sglang/bin/activate
CUDA_VISIBLE_DEVICES=1 bash scripts/serve.sh reranker
```

### 3. Run PTE

```bash
# Terminal 3
source .venv/bin/activate
python run.py
```

The default is **one WebQSP test question**. Open `outputs/sglang/first-1/reranker-8B/webqsp_8b/relation/` for `predictions_full.jsonl` and `eval_all_metrics.json`.

**One GPU available?** Start only the reranker on GPU 0 and run `python run.py --stage prepare` in the client. Stop the reranker, start the LLM on GPU 0, then run `python run.py --stage run`. This works for Relation, which reuses the prepared scores. Path and Union also score new paths during inference.

## Other experiments

```bash
python run.py --dataset cwq --strategy path --limit 3
python run.py --dataset webqsp --strategy union --limit 3
python run.py --dataset webqsp --strategy r2p --limit 3

# Full test splits
python run.py --dataset webqsp --limit 0
python run.py --dataset cwq --limit 0
```

- `relation` ranks relation groups by label score. `path` ranks each group by its best path score. `union` alternates the two rankings under a shared budget.
- `r2p` and `r2u` run both strategies independently. They take the Path or Union answer only when the Relation controller does not end with `answerable`.
- [Recorded settings](configs/recorded_relation_runs.json) include the search budgets, depth, seed 2027, and generation limits. For Qwen3-32B, launch the LLM with `SIZE=32B` and pass `--model 32B` to `run.py`.
- Prepared graphs and completed questions are reused. Limited runs and full runs have separate directories. Pass `--work-dir` to start a fresh experiment.

### Optional scoring models

Run these commands in the server environment. Each command starts one service. Match the model size in the client command.

| Service command | Client option |
|---|---|
| `SIZE=0.6B bash scripts/serve.sh reranker` | `--reranker 0.6B` |
| `SIZE=8B bash scripts/serve.sh reranker` | `--reranker 8B` (default) |
| `SIZE=0.6B bash scripts/serve.sh embedding` | `--embedding 0.6B` |
| `SIZE=8B bash scripts/serve.sh embedding` | `--embedding 8B` |

Embedding experiments first use the reranker to retain one relation per ordered entity pair. The embedding service on port 30001 then scores the retained candidates. Set `CUDA_VISIBLE_DEVICES` to select a free GPU. [serve.sh](scripts/serve.sh) accepts `MODEL_PATH`, `PORT`, and additional SGLang arguments. Override client addresses with `OPENAI_BASE_URL` (ending in `/v1`), `PTE_RERANK_URL` (ending in `/v1/rerank`), and `PTE_EMBED_URL` (ending in `/v1/embeddings`).

## Results and scope

The [18 CSV tables](results/tables) cover the main comparisons, efficiency, ablations, repeats, and additional analyses. The [answer index](results/answers/index.csv) links each configuration to a compressed JSONL file relative to `results/answers/`. Each record contains a question ID, subset membership, the evaluator's `double_check` matching flag, processed gold answers, predictions, and four scores on a 0–1 scale. CSV metrics use percentages. Blank cells indicate unreported values.

- The reported Qwen runs used an OpenAI-compatible vLLM endpoint and local scoring. The SGLang setup is a convenient way to run new experiments. Its reranker returns probabilities, while the local CrossEncoder returns logit differences. For local scoring, install `uv pip install --python .venv/bin/python -r requirements-local.txt` and run `python run.py --scoring local` with the chat server available. The two scoring backends use separate caches.
- The main-table baselines and earlier GLM 12k runs have summary results only. The latency and KG-only baseline files belong to separate experiments. The earlier DeepSeek CWQ results combine the recorded answers with the saved reruns for truncated requests.
- The [submission archive](archive/submission-code.zip) contains the original code, configuration, tests and frozen summary CSVs. Use the root scripts above for new runs. The archive's original README references a dependency lock file that was absent from the submission.

Run the offline tests in the client environment with `python -m unittest discover -s tests`.
