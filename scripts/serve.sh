#!/usr/bin/env bash
# Start one SGLang server. Example: CUDA_VISIBLE_DEVICES=1 SIZE=8B bash scripts/serve.sh reranker
set -euo pipefail

case "${1:-}" in
    llm)
        model="Qwen/Qwen3-${SIZE:-8B}"
        port=30000
        args=(--context-length 28672 --default-chat-template-kwargs '{"enable_thinking":false}')
        ;;
    embedding)
        model="Qwen/Qwen3-Embedding-${SIZE:-0.6B}"
        port=30001
        args=(--is-embedding)
        ;;
    reranker)
        model="Qwen/Qwen3-Reranker-${SIZE:-8B}"
        port=30002
        # /v1/rerank scores the next tokens "yes" and "no" in generation mode.
        args=(--chat-template "$(dirname "$0")/qwen3_reranker.jinja" --context-length 8192)
        ;;
    *)
        echo "Usage: $0 {llm|embedding|reranker} [SGLang options...]" >&2
        exit 2
        ;;
esac
shift

exec sglang serve --model-path "${MODEL_PATH:-$model}" --served-model-name "$model" \
    --host 127.0.0.1 --port "${PORT:-$port}" "${args[@]}" "$@"
