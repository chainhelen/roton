# Local text-generation HTTP quick start (v0.6.0)

`roton serve` runs one GGUF model locally. It implements a text-only subset of OpenAI Chat Completions and Anthropic Messages, with JSON and SSE responses. This is an experimental API, not verified end-to-end Claude Code or OpenCode support.

## Install, download a model, start the server

On an Apple Silicon Mac:

```sh
curl -fsSL https://raw.githubusercontent.com/chainhelen/roton/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
curl -fL -o Qwen3-1.7B-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf
roton serve Qwen3-1.7B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 --model-id qwen3-local \
  --max-ctx 1024 --prefill-batch 64
```

The model download is approximately 1.1 GB. Keep this terminal open; use a second terminal for requests. Stop the server with Ctrl-C. The default backend selects MPP where supported and otherwise Metal 3.

## Send text requests

Check the loaded model:

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
```

OpenAI-shaped JSON response:

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-local","messages":[{"role":"user","content":"What is 2 + 2?"}],"max_tokens":64,"temperature":0,"stream":false}'
```

Anthropic-shaped SSE response:

```sh
curl -fsS -N http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-local","messages":[{"role":"user","content":"What is 2 + 2?"}],"max_tokens":64,"temperature":0,"stream":true}'
```

Both endpoints accept `stream: true` or `false`. Qwen3 may emit thinking text; a short token budget can end before its final answer.

## Supported scope and known limits

- Text messages, a system prompt, `max_tokens`, `temperature`, `top_p`, `seed` and `stream` are parsed. `max_completion_tokens` is also accepted. Send the loaded model ID from `/v1/models`; this is a single-model server, not a model router.
- Tool definitions, tool calls, tool results, images, structured-output constraints and custom stop sequences are not implemented. Unsupported fields/blocks may be silently ignored rather than rejected.
- v0.6.0 reports `stop` / `end_turn` even when generation reaches the token limit. Do not use those fields to infer that an answer is complete.
- Requests run serially. v0.6.0 reuses a common token prefix from one in-memory KV cache across requests, including requests to either endpoint. This is not a separate cache per user or conversation, and it is lost on restart. Logs print the cached token count; it is not currently exposed in the JSON usage fields. Multi-session cache management and disk persistence are not implemented.
- No API-key authentication is enforced. The examples bind to loopback for local use; an `ANTHROPIC_API_KEY` environment variable does not add authentication.

Basic text/SSE smoke checks are separate from SDK compatibility, tool execution and model-quality evaluation. The CLI's printed Claude Code command does not demonstrate those workflows.

[v0.6.0 first-run checks](FIRST_RUN.md) record JSON/SSE responses and cache counters on Qwen3-0.6B. The earlier Qwen3-1.7B endpoint checks used v0.5.0; see [validation history](VALIDATION.md).
