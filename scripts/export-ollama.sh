#!/usr/bin/env bash
# Merge a trained Qwen3-14B LoRA adapter, convert to GGUF with verified special tokens,
# and import into Ollama as Q4_K_M with the official Qwen3 thinking+tools Modelfile.
# Usage: scripts/export-ollama.sh <run_dir> <ollama_tag> [base_model]
set -euo pipefail

RUN_DIR="${1:?Usage: export-ollama.sh <run_dir> <ollama_tag> [base_model]}"
TAG="${2:?Usage: export-ollama.sh <run_dir> <ollama_tag> [base_model]}"
BASE_MODEL="${3:-Qwen/Qwen3-14B}"
ADAPTER_DIR="${RUN_DIR}/adapter"
MERGED_DIR="${RUN_DIR}/merged"
GGUF_PATH="${RUN_DIR}/model-bf16.gguf"
MODELFILE="${RUN_DIR}/Modelfile.qwen3"

LLAMA_CPP="${LLAMA_CPP_DIR:-/data/memo-training/llama.cpp-1.1.1}"
export HF_HOME="${HF_HOME:-/data/hf-cache}"
PY="${EXPORT_PYTHON:-/home/user/code/bloom/worktrees/agy-qwen-1109/bloom-grpo-gym/operator-ready/.venv/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

[ -f "$ADAPTER_DIR/adapter_model.safetensors" ] || { echo "Missing $ADAPTER_DIR/adapter_model.safetensors" >&2; exit 1; }

if [ ! -f "$MERGED_DIR/model.safetensors.index.json" ]; then
  echo "=== [1/4] Merging LoRA adapter into $MERGED_DIR ==="
  "$PY" "$SCRIPT_DIR/merge-lora.py" --base "$BASE_MODEL" --adapter "$ADAPTER_DIR" --out "$MERGED_DIR"
fi

# Ensure full tokenizer files (with <think>, </think>, <tool_call>, <|im_start|>, <|im_end|>) exist in MERGED_DIR
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt special_tokens_map.json; do
  if [ ! -f "$MERGED_DIR/$f" ] && [ -f "$ADAPTER_DIR/$f" ]; then
    cp "$ADAPTER_DIR/$f" "$MERGED_DIR/$f"
  fi
done

echo "=== [2/4] Converting merged HF model to BF16 GGUF ==="
"$PY" "$LLAMA_CPP/convert_hf_to_gguf.py" "$MERGED_DIR" --outfile "$GGUF_PATH" --outtype bf16

echo "=== [3/4] Verifying Qwen3 special tokens in GGUF ==="
python3 - "$GGUF_PATH" "$LLAMA_CPP/gguf-py" <<'EOF'
import sys
sys.path.insert(0, sys.argv[2])
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
toks = r.fields["tokenizer.ggml.tokens"].contents()
for s in ["<think>", "</think>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>"]:
    if s not in toks:
        raise SystemExit(f"FATAL: special token {s!r} missing from GGUF {sys.argv[1]}")
    print(f"  OK {s!r} -> id={toks.index(s)}")
EOF

cat > "$MODELFILE" <<EOF
FROM ${GGUF_PATH}
TEMPLATE """
{{- \$lastUserIdx := -1 -}}
{{- range \$idx, \$msg := .Messages -}}
{{- if eq \$msg.Role "user" }}{{ \$lastUserIdx = \$idx }}{{ end -}}
{{- end }}
{{- if or .System .Tools }}<|im_start|>system
{{ if .System }}
{{ .System }}
{{- end }}
{{- if .Tools }}

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{{- range .Tools }}
{"type": "function", "function": {{ .Function }}}
{{- end }}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
{{- end -}}
<|im_end|>
{{ end }}
{{- range \$i, \$_ := .Messages }}
{{- \$last := eq (len (slice \$.Messages \$i)) 1 -}}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}
{{- if and \$.IsThinkSet (eq \$i \$lastUserIdx) }}
   {{- if \$.Think -}}
      {{- " "}}/think
   {{- else -}}
      {{- " "}}/no_think
   {{- end -}}
{{- end }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ if (and \$.IsThinkSet (and .Thinking (or \$last (gt \$i \$lastUserIdx)))) -}}
<think>{{ .Thinking }}</think>
{{ end -}}
{{ if .Content }}{{ .Content }}
{{- else if .ToolCalls }}<tool_call>
{{ range .ToolCalls }}{"name": "{{ .Function.Name }}", "arguments": {{ .Function.Arguments }}}
{{ end }}</tool_call>
{{- end }}{{ if not \$last }}<|im_end|>
{{ end }}
{{- else if eq .Role "tool" }}<|im_start|>user
<tool_response>
{{ .Content }}
</tool_response><|im_end|>
{{ end }}
{{- if and (ne .Role "assistant") \$last }}<|im_start|>assistant
{{ if and \$.IsThinkSet (not \$.Think) -}}
<think>

</think>

{{ end -}}
{{ end }}
{{- end }}"""
PARAMETER stop <|im_start|>
PARAMETER stop <|im_end|>
PARAMETER repeat_penalty 1
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER num_ctx 16384
EOF

echo "=== [4/4] Creating Ollama Q4_K_M model '${TAG}' ==="
ollama create "$TAG" -q Q4_K_M -f "$MODELFILE"
echo "DONE: Ollama model '${TAG}' ready."
