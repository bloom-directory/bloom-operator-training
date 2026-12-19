"""GPU-side HTTP server for on-policy GRPO RL: serves rollouts and applies live LoRA updates.

Endpoints:
- GET  /v1/models              : health check
- POST /v1/chat/completions    : generate one turn (thinking ON, Hermes tool calls, configurable temp)
- POST /rl/update              : run one GRPO update step over a group of scored rollouts, update LoRA live
- POST /rl/save                : save current LoRA adapter checkpoint to disk

Also supports `--mock-tiny` (CPU tiny LoRA LM) so the full HTTP + real-Bloom RL loop can be
verified end-to-end locally with zero GPU or Colab credits.
"""

from __future__ import annotations

import argparse
import http.server
import json
import re
import shutil
import socketserver
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn

from collect import BASH_TOOL, _extract_fallback_tool_calls
from rl_grpo import RolloutResult, compact_messages, extract_turn_tokens, grpo_update_step


def _parse_qwen3_output(raw: str, turn: int) -> tuple[str, str, list[dict[str, Any]]]:
    think_m = re.search(r"<think>(.*?)</think>", raw, re.DOTALL)
    reasoning = think_m.group(1).strip() if think_m else ""
    after = raw[think_m.end():].strip() if think_m else raw.strip()
    content, tool_calls = _extract_fallback_tool_calls(after, turn)
    return reasoning, content, tool_calls


class _MockTinyModel(nn.Module):
    """Tiny CPU LoRA causal LM with frozen 'ref' SFT adapter for local end-to-end HTTP GRPO testing."""

    def __init__(self, vocab: int = 256, dim: int = 16, r: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.base_head = nn.Linear(dim, vocab, bias=False)
        for p in self.parameters():
            p.requires_grad = False
        self.lora_a = nn.Linear(dim, r, bias=False)
        self.lora_b = nn.Linear(r, vocab, bias=False)
        nn.init.normal_(self.lora_a.weight, std=0.1)
        nn.init.normal_(self.lora_b.weight, std=0.05)
        # Frozen copy of initial SFT adapter weights for exact KL anchor
        self.ref_a = nn.Linear(dim, r, bias=False)
        self.ref_b = nn.Linear(r, vocab, bias=False)
        self.ref_a.weight.data.copy_(self.lora_a.weight.data)
        self.ref_b.weight.data.copy_(self.lora_b.weight.data)
        self.ref_a.weight.requires_grad = False
        self.ref_b.weight.requires_grad = False
        self._active_adapter = "default"

    def has_ref_adapter(self) -> bool:
        return True

    def set_adapter(self, name: str) -> None:
        self._active_adapter = name

    def disable_adapter(self):
        model = self
        class _Ctx:
            def __enter__(self):
                self._prev = model._active_adapter
                model._active_adapter = "none"
            def __exit__(self, *a):
                model._active_adapter = self._prev
        return _Ctx()

    def forward(self, input_ids: torch.Tensor, logits_to_keep: int | None = None):
        h = self.embed(input_ids % 256)
        logits = self.base_head(h)
        if self._active_adapter == "default":
            logits = logits + self.lora_b(self.lora_a(h))
        elif self._active_adapter == "ref":
            logits = logits + self.ref_b(self.ref_a(h))
        if logits_to_keep is not None:
            logits = logits[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=logits)


class RLModelEngine:
    def __init__(self, args) -> None:
        self.args = args
        self.lock = threading.Lock()
        self.step_count = 0
        self.mock = args.mock_tiny
        if self.mock:
            self.model = _MockTinyModel()
            self.tok = None
            self.device = torch.device("cpu")
            self.optimizer = torch.optim.AdamW(
                [p for p in self.model.parameters() if p.requires_grad], lr=args.lr
            )
            return

        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"[rl_server] loading base={args.model} adapter={args.adapter} in bf16...", flush=True)
        self.tok = AutoTokenizer.from_pretrained(args.adapter or args.model, trust_remote_code=False)
        base = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
        )
        base.config.use_cache = True
        if args.adapter:
            self.model = PeftModel.from_pretrained(base, args.adapter, adapter_name="default", is_trainable=True)
            # Load a frozen copy of the SFT adapter as 'ref' (~0.25GB VRAM) so KL anchors to SFT, NOT raw base!
            self.model.load_adapter(args.adapter, adapter_name="ref", is_trainable=False)
            self.model.set_adapter("default")
            # Disable LoRA dropout during RL so old_lp (eval) == cur_lp (train) on step 0
            for mod in self.model.modules():
                if hasattr(mod, "lora_dropout") and isinstance(mod.lora_dropout, nn.ModuleDict):
                    if "default" in mod.lora_dropout:
                        mod.lora_dropout["default"] = nn.Identity()
            if "default" in getattr(self.model, "peft_config", {}):
                self.model.peft_config["default"].lora_dropout = 0.0
        else:
            from peft import LoraConfig, get_peft_model
            self.model = get_peft_model(base, LoraConfig(
                r=32, lora_alpha=64, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ))
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.device = next(self.model.parameters()).device
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
        )
        self.vllm_url = (getattr(args, "vllm_url", "") or "").rstrip("/")
        self.vllm_lora_name = getattr(args, "vllm_lora_name", "bloom-student") or "bloom-student"
        self._live_lora_dir: Path | None = None
        if self.vllm_url:
            self._sync_vllm_lora()
        print(
            f"[rl_server] ready! (ref_adapter={'ref' in getattr(self.model, 'peft_config', {})} vllm={self.vllm_url or 'off'})",
            flush=True,
        )

    def _vllm_post(self, path: str, obj: dict[str, Any], timeout: int = 300) -> dict[str, Any]:
        req = urllib.request.Request(
            self.vllm_url + path,
            data=json.dumps(obj).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            if not raw.strip():
                return {}
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {"text": raw.strip()}

    def _sync_vllm_lora(self) -> None:
        """Save active 'default' LoRA adapter to disk and hot-reload into co-located vLLM (<1s)."""
        if not self.vllm_url or self.mock:
            return
        t0 = time.time()
        new_dir = Path(self.args.out) / f"_live_lora_s{self.step_count}_{int(t0 * 1000)}"
        new_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(self.model, "set_adapter"):
            self.model.set_adapter("default")
        try:
            self.model.save_pretrained(str(new_dir), selected_adapters=["default"])
        except TypeError:
            self.model.save_pretrained(str(new_dir))
        try:
            self._vllm_post("/v1/unload_lora_adapter", {"lora_name": self.vllm_lora_name}, timeout=30)
        except Exception:
            pass
        self._vllm_post(
            "/v1/load_lora_adapter",
            {"lora_name": self.vllm_lora_name, "lora_path": str(new_dir)},
            timeout=60,
        )
        prev = self._live_lora_dir
        self._live_lora_dir = new_dir
        if prev is not None and prev.exists():
            shutil.rmtree(prev, ignore_errors=True)
        print(f"[rl_server] vLLM LoRA hot-reloaded (step={self.step_count}, {time.time()-t0:.2f}s)", flush=True)

    def _vllm_chat(self, msgs: list[dict[str, Any]], temperature: float, max_tokens: int) -> dict[str, Any]:
        clean_msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in msgs]
        budgets = [None, (12000, 4, 300), (7000, 2, 200)]
        resp = None
        last_err: Exception | None = None
        for b in budgets:
            cur_msgs = clean_msgs if b is None else compact_messages(clean_msgs, char_budget=b[0], keep_recent=b[1], old_limit=b[2])
            body: dict[str, Any] = {
                "model": self.vllm_lora_name,
                "messages": cur_msgs,
                "tools": [BASH_TOOL],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if temperature > 0.0:
                body["top_p"] = 0.95
            try:
                resp = self._vllm_post("/v1/chat/completions", body, timeout=300)
                break
            except urllib.error.HTTPError as err:
                err_body = err.read().decode("utf-8", "replace")[:400]
                last_err = RuntimeError(f"vLLM HTTP {err.code}: {err_body}")
                if err.code == 400 and ("context length" in err_body or "max_tokens" in err_body or "maximum" in err_body):
                    print(f"[rl_server] vLLM 400 context overflow, re-compacting (budget={b}): {err_body[:160]}", flush=True)
                    continue
                raise last_err from err
        if resp is None:
            raise last_err or RuntimeError("vLLM request failed")
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls and "<tool_call>" in content:
            content, tool_calls = _extract_fallback_tool_calls(content, len(msgs))
        out_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            out_msg["reasoning_content"] = reasoning
        if tool_calls:
            out_msg["tool_calls"] = tool_calls
        return {"choices": [{"index": 0, "message": out_msg}]}

    def generate_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Generate one turn for B rollouts via co-located vLLM (~10x faster) or HF fallback."""
        reqs = payload.get("requests") or []
        temperature = float(payload.get("temperature", 0.7))
        max_tokens = int(payload.get("max_tokens", 2048))
        if not reqs:
            return {"responses": []}
        if self.mock:
            return {
                "responses": [
                    {"choices": [{"index": 0, "message": {"role": "assistant", "content": "mock reply", "reasoning_content": "mock think"}}]}
                    for _ in reqs
                ]
            }
        if self.vllm_url:
            with ThreadPoolExecutor(max_workers=len(reqs)) as pool:
                futs = [pool.submit(self._vllm_chat, r.get("messages") or [], temperature, max_tokens) for r in reqs]
                return {"responses": [f.result() for f in futs]}

        with self.lock:
            self.model.eval()
            if hasattr(self.model, "set_adapter"):
                self.model.set_adapter("default")
            self.model.config.use_cache = True
            prompts = []
            for req in reqs:
                msgs = req.get("messages") or []
                clean_msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in msgs]
                prompts.append(self.tok.apply_chat_template(
                    clean_msgs, tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True
                ))
            self.tok.padding_side = "left"
            inputs = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            in_len = int(inputs["input_ids"].shape[1])
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_tokens,
                "pad_token_id": self.tok.pad_token_id,
                "eos_token_id": self.tok.eos_token_id,
            }
            if temperature > 0.0:
                gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
            else:
                gen_kwargs["do_sample"] = False
            with torch.no_grad():
                out_ids = self.model.generate(**inputs, **gen_kwargs)
            del inputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            responses = []
            for idx, req in enumerate(reqs):
                new_ids = out_ids[idx, in_len:]
                raw = self.tok.decode(new_ids, skip_special_tokens=False)
                raw = raw.split("<|im_end|>")[0]
                reasoning, content, tool_calls = _parse_qwen3_output(raw, len(req.get("messages") or []))
                msg: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                responses.append({"choices": [{"index": 0, "message": msg}]})
            return {"responses": responses}

    def generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        messages = payload.get("messages") or []
        temperature = float(payload.get("temperature", 0.7))
        max_tokens = int(payload.get("max_tokens", 2048))
        if self.mock:
            return {
                "id": f"mock-{int(time.time())}",
                "model": "bloom-student",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "mock reply", "reasoning_content": "mock think"},
                }],
            }
        if self.vllm_url:
            return self._vllm_chat(messages, temperature, max_tokens)

        with self.lock:
            self.model.eval()
            self.model.config.use_cache = True
            clean_msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]
            prompt = self.tok.apply_chat_template(
                clean_msgs, tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            inputs = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_tokens,
                "pad_token_id": self.tok.eos_token_id,
                "eos_token_id": self.tok.eos_token_id,
            }
            if temperature > 0.0:
                gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
            else:
                gen_kwargs["do_sample"] = False
            with torch.no_grad():
                out_ids = self.model.generate(**inputs, **gen_kwargs)
            new_ids = out_ids[0, inputs["input_ids"].shape[1]:]
            raw = self.tok.decode(new_ids, skip_special_tokens=False)
            raw = raw.split("<|im_end|>")[0]
            reasoning, content, tool_calls = _parse_qwen3_output(raw, len(messages))
            msg: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if tool_calls:
                msg["tool_calls"] = tool_calls
            return {
                "id": f"rl-{int(time.time())}",
                "model": "bloom-student",
                "choices": [{"index": 0, "message": msg}],
                "usage": {
                    "prompt_tokens": int(inputs["input_ids"].shape[1]),
                    "completion_tokens": int(new_ids.shape[0]),
                },
            }

    def update(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_rollouts = payload.get("rollouts") or []
        beta = float(payload.get("beta", self.args.beta))
        clip_eps = float(payload.get("clip_eps", self.args.clip_eps))
        rollouts = [
            RolloutResult(
                task_id=r["task_id"], family=r["family"], verdict=r["verdict"],
                reason=r["reason"], reward=float(r["reward"]), turns=int(r["turns"]),
                dropped_tc=int(r.get("dropped_tc", 0)), repeated_errors=int(r.get("repeated_errors", 0)),
                messages=r["messages"],
            )
            for r in raw_rollouts
        ]
        with self.lock:
            if self.mock:
                # Encode message byte ids for tiny CPU model verification
                turn_tokens = []
                for r in rollouts:
                    enc = [ord(c) % 256 for c in json.dumps(r.messages)[-40:]] or [1, 2, 3, 4]
                    turn_tokens.append([(enc, enc[-6:])])
            else:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.model.config.use_cache = False
                turn_tokens = [extract_turn_tokens(self.tok, r.messages, max_len=self.args.max_len) for r in rollouts]
            metrics = grpo_update_step(
                self.model, self.optimizer, rollouts, turn_tokens, beta=beta, clip_eps=clip_eps
            )
            if metrics.get("skipped", 0.0) == 0.0:
                self.step_count += 1
                if self.vllm_url:
                    self._sync_vllm_lora()
            metrics["step"] = float(self.step_count)
            return metrics

    def save(self, out_dir: str) -> dict[str, Any]:
        target = Path(out_dir or self.args.out)
        target.mkdir(parents=True, exist_ok=True)
        with self.lock:
            if self.mock:
                torch.save(self.model.state_dict(), target / "mock_lora.pt")
            else:
                if hasattr(self.model, "set_adapter"):
                    self.model.set_adapter("default")
                try:
                    self.model.save_pretrained(str(target / "adapter"), selected_adapters=["default"])
                except TypeError:
                    self.model.save_pretrained(str(target / "adapter"))
                self.tok.save_pretrained(str(target / "adapter"))
        return {"saved": str(target), "step": self.step_count}


def make_handler(engine: RLModelEngine):
    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict[str, Any]) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": "bloom-student"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            try:
                if self.path == "/v1/chat/completions":
                    self._send(200, engine.generate(body))
                elif self.path == "/v1/chat/completions_batch":
                    self._send(200, engine.generate_batch(body))
                elif self.path == "/rl/update":
                    self._send(200, engine.update(body))
                elif self.path == "/rl/save":
                    self._send(200, engine.save(body.get("out", "")))
                else:
                    self._send(404, {"error": "not found"})
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self._send(500, {"error": repr(exc)})

        def log_message(self, *args) -> None:
            pass

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", default="/tmp/rl-out")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--vllm-url", default="", help="Optional co-located vLLM URL for ~10x faster batched rollouts with LoRA hot-reload")
    ap.add_argument("--vllm-lora-name", default="bloom-student")
    ap.add_argument("--mock-tiny", action="store_true")
    args = ap.parse_args()

    engine = RLModelEngine(args)
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    httpd = socketserver.ThreadingTCPServer((args.host, args.port), make_handler(engine))
    print(f"[rl_server] listening on http://{args.host}:{args.port} (mock={args.mock_tiny})", flush=True)
    httpd.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
