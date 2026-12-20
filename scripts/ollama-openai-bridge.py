#!/usr/bin/env python3
"""OpenAI /v1/chat/completions -> Ollama /api/chat bridge for Qwen3 Bloom operator models.

Fixes three Ollama /v1/chat/completions issues on custom Qwen3 GGUFs:
1. Uses native /api/chat with think=true and explicit num_ctx=16384 so context never truncates at 4k.
2. Recovers <think>...</think> and <tool_call>{...}</tool_call> if Ollama leaks them into content.
3. Never returns an empty assistant message when thinking/content exists.
"""
from __future__ import annotations

import http.server
import json
import os
import re
import socketserver
import time
import urllib.error
import urllib.request
import uuid

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
PORT = int(os.environ.get("BRIDGE_PORT", "11435"))
DEFAULT_NUM_CTX = int(os.environ.get("BLOOM_CONTEXT", "16384"))


def _extract_fallback_tool_calls(content: str) -> tuple[str, list[dict]]:
    if "<tool_call>" not in content:
        return content, []
    matches = list(re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.DOTALL))
    if not matches:
        m = re.search(r"<tool_call>\s*(\{.*)", content, re.DOTALL)
        if m:
            matches = [m]
    recovered = []
    for idx, m in enumerate(matches):
        raw = m.group(1).strip().replace("\\'", "'")
        obj = None
        for cand in (raw, raw + '"}', raw + '"}}'):
            try:
                parsed = json.loads(cand, strict=False)
                if isinstance(parsed, dict) and "name" in parsed:
                    obj = parsed
                    break
            except json.JSONDecodeError:
                continue
        if obj is not None:
            args = obj.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args, strict=False)
                except json.JSONDecodeError:
                    args = {"command": args}
            recovered.append({
                "id": f"call_{uuid.uuid4().hex[:8]}_{idx}",
                "type": "function",
                "function": {"name": str(obj.get("name", "bash")), "arguments": json.dumps(args)},
            })
    if not recovered:
        return content, []
    stripped = re.sub(r"<tool_call>.*?(?:</tool_call>|$)", "", content, flags=re.DOTALL).strip()
    return stripped, recovered


def _to_ollama_msgs(msgs: list[dict]) -> list[dict]:
    out = []
    for m in msgs:
        role = m.get("role", "user")
        content = m.get("content") or ""
        if isinstance(content, list):
            content = "\n".join(
                p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
            )
        om: dict = {"role": role, "content": str(content)}
        if role == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {"command": args}
                tcs.append({"function": {"name": fn.get("name", "bash"), "arguments": args}})
            om["tool_calls"] = tcs
        out.append(om)
    return out


def _call_ollama(body: dict) -> dict:
    payload: dict = {
        "model": body.get("model", os.environ.get("OLLAMA_MODEL", "bloom-operator:latest")),
        "stream": False,
        "think": True,
        "messages": _to_ollama_msgs(body.get("messages") or []),
    }
    if body.get("tools"):
        payload["tools"] = body["tools"]
    opts: dict = {
        "num_ctx": DEFAULT_NUM_CTX,
        "repeat_penalty": 1.0,
    }
    if "temperature" in body and body["temperature"] is not None:
        opts["temperature"] = body["temperature"]
    if "max_tokens" in body and body["max_tokens"]:
        opts["num_predict"] = body["max_tokens"]
    payload["options"] = opts
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _to_openai_msg(ol: dict) -> tuple[dict, str]:
    msg = ol.get("message") or {}
    content = msg.get("content") or ""
    thinking = msg.get("thinking") or ""

    # Separate leaked <think>...</think> if Ollama didn't split it
    if "<think>" in content and "</think>" in content:
        m = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
        if m:
            if not thinking:
                thinking = m.group(1).strip()
            content = (content[:m.start()] + content[m.end():]).strip()

    raw_tcs = msg.get("tool_calls") or []
    tcs = []
    for idx, tc in enumerate(raw_tcs):
        fn = tc.get("function") or {}
        args = fn.get("arguments", {})
        tcs.append({
            "id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}_{idx}",
            "type": "function",
            "function": {
                "name": fn.get("name", "bash"),
                "arguments": args if isinstance(args, str) else json.dumps(args),
            },
        })
    if not tcs and "<tool_call>" in content:
        content, tcs = _extract_fallback_tool_calls(content)

    # When tool calls exist, any leftover text in content before tool_calls is thinking
    if tcs and not thinking and content.strip():
        thinking = content.strip()
        content = ""

    out: dict = {"role": "assistant", "content": content.strip()}
    if thinking:
        out["reasoning_content"] = thinking
    if tcs:
        out["tool_calls"] = tcs
    elif not out["content"] and thinking:
        # Never return a completely blank assistant turn to Pi
        out["content"] = thinking
    return out, ("tool_calls" if tcs else "stop")


class Handler(http.server.BaseHTTPRequestHandler):
    def _send_json(self, code: int, obj: dict) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/v1/models":
            try:
                with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=5) as resp:
                    tags = json.loads(resp.read().decode("utf-8")).get("models") or []
                data = [{"id": m["name"], "object": "model"} for m in tags if m.get("name")]
            except Exception:
                data = [{"id": os.environ.get("OLLAMA_MODEL", "bloom-operator:v10"), "object": "model"}]
            self._send_json(200, {"object": "list", "data": data})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return
        try:
            ol = _call_ollama(body)
            msg, finish = _to_openai_msg(ol)
            cid = f"chatcmpl-{uuid.uuid4().hex[:10]}"
            now = int(time.time())
            model = body.get("model", "bloom-operator:v10")
            usage = {
                "prompt_tokens": int(ol.get("prompt_eval_count") or 0),
                "completion_tokens": int(ol.get("eval_count") or 0),
                "total_tokens": int(ol.get("prompt_eval_count") or 0) + int(ol.get("eval_count") or 0),
            }
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                delta: dict = {"role": "assistant"}
                if msg.get("reasoning_content"):
                    delta["reasoning_content"] = msg["reasoning_content"]
                if msg.get("content"):
                    delta["content"] = msg["content"]
                if msg.get("tool_calls"):
                    delta["tool_calls"] = [{"index": i, **tc} for i, tc in enumerate(msg["tool_calls"])]
                c1 = {"id": cid, "object": "chat.completion.chunk", "created": now, "model": model,
                      "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                c2 = {"id": cid, "object": "chat.completion.chunk", "created": now, "model": model,
                      "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage}
                self.wfile.write(f"data: {json.dumps(c1)}\n\ndata: {json.dumps(c2)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
            else:
                self._send_json(200, {
                    "id": cid, "object": "chat.completion", "created": now, "model": model,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": usage,
                })
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", "replace")[:500]
            self._send_json(exc.code, {"error": f"Ollama HTTP {exc.code}: {err_body}"})
        except Exception as exc:
            self._send_json(500, {"error": repr(exc)})

    def log_message(self, *args) -> None:
        pass


if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", PORT), Handler)
    print(f"[ollama-openai-bridge] listening on http://127.0.0.1:{PORT} -> {OLLAMA_URL}/api/chat (num_ctx={DEFAULT_NUM_CTX})", flush=True)
    httpd.serve_forever()
