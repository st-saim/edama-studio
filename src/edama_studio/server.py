from __future__ import annotations

import json
import mimetypes
import threading
import time
import urllib.error
import urllib.request
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from edama_ft.schema import ChatTurn
from edama_studio.compaction import (
    HeuristicTokenEstimator,
    compact_novel_turns,
    compact_rp_turns,
    normalize_incoming_messages,
)
from edama_studio.generation import ThinkContentSplitter, collect_chat_completion, stream_chat_events
from edama_studio.presets import list_presets_payload
from edama_studio.runtime import RuntimeManager, RuntimeState

_PKG_DIR = Path(__file__).resolve().parent
_STATIC_DIR = _PKG_DIR / "static"
_ASSETS_DIR = _PKG_DIR / "assets"
_REPO_ROOT = _PKG_DIR.parents[1]
def _resolve_doc(name: str) -> Path:
    packaged = _PKG_DIR / "docs" / name
    return packaged if packaged.is_file() else (_REPO_ROOT / name)


_DOCS_ALLOWLIST = {
    "AI_AGENT_HOWTO_JA.md": _resolve_doc("AI_AGENT_HOWTO_JA.md"),
    "CHARACTER_GUIDE_JA.md": _resolve_doc("CHARACTER_GUIDE_JA.md"),
}


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _sse_line(payload: dict[str, Any] | str) -> bytes:
    data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {data}\n\n".encode("utf-8")


_FALLBACK_TOKEN_ESTIMATOR = HeuristicTokenEstimator()


def _build_upstream_payload(
    turns: list[ChatTurn],
    *,
    model_name: str,
    stream: bool,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    enable_thinking: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [t.to_dict() for t in turns],
        "stream": bool(stream),
        "max_tokens": max(1, int(max_tokens)),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "repeat_penalty": float(repetition_penalty),
        "repetition_penalty": float(repetition_penalty),
        "cache_prompt": True,
        "id_slot": 0,
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    return payload


def create_studio_server(
    manager: RuntimeManager,
    host: str = "127.0.0.1",
    port: int = 7860,
) -> ThreadingHTTPServer:
    class StudioHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _send_json(self, status: int, obj: Any) -> None:
            body = _json_bytes(obj)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._send_cors()
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, content_type: str | None = None) -> None:
            if not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path.name}"})
                return
            data = path.read_bytes()
            ctype = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype == "application/javascript":
                ctype = f"{ctype}; charset=utf-8"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self._send_cors()
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _begin_sse(self) -> None:
            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._send_cors()
            self.end_headers()

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_file(_STATIC_DIR / "index.html", "text/html")
                return
            if path.startswith("/static/"):
                name = Path(path[len("/static/") :]).name
                self._send_file(_STATIC_DIR / name)
                return
            if path.startswith("/assets/"):
                name = Path(path[len("/assets/") :]).name
                self._send_file(_ASSETS_DIR / name)
                return
            if path.startswith("/api/docs/"):
                name = Path(path[len("/api/docs/") :]).name
                doc = _DOCS_ALLOWLIST.get(name)
                if doc is None or not doc.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Document not found: {name}"})
                    return
                self._send_file(doc, "text/markdown")
                return
            if path == "/api/status":
                self._send_json(HTTPStatus.OK, manager.get_status())
                return
            if path == "/api/presets":
                self._send_json(HTTPStatus.OK, list_presets_payload())
                return
            if path == "/api/characters":
                self._send_json(HTTPStatus.OK, {"characters": manager.list_characters()})
                return
            if path == "/api/jobs":
                self._send_json(HTTPStatus.OK, {"jobs": [j.to_dict() for j in manager.jobs.values()]})
                return
            if path == "/v1/models":
                now_ts = int(time.time())
                models = []
                if manager.model_id:
                    models.append(
                        {
                            "id": manager.model_id,
                            "object": "model",
                            "created": now_ts,
                            "owned_by": "studio-yebisu",
                        }
                    )
                if manager.upstream_openai_url:
                    models.append(
                        {
                            "id": "llama-server-upstream",
                            "object": "model",
                            "created": now_ts,
                            "owned_by": "llama-server",
                        }
                    )
                models.append(
                    {
                        "id": "edama-studio",
                        "object": "model",
                        "created": now_ts,
                        "owned_by": "studio-yebisu",
                    }
                )
                self._send_json(HTTPStatus.OK, {"object": "list", "data": models})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return

            try:
                if path == "/api/abort":
                    manager.abort_event.set()
                    self._send_json(HTTPStatus.OK, {"aborted": True})
                    return
                if path == "/api/unload":
                    self._send_json(HTTPStatus.OK, manager.unload_model())
                    return
                if path == "/api/load":
                    res = manager.load_model(
                        str(body.get("model_id", "")),
                        vram_budget_gib=body.get("vram_budget_gib"),
                        headroom_gib=float(body.get("headroom_gib", 2.2)),
                        lora_path=body.get("lora_path") or None,
                        engram_path=body.get("engram_path") or None,
                        engram_cpu_offload=bool(body.get("engram_cpu_offload", True)),
                        cpu_moe_threads=body.get("cpu_moe_threads"),
                        cpu_only=bool(body.get("cpu_only", False)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/adapters":
                    res = manager.switch_adapters(
                        lora_path=body.get("lora_path"),
                        engram_path=body.get("engram_path"),
                        engram_cpu_offload=body.get("engram_cpu_offload"),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/compaction":
                    res = manager.update_compaction_config(
                        enabled=body.get("enabled"),
                        mode=body.get("mode"),
                        rp_max_input_tokens=body.get("rp_max_input_tokens"),
                        novel_max_input_tokens=body.get("novel_max_input_tokens"),
                        target_ratio=body.get("target_ratio"),
                        summary_budget_tokens=body.get("summary_budget_tokens"),
                    )
                    self._send_json(HTTPStatus.OK, {"compaction": res})
                    return
                if path == "/api/kv-cache":
                    action = str(body.get("action", "")).strip().lower()
                    if action == "clear" or bool(body.get("clear", False)):
                        res = manager.clear_kv_cache()
                    else:
                        res = manager.update_kv_cache_config(
                            enabled=body.get("enabled"),
                            max_slots=body.get("max_slots"),
                            cpu_offload_snapshots=body.get("cpu_offload_snapshots"),
                            compress_kv_int8=body.get("compress_kv_int8"),
                            prefill_chunk_tokens=body.get("prefill_chunk_tokens"),
                        )
                    self._send_json(HTTPStatus.OK, {"kv_cache": res, "status": manager.get_status()})
                    return
                if path == "/api/upstream":
                    raw_url = body.get("upstream_openai_url")
                    if raw_url is None and "url" in body:
                        raw_url = body.get("url")
                    url = manager.set_upstream_openai_url(str(raw_url) if raw_url is not None else None)
                    self._send_json(HTTPStatus.OK, {"upstream_openai_url": url, "status": manager.get_status()})
                    return
                if path == "/api/rp/compact":
                    if not self._require_ready_model():
                        return
                    if not manager._gen_lock.acquire(blocking=False):
                        self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "別の生成または圧縮を実行中です。"})
                        return
                    try:
                        res = manager.compact_rp_history_llm(
                            list(body.get("messages", [])),
                            keep_recent_turns=int(body.get("keep_recent_turns", 6)),
                        )
                    finally:
                        manager._gen_lock.release()
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/characters/save":
                    res = manager.save_character(
                        str(body.get("slug", "character")),
                        dict(body.get("profile", {})),
                        body.get("lore"),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/characters/import":
                    res = manager.import_character_files(
                        str(body.get("slug", "character")),
                        list(body.get("files", [])),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/characters/train-lora":
                    job = manager.start_lora_training_job(
                        str(body.get("slug", "character")),
                        lora_loops=int(body.get("lora_loops", 3)),
                        max_steps=int(body.get("max_steps", 120)),
                    )
                    self._send_json(HTTPStatus.OK, job)
                    return
                if path == "/api/rp/engram-edit":
                    if not manager._gen_lock.acquire(blocking=False):
                        self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "別の生成または編集を実行中です。"})
                        return
                    try:
                        res = manager.run_live_engram_edit(
                            dict(body.get("lore_data", {})),
                            base_engram_dir=body.get("base_engram_dir") or None,
                            output_name=str(body.get("output_name", "custom_engram")),
                            steps=body.get("steps"),
                            lr=body.get("lr"),
                            lambda_anchor=body.get("lambda_anchor"),
                        )
                    finally:
                        manager._gen_lock.release()
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/novel/plan":
                    self._handle_novel_plan(body)
                    return
                if path == "/api/novel/write":
                    self._handle_novel_write(body)
                    return
                if path == "/api/rp/chat":
                    self._handle_rp_chat(body)
                    return
                if path == "/v1/chat/completions":
                    self._handle_openai_chat(body)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def _require_ready_model(self, allow_upstream: bool = False) -> bool:
            if allow_upstream and manager.upstream_openai_url:
                return True
            if manager.model is None or manager.tokenizer is None:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {"error": "モデルが未ロードです。「エンジン設定」タブからモデルを読み込むか外部 llama-server URL を設定してください。"},
                )
                return False
            return True

        def _active_tokenizer(self) -> Any:
            return manager.tokenizer if manager.tokenizer is not None else _FALLBACK_TOKEN_ESTIMATOR

        def _parse_turns(self, raw_msgs: list[dict[str, Any]]) -> list[ChatTurn]:
            turns, _, _ = normalize_incoming_messages(raw_msgs)
            return turns

        def _proxy_upstream_studio_sse(
            self,
            upstream_base: str,
            turns: list[ChatTurn],
            *,
            enable_thinking: bool,
            stop_on_think_end: bool,
            max_new_tokens: int,
            temperature: float,
            top_p: float,
            top_k: int,
            repetition_penalty: float,
            compaction_stats: dict[str, Any] | None = None,
        ) -> None:
            if not manager._gen_lock.acquire(blocking=False):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "別の生成を実行中です。"})
                return
            lock_held = True

            def _release_gen_lock() -> None:
                nonlocal lock_held
                if lock_held:
                    manager.state = RuntimeState.READY if manager.model is not None else RuntimeState.UNLOADED
                    lock_held = False
                    manager._gen_lock.release()

            manager.abort_event.clear()
            manager.state = RuntimeState.GENERATING
            self._begin_sse()
            t0 = time.perf_counter()
            t_first: float | None = None
            think_parts: list[str] = []
            content_parts: list[str] = []
            splitter = ThinkContentSplitter(start_in_think=False)
            delta_chunks = 0
            upstream_usage: dict[str, Any] | None = None
            try:
                payload = _build_upstream_payload(
                    turns,
                    model_name=manager.model_id or "edama-studio",
                    stream=True,
                    max_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    enable_thinking=enable_thinking,
                )
                req = urllib.request.Request(
                    f"{upstream_base}/v1/chat/completions",
                    data=_json_bytes(payload),
                    headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
                    method="POST",
                )
                stop_early = False
                with urllib.request.urlopen(req, timeout=600) as resp:
                    for raw_line in resp:
                        if manager.abort_event.is_set() or stop_early:
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            if data_str == "[DONE]":
                                break
                            continue
                        chunk_obj = json.loads(data_str)
                        if isinstance(chunk_obj.get("usage"), dict):
                            upstream_usage = dict(chunk_obj["usage"])
                        choices = chunk_obj.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or choices[0].get("message") or {}
                        r_piece = delta.get("reasoning_content") or ""
                        if r_piece:
                            if t_first is None:
                                t_first = time.perf_counter()
                            delta_chunks += 1
                            think_parts.append(r_piece)
                            self.wfile.write(_sse_line({"type": "think_delta", "text": r_piece}))
                            self.wfile.flush()
                        c_piece = delta.get("content") or ""
                        if c_piece:
                            if t_first is None:
                                t_first = time.perf_counter()
                            delta_chunks += 1
                            for ev_type, piece in splitter.feed(c_piece):
                                if ev_type == "think_delta":
                                    think_parts.append(piece)
                                else:
                                    if stop_on_think_end:
                                        stop_early = True
                                        break
                                    content_parts.append(piece)
                                self.wfile.write(_sse_line({"type": ev_type, "text": piece}))
                                self.wfile.flush()
                if not stop_early:
                    for ev_type, piece in splitter.flush():
                        if ev_type == "think_delta":
                            think_parts.append(piece)
                        elif not stop_on_think_end:
                            content_parts.append(piece)
                        if not (stop_on_think_end and ev_type == "content_delta"):
                            self.wfile.write(_sse_line({"type": ev_type, "text": piece}))
                            self.wfile.flush()

                t_end = time.perf_counter()
                elapsed = max(1e-6, t_end - t0)
                ttft_s = (t_first - t0) if t_first is not None else elapsed
                comp_tok = int((upstream_usage or {}).get("completion_tokens") or delta_chunks)
                prompt_tok = int(
                    (upstream_usage or {}).get("prompt_tokens")
                    or (compaction_stats or {}).get("compacted_prompt_tokens", 0)
                )
                raw_prompt_tok = int((compaction_stats or {}).get("raw_prompt_tokens", prompt_tok))
                if t_first is not None and comp_tok > 1 and (t_end - t_first) > 5e-3:
                    decode_tps = round(max(1, comp_tok - 1) / max(1e-3, t_end - t_first), 2)
                else:
                    decode_tps = round(comp_tok / elapsed, 2)
                stats = {
                    "prompt_tokens": prompt_tok,
                    "raw_prompt_tokens": raw_prompt_tok,
                    "compacted": bool((compaction_stats or {}).get("compacted", False)),
                    "evicted_turns": int((compaction_stats or {}).get("evicted_turns", 0)),
                    "kept_turns": int((compaction_stats or {}).get("kept_turns", max(0, len(turns) - 1))),
                    "summary_tokens": int((compaction_stats or {}).get("summary_tokens", 0)),
                    "compaction": compaction_stats,
                    "kv_cache": manager.prefix_cache.get_stats(),
                    "upstream_openai_url": upstream_base,
                    "completion_tokens": comp_tok,
                    "elapsed_s": round(elapsed, 3),
                    "ttft_s": round(ttft_s, 3),
                    "decode_tok_per_s": decode_tps,
                    "tok_per_s": round(comp_tok / elapsed, 2),
                    "peak_alloc_gib": 0.0,
                    "peak_reserved_gib": 0.0,
                    "aborted": bool(manager.abort_event.is_set()),
                }
                manager.last_gen_stats = stats
                _release_gen_lock()
                self.wfile.write(
                    _sse_line(
                        {
                            "type": "done",
                            "reasoning_content": "".join(think_parts).strip(),
                            "content": "".join(content_parts).strip(),
                            "stats": stats,
                        }
                    )
                )
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                manager.abort_event.set()
            except Exception as exc:
                manager.last_error = str(exc)
                _release_gen_lock()
                try:
                    self.wfile.write(_sse_line({"type": "error", "error": str(exc)}))
                    self.wfile.flush()
                except Exception:
                    pass
            finally:
                _release_gen_lock()

        def _proxy_upstream_openai(
            self,
            upstream_base: str,
            turns: list[ChatTurn],
            *,
            model_name: str,
            stream: bool,
            enable_thinking: bool,
            max_tokens: int,
            temperature: float,
            top_p: float,
            top_k: int,
            repetition_penalty: float,
            comp_dict: dict[str, Any],
        ) -> None:
            if not manager._gen_lock.acquire(blocking=False):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": {"message": "Generation busy."}})
                return
            lock_held = True

            def _release_gen_lock() -> None:
                nonlocal lock_held
                if lock_held:
                    manager.state = RuntimeState.READY if manager.model is not None else RuntimeState.UNLOADED
                    lock_held = False
                    manager._gen_lock.release()

            manager.abort_event.clear()
            manager.state = RuntimeState.GENERATING
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            t0 = time.perf_counter()
            try:
                payload = _build_upstream_payload(
                    turns,
                    model_name=model_name,
                    stream=stream,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    enable_thinking=enable_thinking,
                )
                req = urllib.request.Request(
                    f"{upstream_base}/v1/chat/completions",
                    data=_json_bytes(payload),
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "text/event-stream" if stream else "application/json",
                    },
                    method="POST",
                )
                if not stream:
                    with urllib.request.urlopen(req, timeout=600) as resp:
                        resp_obj = json.loads(resp.read().decode("utf-8", errors="replace"))
                    usage = resp_obj.get("usage")
                    if not isinstance(usage, dict):
                        usage = {}
                        resp_obj["usage"] = usage
                    p_tok = int(usage.get("prompt_tokens") or comp_dict["compacted_prompt_tokens"])
                    c_tok = int(usage.get("completion_tokens") or 0)
                    usage["prompt_tokens"] = p_tok
                    usage["completion_tokens"] = c_tok
                    usage["total_tokens"] = int(usage.get("total_tokens") or (p_tok + c_tok))
                    usage["compaction"] = comp_dict
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    manager.last_gen_stats = {
                        "prompt_tokens": p_tok,
                        "raw_prompt_tokens": int(comp_dict["raw_prompt_tokens"]),
                        "compacted": bool(comp_dict["compacted"]),
                        "evicted_turns": int(comp_dict["evicted_turns"]),
                        "kept_turns": int(comp_dict["kept_turns"]),
                        "summary_tokens": int(comp_dict["summary_tokens"]),
                        "compaction": comp_dict,
                        "upstream_openai_url": upstream_base,
                        "completion_tokens": c_tok,
                        "elapsed_s": round(elapsed, 3),
                        "tok_per_s": round(c_tok / elapsed, 2),
                    }
                    _release_gen_lock()
                    self._send_json(HTTPStatus.OK, resp_obj)
                    return

                self._begin_sse()
                saw_usage = False
                saw_done = False
                delta_count = 0
                last_id = cid
                with urllib.request.urlopen(req, timeout=600) as resp:
                    for raw_line in resp:
                        if manager.abort_event.is_set():
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        if data_str == "[DONE]":
                            elapsed = max(1e-6, time.perf_counter() - t0)
                            manager.last_gen_stats = {
                                "prompt_tokens": int(comp_dict["compacted_prompt_tokens"]),
                                "raw_prompt_tokens": int(comp_dict["raw_prompt_tokens"]),
                                "compacted": bool(comp_dict["compacted"]),
                                "evicted_turns": int(comp_dict["evicted_turns"]),
                                "kept_turns": int(comp_dict["kept_turns"]),
                                "summary_tokens": int(comp_dict["summary_tokens"]),
                                "compaction": comp_dict,
                                "upstream_openai_url": upstream_base,
                                "completion_tokens": delta_count,
                                "elapsed_s": round(elapsed, 3),
                                "tok_per_s": round(delta_count / elapsed, 2),
                            }
                            _release_gen_lock()
                            if not saw_usage:
                                p_tok = int(comp_dict["compacted_prompt_tokens"])
                                usage_chunk = {
                                    "id": last_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": p_tok,
                                        "completion_tokens": delta_count,
                                        "total_tokens": p_tok + delta_count,
                                        "compaction": comp_dict,
                                    },
                                }
                                self.wfile.write(_sse_line(usage_chunk))
                            self.wfile.write(_sse_line("[DONE]"))
                            self.wfile.flush()
                            saw_done = True
                            break
                        chunk_obj = json.loads(data_str)
                        if chunk_obj.get("id"):
                            last_id = str(chunk_obj["id"])
                        choices = chunk_obj.get("choices") or []
                        if choices:
                            d_obj = choices[0].get("delta") or {}
                            if d_obj.get("content") or d_obj.get("reasoning_content"):
                                delta_count += 1
                        if isinstance(chunk_obj.get("usage"), dict):
                            chunk_obj["usage"]["compaction"] = comp_dict
                            saw_usage = True
                        self.wfile.write(_sse_line(chunk_obj))
                        self.wfile.flush()
                if not saw_done:
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    manager.last_gen_stats = {
                        "prompt_tokens": int(comp_dict["compacted_prompt_tokens"]),
                        "raw_prompt_tokens": int(comp_dict["raw_prompt_tokens"]),
                        "compacted": bool(comp_dict["compacted"]),
                        "evicted_turns": int(comp_dict["evicted_turns"]),
                        "kept_turns": int(comp_dict["kept_turns"]),
                        "summary_tokens": int(comp_dict["summary_tokens"]),
                        "compaction": comp_dict,
                        "upstream_openai_url": upstream_base,
                        "completion_tokens": delta_count,
                        "elapsed_s": round(elapsed, 3),
                        "tok_per_s": round(delta_count / elapsed, 2),
                    }
                    _release_gen_lock()
                    if not saw_usage:
                        p_tok = int(comp_dict["compacted_prompt_tokens"])
                        self.wfile.write(
                            _sse_line(
                                {
                                    "id": last_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": p_tok,
                                        "completion_tokens": delta_count,
                                        "total_tokens": p_tok + delta_count,
                                        "compaction": comp_dict,
                                    },
                                }
                            )
                        )
                    self.wfile.write(_sse_line("[DONE]"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                manager.abort_event.set()
            except Exception as exc:
                manager.last_error = str(exc)
                _release_gen_lock()
                if not stream:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": {"message": str(exc)}})
                else:
                    try:
                        self.wfile.write(_sse_line({"error": {"message": str(exc)}}))
                        self.wfile.write(_sse_line("[DONE]"))
                        self.wfile.flush()
                    except Exception:
                        pass
            finally:
                _release_gen_lock()

        def _stream_events_sse(
            self,
            turns: list[ChatTurn],
            *,
            enable_thinking: bool,
            prefill_think: str | None,
            stop_on_think_end: bool,
            max_new_tokens: int,
            temperature: float,
            top_p: float,
            top_k: int,
            repetition_penalty: float,
            compaction_stats: dict[str, Any] | None = None,
        ) -> None:
            if manager.upstream_openai_url:
                self._proxy_upstream_studio_sse(
                    manager.upstream_openai_url,
                    turns,
                    enable_thinking=enable_thinking,
                    stop_on_think_end=stop_on_think_end,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    compaction_stats=compaction_stats,
                )
                return
            if not manager._gen_lock.acquire(blocking=False):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "別の生成を実行中です。"})
                return
            lock_held = True

            def _release_gen_lock() -> None:
                nonlocal lock_held
                if lock_held:
                    manager.state = RuntimeState.READY if manager.model is not None else RuntimeState.UNLOADED
                    lock_held = False
                    manager._gen_lock.release()

            manager.abort_event.clear()
            manager.state = RuntimeState.GENERATING
            self._begin_sse()
            try:
                def _save_stats(st: dict[str, Any]) -> None:
                    manager.last_gen_stats = st

                cpu_moe_layers = int(manager.hybrid_info.get("cpu_moe_layers", 0))
                for ev in stream_chat_events(
                    manager.model,
                    manager.tokenizer,
                    turns,
                    enable_thinking=enable_thinking,
                    prefill_think=prefill_think,
                    stop_on_think_end=stop_on_think_end,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    sidecar=manager.sidecar,
                    prefix_cache=manager.prefix_cache,
                    cpu_moe_layers=cpu_moe_layers,
                    abort_event=manager.abort_event,
                    on_done_stats=_save_stats,
                    compaction_stats=compaction_stats,
                ):
                    if ev.get("type") in ("done", "error"):
                        _release_gen_lock()
                    self.wfile.write(_sse_line(ev))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                manager.abort_event.set()
            except Exception as exc:
                manager.last_error = str(exc)
                _release_gen_lock()
                try:
                    self.wfile.write(_sse_line({"type": "error", "error": str(exc)}))
                    self.wfile.flush()
                except Exception:
                    pass
            finally:
                _release_gen_lock()

        def _handle_novel_plan(self, body: dict[str, Any]) -> None:
            if not self._require_ready_model(allow_upstream=True):
                return
            system_p = str(body.get("system", "あなたは情景描写と人物心理に優れた日本の小説家です。"))
            user_p = str(body.get("prompt", ""))
            turns = [ChatTurn(role="system", content=system_p), ChatTurn(role="user", content=user_p)]
            self._stream_events_sse(
                turns,
                enable_thinking=True,
                prefill_think=None,
                stop_on_think_end=True,
                max_new_tokens=int(body.get("max_tokens", 360)),
                temperature=float(body.get("temperature", 0.7)),
                top_p=float(body.get("top_p", 0.95)),
                top_k=int(body.get("top_k", 20)),
                repetition_penalty=float(body.get("repetition_penalty", 1.05)),
            )

        def _handle_novel_write(self, body: dict[str, Any]) -> None:
            if not self._require_ready_model(allow_upstream=True):
                return
            system_p = str(body.get("system", "あなたは情景描写と人物心理に優れた日本の小説家です。"))
            prompt_p = str(body.get("prompt", ""))
            chapters = [str(c) for c in body.get("previous_chapters", [])]
            cfg = manager.compaction_config
            max_in = int(body.get("max_input_tokens") or cfg.novel_max_input_tokens)
            mode = str(body.get("compaction_mode") or cfg.effective_mode())
            if mode not in ("extractive", "sliding", "off"):
                mode = cfg.effective_mode()
            comp_res = compact_novel_turns(
                system_p,
                chapters,
                prompt_p,
                self._active_tokenizer(),
                max_input_tokens=max_in,
                mode=mode,  # type: ignore[arg-type]
                digest_cache=manager.digest_cache,
            )
            plot = body.get("plot")
            use_think = bool(body.get("enable_thinking", False)) and not plot
            self._stream_events_sse(
                comp_res.turns,
                enable_thinking=use_think,
                prefill_think=str(plot) if plot else None,
                stop_on_think_end=False,
                max_new_tokens=int(body.get("max_tokens", 640)),
                temperature=float(body.get("temperature", 0.72)),
                top_p=float(body.get("top_p", 0.95)),
                top_k=int(body.get("top_k", 20)),
                repetition_penalty=float(body.get("repetition_penalty", 1.08)),
                compaction_stats=comp_res.stats.to_dict(),
            )

        def _handle_rp_chat(self, body: dict[str, Any]) -> None:
            if not self._require_ready_model(allow_upstream=True):
                return
            cfg = manager.compaction_config
            max_in = int(body.get("max_input_tokens") or cfg.rp_max_input_tokens)
            mode = str(body.get("compaction_mode") or cfg.effective_mode())
            if mode not in ("extractive", "sliding", "off"):
                mode = cfg.effective_mode()
            comp_res = compact_rp_turns(
                list(body.get("messages", [])),
                self._active_tokenizer(),
                max_input_tokens=max_in,
                target_ratio=cfg.target_ratio,
                mode=mode,  # type: ignore[arg-type]
                system_budget_ratio=cfg.system_budget_ratio,
                summary_budget_tokens=cfg.summary_budget_tokens,
                min_recent_messages=cfg.min_recent_messages,
                digest_cache=manager.digest_cache,
                epoch_store=manager.epoch_store,
            )
            self._stream_events_sse(
                comp_res.turns,
                enable_thinking=bool(body.get("enable_thinking", False)),
                prefill_think=None,
                stop_on_think_end=False,
                max_new_tokens=int(body.get("max_tokens", 280)),
                temperature=float(body.get("temperature", 0.7)),
                top_p=float(body.get("top_p", 0.95)),
                top_k=int(body.get("top_k", 20)),
                repetition_penalty=float(body.get("repetition_penalty", 1.06)),
                compaction_stats=comp_res.stats.to_dict(),
            )

        def _handle_openai_chat(self, body: dict[str, Any]) -> None:
            if not self._require_ready_model(allow_upstream=True):
                return
            extra = body.get("extra_body") or {}
            cfg = manager.compaction_config
            max_in = int(body.get("max_input_tokens") or extra.get("max_input_tokens") or cfg.rp_max_input_tokens)
            mode = str(body.get("compaction_mode") or extra.get("compaction_mode") or cfg.effective_mode())
            if mode not in ("extractive", "sliding", "off"):
                mode = cfg.effective_mode()
            comp_res = compact_rp_turns(
                list(body.get("messages", [])),
                self._active_tokenizer(),
                max_input_tokens=max_in,
                target_ratio=cfg.target_ratio,
                mode=mode,  # type: ignore[arg-type]
                system_budget_ratio=cfg.system_budget_ratio,
                summary_budget_tokens=cfg.summary_budget_tokens,
                min_recent_messages=cfg.min_recent_messages,
                digest_cache=manager.digest_cache,
                epoch_store=manager.epoch_store,
            )
            turns = comp_res.turns
            comp_dict = comp_res.stats.to_dict()
            kwargs_t = body.get("chat_template_kwargs") or extra.get("chat_template_kwargs") or {}
            enable_thinking = bool(
                body.get("enable_thinking", extra.get("enable_thinking", kwargs_t.get("enable_thinking", False)))
            )
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 320)
            temperature = float(body.get("temperature", 0.7))
            top_p = float(body.get("top_p", 0.95))
            top_k = int(body.get("top_k", extra.get("top_k", 20)))
            rep_pen = float(body.get("repetition_penalty", extra.get("repetition_penalty", 1.0)))
            stream = bool(body.get("stream", False))
            model_name = str(body.get("model") or manager.model_id or "edama-studio")

            if manager.upstream_openai_url:
                self._proxy_upstream_openai(
                    manager.upstream_openai_url,
                    turns,
                    model_name=model_name,
                    stream=stream,
                    enable_thinking=enable_thinking,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=rep_pen,
                    comp_dict=comp_dict,
                )
                return

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if not manager._gen_lock.acquire(blocking=False):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": {"message": "Generation busy."}})
                return
            lock_held = True

            def _release_gen_lock() -> None:
                nonlocal lock_held
                if lock_held:
                    manager.state = RuntimeState.READY if manager.model is not None else RuntimeState.UNLOADED
                    lock_held = False
                    manager._gen_lock.release()

            manager.abort_event.clear()
            manager.state = RuntimeState.GENERATING

            def _save_stats(st: dict[str, Any]) -> None:
                manager.last_gen_stats = st

            try:
                cpu_moe_layers = int(manager.hybrid_info.get("cpu_moe_layers", 0))
                events = stream_chat_events(
                    manager.model,
                    manager.tokenizer,
                    turns,
                    enable_thinking=enable_thinking,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=rep_pen,
                    sidecar=manager.sidecar,
                    prefix_cache=manager.prefix_cache,
                    cpu_moe_layers=cpu_moe_layers,
                    abort_event=manager.abort_event,
                    on_done_stats=_save_stats,
                    compaction_stats=comp_dict,
                )
                if not stream:
                    done = collect_chat_completion(events)
                    st = done["stats"]
                    msg: dict[str, Any] = {"role": "assistant", "content": done["content"]}
                    if done["reasoning_content"]:
                        msg["reasoning_content"] = done["reasoning_content"]
                    _release_gen_lock()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "id": cid,
                            "object": "chat.completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                            "usage": {
                                "prompt_tokens": int(st.get("prompt_tokens", 0)),
                                "completion_tokens": int(st.get("completion_tokens", 0)),
                                "total_tokens": int(st.get("prompt_tokens", 0)) + int(st.get("completion_tokens", 0)),
                                "compaction": comp_dict,
                                "kv_cache": st.get("kv_cache"),
                            },
                        },
                    )
                    return

                self._begin_sse()
                first_chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                }
                self.wfile.write(_sse_line(first_chunk))
                self.wfile.flush()
                for ev in events:
                    if ev["type"] == "think_delta":
                        chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {"reasoning_content": ev["text"]}, "finish_reason": None}],
                        }
                        self.wfile.write(_sse_line(chunk))
                        self.wfile.flush()
                    elif ev["type"] == "content_delta":
                        chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {"content": ev["text"]}, "finish_reason": None}],
                        }
                        self.wfile.write(_sse_line(chunk))
                        self.wfile.flush()
                    elif ev["type"] == "done":
                        st = ev.get("stats") or {}
                        p_tok = int(st.get("prompt_tokens", 0))
                        c_tok = int(st.get("completion_tokens", 0))
                        end_chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "usage": {
                                "prompt_tokens": p_tok,
                                "completion_tokens": c_tok,
                                "total_tokens": p_tok + c_tok,
                                "compaction": comp_dict,
                                "kv_cache": st.get("kv_cache"),
                            },
                        }
                        _release_gen_lock()
                        self.wfile.write(_sse_line(end_chunk))
                        self.wfile.write(_sse_line("[DONE]"))
                        self.wfile.flush()
                    elif ev["type"] == "error":
                        manager.last_error = str(ev["error"])
                        _release_gen_lock()
                        self.wfile.write(_sse_line({"error": {"message": ev["error"]}}))
                        self.wfile.write(_sse_line("[DONE]"))
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                manager.abort_event.set()
            except Exception as exc:
                manager.last_error = str(exc)
                _release_gen_lock()
                if not stream:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                else:
                    try:
                        self.wfile.write(_sse_line({"error": {"message": str(exc)}}))
                        self.wfile.write(_sse_line("[DONE]"))
                        self.wfile.flush()
                    except Exception:
                        pass
            finally:
                _release_gen_lock()

    return ThreadingHTTPServer((host, int(port)), StudioHandler)
