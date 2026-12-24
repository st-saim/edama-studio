from __future__ import annotations

import json
import mimetypes
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from edama_ft.schema import ChatTurn
from edama_studio.generation import build_novel_continuation_turns, collect_chat_completion, stream_chat_events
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

        def _require_ready_model(self) -> bool:
            if manager.model is None or manager.tokenizer is None:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {"error": "モデルが未ロードです。「エンジン設定」タブからモデルを読み込んでください。"},
                )
                return False
            return True

        def _parse_turns(self, raw_msgs: list[dict[str, Any]]) -> list[ChatTurn]:
            turns: list[ChatTurn] = []
            for m in raw_msgs:
                role = str(m.get("role", "user"))
                content = str(m.get("content", ""))
                reasoning = str(m.get("reasoning_content", "") or "")
                turns.append(ChatTurn(role=role, content=content, reasoning_content=reasoning))
            return turns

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
        ) -> None:
            if not manager._gen_lock.acquire(blocking=False):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "別の生成を実行中です。"})
                return
            manager.abort_event.clear()
            manager.state = RuntimeState.GENERATING
            self._begin_sse()
            try:
                def _save_stats(st: dict[str, Any]) -> None:
                    manager.last_gen_stats = st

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
                    abort_event=manager.abort_event,
                    on_done_stats=_save_stats,
                ):
                    self.wfile.write(_sse_line(ev))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                manager.abort_event.set()
            except Exception as exc:
                manager.last_error = str(exc)
                try:
                    self.wfile.write(_sse_line({"type": "error", "error": str(exc)}))
                    self.wfile.flush()
                except Exception:
                    pass
            finally:
                manager.state = RuntimeState.READY if manager.model is not None else RuntimeState.UNLOADED
                manager._gen_lock.release()

        def _handle_novel_plan(self, body: dict[str, Any]) -> None:
            if not self._require_ready_model():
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
            if not self._require_ready_model():
                return
            system_p = str(body.get("system", "あなたは情景描写と人物心理に優れた日本の小説家です。"))
            prompt_p = str(body.get("prompt", ""))
            chapters = [str(c) for c in body.get("previous_chapters", [])]
            if chapters:
                turns = build_novel_continuation_turns(system_p, chapters, prompt_p)
            else:
                turns = [ChatTurn(role="system", content=system_p), ChatTurn(role="user", content=prompt_p)]
            plot = body.get("plot")
            use_think = bool(body.get("enable_thinking", False)) and not plot
            self._stream_events_sse(
                turns,
                enable_thinking=use_think,
                prefill_think=str(plot) if plot else None,
                stop_on_think_end=False,
                max_new_tokens=int(body.get("max_tokens", 640)),
                temperature=float(body.get("temperature", 0.72)),
                top_p=float(body.get("top_p", 0.95)),
                top_k=int(body.get("top_k", 20)),
                repetition_penalty=float(body.get("repetition_penalty", 1.08)),
            )

        def _handle_rp_chat(self, body: dict[str, Any]) -> None:
            if not self._require_ready_model():
                return
            turns = self._parse_turns(list(body.get("messages", [])))
            self._stream_events_sse(
                turns,
                enable_thinking=bool(body.get("enable_thinking", False)),
                prefill_think=None,
                stop_on_think_end=False,
                max_new_tokens=int(body.get("max_tokens", 280)),
                temperature=float(body.get("temperature", 0.7)),
                top_p=float(body.get("top_p", 0.95)),
                top_k=int(body.get("top_k", 20)),
                repetition_penalty=float(body.get("repetition_penalty", 1.06)),
            )

        def _handle_openai_chat(self, body: dict[str, Any]) -> None:
            if not self._require_ready_model():
                return
            turns = self._parse_turns(list(body.get("messages", [])))
            extra = body.get("extra_body") or {}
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
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if not manager._gen_lock.acquire(blocking=False):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": {"message": "Generation busy."}})
                return
            manager.abort_event.clear()
            manager.state = RuntimeState.GENERATING

            def _save_stats(st: dict[str, Any]) -> None:
                manager.last_gen_stats = st

            try:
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
                    abort_event=manager.abort_event,
                    on_done_stats=_save_stats,
                )
                if not stream:
                    done = collect_chat_completion(events)
                    st = done["stats"]
                    msg: dict[str, Any] = {"role": "assistant", "content": done["content"]}
                    if done["reasoning_content"]:
                        msg["reasoning_content"] = done["reasoning_content"]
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
                        end_chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        }
                        self.wfile.write(_sse_line(end_chunk))
                        self.wfile.write(_sse_line("[DONE]"))
                        self.wfile.flush()
                    elif ev["type"] == "error":
                        manager.last_error = str(ev["error"])
                        self.wfile.write(_sse_line({"error": {"message": ev["error"]}}))
                        self.wfile.write(_sse_line("[DONE]"))
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                manager.abort_event.set()
            except Exception as exc:
                manager.last_error = str(exc)
                try:
                    self.wfile.write(_sse_line({"error": {"message": str(exc)}}))
                    self.wfile.write(_sse_line("[DONE]"))
                    self.wfile.flush()
                except Exception:
                    pass
            finally:
                manager.state = RuntimeState.READY if manager.model is not None else RuntimeState.UNLOADED
                manager._gen_lock.release()

    return ThreadingHTTPServer((host, int(port)), StudioHandler)
