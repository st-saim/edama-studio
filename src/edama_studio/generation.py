from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import Any, Iterator

import torch
from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

from edama_ft.collator import render_prompt_for_inference
from edama_ft.device_utils import is_mps_available
from edama_ft.engram import EdamaEngramSidecar
from edama_ft.schema import ChatTurn
from edama_studio.compaction import compact_rp_turns
from edama_studio.kv_cache import HybridPrefixCache, cache_kwarg_name

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_SPECIAL_STOP_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|padding|>")
# Keep one persistent worker thread so OpenMP retains its warm thread team across requests.
_GEN_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="edama-gen")


class AbortStoppingCriteria(StoppingCriteria):
    def __init__(self, abort_event: threading.Event | None) -> None:
        self.abort_event = abort_event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return bool(self.abort_event is not None and self.abort_event.is_set())


class StopOnSubsequenceCriteria(StoppingCriteria):
    def __init__(self, prompt_len: int, target_text: str, tokenizer) -> None:
        self.prompt_len = int(prompt_len)
        self.target_text = target_text
        self.tokenizer = tokenizer

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_len = int(input_ids.shape[1]) - self.prompt_len
        if gen_len <= 0:
            return False
        tail = input_ids[0, max(self.prompt_len, int(input_ids.shape[1]) - 16) :]
        decoded = self.tokenizer.decode(tail, skip_special_tokens=False)
        return self.target_text in decoded


class ThinkContentSplitter:
    """Incrementally separate <think>...</think> reasoning from final content across token boundaries."""

    def __init__(self, start_in_think: bool) -> None:
        self.in_think = start_in_think
        self.buf = ""
        self._lstrip_after_close = False

    def _safe_prefix_len(self, text: str, markers: tuple[str, ...]) -> int:
        hold = 0
        for m in markers:
            max_check = min(len(m) - 1, len(text))
            for k in range(1, max_check + 1):
                if text.endswith(m[:k]):
                    if k > hold:
                        hold = k
        return len(text) - hold

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        if not chunk:
            return []
        self.buf += chunk
        for sp in _SPECIAL_STOP_TOKENS:
            if sp in self.buf:
                self.buf = self.buf.split(sp, 1)[0]

        out: list[tuple[str, str]] = []
        while self.buf:
            if self.in_think:
                idx = self.buf.find(_THINK_CLOSE)
                if idx >= 0:
                    before = self.buf[:idx]
                    if before:
                        out.append(("think_delta", before))
                    self.buf = self.buf[idx + len(_THINK_CLOSE) :]
                    self.in_think = False
                    self._lstrip_after_close = True
                    continue
                cut = self._safe_prefix_len(self.buf, (_THINK_CLOSE, *_SPECIAL_STOP_TOKENS))
                if cut > 0:
                    out.append(("think_delta", self.buf[:cut]))
                    self.buf = self.buf[cut:]
                break
            else:
                if self._lstrip_after_close:
                    stripped = self.buf.lstrip("\r\n ")
                    if not stripped:
                        self.buf = ""
                        break
                    self.buf = stripped
                    self._lstrip_after_close = False
                idx = self.buf.find(_THINK_OPEN)
                if idx >= 0:
                    before = self.buf[:idx]
                    if before:
                        out.append(("content_delta", before))
                    self.buf = self.buf[idx + len(_THINK_OPEN) :]
                    self.in_think = True
                    continue
                cut = self._safe_prefix_len(self.buf, (_THINK_OPEN, *_SPECIAL_STOP_TOKENS))
                if cut > 0:
                    out.append(("content_delta", self.buf[:cut]))
                    self.buf = self.buf[cut:]
                break
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self.buf:
            return []
        rem = self.buf
        self.buf = ""
        for sp in _SPECIAL_STOP_TOKENS:
            rem = rem.replace(sp, "")
        if not rem:
            return []
        if self.in_think:
            return [("think_delta", rem)]
        if self._lstrip_after_close:
            rem = rem.lstrip("\r\n ")
            self._lstrip_after_close = False
            if not rem:
                return []
        return [("content_delta", rem)]


def build_generation_prompt(
    turns: list[ChatTurn],
    tokenizer,
    enable_thinking: bool = False,
    prefill_think: str | None = None,
) -> tuple[str, bool]:
    if prefill_think is not None and prefill_think.strip():
        base = render_prompt_for_inference(turns, tokenizer, enable_thinking=True)
        return base + prefill_think.strip() + "\n</think>\n\n", False
    prompt = render_prompt_for_inference(turns, tokenizer, enable_thinking=enable_thinking)
    return prompt, bool(enable_thinking)


def _model_input_device(model: torch.nn.Module) -> torch.device:
    dev = getattr(model, "device", None)
    if dev is not None:
        return torch.device(dev)
    first_p = next(model.parameters(), None)
    if first_p is not None:
        return first_p.device
    return torch.device("cpu")


def stream_chat_events(
    model: torch.nn.Module,
    tokenizer,
    turns: list[ChatTurn],
    *,
    enable_thinking: bool = False,
    prefill_think: str | None = None,
    stop_on_think_end: bool = False,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 20,
    repetition_penalty: float = 1.0,
    sidecar: EdamaEngramSidecar | None = None,
    prefix_cache: HybridPrefixCache | None = None,
    cpu_moe_layers: int = 0,
    abort_event: threading.Event | None = None,
    on_done_stats: Any = None,
    compaction_stats: dict[str, Any] | None = None,
    safety_max_input_tokens: int | None = 8192,
) -> Iterator[dict[str, Any]]:
    active_turns = turns
    active_compaction = compaction_stats
    prompt_text, start_in_think = build_generation_prompt(
        active_turns,
        tokenizer,
        enable_thinking=enable_thinking,
        prefill_think=prefill_think,
    )
    dev = _model_input_device(model)
    encoded = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    if (
        active_compaction is None
        and safety_max_input_tokens is not None
        and int(encoded["input_ids"].shape[1]) > int(safety_max_input_tokens)
        and prefill_think is None
    ):
        comp_res = compact_rp_turns(
            active_turns,
            tokenizer,
            max_input_tokens=int(safety_max_input_tokens),
            mode="extractive",
        )
        active_turns = comp_res.turns
        active_compaction = comp_res.stats.to_dict()
        prompt_text, start_in_think = build_generation_prompt(
            active_turns,
            tokenizer,
            enable_thinking=enable_thinking,
            prefill_think=prefill_think,
        )
        encoded = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(dev)
    attn_mask = torch.ones_like(input_ids, dtype=torch.long)

    eos_ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        eos_ids.append(int(tokenizer.eos_token_id))
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(int(im_end))
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 1

    criteria = StoppingCriteriaList([AbortStoppingCriteria(abort_event)])
    if stop_on_think_end:
        criteria.append(StopOnSubsequenceCriteria(int(input_ids.shape[1]), _THINK_CLOSE, tokenizer))

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=False, timeout=0.5)
    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "max_new_tokens": max(1, int(max_new_tokens)),
        "do_sample": temperature > 0.0,
        "eos_token_id": eos_ids or None,
        "pad_token_id": pad_id,
        "use_cache": True,
        "stopping_criteria": criteria,
        "streamer": streamer,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)
        if int(top_k) > 0:
            gen_kwargs["top_k"] = int(top_k)
    if float(repetition_penalty) != 1.0:
        gen_kwargs["repetition_penalty"] = float(repetition_penalty)

    gen_error: list[BaseException] = []
    generated_token_count = [0]
    kv_cache_stats: list[dict[str, Any] | None] = [None]
    t0 = time.perf_counter()
    t_first_token: float | None = None
    last_activity = t0
    idle_timeout_s = 600.0
    timed_out = False

    def _run_generate() -> None:
        try:
            ctx = sidecar.attach(model) if sidecar is not None else nullcontext()
            with ctx, torch.no_grad():
                if sidecar is not None:
                    sidecar.eval()
                run_kwargs = dict(gen_kwargs)
                if prefix_cache is not None and prefix_cache.config.enabled:
                    live_cache, _hit_tok, _new_tok, kv_st = prefix_cache.prepare_cache(
                        model=model,
                        tokenizer=tokenizer,
                        prompt_text=prompt_text,
                        full_input_ids=input_ids,
                        sidecar=sidecar,
                        cpu_moe_layers=cpu_moe_layers,
                        abort_event=abort_event,
                    )
                    kv_cache_stats[0] = kv_st
                    if abort_event is not None and abort_event.is_set():
                        streamer.end()
                        return
                    run_kwargs[cache_kwarg_name(model)] = live_cache
                else:
                    if sidecar is not None:
                        sidecar.reset_state()
                    if prefix_cache is not None:
                        kv_cache_stats[0] = prefix_cache.record_bypass(int(input_ids.shape[1]))
                out = model.generate(**run_kwargs)
                generated_token_count[0] = max(0, int(out.shape[1]) - int(input_ids.shape[1]))
        except BaseException as exc:
            gen_error.append(exc)
            streamer.end()

    future = _GEN_EXECUTOR.submit(_run_generate)

    splitter = ThinkContentSplitter(start_in_think=start_in_think)
    think_parts: list[str] = []
    content_parts: list[str] = []
    try:
        while True:
            if abort_event is not None and abort_event.is_set():
                break
            try:
                text_chunk = streamer.text_queue.get(timeout=0.5)
            except queue.Empty:
                if future.done():
                    break
                if (time.perf_counter() - last_activity) >= idle_timeout_s:
                    timed_out = True
                    if abort_event is not None:
                        abort_event.set()
                    break
                continue
            if text_chunk == streamer.stop_signal:
                break
            last_activity = time.perf_counter()
            if text_chunk and t_first_token is None:
                t_first_token = last_activity
            for ev_type, piece in splitter.feed(text_chunk):
                if ev_type == "think_delta":
                    think_parts.append(piece)
                else:
                    content_parts.append(piece)
                yield {"type": ev_type, "text": piece}
        if not timed_out:
            for ev_type, piece in splitter.flush():
                if ev_type == "think_delta":
                    think_parts.append(piece)
                else:
                    content_parts.append(piece)
                yield {"type": ev_type, "text": piece}
    finally:
        try:
            future.result(timeout=30.0)
        except Exception:
            pass

    if timed_out:
        yield {
            "type": "error",
            "error": "生成がタイムアウトしました（CPUオフロード環境では build-essential / Rust の導入を推奨します）。",
        }
        return

    if gen_error:
        yield {"type": "error", "error": str(gen_error[0])}
        return

    t_end = time.perf_counter()
    elapsed = max(1e-6, t_end - t0)
    full_text = "".join(think_parts) + "".join(content_parts)
    approx_tok = generated_token_count[0]
    if approx_tok <= 0 and full_text:
        approx_tok = len(tokenizer.encode(full_text, add_special_tokens=False))
    ttft_s = (t_first_token - t0) if t_first_token is not None else elapsed
    if t_first_token is not None and approx_tok > 1 and (t_end - t_first_token) > 5e-3:
        decode_tok_per_s = round(max(1, approx_tok - 1) / max(1e-3, t_end - t_first_token), 2)
    else:
        decode_tok_per_s = round(approx_tok / elapsed, 2)
    peak_alloc_gib = 0.0
    peak_res_gib = 0.0
    if torch.cuda.is_available():
        peak_alloc_gib = round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
        peak_res_gib = round(torch.cuda.max_memory_reserved(0) / (1024**3), 3)
    elif is_mps_available():
        if hasattr(torch.mps, "current_allocated_memory"):
            peak_alloc_gib = round(torch.mps.current_allocated_memory() / (1024**3), 3)
        if hasattr(torch.mps, "driver_allocated_memory"):
            peak_res_gib = round(torch.mps.driver_allocated_memory() / (1024**3), 3)
        else:
            peak_res_gib = peak_alloc_gib

    stats = {
        "prompt_tokens": int(input_ids.shape[1]),
        "raw_prompt_tokens": int(active_compaction["raw_prompt_tokens"]) if active_compaction else int(input_ids.shape[1]),
        "compacted": bool(active_compaction.get("compacted", False)) if active_compaction else False,
        "evicted_turns": int(active_compaction.get("evicted_turns", 0)) if active_compaction else 0,
        "kept_turns": int(active_compaction.get("kept_turns", max(0, len(active_turns) - 1))) if active_compaction else max(0, len(active_turns) - 1),
        "summary_tokens": int(active_compaction.get("summary_tokens", 0)) if active_compaction else 0,
        "compaction": active_compaction,
        "kv_cache": kv_cache_stats[0] if kv_cache_stats[0] is not None else (prefix_cache.get_stats() if prefix_cache is not None else None),
        "completion_tokens": int(approx_tok),
        "elapsed_s": round(elapsed, 3),
        "ttft_s": round(ttft_s, 3),
        "decode_tok_per_s": decode_tok_per_s,
        "tok_per_s": round(approx_tok / elapsed, 2),
        "peak_alloc_gib": peak_alloc_gib,
        "peak_reserved_gib": peak_res_gib,
        "aborted": bool(abort_event is not None and abort_event.is_set()),
    }
    if callable(on_done_stats):
        on_done_stats(stats)
    yield {
        "type": "done",
        "reasoning_content": "".join(think_parts).strip(),
        "content": "".join(content_parts).strip(),
        "stats": stats,
    }


def collect_chat_completion(events: Iterator[dict[str, Any]]) -> dict[str, Any]:
    reasoning = ""
    content = ""
    stats: dict[str, Any] = {}
    for ev in events:
        if ev["type"] == "error":
            raise RuntimeError(ev["error"])
        if ev["type"] == "done":
            reasoning = ev.get("reasoning_content", "")
            content = ev.get("content", "")
            stats = ev.get("stats", {})
    return {
        "reasoning_content": reasoning,
        "content": content,
        "stats": stats,
    }


def build_novel_continuation_turns(
    system_prompt: str,
    previous_chapters: list[str],
    next_instruction: str,
    tail_chars: int = 1200,
) -> list[ChatTurn]:
    """Keep recent manuscript tail as continuation context to avoid repeating Chapter 1."""
    joined = "\n\n".join(ch.strip() for ch in previous_chapters if ch.strip())
    if not joined:
        return [
            ChatTurn(role="system", content=system_prompt),
            ChatTurn(role="user", content=next_instruction),
        ]
    excerpt = joined[-tail_chars:]
    user_text = (
        "以下はこれまでに執筆した直前の本文です。既に書いた描写や冒頭を繰り返さず、"
        "最後の文から自然に続く新しい場面だけを執筆してください。\n\n"
        f"[直前の本文（末尾抜粋）]\n{excerpt}\n\n"
        f"[続きの指示]\n{next_instruction}"
    )
    return [
        ChatTurn(role="system", content=system_prompt),
        ChatTurn(role="user", content=user_text),
    ]
