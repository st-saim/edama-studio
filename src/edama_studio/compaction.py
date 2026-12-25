from __future__ import annotations

import hashlib
import re
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Literal, Sequence

import torch

from edama_ft.collator import DEFAULT_SYSTEM_PROMPT, render_prompt_for_inference
from edama_ft.schema import ChatTurn

CompactionMode = Literal["extractive", "sliding", "off"]

_CHATML_TURN_OVERHEAD = 6
_CHATML_GEN_PROMPT_OVERHEAD = 10

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?\n])")
_QUOTE_RE = re.compile(r"[「『][^「」『』]{2,80}[」』]")
_KATAKANA_RE = re.compile(r"[\u30a1-\u30fa\u30fc]{2,}")
_NUMBER_RE = re.compile(r"(?:\d+|[一二三四五六七八九十百千]+(?:時|分|日|月|年|枚|本|個|回|番|階|両|円|歳|人))")
_STATE_CUE_RE = re.compile(
    r"(約束|秘密|渡す|渡した|渡し|預け|預かっ|預かり|貸し|貸す|借り|返し|返す|鍵|手紙|封筒|時計|羅針盤|剣|護符|"
    r"傷|怪我|病気|毒|場所|合図|撤退|北|南|東|西|灯台|塔|城|駅|店|森|山|港|呼ぶ|呼んで|名前|一人称|二人称|正体|契約|裏切|記憶)"
)
_FILLER_RE = re.compile(r"^(?:うん|ああ|ええ|はい|いいえ|そうか|なるほど|わかった|了解|おはよう|こんにちは|こんばんは|ありがとう)[。！？!?\s]*$")


@dataclass
class CompactionConfig:
    enabled: bool = True
    mode: CompactionMode = "extractive"
    rp_max_input_tokens: int = 4096
    novel_max_input_tokens: int = 6144
    target_ratio: float = 0.72
    system_budget_ratio: float = 0.38
    summary_budget_tokens: int = 480
    min_recent_messages: int = 6

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def effective_mode(self) -> CompactionMode:
        return self.mode if self.enabled else "off"


@dataclass(frozen=True)
class CompactionStats:
    compacted: bool
    mode: CompactionMode
    max_input_tokens: int
    raw_prompt_tokens: int
    compacted_prompt_tokens: int
    evicted_turns: int
    kept_turns: int
    system_trimmed: bool
    summary_tokens: int
    stripped_think_count: int
    folded_mid_system_count: int
    cache_hit: bool = False
    epoch_reused: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CompactionResult:
    turns: list[ChatTurn]
    stats: CompactionStats
    digest_text: str = ""


@dataclass(frozen=True)
class EpochAnchor:
    evicted_count: int
    frozen_digest: str
    max_input_tokens: int
    mode: CompactionMode


class EpochAnchorStore:
    """Thread-safe LRU store freezing evicted turn boundaries across turns until max_input_tokens is crossed again."""

    def __init__(self, max_conversations: int = 32) -> None:
        self.max_conversations = max(1, int(max_conversations))
        self._lock = threading.RLock()
        self._anchors: OrderedDict[str, EpochAnchor] = OrderedDict()

    @staticmethod
    def compute_key(base_system: str, history: Sequence[ChatTurn]) -> str:
        canonical_sys = base_system.split("\n\n[直近の補足指示]\n", 1)[0].strip()
        first_user = next((t.content.strip() for t in history if t.role == "user"), "")
        h = hashlib.sha256()
        h.update(canonical_sys.encode("utf-8"))
        h.update(b"\x00")
        h.update(first_user.encode("utf-8"))
        return h.hexdigest()

    def get(self, key: str) -> EpochAnchor | None:
        with self._lock:
            anchor = self._anchors.get(key)
            if anchor is not None:
                self._anchors.move_to_end(key)
            return anchor

    def put(self, key: str, anchor: EpochAnchor) -> None:
        with self._lock:
            self._anchors[key] = anchor
            self._anchors.move_to_end(key)
            while len(self._anchors) > self.max_conversations:
                self._anchors.popitem(last=False)

    def remove(self, key: str) -> None:
        with self._lock:
            self._anchors.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._anchors.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._anchors)


class HeuristicTokenEstimator:
    """Deterministic char and byte calibrated token estimator used when no local tokenizer is loaded."""

    chat_template = None
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        specials = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|padding|>", "<think>", "</think>")
        rem = text
        sp_tokens = 0
        for sp in specials:
            cnt = rem.count(sp)
            if cnt:
                sp_tokens += cnt
                rem = rem.replace(sp, "")
        ascii_chars = 0
        bmp_non_ascii = 0
        astral_chars = 0
        for ch in rem:
            code = ord(ch)
            if code < 0x80:
                ascii_chars += 1
            elif code <= 0xFFFF:
                bmp_non_ascii += 1
            else:
                astral_chars += 2
        est = sp_tokens + bmp_non_ascii + astral_chars + ((ascii_chars + 2) // 3)
        if est <= 0:
            est = 1
        return [1] * est


def _extract_content_text(raw_content: Any) -> str:
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" or "text" in item:
                    parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(raw_content)


def _strip_think_tags(text: str) -> tuple[str, bool]:
    changed = False
    cleaned = text
    if _THINK_CLOSED_RE.search(cleaned):
        cleaned = _THINK_CLOSED_RE.sub("", cleaned)
        changed = True
    if _THINK_UNCLOSED_RE.search(cleaned):
        cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
        changed = True
    return cleaned.strip(), changed


def normalize_incoming_messages(raw_msgs: Sequence[dict[str, Any] | ChatTurn]) -> tuple[list[ChatTurn], int, int]:
    """Normalize roles, OpenAI list contents, mid-history system notes, and historical <think> blocks."""
    stripped_think_count = 0
    folded_mid_system_count = 0

    parsed: list[tuple[str, str]] = []
    for item in raw_msgs:
        if isinstance(item, ChatTurn):
            role = item.role
            content = item.content
            had_reasoning = bool(item.reasoning_content and item.reasoning_content.strip())
        else:
            role = str(item.get("role", "user")).strip().lower()
            content = _extract_content_text(item.get("content", ""))
            had_reasoning = bool(item.get("reasoning_content"))
        if role == "developer":
            role = "system"
        elif role not in ("system", "user", "assistant"):
            role = "user"
        if role == "assistant":
            content, tag_stripped = _strip_think_tags(content)
            if tag_stripped or had_reasoning:
                stripped_think_count += 1
        else:
            content = content.strip()
        if not content:
            continue
        parsed.append((role, content))

    if not parsed:
        return [ChatTurn(role="system", content=DEFAULT_SYSTEM_PROMPT), ChatTurn(role="user", content="")], 0, 0

    # Gather leading system messages into turns[0].
    system_parts: list[str] = []
    idx = 0
    while idx < len(parsed) and parsed[idx][0] == "system":
        system_parts.append(parsed[idx][1])
        idx += 1

    # Tail system messages (last 4 items, e.g. SillyTavern Author's Note / Post-History) stay protected in turns[0].
    remaining = parsed[idx:]
    tail_cutoff = max(0, len(remaining) - 4)
    tail_system_parts: list[str] = []
    history_items: list[tuple[str, str]] = []
    for r_idx, (role, content) in enumerate(remaining):
        if role == "system":
            folded_mid_system_count += 1
            if r_idx >= tail_cutoff:
                tail_system_parts.append(content)
            else:
                history_items.append(("user", f"[場面メモ] {content}"))
        else:
            history_items.append((role, content))

    sys_text = "\n\n".join(system_parts).strip() or DEFAULT_SYSTEM_PROMPT
    if tail_system_parts:
        sys_text = sys_text + "\n\n[直近の補足指示]\n" + "\n\n".join(tail_system_parts)

    # Coalesce adjacent same-role turns so ChatML alternates cleanly.
    merged: list[ChatTurn] = []
    for role, content in history_items:
        if merged and merged[-1].role == role:
            merged[-1] = ChatTurn(role=role, content=merged[-1].content + "\n\n" + content)
        else:
            merged.append(ChatTurn(role=role, content=content))

    if not any(t.role == "user" for t in merged):
        merged.append(ChatTurn(role="user", content="（続きをお願いします。）"))

    return [ChatTurn(role="system", content=sys_text)] + merged, stripped_think_count, folded_mid_system_count


def _count_text_tokens(text: str, tokenizer) -> int:
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def estimate_turns_tokens(turns: Sequence[ChatTurn], tokenizer) -> int:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            rendered = render_prompt_for_inference(turns, tokenizer, enable_thinking=False)
            return _count_text_tokens(rendered, tokenizer)
        except Exception:
            pass
    total = _CHATML_GEN_PROMPT_OVERHEAD
    for t in turns:
        total += _count_text_tokens(t.content, tokenizer) + _CHATML_TURN_OVERHEAD
    return total


def _trim_head_tail_sentences(text: str, tokenizer, max_tokens: int, head_ratio: float = 0.70) -> tuple[str, bool]:
    if max_tokens <= 0:
        return "", bool(text)
    if _count_text_tokens(text, tokenizer) <= max_tokens:
        return text, False
    marker = "\n...(中略)...\n"
    marker_tok = _count_text_tokens(marker, tokenizer)
    usable = max(8, max_tokens - marker_tok)
    head_budget = max(4, int(usable * head_ratio))
    tail_budget = max(4, usable - head_budget)

    pieces = [p for p in _SENT_SPLIT_RE.split(text) if p]
    if not pieces:
        pieces = [text]

    head_parts: list[str] = []
    h_tok = 0
    for p in pieces:
        pt = _count_text_tokens(p, tokenizer)
        if head_parts and h_tok + pt > head_budget:
            break
        head_parts.append(p)
        h_tok += pt

    tail_parts: list[str] = []
    t_tok = 0
    for p in reversed(pieces):
        pt = _count_text_tokens(p, tokenizer)
        if tail_parts and t_tok + pt > tail_budget:
            break
        tail_parts.append(p)
        t_tok += pt
    tail_parts.reverse()

    head_str = "".join(head_parts).strip()
    tail_str = "".join(tail_parts).strip()
    if head_str and _count_text_tokens(head_str, tokenizer) > head_budget:
        head_str = head_str[: max(16, head_budget * 2)].rstrip()
    if tail_str and _count_text_tokens(tail_str, tokenizer) > tail_budget:
        tail_str = tail_str[-max(16, tail_budget * 2) :].lstrip()
    combined = f"{head_str}{marker}{tail_str}" if (head_str and tail_str) else (head_str or tail_str)
    while combined and _count_text_tokens(combined, tokenizer) > max_tokens and len(combined) > 16:
        cut = max(8, int(len(combined) * 0.1))
        combined = combined[:-cut].rstrip()
    return combined, True


def _score_snippet(text: str) -> float:
    clean = text.strip()
    if not clean or _FILLER_RE.match(clean):
        return -10.0
    score = 0.0
    score += 3.0 * len(_STATE_CUE_RE.findall(clean))
    score += 2.2 * len(_QUOTE_RE.findall(clean))
    score += 1.0 * min(4, len(_KATAKANA_RE.findall(clean)))
    score += 1.4 * min(3, len(_NUMBER_RE.findall(clean)))
    if len(clean) >= 18:
        score += 1.0
    if len(clean) > 220:
        score -= 0.5
    return score


def _condense_utterance(text: str, max_chars: int = 120) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_chars:
        return compact
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(compact) if s.strip()]
    if not sents:
        return compact[:max_chars].rstrip() + "…"
    ranked = sorted(enumerate(sents), key=lambda pair: (_score_snippet(pair[1]), -pair[0]), reverse=True)
    chosen = ranked[0][1]
    if len(chosen) <= max_chars:
        return chosen
    return chosen[: max(12, max_chars - 1)].rstrip() + "…"


def build_extractive_digest(
    evicted_turns: Sequence[ChatTurn],
    tokenizer,
    budget_tokens: int,
    *,
    cache: OrderedDict[str, str] | None = None,
    cache_limit: int = 64,
) -> tuple[str, bool]:
    """Build a chronological 3-bucket extractive digest of evicted turns within budget_tokens."""
    if not evicted_turns or budget_tokens <= 24:
        return "", False

    h = hashlib.sha256()
    h.update(str(budget_tokens).encode("utf-8"))
    for t in evicted_turns:
        h.update(f"\n{t.role}:{t.content}".encode("utf-8"))
    key = h.hexdigest()
    if cache is not None and key in cache:
        cache.move_to_end(key)
        return cache[key], True

    n = len(evicted_turns)
    bucket_defs: list[tuple[str, list[tuple[int, ChatTurn]]]] = []
    if n <= 3:
        bucket_defs.append(("前段", list(enumerate(evicted_turns))))
    else:
        b1 = max(1, n // 3)
        b2 = max(b1 + 1, (2 * n) // 3)
        bucket_defs.append(("序盤", list(enumerate(evicted_turns[:b1]))))
        bucket_defs.append(("中盤", list(enumerate(evicted_turns[b1:b2], start=b1))))
        bucket_defs.append(("前段", list(enumerate(evicted_turns[b2:], start=b2))))

    header = "[これまでの会話の要点（自動圧縮）]"
    used = _count_text_tokens(header, tokenizer) + 4
    lines: list[str] = [header]
    per_bucket_budget = max(24, (budget_tokens - used) // max(1, len(bucket_defs)))

    seen_lines: set[str] = set()
    for b_label, items in bucket_defs:
        scored = sorted(
            items,
            key=lambda pair: (_score_snippet(pair[1].content), -pair[0]),
            reverse=True,
        )
        picked: list[tuple[int, str]] = []
        b_used = 0
        for idx, turn in scored:
            sc = _score_snippet(turn.content)
            if sc < 0 and picked:
                continue
            role_tag = "相手" if turn.role == "user" else "応答"
            snippet = _condense_utterance(turn.content, max_chars=110)
            line = f"- {b_label}({role_tag}): {snippet}"
            if line in seen_lines:
                continue
            lt = _count_text_tokens(line, tokenizer) + 1
            if picked and (b_used + lt > per_bucket_budget or used + lt > budget_tokens):
                continue
            if used + lt > budget_tokens:
                continue
            picked.append((idx, line))
            seen_lines.add(line)
            b_used += lt
            used += lt
        picked.sort(key=lambda pair: pair[0])
        lines.extend(ln for _, ln in picked)

    digest = "\n".join(lines).strip() if len(lines) > 1 else ""
    while digest and _count_text_tokens(digest, tokenizer) > budget_tokens:
        split_l = digest.splitlines()
        if len(split_l) <= 2:
            digest, _ = _trim_head_tail_sentences(digest, tokenizer, budget_tokens, head_ratio=0.7)
            break
        digest = "\n".join(split_l[:-1]).strip()

    if cache is not None:
        cache[key] = digest
        cache.move_to_end(key)
        while len(cache) > cache_limit:
            cache.popitem(last=False)
    return digest, False


def _select_recent_turns_within_budget(
    history: Sequence[ChatTurn],
    tokenizer,
    recent_budget: int,
    min_recent_messages: int,
) -> tuple[list[ChatTurn], list[ChatTurn]]:
    if not history:
        return [], []
    kept: list[ChatTurn] = []
    used = 0
    idx = len(history) - 1
    while idx >= 0:
        cur = history[idx]
        cur_tok = _count_text_tokens(cur.content, tokenizer) + _CHATML_TURN_OVERHEAD
        # When keeping an assistant turn that follows a user turn, keep the pair together so roles stay coherent.
        if cur.role == "assistant" and idx > 0 and history[idx - 1].role == "user":
            pair_tok = cur_tok + _count_text_tokens(history[idx - 1].content, tokenizer) + _CHATML_TURN_OVERHEAD
            if kept and used + pair_tok > recent_budget:
                break
            kept.append(cur)
            kept.append(history[idx - 1])
            used += pair_tok
            idx -= 2
            continue
        if kept and used + cur_tok > recent_budget:
            break
        kept.append(cur)
        used += cur_tok
        idx -= 1
    kept.reverse()
    evicted = list(history[: len(history) - len(kept)])

    # Ensure kept starts on a user turn when possible (drop leading orphan assistant turn into evicted).
    while len(kept) > 1 and kept[0].role == "assistant":
        evicted.append(kept.pop(0))

    # Preserve at least the latest user turn even if oversized; trim head(35%)+tail(65%) so the final prompt survives.
    if kept and kept[-1].role == "user":
        last_tok = _count_text_tokens(kept[-1].content, tokenizer) + _CHATML_TURN_OVERHEAD
        if last_tok > recent_budget and recent_budget > 24:
            trimmed, _ = _trim_head_tail_sentences(
                kept[-1].content, tokenizer, max(16, recent_budget - _CHATML_TURN_OVERHEAD), head_ratio=0.35
            )
            kept[-1] = ChatTurn(role="user", content=trimmed)
    return evicted, kept


def compact_rp_turns(
    raw_messages: Sequence[dict[str, Any] | ChatTurn],
    tokenizer,
    *,
    max_input_tokens: int = 4096,
    target_ratio: float = 0.72,
    mode: CompactionMode = "extractive",
    system_budget_ratio: float = 0.38,
    summary_budget_tokens: int = 480,
    min_recent_messages: int = 6,
    pinned_digest: str = "",
    digest_cache: OrderedDict[str, str] | None = None,
    epoch_store: EpochAnchorStore | None = None,
) -> CompactionResult:
    active_tok = tokenizer if tokenizer is not None else HeuristicTokenEstimator()
    norm_turns, stripped_think, folded_mid = normalize_incoming_messages(raw_messages)
    raw_tokens = estimate_turns_tokens(norm_turns, active_tok)
    limit = max(256, int(max_input_tokens))
    base_sys = norm_turns[0].content
    history = norm_turns[1:]
    conv_key = EpochAnchorStore.compute_key(base_sys, history) if epoch_store is not None else ""

    if mode == "off" or (raw_tokens <= limit and not pinned_digest.strip()):
        if epoch_store is not None and conv_key:
            epoch_store.remove(conv_key)
        return CompactionResult(
            turns=norm_turns,
            stats=CompactionStats(
                compacted=False,
                mode=mode,
                max_input_tokens=limit,
                raw_prompt_tokens=raw_tokens,
                compacted_prompt_tokens=raw_tokens,
                evicted_turns=0,
                kept_turns=max(0, len(norm_turns) - 1),
                system_trimmed=False,
                summary_tokens=0,
                stripped_think_count=stripped_think,
                folded_mid_system_count=folded_mid,
                epoch_reused=False,
            ),
        )

    target_budget = max(256, min(limit, int(limit * target_ratio)))

    sys_budget = max(128, int(limit * system_budget_ratio))
    trimmed_sys, sys_was_trimmed = _trim_head_tail_sentences(base_sys, active_tok, sys_budget, head_ratio=0.70)
    sys_tok = _count_text_tokens(trimmed_sys, active_tok) + _CHATML_TURN_OVERHEAD

    pinned_clean = pinned_digest.strip()

    def _assemble(sys_body: str, pin: str, dig: str, kept_list: list[ChatTurn]) -> list[ChatTurn]:
        blocks = [sys_body]
        if pin:
            blocks.append(pin)
        if dig:
            blocks.append(dig)
        return [ChatTurn(role="system", content="\n\n".join(b for b in blocks if b))] + list(kept_list)

    if epoch_store is not None and conv_key and not pinned_clean:
        anchor = epoch_store.get(conv_key)
        if (
            anchor is not None
            and anchor.max_input_tokens == limit
            and anchor.mode == mode
            and 0 < anchor.evicted_count < len(history)
        ):
            reused_kept = list(history[anchor.evicted_count :])
            reused_dig = anchor.frozen_digest if mode == "extractive" else ""
            reused_turns = _assemble(trimmed_sys, pinned_clean, reused_dig, reused_kept)
            reused_tokens = estimate_turns_tokens(reused_turns, active_tok)
            if reused_tokens <= limit:
                reused_summary_tok = _count_text_tokens(reused_dig, active_tok) if reused_dig else 0
                return CompactionResult(
                    turns=reused_turns,
                    stats=CompactionStats(
                        compacted=True,
                        mode=mode,
                        max_input_tokens=limit,
                        raw_prompt_tokens=raw_tokens,
                        compacted_prompt_tokens=reused_tokens,
                        evicted_turns=anchor.evicted_count,
                        kept_turns=len(reused_kept),
                        system_trimmed=sys_was_trimmed,
                        summary_tokens=reused_summary_tok,
                        stripped_think_count=stripped_think,
                        folded_mid_system_count=folded_mid,
                        cache_hit=True,
                        epoch_reused=True,
                    ),
                    digest_text=reused_dig,
                )

    pinned_tok = _count_text_tokens(pinned_clean, active_tok) + 4 if pinned_clean else 0
    summary_reserve = 0
    if mode == "extractive":
        summary_reserve = min(int(summary_budget_tokens), max(64, limit // 5))
    summary_reserve = max(summary_reserve, pinned_tok)

    recent_budget = max(128, target_budget - sys_tok - summary_reserve - _CHATML_GEN_PROMPT_OVERHEAD)
    evicted, kept = _select_recent_turns_within_budget(history, active_tok, recent_budget, min_recent_messages)

    digest_text = ""
    cache_hit = False
    if mode == "extractive" and evicted:
        digest_budget = max(48, min(summary_reserve, limit - sys_tok - _CHATML_GEN_PROMPT_OVERHEAD - 128))
        digest_text, cache_hit = build_extractive_digest(evicted, active_tok, digest_budget, cache=digest_cache)

    final_turns = _assemble(trimmed_sys, pinned_clean, digest_text, kept)
    final_tokens = estimate_turns_tokens(final_turns, active_tok)

    # Hard post-check guarantees final prompt stays inside max_input_tokens even with ChatML or template overhead.
    evicted_changed = False
    while final_tokens > limit:
        if len(kept) > 2:
            evicted.append(kept.pop(0))
            evicted_changed = True
            while len(kept) > 1 and kept[0].role == "assistant":
                evicted.append(kept.pop(0))
        elif digest_text:
            d_lines = digest_text.splitlines()
            digest_text = "\n".join(d_lines[:-1]).strip() if len(d_lines) > 2 else ""
        elif pinned_clean:
            pinned_clean, _ = _trim_head_tail_sentences(
                pinned_clean, active_tok, max(0, _count_text_tokens(pinned_clean, active_tok) - 128)
            )
        else:
            last_u = kept[-1]
            cur_u_tok = _count_text_tokens(last_u.content, active_tok)
            overflow = final_tokens - limit + 16
            if cur_u_tok > 32:
                new_u, _ = _trim_head_tail_sentences(
                    last_u.content, active_tok, max(24, cur_u_tok - overflow), head_ratio=0.35
                )
                kept[-1] = ChatTurn(role=last_u.role, content=new_u)
            elif _count_text_tokens(trimmed_sys, active_tok) > 64:
                trimmed_sys, _ = _trim_head_tail_sentences(
                    trimmed_sys, active_tok, max(48, _count_text_tokens(trimmed_sys, active_tok) - overflow), head_ratio=0.70
                )
                sys_was_trimmed = True
            else:
                break
        if evicted_changed and mode == "extractive" and evicted:
            digest_budget = max(48, min(summary_reserve, limit - sys_tok - _CHATML_GEN_PROMPT_OVERHEAD - 128))
            digest_text, cache_hit = build_extractive_digest(evicted, active_tok, digest_budget, cache=digest_cache)
            evicted_changed = False
        final_turns = _assemble(trimmed_sys, pinned_clean, digest_text, kept)
        final_tokens = estimate_turns_tokens(final_turns, active_tok)

    if epoch_store is not None and conv_key and not pinned_clean and len(evicted) > 0:
        epoch_store.put(
            conv_key,
            EpochAnchor(
                evicted_count=len(evicted),
                frozen_digest=digest_text if mode == "extractive" else "",
                max_input_tokens=limit,
                mode=mode,
            ),
        )

    combined_digest = "\n\n".join(b for b in (pinned_clean, digest_text) if b)
    summary_tokens = _count_text_tokens(combined_digest, active_tok) if combined_digest else 0
    return CompactionResult(
        turns=final_turns,
        stats=CompactionStats(
            compacted=True,
            mode=mode,
            max_input_tokens=limit,
            raw_prompt_tokens=raw_tokens,
            compacted_prompt_tokens=final_tokens,
            evicted_turns=len(evicted),
            kept_turns=len(kept),
            system_trimmed=sys_was_trimmed,
            summary_tokens=summary_tokens,
            stripped_think_count=stripped_think,
            folded_mid_system_count=folded_mid,
            cache_hit=cache_hit,
            epoch_reused=False,
        ),
        digest_text=combined_digest,
    )


def compact_novel_turns(
    system_prompt: str,
    previous_chapters: Sequence[str],
    next_instruction: str,
    tokenizer,
    *,
    max_input_tokens: int = 6144,
    mode: CompactionMode = "extractive",
    digest_cache: OrderedDict[str, str] | None = None,
) -> CompactionResult:
    """Keep recent verbatim manuscript tail plus an extractive digest of earlier chapters within budget."""
    tokenizer = tokenizer if tokenizer is not None else HeuristicTokenEstimator()
    clean_chapters = [ch.strip() for ch in previous_chapters if ch and ch.strip()]
    joined = "\n\n".join(clean_chapters)
    limit = max(512, int(max_input_tokens))
    sys_clean = system_prompt.strip() or DEFAULT_SYSTEM_PROMPT
    instr_clean = next_instruction.strip()

    if not joined:
        turns = [ChatTurn(role="system", content=sys_clean), ChatTurn(role="user", content=instr_clean)]
        tok = estimate_turns_tokens(turns, tokenizer)
        return CompactionResult(
            turns=turns,
            stats=CompactionStats(
                compacted=False,
                mode=mode,
                max_input_tokens=limit,
                raw_prompt_tokens=tok,
                compacted_prompt_tokens=tok,
                evicted_turns=0,
                kept_turns=1,
                system_trimmed=False,
                summary_tokens=0,
                stripped_think_count=0,
                folded_mid_system_count=0,
            ),
        )

    full_user = (
        "以下はこれまでに執筆した直前の本文です。既に書いた描写や冒頭を繰り返さず、"
        "最後の文から自然に続く新しい場面だけを執筆してください。\n\n"
        f"[直前の本文]\n{joined}\n\n"
        f"[続きの指示]\n{instr_clean}"
    )
    raw_turns = [ChatTurn(role="system", content=sys_clean), ChatTurn(role="user", content=full_user)]
    raw_tokens = estimate_turns_tokens(raw_turns, tokenizer)
    if mode == "off" or raw_tokens <= limit:
        return CompactionResult(
            turns=raw_turns,
            stats=CompactionStats(
                compacted=False,
                mode=mode,
                max_input_tokens=limit,
                raw_prompt_tokens=raw_tokens,
                compacted_prompt_tokens=raw_tokens,
                evicted_turns=0,
                kept_turns=1,
                system_trimmed=False,
                summary_tokens=0,
                stripped_think_count=0,
                folded_mid_system_count=0,
            ),
        )

    sys_trimmed, sys_was_trimmed = _trim_head_tail_sentences(sys_clean, tokenizer, max(128, int(limit * 0.25)))
    sys_tok = _count_text_tokens(sys_trimmed, tokenizer) + _CHATML_TURN_OVERHEAD
    instr_tok = _count_text_tokens(instr_clean, tokenizer)
    tail_budget = max(256, int(limit * 0.55))

    # Walk backwards across chapters/paragraphs to keep verbatim tail prose.
    paras = [p.strip() for p in joined.split("\n\n") if p.strip()]
    tail_parts: list[str] = []
    t_used = 0
    split_idx = len(paras)
    for pi in range(len(paras) - 1, -1, -1):
        pt = _count_text_tokens(paras[pi], tokenizer) + 2
        if tail_parts and t_used + pt > tail_budget:
            break
        tail_parts.append(paras[pi])
        t_used += pt
        split_idx = pi
    tail_parts.reverse()
    tail_text = "\n\n".join(tail_parts)
    if _count_text_tokens(tail_text, tokenizer) > tail_budget:
        tail_text, _ = _trim_head_tail_sentences(tail_text, tokenizer, tail_budget, head_ratio=0.10)

    earlier_paras = paras[:split_idx]
    digest_text = ""
    cache_hit = False
    if mode == "extractive" and earlier_paras:
        digest_budget = max(120, min(900, limit - sys_tok - instr_tok - _count_text_tokens(tail_text, tokenizer) - 120))
        earlier_turns = [ChatTurn(role="assistant", content=p) for p in earlier_paras]
        raw_dig, cache_hit = build_extractive_digest(earlier_turns, tokenizer, digest_budget, cache=digest_cache)
        if raw_dig:
            digest_text = raw_dig.replace(
                "[これまでの会話の要点（自動圧縮）]",
                "[これまでの章の経緯・固有名詞メモ]",
            )

    def _build_user(dig: str, tail: str) -> str:
        sections: list[str] = [
            "以下はこれまでに執筆した本文の要点と直前の末尾です。既に書いた描写や冒頭を繰り返さず、"
            "最後の文から自然に続く新しい場面だけを執筆してください。"
        ]
        if dig:
            sections.append(dig)
        sections.append(f"[直前の本文（末尾抜粋）]\n{tail}")
        sections.append(f"[続きの指示]\n{instr_clean}")
        return "\n\n".join(sections)

    final_turns = [ChatTurn(role="system", content=sys_trimmed), ChatTurn(role="user", content=_build_user(digest_text, tail_text))]
    final_tok = estimate_turns_tokens(final_turns, tokenizer)
    while final_tok > limit and (_count_text_tokens(tail_text, tokenizer) > 128 or digest_text):
        if digest_text:
            dl = digest_text.splitlines()
            digest_text = "\n".join(dl[:-1]).strip() if len(dl) > 2 else ""
        else:
            overflow = final_tok - limit + 24
            tail_text, _ = _trim_head_tail_sentences(
                tail_text, tokenizer, max(96, _count_text_tokens(tail_text, tokenizer) - overflow), head_ratio=0.05
            )
        final_turns = [ChatTurn(role="system", content=sys_trimmed), ChatTurn(role="user", content=_build_user(digest_text, tail_text))]
        final_tok = estimate_turns_tokens(final_turns, tokenizer)

    return CompactionResult(
        turns=final_turns,
        stats=CompactionStats(
            compacted=True,
            mode=mode,
            max_input_tokens=limit,
            raw_prompt_tokens=raw_tokens,
            compacted_prompt_tokens=final_tok,
            evicted_turns=len(earlier_paras),
            kept_turns=len(tail_parts),
            system_trimmed=sys_was_trimmed,
            summary_tokens=_count_text_tokens(digest_text, tokenizer) if digest_text else 0,
            stripped_think_count=0,
            folded_mid_system_count=0,
            cache_hit=cache_hit,
        ),
        digest_text=digest_text,
    )


@torch.inference_mode()
def summarize_turns_with_llm(
    model: torch.nn.Module,
    tokenizer,
    evicted_turns: Sequence[ChatTurn],
    max_new_tokens: int = 280,
) -> str:
    """Optional on-demand LLM compressor producing concise Japanese RP state notes."""
    if not evicted_turns:
        return ""
    lines = []
    for t in evicted_turns:
        role_label = "ユーザー" if t.role == "user" else "キャラクター"
        lines.append(f"{role_label}: {t.content.strip()}")
    transcript = "\n".join(lines)
    # Cap transcript sent into the summarizer itself so it stays inside the trained envelope.
    transcript, _ = _trim_head_tail_sentences(transcript, tokenizer, max_tokens=2400, head_ratio=0.45)

    turns = [
        ChatTurn(
            role="system",
            content=(
                "あなたはロールプレイ会話の記憶整理係です。"
                "与えられた会話ログから、今後の会話で維持すべき重要事項（約束、秘密、受け渡した物、負傷、"
                "現在地、関係性、呼び方・一人称）だけを短い日本語の箇条書き（最大8項目）で整理してください。"
            ),
        ),
        ChatTurn(role="user", content=transcript),
    ]
    prompt = render_prompt_for_inference(turns, tokenizer, enable_thinking=False)
    dev = getattr(model, "device", None) or next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(dev)
    attn_mask = torch.ones_like(input_ids, dtype=torch.long)
    eos_ids = []
    if tokenizer.eos_token_id is not None:
        eos_ids.append(int(tokenizer.eos_token_id))
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(int(im_end))
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 1

    out = model.generate(
        input_ids=input_ids,
        attention_mask=attn_mask,
        max_new_tokens=max(64, int(max_new_tokens)),
        do_sample=False,
        eos_token_id=eos_ids or None,
        pad_token_id=pad_id,
        use_cache=True,
    )
    gen_ids = out[0, input_ids.shape[1] :]
    text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    for stop_tok in ("<|im_end|>", "<|endoftext|>"):
        if stop_tok in text:
            text = text.split(stop_tok, 1)[0]
    cleaned, _ = _strip_think_tags(text)
    return cleaned.strip()
