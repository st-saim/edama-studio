from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import re
import statistics
from pathlib import Path
from typing import Any, Sequence

from edama_ft.collator import encode_sample_for_edama
from edama_ft.neon_character_kit import (
    CharacterProfile,
    render_minimal_profile_system_prompt,
    render_profile_system_prompt,
)
from edama_ft.text_utils import repair_mojibake
from edama_ft.schema import ChatTurn, Domain, TrainingSample, write_jsonl_samples

FIRST_PERSON_CANDIDATES: tuple[str, ...] = (
    "私",
    "僕",
    "俺",
    "あたし",
    "わたくし",
    "拙者",
    "わらわ",
    "吾輩",
)
META_LEAK_PHRASES: tuple[str, ...] = (
    "AIとして",
    "言語モデル",
    "アシスタントとして",
    "お手伝いします",
)

_CSV_COL_ALIASES: dict[str, tuple[str, ...]] = {
    "user": ("user", "prompt", "input", "question", "相手", "ユーザー"),
    "assistant": ("assistant", "reply", "output", "response", "answer", "character", "キャラ", "セリフ", "応答"),
    "thought": ("thought", "inner_thought", "reasoning", "reasoning_content", "思考", "内心"),
    "system": ("system", "システム", "設定"),
    "conv_id": ("conversation_id", "conv_id", "scene", "会話id"),
}

_MD_SPLIT_RE = re.compile(r"^\s*(?:---+|_{3,}|===+)\s*$")
_MD_SPEAKER_RE = re.compile(r"^\s*\*{0,2}([^:：\n*]{1,32})\*{0,2}\s*[:：]\s*(.*)$")
_MD_SYSTEM_LABELS = {"system", "システム", "設定"}
_MD_USER_LABELS = {"user", "human", "ユーザー", "相手", "q"}
_MD_THOUGHT_LABELS = {"thought", "inner_thought", "思考", "内心"}
_MD_ASSISTANT_LABELS = {"assistant", "char", "character", "キャラ", "a"}


def _read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp932"):
        try:
            text = raw.decode(enc)
            if "\ufffd" not in text:
                return text
        except UnicodeDecodeError:
            continue
    text = raw.decode("utf-8", errors="replace")
    fixed, _ = repair_mojibake(text)
    return fixed


def _resolve_csv_header_map(fieldnames: Sequence[str] | None) -> dict[str, str]:
    if not fieldnames:
        raise ValueError("CSV/TSV file has no header row.")
    lowered = {name.strip().lower(): name for name in fieldnames if name is not None}
    resolved: dict[str, str] = {}
    for canonical, aliases in _CSV_COL_ALIASES.items():
        for alias in aliases:
            if alias.lower() in lowered:
                resolved[canonical] = lowered[alias.lower()]
                break
    if "user" not in resolved or "assistant" not in resolved:
        raise ValueError(
            f"CSV/TSV must contain user and assistant columns (found: {list(fieldnames)})."
        )
    return resolved


def _parse_csv_records(path: Path) -> list[dict[str, Any]]:
    text = _read_text_auto(path)
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    col_map = _resolve_csv_header_map(reader.fieldnames)

    grouped: dict[str, dict[str, Any]] = {}
    group_order: list[str] = []
    singles: list[tuple[int, dict[str, Any]]] = []
    row_seq = 0

    for row in reader:
        if row is None:
            continue
        user_txt = str(row.get(col_map["user"]) or "").strip()
        asst_txt = str(row.get(col_map["assistant"]) or "").strip()
        if not user_txt and not asst_txt:
            continue
        thought_txt = str(row.get(col_map["thought"]) or "").strip() if "thought" in col_map else ""
        sys_txt = str(row.get(col_map["system"]) or "").strip() if "system" in col_map else ""
        conv_id = str(row.get(col_map["conv_id"]) or "").strip() if "conv_id" in col_map else ""

        turn_pair: list[dict[str, str]] = []
        if user_txt:
            turn_pair.append({"role": "user", "content": user_txt, "reasoning_content": ""})
        if asst_txt:
            turn_pair.append({"role": "assistant", "content": asst_txt, "reasoning_content": thought_txt})

        if conv_id:
            if conv_id not in grouped:
                grouped[conv_id] = {"system": sys_txt, "turns": [], "source_hint": f"csv:{path.name}:{conv_id}"}
                group_order.append(conv_id)
            elif sys_txt and not grouped[conv_id]["system"]:
                grouped[conv_id]["system"] = sys_txt
            grouped[conv_id]["turns"].extend(turn_pair)
        else:
            singles.append(
                (row_seq, {"system": sys_txt, "turns": turn_pair, "source_hint": f"csv:{path.name}:{row_seq}"})
            )
        row_seq += 1

    records: list[dict[str, Any]] = [grouped[cid] for cid in group_order]
    records.extend(rec for _, rec in singles)
    return records


def _parse_markdown_records(path: Path, character_name: str = "") -> list[dict[str, Any]]:
    text = _read_text_auto(path)
    asst_labels = set(_MD_ASSISTANT_LABELS)
    if character_name.strip():
        asst_labels.add(character_name.strip().lower())

    blocks: list[list[str]] = []
    current: list[str] = []
    for raw_line in text.splitlines():
        if _MD_SPLIT_RE.match(raw_line):
            if any(line.strip() for line in current):
                blocks.append(current)
            current = []
        else:
            current.append(raw_line)
    if any(line.strip() for line in current):
        blocks.append(current)

    records: list[dict[str, Any]] = []
    for b_idx, lines in enumerate(blocks):
        system_parts: list[str] = []
        turns: list[dict[str, str]] = []
        pending_thought: list[str] = []
        active_kind: str | None = None

        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            if stripped.startswith("<!--") and stripped.endswith("-->"):
                continue
            if active_kind is None and stripped.startswith("#"):
                continue

            match = _MD_SPEAKER_RE.match(raw_line)
            if match:
                label = match.group(1).strip().lower()
                body = match.group(2).strip()
                if label in _MD_SYSTEM_LABELS:
                    active_kind = "system"
                    if body:
                        system_parts.append(body)
                    continue
                if label in _MD_USER_LABELS:
                    active_kind = "user"
                    turns.append({"role": "user", "content": body, "reasoning_content": ""})
                    continue
                if label in _MD_THOUGHT_LABELS:
                    active_kind = "thought"
                    if body:
                        if turns and turns[-1]["role"] == "assistant":
                            prev = turns[-1]["reasoning_content"]
                            turns[-1]["reasoning_content"] = f"{prev}\n{body}".strip() if prev else body
                        else:
                            pending_thought.append(body)
                    continue
                if label in asst_labels:
                    active_kind = "assistant"
                    thought_text = "\n".join(pending_thought).strip()
                    pending_thought.clear()
                    turns.append({"role": "assistant", "content": body, "reasoning_content": thought_text})
                    continue

            if active_kind == "system":
                system_parts.append(stripped)
            elif active_kind == "thought":
                if turns and turns[-1]["role"] == "assistant":
                    prev = turns[-1]["reasoning_content"]
                    turns[-1]["reasoning_content"] = f"{prev}\n{stripped}".strip() if prev else stripped
                else:
                    pending_thought.append(stripped)
            elif active_kind in ("user", "assistant") and turns:
                prev = turns[-1]["content"]
                turns[-1]["content"] = f"{prev}\n{stripped}".strip() if prev else stripped

        if turns:
            records.append(
                {
                    "system": "\n".join(system_parts).strip(),
                    "turns": turns,
                    "source_hint": f"script:{path.name}:{b_idx}",
                }
            )
    return records


def _map_json_role(raw_role: Any) -> str | None:
    role = str(raw_role or "").strip().lower()
    if role == "system":
        return "system"
    if role in ("user", "human"):
        return "user"
    if role in ("assistant", "gpt", "char", "character", "model"):
        return "assistant"
    return None


def _extract_record_from_json_obj(obj: Any, source_hint: str) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    sys_txt = str(obj.get("system") or "").strip()
    turns: list[dict[str, str]] = []

    if isinstance(obj.get("turns"), list):
        raw_items = obj["turns"]
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            role = _map_json_role(item.get("role"))
            if role is None:
                continue
            content = str(item.get("content") or "").strip()
            thought = str(item.get("reasoning_content") or item.get("thought") or "").strip()
            if role == "system":
                if content:
                    sys_txt = content if not sys_txt else f"{sys_txt}\n{content}"
            else:
                turns.append({"role": role, "content": content, "reasoning_content": thought})
    elif isinstance(obj.get("messages"), list):
        for item in obj["messages"]:
            if not isinstance(item, dict):
                continue
            role = _map_json_role(item.get("role"))
            if role is None:
                continue
            content = str(item.get("content") or "").strip()
            thought = str(item.get("reasoning_content") or item.get("thought") or "").strip()
            if role == "system":
                if content:
                    sys_txt = content if not sys_txt else f"{sys_txt}\n{content}"
            else:
                turns.append({"role": role, "content": content, "reasoning_content": thought})
    elif isinstance(obj.get("conversations"), list):
        for item in obj["conversations"]:
            if not isinstance(item, dict):
                continue
            role = _map_json_role(item.get("from", item.get("role")))
            if role is None:
                continue
            content = str(item.get("value", item.get("content")) or "").strip()
            thought = str(item.get("thought") or item.get("reasoning_content") or "").strip()
            if role == "system":
                if content:
                    sys_txt = content if not sys_txt else f"{sys_txt}\n{content}"
            else:
                turns.append({"role": role, "content": content, "reasoning_content": thought})
    else:
        return None

    return {
        "system": sys_txt,
        "turns": turns,
        "source_hint": str(obj.get("source") or source_hint),
        "sample_id": str(obj.get("sample_id") or "").strip(),
        "tags": tuple(str(x) for x in (obj.get("tags") or ())),
    }


def _parse_json_records(path: Path) -> list[dict[str, Any]]:
    text = _read_text_auto(path)
    records: list[dict[str, Any]] = []
    if path.suffix.lower() == ".jsonl":
        for idx, line in enumerate(text.splitlines()):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            rec = _extract_record_from_json_obj(obj, f"jsonl:{path.name}:{idx}")
            if rec is not None:
                records.append(rec)
        return records

    payload = json.loads(text)
    if isinstance(payload, list):
        for idx, item in enumerate(payload):
            rec = _extract_record_from_json_obj(item, f"json:{path.name}:{idx}")
            if rec is not None:
                records.append(rec)
        return records
    if isinstance(payload, dict):
        rec = _extract_record_from_json_obj(payload, f"json:{path.name}:0")
        if rec is not None:
            records.append(rec)
        return records
    raise ValueError(f"Unsupported JSON root type in {path}: {type(payload).__name__}")


def _load_records_from_file(path: Path, character_name: str = "") -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input dataset file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        return _parse_csv_records(path)
    if suffix in (".md", ".txt"):
        return _parse_markdown_records(path, character_name=character_name)
    if suffix in (".json", ".jsonl"):
        return _parse_json_records(path)
    raise ValueError(f"Unsupported file extension {suffix!r} for {path}. Use .csv, .tsv, .md, .txt, .json, or .jsonl.")


def _normalize_dialogue_turns(raw_turns: Sequence[dict[str, str]]) -> list[ChatTurn]:
    merged: list[ChatTurn] = []
    for item in raw_turns:
        role = item.get("role")
        if role not in ("user", "assistant"):
            continue
        content = str(item.get("content") or "").strip()
        thought = str(item.get("reasoning_content") or "").strip() if role == "assistant" else ""
        if not content:
            continue
        if merged and merged[-1].role == role:
            prev = merged[-1]
            new_content = f"{prev.content}\n{content}".strip()
            new_thought = (
                f"{prev.reasoning_content}\n{thought}".strip()
                if (prev.reasoning_content and thought)
                else (prev.reasoning_content or thought)
            )
            merged[-1] = ChatTurn(role=role, content=new_content, reasoning_content=new_thought)
        else:
            merged.append(ChatTurn(role=role, content=content, reasoning_content=thought))

    while merged and merged[0].role != "user":
        merged.pop(0)
    while merged and merged[-1].role != "assistant":
        merged.pop()
    if len(merged) < 2 or not any(t.role == "assistant" and t.content.strip() for t in merged):
        return []
    return merged


def _build_first_person_mismatch_re(expected_first_person: str) -> re.Pattern[str] | None:
    expected = expected_first_person.strip()
    if not expected:
        return None
    rivals = [p for p in FIRST_PERSON_CANDIDATES if p != expected and p not in expected]
    if not rivals:
        return None
    alt = "|".join(re.escape(p) for p in rivals)
    return re.compile(rf"(?:^|[「『（\s、。！？])({alt})(?:は|が|も|の|を|に|へ|と|から|って|たち|達|、)")


def _resolve_system_text(
    idx: int,
    existing_system: str,
    explicit_system: str | None,
    profile: CharacterProfile | None,
    fixed_system: bool,
    override_system: bool,
) -> str:
    candidate = ""
    if explicit_system and explicit_system.strip():
        candidate = explicit_system.strip()
    elif profile is not None:
        candidate = render_profile_system_prompt(profile, 0 if fixed_system else idx)

    if override_system and candidate:
        return candidate
    if existing_system.strip():
        return existing_system.strip()
    return candidate


def _resolve_tokenizer(tokenizer_or_path: Any | None) -> Any | None:
    if tokenizer_or_path is None:
        return None
    if isinstance(tokenizer_or_path, (str, Path)):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(tokenizer_or_path), trust_remote_code=False)
    return tokenizer_or_path


DEFAULT_UNRELATED_CONTROLS: tuple[dict[str, str], ...] = (
    {
        "system": "あなたは一般的なアシスタントです。",
        "prompt": "日本の首都はどこですか？",
        "answer": "日本の首都は東京です。",
    },
    {
        "system": "あなたは一般的なアシスタントです。",
        "prompt": "水の化学式は？",
        "answer": "水の化学式はH2Oです。",
    },
)


def _validate_lore_entries(
    items: list[Any],
    key: str,
    lore_warnings: list[str],
    *,
    check_meta: bool,
) -> list[dict[str, str]]:
    cleaned: list[dict[str, str]] = []
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise ValueError(f"char_lore.json {key}[{idx}] must be an object.")
        prompt = str(entry.get("prompt") or "").strip()
        answer = str(entry.get("answer") or "").strip()
        if not prompt:
            raise ValueError(f"char_lore.json {key}[{idx}] missing non-empty 'prompt'.")
        if not answer:
            raise ValueError(f"char_lore.json {key}[{idx}] missing non-empty 'answer'.")
        if "system" in entry and not isinstance(entry["system"], str):
            raise ValueError(f"char_lore.json {key}[{idx}] 'system' must be a string.")
        if check_meta and any(p in answer for p in META_LEAK_PHRASES):
            lore_warnings.append(
                f"char_lore.json の {key}[{idx}].answer に AI メタ発言表現が含まれている可能性があります。"
            )
        row: dict[str, str] = {"prompt": prompt, "answer": answer}
        if "system" in entry:
            row["system"] = str(entry["system"])
        cleaned.append(row)
    return cleaned


def normalize_lore_data(lore_data: Any) -> tuple[dict[str, Any], list[str]]:
    if not isinstance(lore_data, dict):
        raise ValueError("char_lore.json root must be a JSON object.")
    lore_warnings: list[str] = []

    raw_edits = lore_data.get("edits")
    if not isinstance(raw_edits, list):
        raise ValueError("char_lore.json key 'edits' must be a list.")
    if len(raw_edits) < 1:
        raise ValueError("char_lore.json key 'edits' must contain at least 1 entry.")
    edits = _validate_lore_entries(raw_edits, "edits", lore_warnings, check_meta=True)

    raw_probes = lore_data.get("eval_paraphrases")
    if raw_probes is None or (isinstance(raw_probes, list) and len(raw_probes) == 0):
        probes = [dict(entry) for entry in edits]
        lore_warnings.append(
            "eval_paraphrases が省略されたため edits を検証用プローブとして自動補完しました。"
        )
    elif not isinstance(raw_probes, list):
        raise ValueError("char_lore.json key 'eval_paraphrases' must be a list.")
    else:
        probes = _validate_lore_entries(raw_probes, "eval_paraphrases", lore_warnings, check_meta=True)

    raw_controls = lore_data.get("unrelated_controls")
    if raw_controls is None or (isinstance(raw_controls, list) and len(raw_controls) == 0):
        controls = [dict(entry) for entry in DEFAULT_UNRELATED_CONTROLS]
        lore_warnings.append(
            "unrelated_controls が省略されたため既定の一般知識コントロール 2 件を自動補完しました。"
        )
    elif not isinstance(raw_controls, list):
        raise ValueError("char_lore.json key 'unrelated_controls' must be a list.")
    else:
        controls = _validate_lore_entries(raw_controls, "unrelated_controls", lore_warnings, check_meta=False)
        if len(controls) < 2:
            lore_warnings.append(
                "char_lore.json の unrelated_controls は忘却防止のため 2 件以上（推奨 3〜5 件）を推奨します。"
            )

    normalized = dict(lore_data)
    normalized["edits"] = edits
    normalized["eval_paraphrases"] = probes
    normalized["unrelated_controls"] = controls
    return normalized, lore_warnings


def validate_lore_data(lore_data: Any) -> dict[str, Any]:
    normalized, lore_warnings = normalize_lore_data(lore_data)
    return {
        "valid": True,
        "num_edits": len(normalized["edits"]),
        "num_eval_paraphrases": len(normalized["eval_paraphrases"]),
        "num_unrelated_controls": len(normalized["unrelated_controls"]),
        "warnings": lore_warnings,
    }


def classify_uploaded_character_files(paths: Sequence[Path | str]) -> dict[str, Any]:
    profile_path: Path | None = None
    lore_path: Path | None = None
    dialogue_paths: list[Path] = []

    for raw in paths:
        p = Path(raw)
        if p.suffix.lower() == ".json" and p.is_file():
            try:
                obj = json.loads(_read_text_auto(p))
            except Exception:
                dialogue_paths.append(p)
                continue
            if (
                isinstance(obj, dict)
                and "name" in obj
                and any(k in obj for k in ("speech_style", "personality", "first_person"))
                and not any(k in obj for k in ("turns", "messages", "conversations", "edits"))
            ):
                profile_path = p
                continue
            if (
                isinstance(obj, dict)
                and isinstance(obj.get("edits"), list)
                and not any(k in obj for k in ("turns", "messages", "conversations"))
            ):
                lore_path = p
                continue
        dialogue_paths.append(p)

    return {
        "profile_path": profile_path,
        "lore_path": lore_path,
        "dialogue_paths": dialogue_paths,
    }


def build_character_dataset(
    input_paths: Sequence[Path | str],
    output_dir: Path | str,
    profile: CharacterProfile | None = None,
    character_name: str = "",
    first_person: str = "",
    system_prompt: str | None = None,
    system_file: Path | str | None = None,
    fixed_system: bool = False,
    override_system: bool = False,
    domain: Domain = "rp",
    val_ratio: float = 0.1,
    max_seq_len: int = 2048,
    tokenizer: Any | None = None,
    lore_json_path: Path | str | None = None,
    seed: int = 42,
    minimal_system_ratio: float = 0.25,
    augment_lore_to_train: bool = True,
) -> dict[str, Any]:
    if domain not in ("rp", "novel"):
        raise ValueError(f"Unsupported domain: {domain!r}. Use 'rp' or 'novel'.")
    paths = [Path(p) for p in input_paths]
    if not paths:
        raise ValueError("At least one input dataset file is required.")

    explicit_system = system_prompt
    if (not explicit_system or not explicit_system.strip()) and system_file:
        explicit_system = _read_text_auto(Path(system_file)).strip()

    eff_name = character_name.strip() or (profile.name if profile is not None else "")
    eff_first_person = first_person.strip() or (profile.first_person if profile is not None else "")
    mismatch_re = _build_first_person_mismatch_re(eff_first_person)
    tok = _resolve_tokenizer(tokenizer)

    raw_records: list[dict[str, Any]] = []
    for p in paths:
        raw_records.extend(_load_records_from_file(p, character_name=eff_name))

    samples: list[TrainingSample] = []
    seen_keys: set[tuple[tuple[str, str], ...]] = set()
    invalid_dropped = 0
    duplicates_dropped = 0
    tokenizer_dropped = 0
    missing_system_count = 0
    first_person_mismatch_ids: list[str] = []
    meta_leak_ids: list[str] = []
    token_lengths: list[int] = []

    for rec_idx, rec in enumerate(raw_records):
        dialogue = _normalize_dialogue_turns(rec.get("turns") or ())
        if not dialogue:
            invalid_dropped += 1
            continue

        dedup_key = tuple((t.role, t.content.strip()) for t in dialogue)
        if dedup_key in seen_keys:
            duplicates_dropped += 1
            continue
        seen_keys.add(dedup_key)

        sys_text = _resolve_system_text(
            idx=len(samples),
            existing_system=str(rec.get("system") or ""),
            explicit_system=explicit_system,
            profile=profile,
            fixed_system=fixed_system,
            override_system=override_system,
        )
        if sys_text:
            turns = (ChatTurn(role="system", content=sys_text), *dialogue)
        else:
            missing_system_count += 1
            turns = tuple(dialogue)

        sid = str(rec.get("sample_id") or "").strip() or f"char_{len(samples):04d}"
        sample = TrainingSample(
            sample_id=sid,
            source=str(rec.get("source_hint") or f"user:{rec_idx}"),
            domain=domain,
            turns=turns,
            tags=tuple(rec.get("tags") or ()),
        )

        if tok is not None:
            enc = encode_sample_for_edama(sample, tok, max_seq_len=max_seq_len)
            if enc is None:
                tokenizer_dropped += 1
                continue
            token_lengths.append(len(enc.input_ids))

        asst_text = "\n".join(t.content for t in dialogue if t.role == "assistant")
        if mismatch_re is not None and mismatch_re.search(asst_text):
            first_person_mismatch_ids.append(sid)
        if any(phrase in asst_text for phrase in META_LEAK_PHRASES):
            meta_leak_ids.append(sid)
        samples.append(sample)

    if len(samples) < 2:
        raise ValueError(
            f"有効な会話が 2 件未満です（total_valid={len(samples)}, raw={len(raw_records)}）。"
            "最低 2 会話以上（口調定着の目安は 30〜200 会話）を用意してください。"
        )

    rng = random.Random(seed)
    rng.shuffle(samples)
    val_count = max(1, round(len(samples) * val_ratio))
    if val_count >= len(samples):
        val_count = 1
    val_samples = samples[:val_count]
    train_samples = samples[val_count:]

    lore_summary: dict[str, Any] | None = None
    lore_obj: dict[str, Any] | None = None
    if lore_json_path is not None:
        lore_obj = json.loads(_read_text_auto(Path(lore_json_path)))
        lore_summary = validate_lore_data(lore_obj)

    minimal_system_train_count = 0
    if (
        profile is not None
        and not fixed_system
        and not (explicit_system and explicit_system.strip())
        and minimal_system_ratio > 0.0
    ):
        min_sys_text = render_minimal_profile_system_prompt(profile)
        n_min = min(len(train_samples), int(round(len(train_samples) * minimal_system_ratio)))
        if n_min > 0:
            chosen_indices = rng.sample(range(len(train_samples)), n_min)
            for t_idx in chosen_indices:
                orig = train_samples[t_idx]
                if not orig.turns or orig.turns[0].role != "system":
                    continue
                updated = TrainingSample(
                    sample_id=orig.sample_id,
                    source=orig.source,
                    domain=orig.domain,
                    turns=(ChatTurn(role="system", content=min_sys_text), *orig.turns[1:]),
                    tags=tuple((*orig.tags, "minimal_system")),
                )
                if tok is not None and encode_sample_for_edama(updated, tok, max_seq_len=max_seq_len) is None:
                    continue
                train_samples[t_idx] = updated
                minimal_system_train_count += 1

    lore_augmented_train_count = 0
    matched_char_edits: list[tuple[int, str, str, str]] = []
    if augment_lore_to_train and lore_obj is not None and eff_name:
        lore_char = str(lore_obj.get("character_name") or "").strip()
        min_sys_default = (
            render_minimal_profile_system_prompt(profile)
            if profile is not None
            else f"あなたは{eff_name}として会話してください。"
        )
        for l_idx, entry in enumerate(lore_obj.get("edits") or []):
            sys_e = str(entry.get("system") or "").strip()
            prompt_e = str(entry.get("prompt") or "").strip()
            answer_e = str(entry.get("answer") or "").strip()
            if not prompt_e or not answer_e:
                continue
            if "案内役" in sys_e or "一般的なアシスタント" in sys_e:
                continue
            matches_char = (lore_char == eff_name) or (eff_name in sys_e) or (eff_name in prompt_e)
            if not matches_char:
                continue
            if mismatch_re is not None and mismatch_re.search(answer_e):
                continue
            if any(phrase in answer_e for phrase in META_LEAK_PHRASES):
                continue
            matched_char_edits.append((l_idx, sys_e, prompt_e, answer_e))

        def _append_lore_pair(
            stem: str,
            style_seed: int,
            fallback_sys: str,
            prompt_text: str,
            answer_text: str,
        ) -> int:
            added = 0
            full_sys_e = render_profile_system_prompt(profile, style_seed) if profile is not None else fallback_sys
            variants = (
                (f"{stem}_full", full_sys_e, ("lore_aug",)),
                (f"{stem}_min", min_sys_default, ("lore_aug", "minimal_system")),
            )
            for aug_id, aug_sys, aug_tags in variants:
                aug_turns: tuple[ChatTurn, ...] = (
                    (
                        ChatTurn(role="system", content=aug_sys),
                        ChatTurn(role="user", content=prompt_text),
                        ChatTurn(role="assistant", content=answer_text),
                    )
                    if aug_sys
                    else (
                        ChatTurn(role="user", content=prompt_text),
                        ChatTurn(role="assistant", content=answer_text),
                    )
                )
                aug_sample = TrainingSample(
                    sample_id=aug_id,
                    source=f"lore_aug:{eff_name}",
                    domain=domain,
                    turns=aug_turns,
                    tags=aug_tags,
                )
                if tok is not None and encode_sample_for_edama(aug_sample, tok, max_seq_len=max_seq_len) is None:
                    continue
                train_samples.append(aug_sample)
                added += 1
            return added

        for l_idx, sys_e, prompt_e, answer_e in matched_char_edits:
            lore_augmented_train_count += _append_lore_pair(
                f"lore_aug_{l_idx:03d}", l_idx, sys_e, prompt_e, answer_e
            )

        n_matched = len(matched_char_edits)
        if n_matched >= 2:
            # Multi-fact combinations teach recalling 2-3 facts together in a single assistant turn.
            seen_pairs: set[tuple[int, int]] = set()
            pair_seq = 0
            for i in range(n_matched):
                for delta in (1, 2):
                    j = (i + delta) % n_matched
                    if i == j or (i, j) in seen_pairs:
                        continue
                    seen_pairs.add((i, j))
                    _, sys_a, p_a, a_a = matched_char_edits[i]
                    _, _sys_b, p_b, a_b = matched_char_edits[j]
                    lore_augmented_train_count += _append_lore_pair(
                        f"lore_aug_pair_{pair_seq:03d}",
                        pair_seq,
                        sys_a,
                        f"{p_a} あと、{p_b}",
                        f"{a_a}\n{a_b}",
                    )
                    pair_seq += 1

            if n_matched >= 3:
                for i in range(n_matched):
                    j = (i + 1) % n_matched
                    k = (i + 2) % n_matched
                    _, sys_a, p_a, a_a = matched_char_edits[i]
                    _, _sys_b, p_b, a_b = matched_char_edits[j]
                    _, _sys_c, p_c, a_c = matched_char_edits[k]
                    lore_augmented_train_count += _append_lore_pair(
                        f"lore_aug_triple_{i:03d}",
                        i,
                        sys_a,
                        f"{p_a} それと、{p_b} ついでに{p_c}",
                        f"{a_a}\n{a_b}\n{a_c}",
                    )

                def _fact_prompt_for_val(idx_m: int) -> str:
                    if profile is not None and idx_m < len(profile.lore_facts):
                        return profile.lore_facts[idx_m]["prompt"]
                    return matched_char_edits[idx_m][2]

                second_pair = (2, 3) if n_matched >= 4 else (1, 2)
                val_specs = (
                    ("lore_val_0_full", (0, 1), render_profile_system_prompt(profile, 0) if profile is not None else matched_char_edits[0][1], ("lore_val",)),
                    ("lore_val_1_min", second_pair, min_sys_default, ("lore_val", "minimal_system")),
                )
                for v_id, (ia, ib), v_sys, v_tags in val_specs:
                    vp = f"{_fact_prompt_for_val(ia)} あと、{_fact_prompt_for_val(ib)}"
                    va = f"{matched_char_edits[ia][3]}\n{matched_char_edits[ib][3]}"
                    v_turns: tuple[ChatTurn, ...] = (
                        (
                            ChatTurn(role="system", content=v_sys),
                            ChatTurn(role="user", content=vp),
                            ChatTurn(role="assistant", content=va),
                        )
                        if v_sys
                        else (
                            ChatTurn(role="user", content=vp),
                            ChatTurn(role="assistant", content=va),
                        )
                    )
                    v_sample = TrainingSample(
                        sample_id=v_id,
                        source=f"lore_val:{eff_name}",
                        domain=domain,
                        turns=v_turns,
                        tags=v_tags,
                    )
                    if tok is not None and encode_sample_for_edama(v_sample, tok, max_seq_len=max_seq_len) is None:
                        continue
                    val_samples.append(v_sample)

            rng.shuffle(train_samples)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "char_train.jsonl"
    val_path = out_dir / "char_val.jsonl"
    write_jsonl_samples(train_path, train_samples)
    write_jsonl_samples(val_path, val_samples)

    steps_per_epoch = max(1, math.ceil(len(train_samples) / 4))
    has_multifact_lore = lore_augmented_train_count > 0 and len(matched_char_edits) >= 2
    if has_multifact_lore:
        epochs_rec = 5
        rec_lr = 2.5e-4
    else:
        epochs_rec = 2 if len(train_samples) < 16 else 3
        rec_lr = 1.5e-4
    rec_max_steps = max(10, min(240, steps_per_epoch * epochs_rec))
    recommended_train_args = {
        "batch_size": 1,
        "grad_accum": 4,
        "steps_per_epoch": steps_per_epoch,
        "recommended_epochs": epochs_rec,
        "max_steps": rec_max_steps,
        "eval_every": max(5, rec_max_steps // 2),
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_loops": 3,
        "lr": rec_lr,
    }

    warnings: list[str] = []
    if len(samples) < 20:
        warnings.append(
            "口調の定着には最低 30〜50 会話（推奨 100〜200 会話）を推奨します。少数データでは max_steps を抑えて過学習を防いでください。"
        )
    if missing_system_count > 0:
        warnings.append(
            f"system ターンが未設定のサンプルが {missing_system_count} 件あります。"
            "未設定のまま学習すると collator.py が既定の 'You are edama, a language model developed by Third Intelligence.' で埋めるため、--system または --profile の指定を推奨します。"
        )
    if first_person_mismatch_ids:
        warnings.append(
            f"指定した一人称「{eff_first_person}」と異なる一人称が含まれる可能性があるサンプルが {len(first_person_mismatch_ids)} 件見つかりました。"
        )
    if meta_leak_ids:
        warnings.append(
            f"AI メタ発言の可能性がある表現を含むサンプルが {len(meta_leak_ids)} 件見つかりました。"
        )

    multi_turn_count = sum(1 for s in samples if sum(1 for t in s.turns if t.role == "user") >= 2)
    thought_sample_count = sum(
        1 for s in samples if any(t.role == "assistant" and t.reasoning_content.strip() for t in s.turns)
    )
    asst_texts = [t.content for s in samples for t in s.turns if t.role == "assistant"]
    asst_lengths = [len(txt) for txt in asst_texts]
    assistant_char_stats = {
        "min_chars": min(asst_lengths) if asst_lengths else 0,
        "median_chars": int(round(statistics.median(asst_lengths))) if asst_lengths else 0,
        "max_chars": max(asst_lengths) if asst_lengths else 0,
    }

    repeated_opening_warnings: list[str] = []
    if len(samples) >= 10 and asst_texts:
        opening_counts: dict[str, int] = {}
        strip_chars = "「『（( \u3000\t\n…・."
        for txt in asst_texts:
            cleaned = txt.lstrip(strip_chars)
            if len(cleaned) >= 6:
                prefix = cleaned[:6]
                opening_counts[prefix] = opening_counts.get(prefix, 0) + 1
        for prefix, cnt in sorted(opening_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            ratio = cnt / len(asst_texts)
            if ratio > 0.30:
                msg = (
                    f"応答冒頭「{prefix}」が全アシスタント応答の {ratio:.0%}（{cnt}/{len(asst_texts)}）で重複しています。"
                    "書き出しのバリエーションを増やしてください。"
                )
                repeated_opening_warnings.append(msg)
                warnings.append(msg)

    catchphrase_overuse_warnings: list[str] = []
    if profile is not None and len(samples) >= 10:
        for fact in profile.lore_facts:
            phrase = str(fact.get("answer") or "").strip()
            if len(phrase) < 6:
                continue
            hit_count = sum(
                1
                for s in samples
                if any(t.role == "assistant" and phrase in t.content for t in s.turns)
            )
            ratio = hit_count / len(samples)
            if ratio > 0.35:
                msg = (
                    f"固定設定・口癖「{phrase}」が {ratio:.0%}（{hit_count}/{len(samples)}）の会話に出現しています。"
                    "連呼崩壊を防ぐため 15〜20% 以下に抑えることを推奨します。"
                )
                catchphrase_overuse_warnings.append(msg)
                warnings.append(msg)

    if lore_summary is not None:
        warnings.extend(lore_summary["warnings"])

    token_stats: dict[str, int] | None = None
    if token_lengths:
        token_stats = {
            "min_tokens": min(token_lengths),
            "median_tokens": int(round(statistics.median(token_lengths))),
            "max_tokens": max(token_lengths),
        }

    report: dict[str, Any] = {
        "input_files": [str(p) for p in paths],
        "domain": domain,
        "character_name": eff_name,
        "expected_first_person": eff_first_person,
        "raw_records": len(raw_records),
        "valid_before_dedup": len(raw_records) - invalid_dropped,
        "duplicates_dropped": duplicates_dropped,
        "invalid_dropped": invalid_dropped,
        "tokenizer_dropped": tokenizer_dropped,
        "total_valid": len(train_samples) + len(val_samples),
        "train_count": len(train_samples),
        "val_count": len(val_samples),
        "minimal_system_train_count": minimal_system_train_count,
        "lore_augmented_train_count": lore_augmented_train_count,
        "multi_turn_count": multi_turn_count,
        "thought_sample_count": thought_sample_count,
        "assistant_char_stats": assistant_char_stats,
        "missing_system_count": missing_system_count,
        "first_person_mismatch_ids": first_person_mismatch_ids,
        "meta_leak_ids": meta_leak_ids,
        "repeated_opening_warnings": repeated_opening_warnings,
        "catchphrase_overuse_warnings": catchphrase_overuse_warnings,
        "lore_summary": lore_summary,
        "token_stats": token_stats,
        "recommended_train_args": recommended_train_args,
        "warnings": warnings,
        "train_path": str(train_path),
        "val_path": str(val_path),
        "report_path": str(out_dir / "dataset_report.json"),
    }
    Path(report["report_path"]).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert and audit user-created character speech-style data (CSV/TSV/Markdown/JSON/JSONL) for edama LoRA training."
    )
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--character-name", default="")
    parser.add_argument("--first-person", default="")
    parser.add_argument("--system", default=None)
    parser.add_argument("--system-file", type=Path, default=None)
    parser.add_argument("--fixed-system", action="store_true")
    parser.add_argument("--override-system", action="store_true")
    parser.add_argument("--domain", choices=("rp", "novel"), default="rp")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--lore-json", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minimal-system-ratio", type=float, default=0.25)
    parser.add_argument("--no-augment-lore", action="store_true")
    args = parser.parse_args()

    profile = CharacterProfile.from_json_file(args.profile) if args.profile else None
    report = build_character_dataset(
        input_paths=args.input,
        output_dir=args.output_dir,
        profile=profile,
        character_name=args.character_name,
        first_person=args.first_person,
        system_prompt=args.system,
        system_file=args.system_file,
        fixed_system=args.fixed_system,
        override_system=args.override_system,
        domain=args.domain,
        val_ratio=args.val_ratio,
        max_seq_len=args.max_seq_len,
        tokenizer=args.tokenizer,
        lore_json_path=args.lore_json,
        seed=args.seed,
        minimal_system_ratio=args.minimal_system_ratio,
        augment_lore_to_train=not args.no_augment_lore,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
