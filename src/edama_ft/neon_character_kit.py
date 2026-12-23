from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from edama_ft.collator import encode_sample_for_edama
from edama_ft.text_utils import repair_mojibake
from edama_ft.schema import ChatTurn, TrainingSample, write_jsonl_samples

NEON_MODEL_ID = "gemini-4-neon"
VALID_THINKING_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
MAX_SOURCE_TEXT_CHARS = 24_000

SCENARIO_CATEGORIES: tuple[str, ...] = (
    "日常の挨拶と何気ない掛け合い",
    "相手の悩み相談と本音の引き出し",
    "意見の食い違いと軽い口論・ツッコミ",
    "過去の記憶や世界観・固有名詞に触れる会話",
    "小さなトラブル対応と協力",
    "季節や天候・場の空気感を描く静かなやり取り",
    "少し照れた場面や感情の揺らぎ",
    "別れ際や次の約束を残す余韻のある締め",
)

RP_BATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "conversations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "scenario": {"type": "string"},
                    "turns": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "role": {"type": "string", "enum": ["user", "assistant"]},
                                "content": {"type": "string"},
                                "inner_thought": {"type": "string"},
                            },
                            "required": ["role", "content", "inner_thought"],
                        },
                    },
                },
                "required": ["scenario", "turns"],
            },
        }
    },
    "required": ["conversations"],
}

LORE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "system": {"type": "string"},
                    "prompt": {"type": "string"},
                    "answer": {"type": "string"},
                },
                "required": ["system", "prompt", "answer"],
            },
        },
        "eval_paraphrases": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "system": {"type": "string"},
                    "prompt": {"type": "string"},
                    "answer": {"type": "string"},
                },
                "required": ["system", "prompt", "answer"],
            },
        },
        "unrelated_controls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "system": {"type": "string"},
                    "prompt": {"type": "string"},
                    "answer": {"type": "string"},
                },
                "required": ["system", "prompt", "answer"],
            },
        },
    },
    "required": ["edits", "eval_paraphrases", "unrelated_controls"],
}


@dataclass(frozen=True)
class CharacterProfile:
    name: str
    role_title: str
    first_person: str
    second_person: str
    speech_style: str
    personality: str
    worldview_and_backstory: str
    sample_dialogues: tuple[str, ...] = ()
    lore_facts: tuple[dict[str, str], ...] = ()
    prohibitions: tuple[str, ...] = ()
    source_text_path: str | None = None
    extra_notes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["sample_dialogues"] = list(self.sample_dialogues)
        data["lore_facts"] = [dict(x) for x in self.lore_facts]
        data["prohibitions"] = list(self.prohibitions)
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CharacterProfile:
        return cls(
            name=str(raw["name"]).strip(),
            role_title=str(raw.get("role_title", "")).strip(),
            first_person=str(raw.get("first_person", "私")).strip(),
            second_person=str(raw.get("second_person", "あなた")).strip(),
            speech_style=str(raw.get("speech_style", "")).strip(),
            personality=str(raw.get("personality", "")).strip(),
            worldview_and_backstory=str(raw.get("worldview_and_backstory", "")).strip(),
            sample_dialogues=tuple(str(x).strip() for x in raw.get("sample_dialogues", ()) if str(x).strip()),
            lore_facts=tuple(
                {
                    "topic": str(item.get("topic", "")).strip(),
                    "prompt": str(item.get("prompt", "")).strip(),
                    "answer": str(item.get("answer", "")).strip(),
                }
                for item in raw.get("lore_facts", ())
                if str(item.get("prompt", "")).strip() and str(item.get("answer", "")).strip()
            ),
            prohibitions=tuple(str(x).strip() for x in raw.get("prohibitions", ()) if str(x).strip()),
            source_text_path=str(raw["source_text_path"]).strip() if raw.get("source_text_path") else None,
            extra_notes=dict(raw.get("extra_notes") or {}),
        )

    @classmethod
    def from_json_file(cls, path: Path) -> CharacterProfile:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(raw)


def resolve_gemini_api_key(explicit_key: str | None = None) -> str:
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        from google.colab import userdata  # type: ignore

        secret = userdata.get("GEMINI_API_KEY")
        if secret and str(secret).strip():
            return str(secret).strip()
    except Exception:
        pass
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Set GEMINI_API_KEY in the environment or Colab Secrets. "
        "Note: gemini-4-neon requires a Gemini API paid tier (有料ティア専用)."
    )


def build_neon_client(api_key: str | None = None):
    from google import genai

    resolved = resolve_gemini_api_key(api_key)
    return genai.Client(api_key=resolved)


def _read_optional_source_excerpt(source_text_path: str | None) -> str:
    if not source_text_path:
        return ""
    path = Path(source_text_path)
    if not path.is_file():
        raise FileNotFoundError(f"source_text_path not found: {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    fixed, _ = repair_mojibake(text)
    cleaned = fixed.replace("\ufffd", "").strip()
    if len(cleaned) > MAX_SOURCE_TEXT_CHARS:
        cleaned = cleaned[:MAX_SOURCE_TEXT_CHARS]
    return cleaned


def build_shared_character_prefix(profile: CharacterProfile) -> str:
    # Keep this canonical header byte-identical across calls to hit Gemini 4's >=4096-token implicit prefix cache.
    lines = [
        "=== キャラクター公式資料（全生成リクエスト共通プレフィックス） ===",
        f"名前: {profile.name}",
        f"肩書き・役割: {profile.role_title}",
        f"一人称: {profile.first_person}",
        f"二人称: {profile.second_person}",
        f"口調・語尾: {profile.speech_style}",
        f"性格: {profile.personality}",
        f"世界観・過去設定: {profile.worldview_and_backstory}",
    ]
    if profile.sample_dialogues:
        lines.append("\n[セリフ例]")
        for i, line in enumerate(profile.sample_dialogues, start=1):
            lines.append(f"{i}. {line}")
    if profile.lore_facts:
        lines.append("\n[固定ロア設定]")
        for fact in profile.lore_facts:
            lines.append(f"- ({fact['topic']}) Q: {fact['prompt']} / A: {fact['answer']}")
    if profile.prohibitions:
        lines.append("\n[禁止事項]")
        for rule in profile.prohibitions:
            lines.append(f"- {rule}")
    excerpt = _read_optional_source_excerpt(profile.source_text_path)
    if excerpt:
        lines.append("\n[原作テキスト抜粋]")
        lines.append(excerpt)
    lines.append("=== 共通資料ここまで ===")
    return "\n".join(lines)


def render_minimal_profile_system_prompt(profile: CharacterProfile) -> str:
    if profile.role_title:
        return f"あなたは{profile.role_title}の{profile.name}として会話してください。"
    return f"あなたは{profile.name}として会話してください。"


def render_profile_system_prompt(profile: CharacterProfile, style_idx: int) -> str:
    prohib = " / ".join(profile.prohibitions) if profile.prohibitions else "メタ発言を避ける"
    if style_idx % 3 == 0:
        return (
            "あなたはロールプレイの登場人物として応答します。以下の設定を厳守し、設定外のメタ発言を避けてください。\n\n"
            f"[世界観]\n{profile.worldview_and_backstory}\n\n"
            f"[キャラクター設定]\n{profile.name}（{profile.role_title}）。{profile.personality}\n"
            f"一人称: {profile.first_person} / 二人称: {profile.second_person}\n"
            f"口調: {profile.speech_style}\n\n"
            f"[禁止事項]\n{prohib}"
        )
    if style_idx % 3 == 1:
        return (
            f"### Roleplay Character Card ({profile.name})\n"
            f"- **Role**: {profile.role_title}\n"
            f"- **Persona**: {profile.personality}\n"
            f"- **Speech**: 一人称「{profile.first_person}」、二人称「{profile.second_person}」。{profile.speech_style}\n"
            f"- **World**: {profile.worldview_and_backstory}\n"
            f"- **Constraints**: {prohib}\n\n"
            "キャラクターの一人称・口調・感情表現を維持したまま自然に演じ続けてください。"
        )
    return (
        f"次の人物になりきって対話を続けてください。\n"
        f"人物: {profile.name}（{profile.role_title}）\n"
        f"性格: {profile.personality}\n"
        f"口調: 一人称は「{profile.first_person}」、二人称は「{profile.second_person}」。{profile.speech_style}\n"
        f"背景: {profile.worldview_and_backstory}\n"
        f"注意: {prohib}"
    )


def call_neon_structured(
    client,
    prompt: str,
    schema: dict[str, Any],
    system_instruction: str,
    thinking_level: str = "medium",
    max_output_tokens: int = 8192,
) -> dict[str, Any]:
    if thinking_level not in VALID_THINKING_LEVELS:
        raise ValueError(
            f"Unsupported thinking_level={thinking_level!r}. "
            f"Valid options for {NEON_MODEL_ID}: {VALID_THINKING_LEVELS} ('minimal' is not supported)."
        )
    from google.genai import types

    # Gemini 4 Neon rejects or ignores sampling controls and does not support explicit cachedContents.
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
        response_mime_type="application/json",
        response_json_schema=schema,
        max_output_tokens=max_output_tokens,
    )
    try:
        response = client.models.generate_content(
            model=NEON_MODEL_ID,
            contents=prompt,
            config=config,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Gemini 4 Neon API call failed ({exc}). "
            f"Confirm GEMINI_API_KEY belongs to a paid tier account (gemini-4-neon is 有料ティア専用)."
        ) from exc

    raw_text = getattr(response, "text", None)
    if not raw_text or not str(raw_text).strip():
        raise RuntimeError("Gemini 4 Neon returned an empty response body.")
    return json.loads(raw_text)


def _clean_text_field(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    fixed, _ = repair_mojibake(text)
    if "\ufffd" in fixed:
        return ""
    return fixed.strip()


def _conversation_to_sample(
    raw_conv: dict[str, Any],
    profile: CharacterProfile,
    sample_id: str,
    style_idx: int,
    keep_thinking: bool,
) -> TrainingSample | None:
    raw_turns = raw_conv.get("turns") or []
    dialog_turns: list[ChatTurn] = []
    for item in raw_turns:
        role = str(item.get("role", "")).strip()
        if role not in ("user", "assistant"):
            continue
        content = _clean_text_field(item.get("content"))
        if not content:
            return None
        thought = _clean_text_field(item.get("inner_thought")) if (role == "assistant" and keep_thinking) else ""
        if dialog_turns and dialog_turns[-1].role == role:
            return None
        dialog_turns.append(ChatTurn(role=role, content=content, reasoning_content=thought))

    while dialog_turns and dialog_turns[0].role != "user":
        dialog_turns.pop(0)
    while dialog_turns and dialog_turns[-1].role != "assistant":
        dialog_turns.pop()
    if len(dialog_turns) < 2 or not any(t.role == "assistant" for t in dialog_turns):
        return None

    system_turn = ChatTurn(role="system", content=render_profile_system_prompt(profile, style_idx))
    scenario = _clean_text_field(raw_conv.get("scenario")) or "rp"
    return TrainingSample(
        sample_id=sample_id,
        source=f"gemini-4-neon:{profile.name}",
        domain="rp",
        turns=(system_turn, *dialog_turns),
        tags=(profile.name, scenario),
    )


def _validate_lore_payload(payload: dict[str, Any], profile: CharacterProfile) -> dict[str, Any]:
    default_sys = "あなたは架空世界の案内役です。設定に従って簡潔に答えてください。"

    def _clean_entries(items: Any) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for entry in items or []:
            prompt = _clean_text_field(entry.get("prompt"))
            answer = _clean_text_field(entry.get("answer"))
            sys_txt = _clean_text_field(entry.get("system")) or default_sys
            if prompt and answer:
                out.append({"system": sys_txt, "prompt": prompt, "answer": answer})
        return out

    edits = _clean_entries(payload.get("edits"))
    paraphrases = _clean_entries(payload.get("eval_paraphrases"))
    unrelated = _clean_entries(payload.get("unrelated_controls"))

    for fact in profile.lore_facts:
        if not any(e["prompt"] == fact["prompt"] for e in edits):
            edits.append({"system": default_sys, "prompt": fact["prompt"], "answer": fact["answer"]})

    if not edits:
        raise RuntimeError("No valid edit entries produced for char_lore.json.")
    if not paraphrases:
        paraphrases = [dict(edits[0])]
    if not unrelated:
        unrelated = [
            {"system": "簡潔に答えてください。", "prompt": "日本の首都はどこですか？", "answer": "東京です。"},
            {"system": "簡潔に答えてください。", "prompt": "水の化学式は何ですか？", "answer": "H2Oです。"},
        ]
    return {
        "character_name": profile.name,
        "edits": edits,
        "eval_paraphrases": paraphrases,
        "unrelated_controls": unrelated,
    }


def synthesize_character_dataset_and_lore(
    profile: CharacterProfile,
    output_dir: Path,
    client=None,
    num_samples: int = 40,
    batch_size: int = 5,
    val_ratio: float = 0.1,
    thinking_turn_ratio: float = 0.75,
    thinking_level: str = "medium",
    tokenizer=None,
    max_seq_len: int = 2048,
    seed: int = 42,
    api_key: str | None = None,
) -> dict[str, Any]:
    if num_samples < 2:
        raise ValueError(f"num_samples must be >= 2, got {num_samples}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if client is None:
        client = build_neon_client(api_key)

    output_dir.mkdir(parents=True, exist_ok=True)
    shared_prefix = build_shared_character_prefix(profile)
    rng = random.Random(seed)
    system_instruction = (
        "あなたは日本語キャラクターロールプレイ用SFT教師データを作成する高品質な脚本家です。"
        "設定の一人称・口調・性格・禁止事項を絶対に破らない自然な会話と内心をJSON形式で出力してください。"
    )

    samples: list[TrainingSample] = []
    skipped = 0
    batch_idx = 0
    max_batches = (num_samples // batch_size) + 4

    while len(samples) < num_samples and batch_idx < max_batches:
        remaining = num_samples - len(samples)
        req_count = min(batch_size, remaining)
        chosen_scenarios = [
            SCENARIO_CATEGORIES[(batch_idx * batch_size + k) % len(SCENARIO_CATEGORIES)]
            for k in range(req_count)
        ]
        scenario_list = "\n".join(f"- {s}" for s in chosen_scenarios)
        prompt = (
            f"{shared_prefix}\n\n"
            f"[生成タスク: 会話バッチ {batch_idx + 1}]\n"
            f"上記のキャラクター設定を厳守し、次のシチュエーションに沿って {req_count} 本の"
            f"マルチターン日本語ロールプレイ会話（各 2〜3 往復、user で開始し assistant で終了）を作成してください。\n"
            f"各 assistant ターンには、セリフと地の文・所作を含む content と、"
            f"キャラクター視点での短い思考・感情（一人称）を表す inner_thought を入れてください。\n"
            f"シチュエーション候補:\n{scenario_list}"
        )
        payload = call_neon_structured(
            client=client,
            prompt=prompt,
            schema=RP_BATCH_SCHEMA,
            system_instruction=system_instruction,
            thinking_level=thinking_level,
        )
        for conv in payload.get("conversations") or []:
            if len(samples) >= num_samples:
                break
            keep_thinking = rng.random() < thinking_turn_ratio
            sample = _conversation_to_sample(
                raw_conv=conv,
                profile=profile,
                sample_id=f"neon_{profile.name}_{len(samples):04d}",
                style_idx=len(samples) % 3,
                keep_thinking=keep_thinking,
            )
            if sample is None:
                skipped += 1
                continue
            if tokenizer is not None and encode_sample_for_edama(sample, tokenizer, max_seq_len=max_seq_len) is None:
                skipped += 1
                continue
            samples.append(sample)
        batch_idx += 1

    if len(samples) < 2:
        raise RuntimeError(f"Only {len(samples)} valid conversations generated (skipped={skipped}).")

    rng.shuffle(samples)
    val_count = max(1, round(len(samples) * val_ratio))
    val_samples = samples[:val_count]
    train_samples = samples[val_count:]
    train_path = output_dir / "char_train.jsonl"
    val_path = output_dir / "char_val.jsonl"
    write_jsonl_samples(train_path, train_samples)
    write_jsonl_samples(val_path, val_samples)

    lore_prompt = (
        f"{shared_prefix}\n\n"
        "[生成タスク: EngramEdit 用ロアパッチ]\n"
        "上記の固定ロア設定や口癖・固有名詞をもとに、外付け Engram メモリ編集用のデータを出力してください。\n"
        "- edits: 記憶させるべき事実・口癖の短い Q&A（簡潔で一意な回答）\n"
        "- eval_paraphrases: 同じ事実を別表現で尋ねる評価用 Q&A\n"
        "- unrelated_controls: キャラクター設定と無関係な一般知識 Q&A（2〜3件）"
    )
    lore_raw = call_neon_structured(
        client=client,
        prompt=lore_prompt,
        schema=LORE_SCHEMA,
        system_instruction=system_instruction,
        thinking_level=thinking_level,
        max_output_tokens=4096,
    )
    lore_data = _validate_lore_payload(lore_raw, profile)
    lore_path = output_dir / "char_lore.json"
    lore_path.write_text(json.dumps(lore_data, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "model": NEON_MODEL_ID,
        "thinking_level": thinking_level,
        "character_name": profile.name,
        "train_count": len(train_samples),
        "val_count": len(val_samples),
        "skipped": skipped,
        "api_batches": batch_idx,
        "shared_prefix_chars": len(shared_prefix),
        "train_path": str(train_path),
        "val_path": str(val_path),
        "lore_path": str(lore_path),
    }
    (output_dir / "synthesis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Synthesize Japanese character RP dataset and EngramEdit lore using Gemini 4 Neon (paid tier)."
    )
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--thinking-turn-ratio", type=float, default=0.75)
    parser.add_argument("--thinking-level", choices=VALID_THINKING_LEVELS, default="medium")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    profile = CharacterProfile.from_json_file(args.profile)
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=False)
    summary = synthesize_character_dataset_and_lore(
        profile=profile,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        thinking_turn_ratio=args.thinking_turn_ratio,
        thinking_level=args.thinking_level,
        tokenizer=tok,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
