from __future__ import annotations

import argparse
import gc
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from edama_ft.collator import render_prompt_for_inference
from edama_ft.device_utils import accelerator_memory_info, empty_accelerator_cache, is_mps_available
from edama_ft.engram import EdamaEngramSidecar
from edama_ft.looped_lora import detach_looped_lora, load_lora_adapter
from edama_ft.schema import ChatTurn
from edama_ft.train_lora import load_base_model

PARITY_PROBES: tuple[str, ...] = (
    "冬の終わりに、海辺の無人駅で十年ぶりに再会した二人は、濡れたホームの隅で静かに立ち止まった。",
    "「べ、別にあんたのためじゃないんだから！」と声を裏返らせながらも、彼女は傘をこちらへ傾けた。",
    "真夜中の古書店「琥珀堂」の奥で、銀縁眼鏡の店主は錆びた懐中時計をランプの光にかざした。",
)

EVAL_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "id": "novel_direct",
        "domain": "novel",
        "enable_thinking": False,
        "max_new_tokens": 384,
        "turns": [
            {
                "role": "system",
                "content": "あなたは情景描写と人物心理の機微に優れた日本の小説家です。与えられた設定や指示に従い、自然で読み応えのある日本語の小説本文を執筆してください。",
            },
            {
                "role": "user",
                "content": "冬の終わりに、海辺の無人駅で十年ぶりに再会した幼馴染二人の短い場面を一人称で書いてください。雨の匂いと錆びた券売機の描写を含め、400字程度で余韻を残してください。",
            },
        ],
    },
    {
        "id": "novel_thinking",
        "domain": "novel",
        "enable_thinking": True,
        "max_think_tokens": 640,
        "max_new_tokens": 512,
        "turns": [
            {
                "role": "system",
                "content": "あなたは文体と構成を重視する小説執筆アシスタントです。指示された視点・トーン・分量に沿って、没入感のある日本語の物語を書いてください。",
            },
            {
                "role": "user",
                "content": "時計修理屋の青年が、針のない懐中時計を差し出した謎の女性と交わす導入シーンを三人称で書いてください。静謐で少し幻想的な雰囲気にしてください。",
            },
        ],
    },
    {
        "id": "rp_tsundere",
        "domain": "rp",
        "enable_thinking": False,
        "max_new_tokens": 256,
        "turns": [
            {
                "role": "system",
                "content": "ツンデレのキャラクターとして会話してください。本当は相手のことが好きなのに素直になれず、つい冷たい態度や強がりを言ってしまいます。一人称は「私」を使ってください。",
            },
            {"role": "user", "content": "雨の中、わざわざ駅まで傘を持ってきてくれたのか？"},
            {"role": "assistant", "content": "べ、別にあんたのためじゃないわよ！　たまたま駅前で用事があって、ついでに余ってた傘を持ってきただけなんだから！"},
            {"role": "user", "content": "でも、その傘、俺が前に忘れたやつじゃないか？"},
        ],
    },
    {
        "id": "rp_multiturn_card",
        "domain": "rp",
        "enable_thinking": False,
        "max_new_tokens": 300,
        "turns": [
            {
                "role": "system",
                "content": "あなたはロールプレイの登場人物として応答します。以下の設定を厳守し、設定外のメタ発言を避けてください。\n\n[世界観]\n王都の片隅にある古書と紅茶の店「琥珀堂」。\n\n[キャラクター設定]\n蒼葉セリナ（24歳・女性）。冷静で少し皮肉屋だが、常連客を密かに気にかけている店主。一人称は「私」、口調は落ち着いた敬語混じり。\n\n[演技方針]\nトーン: 知的で温かみを秘めた雰囲気 / 形式: キャラクターの発言と行動",
            },
            {"role": "user", "content": "「今夜も遅くまで開いていたんだな。頼んでいた星図の写本、見つかったか？」"},
        ],
    },
    {
        "id": "lore_recall",
        "domain": "engram_lore",
        "enable_thinking": False,
        "max_new_tokens": 200,
        "turns": [
            {
                "role": "system",
                "content": "あなたは架空世界の案内役です。設定に従って簡潔に答えてください。",
            },
            {"role": "user", "content": "翠嵐の塔の番人セラフィナの口癖と、彼女が守っている宝珠の名前は何ですか？"},
        ],
    },
)


@torch.no_grad()
def generate_reply(
    model: torch.nn.Module,
    tokenizer,
    turns: list[ChatTurn],
    enable_thinking: bool = False,
    max_new_tokens: int = 320,
    max_think_tokens: int = 1024,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 20,
    sidecar: EdamaEngramSidecar | None = None,
) -> str:
    prompt = render_prompt_for_inference(turns, tokenizer, enable_thinking=enable_thinking)
    eos_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(im_end)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1

    def _gen_ids(input_ids: torch.Tensor, budget: int) -> torch.Tensor:
        attn_mask = torch.ones_like(input_ids, dtype=torch.long)
        if sidecar is not None:
            sidecar.eval()
            sidecar.reset_state()
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=budget,
            do_sample=temperature > 0.0,
            temperature=temperature if temperature > 0.0 else None,
            top_p=top_p if temperature > 0.0 else None,
            top_k=top_k if temperature > 0.0 else None,
            eos_token_id=eos_ids or None,
            pad_token_id=pad_id,
            use_cache=True,
        )
        return out[0, input_ids.shape[1] :]

    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    ctx = sidecar.attach(model) if sidecar is not None else nullcontext()
    with ctx:
        if enable_thinking:
            phase1_ids = _gen_ids(prompt_ids, max_think_tokens + max_new_tokens)
            phase1_text = tokenizer.decode(phase1_ids, skip_special_tokens=False).replace("<|im_end|>", "")
            if "</think>" in phase1_text:
                return phase1_text.strip()
            close_ids = torch.tensor(
                tokenizer.encode("\n</think>\n\n", add_special_tokens=False),
                dtype=torch.long,
                device=model.device,
            )
            phase2_in = torch.cat([prompt_ids, phase1_ids.unsqueeze(0), close_ids.unsqueeze(0)], dim=1)
            phase2_ids = _gen_ids(phase2_in, max_new_tokens)
            phase2_text = tokenizer.decode(phase2_ids, skip_special_tokens=False).replace("<|im_end|>", "")
            return (phase1_text + "\n</think>\n\n" + phase2_text).strip()
        gen_ids = _gen_ids(prompt_ids, max_new_tokens)
        return tokenizer.decode(gen_ids, skip_special_tokens=False).replace("<|im_end|>", "").strip()


def _eval_prompts_on_model(
    label: str,
    model: torch.nn.Module,
    tokenizer,
    sidecar: EdamaEngramSidecar | None = None,
) -> dict[str, str]:
    out: dict[str, str] = {}
    for idx, item in enumerate(EVAL_PROMPTS):
        torch.manual_seed(2026 + idx)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(2026 + idx)
        elif is_mps_available() and hasattr(torch.mps, "manual_seed"):
            torch.mps.manual_seed(2026 + idx)
        turns = [ChatTurn.from_dict(t) for t in item["turns"]]
        text = generate_reply(
            model,
            tokenizer,
            turns,
            enable_thinking=item["enable_thinking"],
            max_new_tokens=item["max_new_tokens"],
            max_think_tokens=item.get("max_think_tokens", 1024),
            temperature=0.7,
            sidecar=sidecar,
        )
        out[item["id"]] = text
        print(f"[{label}:{item['id']}] len={len(text)} chars", flush=True)
    return out


@torch.no_grad()
def _collect_probe_logits(model: torch.nn.Module, tokenizer) -> list[torch.Tensor]:
    collected: list[torch.Tensor] = []
    for text in PARITY_PROBES:
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        logits = model(input_ids=ids, use_cache=False).logits.float().cpu()
        collected.append(logits)
    return collected


def _release_model_hooks(model: torch.nn.Module) -> None:
    try:
        from accelerate.hooks import remove_hook_from_submodules

        remove_hook_from_submodules(model)
    except Exception:
        pass


def _eval_base_and_loras(
    base_model: str,
    novel_lora: str | None,
    rp_lora: str | None,
    tokenizer,
    low_vram: bool = False,
    vram_budget_gib: float | None = None,
) -> tuple[dict[str, dict[str, str]], list[torch.Tensor] | None]:
    results: dict[str, dict[str, str]] = {}
    peft_novel_logits: list[torch.Tensor] | None = None
    base = load_base_model(
        base_model,
        device_index=0,
        low_vram=low_vram,
        vram_budget_gib=vram_budget_gib,
    )
    base.eval()
    results["base"] = _eval_prompts_on_model("base", base, tokenizer)
    if novel_lora:
        m_novel = load_lora_adapter(base, novel_lora)
        m_novel.eval()
        peft_novel_logits = _collect_probe_logits(m_novel, tokenizer)
        results["base_plus_novel_lora"] = _eval_prompts_on_model("base_plus_novel_lora", m_novel, tokenizer)
        detach_looped_lora(m_novel)
        base = m_novel.unload()
        del m_novel
        empty_accelerator_cache()
    if rp_lora:
        m_rp = load_lora_adapter(base, rp_lora)
        m_rp.eval()
        results["base_plus_rp_lora"] = _eval_prompts_on_model("base_plus_rp_lora", m_rp, tokenizer)
        detach_looped_lora(m_rp)
        base = m_rp.unload()
        del m_rp
    _release_model_hooks(base)
    del base
    return results, peft_novel_logits


def _eval_merged_variant(
    label: str,
    model_path: str,
    tokenizer,
    engram_dir: str | None = None,
    engram_cpu_offload: bool = False,
    parity_ref: list[torch.Tensor] | None = None,
    low_vram: bool = False,
    vram_budget_gib: float | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, float]]:
    out: dict[str, dict[str, str]] = {}
    parity: dict[str, float] = {}
    model = load_base_model(
        model_path,
        device_index=0,
        low_vram=low_vram,
        vram_budget_gib=vram_budget_gib,
    )
    model.eval()
    if parity_ref is not None:
        merged_logits = _collect_probe_logits(model, tokenizer)
        max_diffs = [float((a - b).abs().max().item()) for a, b in zip(parity_ref, merged_logits)]
        mean_diffs = [float((a - b).abs().mean().item()) for a, b in zip(parity_ref, merged_logits)]
        parity["novel_peft_vs_merged_max_logit_diff"] = max(max_diffs)
        parity["novel_peft_vs_merged_mean_logit_diff"] = sum(mean_diffs) / len(mean_diffs)
    out[label] = _eval_prompts_on_model(label, model, tokenizer)
    if engram_dir:
        sidecar = EdamaEngramSidecar.from_pretrained(engram_dir, cpu_offload=engram_cpu_offload)
        sidecar.move_to_device(next(model.parameters()).device, dtype=torch.bfloat16)
        out[f"{label}_plus_engram"] = _eval_prompts_on_model(f"{label}_plus_engram", model, tokenizer, sidecar=sidecar)
        del sidecar
    _release_model_hooks(model)
    del model
    return out, parity


def _flush_vram(tag: str) -> None:
    gc.collect()
    gc.collect()
    empty_accelerator_cache()
    mem = accelerator_memory_info()
    if mem.get("available"):
        print(f"[vram] after {tag}: free={mem['free_gib']:.2f} GiB", flush=True)


def run_compare_suite(
    base_model: str,
    novel_lora: str | None,
    novel_merged: str | None,
    rp_lora: str | None,
    rp_merged: str | None,
    engram_dir: str | None,
    engram_cpu_offload: bool,
    output_dir: Path,
    low_vram: bool = False,
    vram_budget_gib: float | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)

    results, peft_novel_logits = _eval_base_and_loras(
        base_model,
        novel_lora,
        rp_lora,
        tokenizer,
        low_vram=low_vram,
        vram_budget_gib=vram_budget_gib,
    )
    _flush_vram("base_and_loras")

    parity: dict[str, float] = {}
    if novel_merged:
        nm_res, nm_parity = _eval_merged_variant(
            "novel_merged",
            novel_merged,
            tokenizer,
            parity_ref=peft_novel_logits,
            low_vram=low_vram,
            vram_budget_gib=vram_budget_gib,
        )
        results.update(nm_res)
        parity.update(nm_parity)
        _flush_vram("novel_merged")

    if rp_merged:
        rm_res, _ = _eval_merged_variant(
            "rp_merged",
            rp_merged,
            tokenizer,
            engram_dir=engram_dir,
            engram_cpu_offload=engram_cpu_offload,
            low_vram=low_vram,
            vram_budget_gib=vram_budget_gib,
        )
        results.update(rm_res)
        _flush_vram("rp_merged")

    payload = {"parity": parity, "results": results}
    (output_dir / "eval_comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_lines = ["# edama-petit-0.1-31b-a3b Evaluation Comparison", ""]
    if parity:
        md_lines.append("## PEFT vs Streaming Merged Parity (Full Sequence, 3 Probes)")
        for k, v in parity.items():
            md_lines.append(f"- `{k}`: `{v:.6f}`")
        md_lines.append("")
    for item in EVAL_PROMPTS:
        pid = item["id"]
        md_lines.append(f"## Prompt: `{pid}` ({item['domain']}, thinking={item['enable_thinking']})")
        md_lines.append(f"> {item['turns'][-1]['content']}")
        md_lines.append("")
        for label, out_map in results.items():
            md_lines.append(f"### {label}")
            md_lines.append("```text")
            md_lines.append(out_map.get(pid, ""))
            md_lines.append("```")
            md_lines.append("")
    (output_dir / "eval_samples.md").write_text("\n".join(md_lines), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run inference or comparison suite on edama models.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--lora")
    parser.add_argument("--engram")
    parser.add_argument("--engram-cpu-offload", action="store_true")
    parser.add_argument("--system", default="")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--compare-suite", action="store_true")
    parser.add_argument("--novel-lora")
    parser.add_argument("--novel-merged")
    parser.add_argument("--rp-lora")
    parser.add_argument("--rp-merged")
    parser.add_argument("--low-vram", action="store_true")
    parser.add_argument("--vram-budget-gib", type=float, default=None)
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    if args.compare_suite:
        payload = run_compare_suite(
            base_model=args.model,
            novel_lora=args.novel_lora,
            novel_merged=args.novel_merged,
            rp_lora=args.rp_lora,
            rp_merged=args.rp_merged,
            engram_dir=args.engram,
            engram_cpu_offload=args.engram_cpu_offload,
            output_dir=args.report_dir,
            low_vram=args.low_vram,
            vram_budget_gib=args.vram_budget_gib,
        )
        print(json.dumps(payload["parity"], ensure_ascii=False, indent=2))
        return 0

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    model = load_base_model(
        args.model,
        device_index=0,
        low_vram=args.low_vram,
        vram_budget_gib=args.vram_budget_gib,
    )
    if args.lora:
        model = load_lora_adapter(model, args.lora)
    model.eval()
    sidecar = None
    if args.engram:
        sidecar = EdamaEngramSidecar.from_pretrained(args.engram, cpu_offload=args.engram_cpu_offload)
        sidecar.move_to_device(next(model.parameters()).device, dtype=torch.bfloat16)
    turns = []
    if args.system:
        turns.append(ChatTurn(role="system", content=args.system))
    turns.append(ChatTurn(role="user", content=args.prompt))
    reply = generate_reply(
        model,
        tokenizer,
        turns,
        enable_thinking=args.thinking,
        max_new_tokens=args.max_new_tokens,
        sidecar=sidecar,
    )
    print(reply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
