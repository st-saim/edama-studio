from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import torch
from transformers import NemotronHConfig, NemotronHForCausalLM

from edama_studio.compaction import (
    EpochAnchorStore,
    HeuristicTokenEstimator,
    compact_novel_turns,
    compact_rp_turns,
    estimate_turns_tokens,
    normalize_incoming_messages,
)
from edama_studio.runtime import RuntimeManager
from edama_studio.server import create_studio_server


class _CompTok:
    def __init__(self) -> None:
        base = ["<|padding|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "\n", " "]
        chars = list(
            "systemuserassistantYouareedama"
            "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
            "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽゃゅょっーアイウエオカキクケコサシスセソタチツテト"
            "ナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲンヴ銀懐中時計北灯台約束秘密渡借貸預返鍵手紙"
            "私あなた雨夜星図紅茶琥珀堂蒼葉セリナ口癖真鍮場所名前一人称場面補足指示中略要点自動圧縮序中前段"
            "相手応答承知経緯続、。！？「」『』[]():.,-/0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ…"
        )
        seen: list[str] = []
        for t in base + chars:
            if t not in seen:
                seen.append(t)
        self.tokens = seen
        self.tok2id = {t: i for i, t in enumerate(seen)}
        self.pad_token_id = 0
        self.eos_token_id = 3
        self.chat_template = None

    def __len__(self) -> int:
        return len(self.tokens)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.tok2id.get(tok, 1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        pos = 0
        specials = ["<|padding|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        while pos < len(text):
            matched = None
            for sp in specials:
                if text.startswith(sp, pos):
                    matched = sp
                    break
            if matched is not None:
                ids.append(self.tok2id[matched])
                pos += len(matched)
                continue
            ids.append(self.tok2id.get(text[pos], 1))
            pos += 1
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if isinstance(ids, int):
            ids = [ids]
        return "".join(self.tokens[int(i)] for i in ids)

    def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = False):
        return {"input_ids": torch.tensor([self.encode(text, add_special_tokens=add_special_tokens)], dtype=torch.long)}


def _tiny_model(vocab_size: int) -> NemotronHForCausalLM:
    cfg = NemotronHConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        layers_block_type=["mamba", "moe", "attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mamba_num_heads=4,
        mamba_head_dim=32,
        n_groups=2,
        ssm_state_size=16,
        expand=2,
        chunk_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=128,
        n_shared_experts=1,
        mlp_hidden_act="relu2",
        experts_implementation="eager",
    )
    torch.manual_seed(5)
    return NemotronHForCausalLM(cfg).to(dtype=torch.float32)


def test_rp_compaction_22k_preserves_early_facts_author_note_and_strips_think() -> None:
    tok = _CompTok()
    msgs: list[dict] = [
        {"role": "system", "content": "あなたは古書店の店主、蒼葉セリナです。一人称は「私」。落ち着いた敬語で話してください。"},
        {"role": "user", "content": [{"type": "text", "text": "銀の懐中時計を預けます。約束として北の灯台で返してください。"}]},
        {"role": "assistant", "content": "<think>大事な約束を記憶する</think>\n「確かに銀の懐中時計をお預かりしました。北の灯台でお返しします」"},
    ]
    for i in range(60):
        filler = "雨の匂いがする店内で、静かに紅茶を飲みながら古い本の話を続けている。" * 5
        msgs.append({"role": "user", "content": f"第{i}回のおしゃべり。{filler}"})
        if i == 20:
            msgs.append({"role": "system", "content": "途中の場面メモ。外は吹雪が強まった。"})
        if i == 40:
            msgs.append({"role": "assistant", "content": "<think>閉じていない思考ログが長々と続いてしまった状態"})
        else:
            msgs.append({"role": "assistant", "content": f"「第{i}回のお返事です。」{filler}"})
    # SillyTavern Author's Note near tail.
    msgs.append({"role": "system", "content": "必ず一人称「私」を維持して丁寧語で返すこと。"})
    msgs.append({"role": "user", "content": "約束していた時計と、待ち合わせの場所を覚えていますか？"})

    res = compact_rp_turns(msgs, tok, max_input_tokens=4096, mode="extractive")
    assert res.stats.raw_prompt_tokens > 20000, f"expected >20k tokens, got {res.stats.raw_prompt_tokens}"
    assert res.stats.compacted is True
    assert res.stats.compacted_prompt_tokens <= 4096
    assert res.stats.stripped_think_count >= 2
    assert res.stats.folded_mid_system_count == 2
    assert res.turns[0].role == "system"
    assert all(t.role != "system" for t in res.turns[1:]), "no mid-conversation system turns may remain"
    sys_content = res.turns[0].content
    assert "銀の懐中時計" in sys_content, "early key item must survive in extractive digest"
    assert "北の灯台" in sys_content, "early key location must survive in extractive digest"
    assert "必ず一人称「私」を維持" in sys_content, "tail Author's Note must stay protected in system"
    assert "<think>" not in " ".join(t.content for t in res.turns[1:])
    assert res.turns[-1].content == "約束していた時計と、待ち合わせの場所を覚えていますか？"
    assert estimate_turns_tokens(res.turns, tok) <= 4096


def test_normalize_handles_developer_and_list_content() -> None:
    turns, stripped, folded = normalize_incoming_messages(
        [
            {"role": "developer", "content": [{"type": "text", "text": "一人称は「私」。"}]},
            {"role": "user", "content": [{"type": "text", "text": "こんばんは"}]},
            {"role": "assistant", "content": "<think>内心</think>こんばんは。"},
        ]
    )
    assert turns[0].role == "system" and turns[0].content == "一人称は「私」。"
    assert turns[1].role == "user" and turns[1].content == "こんばんは"
    assert turns[2].role == "assistant" and turns[2].content == "こんばんは。"
    assert stripped == 1
    assert folded == 0


def test_system_card_12k_head_tail_trim() -> None:
    tok = _CompTok()
    head = "あなたは銀狼騎士団の団長ヴァレリア。一人称は「私」。毅然とした口調。"
    middle = ("世界設定の細かな年表と王家の系譜の説明が延々と続いている。" * 450)
    tail = "重要な制約。必ず「セリフ」と仕草で応答し、メタ発言を出さないこと。"
    msgs = [
        {"role": "system", "content": f"{head}\n{middle}\n{tail}"},
        {"role": "user", "content": "おはようございます。"},
    ]
    res = compact_rp_turns(msgs, tok, max_input_tokens=4096, mode="extractive")
    assert res.stats.raw_prompt_tokens > 12000
    assert res.stats.compacted_prompt_tokens <= 4096
    assert res.stats.system_trimmed is True
    assert "ヴァレリア" in res.turns[0].content
    assert "メタ発言を出さないこと" in res.turns[0].content
    assert "...(中略)..." in res.turns[0].content


def test_novel_compaction_15k_keeps_tail_and_early_digest() -> None:
    tok = _CompTok()
    ch1 = "港町の時計屋で、青年は銀の懐中時計を蒼葉セリナから預かった。北の灯台で必ず返すと約束した。"
    middle = [("雨の降る夜に街灯の下を歩きながら、古い石畳と潮風を感じていた。" * 100) for _ in range(5)]
    last = "最後の扉がゆっくりと開き、潮の匂いが部屋いっぱいに広がった。"
    res = compact_novel_turns("あなたは日本の小説家です。", [ch1, *middle, last], "続きを書いてください。", tok, max_input_tokens=6144)
    assert res.stats.raw_prompt_tokens > 14000
    assert res.stats.compacted is True
    assert res.stats.compacted_prompt_tokens <= 6144
    user_body = res.turns[-1].content
    assert "銀の懐中時計" in user_body
    assert "最後の扉がゆっくりと開き" in user_body


def test_http_e2e_compaction_endpoints(tmp_path: Path) -> None:
    tok = _CompTok()
    model = _tiny_model(len(tok))
    mgr = RuntimeManager(work_dir=tmp_path / "work_comp")
    mgr.attach_preloaded_model(model, tok, model_id="tiny-comp")
    srv = create_studio_server(mgr, host="127.0.0.1", port=0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        def _post(path: str, payload: dict) -> dict:
            req = urllib.request.Request(
                f"{base}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            return json.loads(urllib.request.urlopen(req).read().decode("utf-8"))

        cfg_res = _post("/api/compaction", {"mode": "extractive", "rp_max_input_tokens": 4096})
        assert cfg_res["compaction"]["rp_max_input_tokens"] == 4096

        msgs = [
            {"role": "system", "content": "あなたは蒼葉セリナです。一人称は「私」。"},
            {"role": "user", "content": "銀の懐中時計を預けて、北の灯台で会う約束をした。"},
            {"role": "assistant", "content": "「分かりました。銀の懐中時計は確かに預かりました。」"},
        ]
        for i in range(55):
            pad = "雨の夜、紅茶を飲みながら静かに話をしている。" * 8
            msgs.append({"role": "user", "content": f"雑談{i}。{pad}"})
            msgs.append({"role": "assistant", "content": f"返事{i}。{pad}"})
        msgs.append({"role": "system", "content": "Author Note: 一人称は私。"})
        msgs.append({"role": "user", "content": "時計の約束を覚えていますか？"})

        oai = _post("/v1/chat/completions", {"model": "tiny-comp", "stream": False, "max_tokens": 4, "messages": msgs})
        comp = oai["usage"]["compaction"]
        assert comp["compacted"] is True
        assert comp["raw_prompt_tokens"] > 20000
        assert oai["usage"]["prompt_tokens"] <= 4096

        llm_comp = _post("/api/rp/compact", {"messages": msgs[:12], "keep_recent_turns": 4})
        assert "messages" in llm_comp and len(llm_comp["messages"]) >= 4
        assert "stats" in llm_comp

        req_sse = urllib.request.Request(
            f"{base}/api/rp/chat",
            data=json.dumps({"messages": msgs, "max_tokens": 4}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        raw_sse = urllib.request.urlopen(req_sse).read().decode("utf-8")
        evs = [json.loads(ln[6:]) for ln in raw_sse.splitlines() if ln.startswith("data: ")]
        done = [e for e in evs if e.get("type") == "done"][-1]
        assert done["stats"]["compacted"] is True
        assert done["stats"]["prompt_tokens"] <= 4096
    finally:
        srv.shutdown()
        srv.server_close()


def test_heuristic_estimator_and_epoch_store_lru() -> None:
    store = EpochAnchorStore(max_conversations=2)
    msgs_a = [
        {"role": "system", "content": "あなたは蒼葉セリナです。"},
        {"role": "user", "content": "銀の懐中時計を北の灯台で返してください。"},
    ]
    for i in range(40):
        pad = "雨の夜に静かな古書店で紅茶を飲みながら話をしている。" * 4
        msgs_a.append({"role": "assistant", "content": f"返答{i}。{pad}"})
        msgs_a.append({"role": "user", "content": f"質問{i}。{pad}"})

    r1 = compact_rp_turns(msgs_a, None, max_input_tokens=2048, epoch_store=store)
    assert r1.stats.compacted is True
    assert r1.stats.compacted_prompt_tokens <= 2048
    assert r1.stats.epoch_reused is False

    msgs_a2 = msgs_a + [
        {"role": "assistant", "content": "承知しました。"},
        {"role": "user", "content": "よろしくお願いします。"},
    ]
    r2 = compact_rp_turns(msgs_a2, None, max_input_tokens=2048, epoch_store=store)
    assert r2.stats.epoch_reused is True
    assert r2.stats.evicted_turns == r1.stats.evicted_turns
    assert len(HeuristicTokenEstimator().encode("こんばんは <|im_start|>assistant\n")) >= 6

