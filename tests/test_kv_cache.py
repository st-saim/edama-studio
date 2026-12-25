from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import NemotronHConfig, NemotronHForCausalLM

from edama_ft.engram import EdamaEngramSidecar
from edama_ft.schema import ChatTurn, EngramHyperConfig
from edama_studio.compaction import EpochAnchorStore, HeuristicTokenEstimator, compact_rp_turns, estimate_turns_tokens
from edama_studio.generation import collect_chat_completion, stream_chat_events
from edama_studio.kv_cache import HybridPrefixCache, KVCacheConfig, QuantizedInt8Tensor
from edama_studio.runtime import RuntimeManager
from edama_studio.server import create_studio_server


class _CacheTok:
    def __init__(self) -> None:
        base = ["<|padding|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "\n", " "]
        chars = list(
            "systemuserassistantYouareedama"
            "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
            "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽゃゅょっー"
            "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲンヴ"
            "銀懐中時計北灯台約束秘密渡借貸預返鍵手紙私あなた雨夜星図紅茶琥珀堂蒼葉セリナ口癖真鍮場所名前一人称"
            "場面補足指示中略要点自動圧縮序中前段相手応答承知経緯続第回雑談返事外吹雪強丁寧語維持覚店古書静飲話"
            "、。！？「」『』[]():.,-/0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ…"
        )
        seen: list[str] = []
        for tok in base + chars:
            if tok not in seen:
                seen.append(tok)
        self.tokens = seen
        self.tok2id = {tok: idx for idx, tok in enumerate(seen)}
        self.pad_token_id = 0
        self.eos_token_id = 3
        self.chat_template = None

    def __len__(self) -> int:
        return len(self.tokens)

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self.tokens[int(tid)]

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.tok2id.get(tok, 1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        pos = 0
        specials = ("<|padding|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")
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

    def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if isinstance(ids, int):
            ids = [ids]
        out: list[str] = []
        for idx in ids:
            tok = self.tokens[int(idx)]
            if skip_special_tokens and tok.startswith("<|") and tok.endswith("|>"):
                continue
            out.append(tok)
        return "".join(out)

    def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = False) -> dict[str, torch.Tensor]:
        return {"input_ids": torch.tensor([self.encode(text, add_special_tokens=add_special_tokens)], dtype=torch.long)}

    def save_pretrained(self, out_dir: Path | str) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def _build_tiny_hybrid_model(vocab_size: int, seed: int = 11) -> NemotronHForCausalLM:
    cfg = NemotronHConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=5,
        layers_block_type=["mamba", "moe", "attention", "mamba", "attention"],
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
    torch.manual_seed(seed)
    model = NemotronHForCausalLM(cfg).to(dtype=torch.float32)
    # Suppress EOS on random weights so multi-token greedy decoding exercises multiple decode steps.
    with torch.no_grad():
        model.lm_head.weight[3].fill_(-25.0)
        model.lm_head.weight[1].fill_(-25.0)
    return model.eval()


def _build_active_sidecar(tok: _CacheTok, seed: int = 23) -> EdamaEngramSidecar:
    torch.manual_seed(seed)
    ecfg = EngramHyperConfig(
        tokenizer_name_or_path="tiny-cache",
        layer_ids=(1, 3),
        hidden_size=64,
        max_ngram_size=3,
        n_embed_per_ngram=16,
        n_head_per_ngram=4,
        engram_vocab_size=(128, 128),
        kernel_size=4,
        pad_id=0,
        vocab_size=len(tok),
    )
    sidecar = EdamaEngramSidecar.from_tokenizer(ecfg, tokenizer=tok, cpu_offload=False).to(dtype=torch.float32)
    with torch.no_grad():
        for layer in sidecar.layers.values():
            layer.output_scale.data.fill_(0.30)
            layer.attn_scale.data.fill_(0.25)
            nn.init.normal_(layer.uni_proj.weight, mean=0.0, std=0.04)
            nn.init.normal_(layer.short_conv.conv.weight, mean=0.0, std=0.12)
    return sidecar.eval()


def _run_greedy_turn(
    model: NemotronHForCausalLM,
    tok: _CacheTok,
    turns: list[ChatTurn],
    *,
    sidecar: EdamaEngramSidecar | None = None,
    prefix_cache: HybridPrefixCache | None = None,
    enable_thinking: bool = False,
    max_new_tokens: int = 8,
) -> dict[str, Any]:
    return collect_chat_completion(
        stream_chat_events(
            model,
            tok,
            turns,
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            sidecar=sidecar,
            prefix_cache=prefix_cache,
        )
    )


def test_engram_layer_multi_token_delta_chunk_equivalence() -> None:
    tok = _CacheTok()
    sidecar = _build_active_sidecar(tok)
    layer = sidecar.layers["1"]

    torch.manual_seed(31)
    seq_ids = torch.tensor([[tok.encode("銀の懐中時計を北の灯台で渡す約束です。")[i % 15] for i in range(19)]], dtype=torch.long)
    hidden = torch.randn(1, 19, 64, dtype=torch.float32)

    with torch.no_grad():
        full_delta = layer(hidden, seq_ids, session=None, use_session=False)

        sidecar.reset_state()
        c1 = layer(hidden[:, :6, :], seq_ids[:, :6], session=sidecar._session, use_session=True)
        snap = sidecar.clone_session()
        c2 = layer(hidden[:, 6:7, :], seq_ids[:, 6:7], session=sidecar._session, use_session=True)
        c3 = layer(hidden[:, 7:14, :], seq_ids[:, 7:14], session=sidecar._session, use_session=True)
        c4 = layer(hidden[:, 14:19, :], seq_ids[:, 14:19], session=sidecar._session, use_session=True)
        chunked_delta = torch.cat([c1, c2, c3, c4], dim=1)

        # Verify restore_session reproduces identical delta from the mid-stream checkpoint even after mutation.
        sidecar.restore_session(snap)
        r_tail = layer(hidden[:, 6:19, :], seq_ids[:, 6:19], session=sidecar._session, use_session=True)
        restored_delta = torch.cat([c1, r_tail], dim=1)

    assert torch.allclose(full_delta, chunked_delta, atol=1e-5), f"max diff {(full_delta - chunked_delta).abs().max().item()}"
    assert torch.allclose(full_delta, restored_delta, atol=1e-5), f"max diff {(full_delta - restored_delta).abs().max().item()}"


def test_multiturn_greedy_parity_without_and_with_engram_plus_retry() -> None:
    tok = _CacheTok()
    model = _build_tiny_hybrid_model(len(tok))
    sidecar = _build_active_sidecar(tok)

    turn1 = [
        ChatTurn(role="system", content="あなたは古書店の店主、蒼葉セリナです。一人称は「私」。"),
        ChatTurn(role="user", content="銀の懐中時計を預けます。"),
    ]

    # Confirm active sidecar genuinely alters greedy output relative to detached backbone.
    plain_t1 = _run_greedy_turn(model, tok, turn1, sidecar=None, prefix_cache=None)
    engram_t1 = _run_greedy_turn(model, tok, turn1, sidecar=sidecar, prefix_cache=None)
    assert (plain_t1["content"], plain_t1["reasoning_content"]) != (
        engram_t1["content"],
        engram_t1["reasoning_content"],
    ), "active Engram sidecar must influence generation logits"

    for attach_sidecar in (None, sidecar):
        cache = HybridPrefixCache(
            KVCacheConfig(
                enabled=True,
                max_slots=4,
                cpu_offload_snapshots=True,
                compress_kv_int8=False,
                prefill_chunk_tokens=7,
            )
        )

        # Turn 1
        unc_1 = _run_greedy_turn(model, tok, turn1, sidecar=attach_sidecar, prefix_cache=None)
        cac_1 = _run_greedy_turn(model, tok, turn1, sidecar=attach_sidecar, prefix_cache=cache)
        assert cac_1["content"] == unc_1["content"]
        assert cac_1["reasoning_content"] == unc_1["reasoning_content"]
        kv1 = cac_1["stats"]["kv_cache"]
        assert kv1["prefix_hit_tokens"] == 0
        assert kv1["total_misses"] == 1

        # Turn 2
        turn2 = turn1 + [
            ChatTurn(role="assistant", content="「確かに銀の懐中時計をお預かりしました。」", reasoning_content="時計を保管する"),
            ChatTurn(role="user", content="北の灯台で返してください。"),
        ]
        unc_2 = _run_greedy_turn(model, tok, turn2, sidecar=attach_sidecar, prefix_cache=None)
        cac_2 = _run_greedy_turn(model, tok, turn2, sidecar=attach_sidecar, prefix_cache=cache)
        assert cac_2["content"] == unc_2["content"]
        assert cac_2["reasoning_content"] == unc_2["reasoning_content"]
        kv2 = cac_2["stats"]["kv_cache"]
        assert kv2["prefix_hit_tokens"] > 0
        assert kv2["total_hits"] == 1

        # Turn 3
        turn3 = turn2 + [
            ChatTurn(role="assistant", content="「北の灯台でお待ちしております。」"),
            ChatTurn(role="user", content="約束の場所を覚えていますか？"),
        ]
        unc_3 = _run_greedy_turn(model, tok, turn3, sidecar=attach_sidecar, prefix_cache=None)
        cac_3 = _run_greedy_turn(model, tok, turn3, sidecar=attach_sidecar, prefix_cache=cache)
        assert cac_3["content"] == unc_3["content"]
        assert cac_3["reasoning_content"] == unc_3["reasoning_content"]
        kv3 = cac_3["stats"]["kv_cache"]
        assert kv3["prefix_hit_tokens"] > kv2["prefix_hit_tokens"]
        assert kv3["total_hits"] == 2

        # Turn 3b Retry (same stable prefix, toggling enable_thinking=True to test suffix independence)
        unc_3b = _run_greedy_turn(
            model,
            tok,
            turn3,
            sidecar=attach_sidecar,
            prefix_cache=None,
            enable_thinking=True,
        )
        cac_3b = _run_greedy_turn(
            model,
            tok,
            turn3,
            sidecar=attach_sidecar,
            prefix_cache=cache,
            enable_thinking=True,
        )
        assert cac_3b["content"] == unc_3b["content"]
        assert cac_3b["reasoning_content"] == unc_3b["reasoning_content"]
        kv3b = cac_3b["stats"]["kv_cache"]
        assert kv3b["prefix_hit_tokens"] > kv3["prefix_hit_tokens"]
        assert kv3b["prefill_new_tokens"] == 0
        assert kv3b["hit_rate"] == 1.0
        assert kv3b["total_hits"] == 3


def test_cpu_offload_int8_kv_snapshot_and_mismatched_prefix_safety() -> None:
    tok = _CacheTok()
    model = _build_tiny_hybrid_model(len(tok))

    turns_a1 = [
        ChatTurn(role="system", content="あなたは蒼葉セリナです。一人称は「私」。"),
        ChatTurn(role="user", content="雨の夜に紅茶を淹れてください。"),
    ]
    turns_a2 = turns_a1 + [
        ChatTurn(role="assistant", content="「琥珀堂の紅茶をご用意します。」"),
        ChatTurn(role="user", content="星図も見せてください。"),
    ]
    turns_other_sys = [
        ChatTurn(role="system", content="別キャラクターの設定です。"),
        ChatTurn(role="user", content="雨の夜に紅茶を淹れてください。"),
    ]

    cache_fp = HybridPrefixCache(KVCacheConfig(enabled=True, max_slots=4, cpu_offload_snapshots=True, compress_kv_int8=False))
    cache_i8 = HybridPrefixCache(KVCacheConfig(enabled=True, max_slots=4, cpu_offload_snapshots=True, compress_kv_int8=True))

    _run_greedy_turn(model, tok, turns_a1, prefix_cache=cache_fp, max_new_tokens=6)
    _run_greedy_turn(model, tok, turns_a1, prefix_cache=cache_i8, max_new_tokens=6)

    slot_fp = next(iter(cache_fp._slots.values()))
    slot_i8 = next(iter(cache_i8._slots.values()))
    assert slot_i8.cpu_bytes < slot_fp.cpu_bytes

    dyn_layers_i8 = [ly for ly in slot_i8.layers if ly.layer_class_name == "DynamicLayer"]
    ssm_layers_i8 = [ly for ly in slot_i8.layers if "LinearAttention" in ly.layer_class_name]
    assert len(dyn_layers_i8) == 2
    assert len(ssm_layers_i8) == 2
    for ly in dyn_layers_i8:
        assert isinstance(ly.attrs["keys"], QuantizedInt8Tensor)
        assert isinstance(ly.attrs["values"], QuantizedInt8Tensor)
        assert ly.attrs["keys"].qdata.dtype == torch.int8
        assert ly.attrs["keys"].qdata.device.type == "cpu"
    for ly in ssm_layers_i8:
        assert isinstance(ly.attrs["recurrent_states"][0], torch.Tensor)
        assert ly.attrs["recurrent_states"][0].dtype == torch.float32

    # Active restored cache must keep lossless floating-point DynamicLayer tensors.
    restored = cache_i8.restore_dynamic_cache(slot_i8, model.config, torch.device("cpu"))
    assert restored.layers[2].keys.dtype == torch.float32
    assert restored.layers[2].values.dtype == torch.float32

    # Mismatched system prefix must NOT reuse Mamba-2 state from turns_a1.
    miss_other = _run_greedy_turn(model, tok, turns_other_sys, prefix_cache=cache_i8, max_new_tokens=6)
    assert miss_other["stats"]["kv_cache"]["prefix_hit_tokens"] == 0

    # Continuing turns_a2 must still hit turns_a1 from the multi-slot LRU and run cleanly with int8 decompression.
    hit_a2 = _run_greedy_turn(model, tok, turns_a2, prefix_cache=cache_i8, max_new_tokens=6)
    assert hit_a2["stats"]["kv_cache"]["prefix_hit_tokens"] > 0
    assert len(hit_a2["content"]) > 0


def test_kv_cache_invalidation_on_switch_adapters_and_api_clear(tmp_path: Path) -> None:
    tok = _CacheTok()
    model = _build_tiny_hybrid_model(len(tok))
    sidecar = _build_active_sidecar(tok)
    engram_dir = tmp_path / "engram_ckpt"
    sidecar.save_pretrained(engram_dir, dtype=torch.float32)

    mgr = RuntimeManager(work_dir=tmp_path / "work_inv")
    mgr.attach_preloaded_model(model, tok, model_id="tiny-inv")
    srv = create_studio_server(mgr, host="127.0.0.1", port=0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        def _post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(
                f"{base}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            return json.loads(urllib.request.urlopen(req).read().decode("utf-8"))

        msgs1 = [
            {"role": "system", "content": "あなたは蒼葉セリナです。"},
            {"role": "user", "content": "あいうえお"},
        ]
        r1 = _post("/v1/chat/completions", {"model": "tiny-inv", "stream": False, "max_tokens": 4, "messages": msgs1})
        assert r1["usage"]["kv_cache"]["slots_used"] == 1

        msgs2 = msgs1 + [
            {"role": "assistant", "content": "かきくけこ"},
            {"role": "user", "content": "さしすせそ"},
        ]
        r2 = _post("/v1/chat/completions", {"model": "tiny-inv", "stream": False, "max_tokens": 4, "messages": msgs2})
        assert r2["usage"]["kv_cache"]["prefix_hit_tokens"] > 0
        assert mgr.get_status()["kv_cache"]["slots_used"] == 2

        # Hot-swapping adapters must invalidate all cached KV/SSM slots.
        swap_st = _post("/api/adapters", {"lora_path": "", "engram_path": str(engram_dir)})
        assert swap_st["kv_cache"]["slots_used"] == 0
        assert swap_st["kv_cache"]["total_hits"] == 0

        # Populate again, then clear via POST /api/kv-cache.
        _post("/v1/chat/completions", {"model": "tiny-inv", "stream": False, "max_tokens": 4, "messages": msgs1})
        assert mgr.get_status()["kv_cache"]["slots_used"] == 1

        clr = _post("/api/kv-cache", {"action": "clear"})
        assert clr["kv_cache"]["slots_used"] == 0

        cfg_upd = _post("/api/kv-cache", {"compress_kv_int8": True, "max_slots": 3})
        assert cfg_upd["kv_cache"]["compress_kv_int8"] is True
        assert cfg_upd["kv_cache"]["max_slots"] == 3
        assert cfg_upd["kv_cache"]["slots_used"] == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_epoch_anchored_hysteresis_zero_prefix_churn_across_consecutive_turns() -> None:
    tok = _CacheTok()
    model = _build_tiny_hybrid_model(len(tok))
    store = EpochAnchorStore(max_conversations=32)
    cache = HybridPrefixCache(KVCacheConfig(enabled=True, max_slots=4, cpu_offload_snapshots=True))

    limit = 1200
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": "あなたは古書店の店主、蒼葉セリナです。一人称は「私」。"},
        {"role": "user", "content": "銀の懐中時計を預けます。北の灯台で返してください。"},
        {"role": "assistant", "content": "「確かに銀の懐中時計をお預かりしました。北の灯台でお返しします。」"},
    ]
    for i in range(14):
        body = "雨の夜に静かな店内で紅茶を飲みながら星図を眺めている。" * 2
        msgs.append({"role": "user", "content": f"第{i}回の会話。{body}"})
        msgs.append({"role": "assistant", "content": f"第{i}回の返答。{body}"})
    msgs.append({"role": "user", "content": "約束の時計はまだありますか？"})

    # Epoch 1 creation when crossing limit=1200.
    c0 = compact_rp_turns(msgs, tok, max_input_tokens=limit, epoch_store=store)
    assert c0.stats.raw_prompt_tokens > limit
    assert c0.stats.compacted is True
    assert c0.stats.epoch_reused is False
    assert c0.stats.compacted_prompt_tokens <= int(limit * 0.80)
    evicted_anchor = c0.stats.evicted_turns
    frozen_sys = c0.turns[0].content
    frozen_prefix = list(c0.turns)

    _run_greedy_turn(model, tok, c0.turns, prefix_cache=cache, max_new_tokens=3)

    # Next 3 consecutive turns stay <= 1200 and must reuse the exact evicted boundary and frozen digest.
    prev_turns = frozen_prefix
    for step in range(1, 4):
        msgs.append({"role": "assistant", "content": f"「はい、第{step}確認でも大切に保管しています。」"})
        msgs.append({"role": "user", "content": f"ありがとう、確認その{step}です。"})
        cn = compact_rp_turns(msgs, tok, max_input_tokens=limit, epoch_store=store)
        assert cn.stats.compacted is True
        assert cn.stats.epoch_reused is True, f"step {step} failed to reuse epoch"
        assert cn.stats.evicted_turns == evicted_anchor
        assert cn.turns[0].content == frozen_sys
        assert cn.turns[: len(prev_turns)] == prev_turns
        assert cn.stats.compacted_prompt_tokens <= limit

        gen_n = _run_greedy_turn(model, tok, cn.turns, prefix_cache=cache, max_new_tokens=3)
        assert gen_n["stats"]["kv_cache"]["prefix_hit_tokens"] > 0
        prev_turns = list(cn.turns)

    # Push past limit=1200 again and verify the epoch advances cleanly.
    for j in range(8):
        pad = "外は吹雪が強まり、真鍮の時計の針が静かに進んでいる。" * 2
        msgs.append({"role": "assistant", "content": f"追加返答{j}。{pad}"})
        msgs.append({"role": "user", "content": f"追加質問{j}。{pad}"})

    c_next = compact_rp_turns(msgs, tok, max_input_tokens=limit, epoch_store=store)
    assert c_next.stats.compacted is True
    assert c_next.stats.epoch_reused is False
    assert c_next.stats.evicted_turns > evicted_anchor
    assert c_next.stats.compacted_prompt_tokens <= limit


def test_upstream_llama_server_proxy_without_local_model(tmp_path: Path) -> None:
    captured_requests: list[dict[str, Any]] = []

    class _MockLlamaHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_requests.append(body)
            if not body.get("stream", False):
                resp = {
                    "id": "chatcmpl-mock-sync",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": body.get("model", "q8-gguf"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "時計の約束を確認",
                                "content": "「銀の懐中時計は北の灯台でお返しします。」",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 2850, "completion_tokens": 18, "total_tokens": 2868},
                }
                raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            chunks = [
                {
                    "id": "chatcmpl-mock-sse",
                    "object": "chat.completion.chunk",
                    "created": 1700000001,
                    "model": body.get("model", "q8-gguf"),
                    "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "記憶照合"}, "finish_reason": None}],
                },
                {
                    "id": "chatcmpl-mock-sse",
                    "object": "chat.completion.chunk",
                    "created": 1700000001,
                    "model": body.get("model", "q8-gguf"),
                    "choices": [{"index": 0, "delta": {"content": "「北の灯台で"}, "finish_reason": None}],
                },
                {
                    "id": "chatcmpl-mock-sse",
                    "object": "chat.completion.chunk",
                    "created": 1700000001,
                    "model": body.get("model", "q8-gguf"),
                    "choices": [{"index": 0, "delta": {"content": "お待ちしています。」"}, "finish_reason": "stop"}],
                },
            ]
            for ch in chunks:
                self.wfile.write(f"data: {json.dumps(ch, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockLlamaHandler)
    mock_url = f"http://127.0.0.1:{mock_srv.server_address[1]}"
    mock_th = threading.Thread(target=mock_srv.serve_forever, daemon=True)
    mock_th.start()

    # No local PyTorch model or tokenizer is loaded into RuntimeManager.
    mgr = RuntimeManager(work_dir=tmp_path / "work_proxy")
    assert mgr.model is None and mgr.tokenizer is None
    srv = create_studio_server(mgr, host="127.0.0.1", port=0)
    studio_url = f"http://127.0.0.1:{srv.server_address[1]}"
    srv_th = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_th.start()

    try:
        def _post_json(path: str, payload: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(
                f"{studio_url}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            return json.loads(urllib.request.urlopen(req).read().decode("utf-8"))

        def _post_sse(path: str, payload: dict[str, Any]) -> list[str]:
            req = urllib.request.Request(
                f"{studio_url}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            raw = urllib.request.urlopen(req).read().decode("utf-8")
            return [ln[6:] for ln in raw.splitlines() if ln.startswith("data: ")]

        up_res = _post_json("/api/upstream", {"upstream_openai_url": f"{mock_url}/v1/"})
        assert up_res["upstream_openai_url"] == mock_url

        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "あなたは古書店の店主、蒼葉セリナです。一人称は「私」。"},
            {"role": "user", "content": "銀の懐中時計を預けます。約束として北の灯台で返してください。"},
            {"role": "assistant", "content": "<think>重要な約束</think>「確かに銀の懐中時計をお預かりしました。」"},
        ]
        for idx in range(60):
            pad = "雨の夜に静かな店内で紅茶を飲みながら古い本の話を続けている。" * 6
            msgs.append({"role": "user", "content": f"雑談{idx}。{pad}"})
            if idx == 25:
                msgs.append({"role": "system", "content": "途中の場面メモ。外は吹雪。"})
            msgs.append({"role": "assistant", "content": f"<think>思考{idx}</think>返答{idx}。{pad}"})
        msgs.append({"role": "system", "content": "一人称は必ず私を維持すること。"})
        msgs.append({"role": "user", "content": "約束の時計と場所を覚えていますか？"})

        # 1. Non-streaming /v1/chat/completions
        sync_out = _post_json(
            "/v1/chat/completions",
            {"model": "edama-q8", "stream": False, "max_tokens": 64, "messages": msgs},
        )
        assert sync_out["choices"][0]["message"]["content"] == "「銀の懐中時計は北の灯台でお返しします。」"
        assert sync_out["usage"]["compaction"]["compacted"] is True
        assert sync_out["usage"]["compaction"]["raw_prompt_tokens"] > 20000
        assert sync_out["usage"]["compaction"]["compacted_prompt_tokens"] < 4096

        req_0 = captured_requests[-1]
        assert req_0["cache_prompt"] is True
        assert req_0["id_slot"] == 0
        assert req_0["stream"] is False
        est = HeuristicTokenEstimator()
        sent_turns = [ChatTurn.from_dict(m) for m in req_0["messages"]]
        assert estimate_turns_tokens(sent_turns, est) < 4096
        assert all(m["role"] != "system" for m in req_0["messages"][1:])
        assert "<think>" not in json.dumps(req_0["messages"], ensure_ascii=False)
        assert "銀の懐中時計" in req_0["messages"][0]["content"]

        # 2. Streaming /v1/chat/completions on next turn (must also reuse Epoch-Anchored prefix!)
        msgs_t2 = msgs + [
            {"role": "assistant", "content": "「銀の懐中時計は北の灯台でお返しします。」"},
            {"role": "user", "content": "では今夜向かいます。"},
        ]
        sse_lines = _post_sse(
            "/v1/chat/completions",
            {"model": "edama-q8", "stream": True, "max_tokens": 64, "messages": msgs_t2},
        )
        assert sse_lines[-1] == "[DONE]"
        parsed_chunks = [json.loads(x) for x in sse_lines[:-1]]
        usage_chunks = [c for c in parsed_chunks if isinstance(c.get("usage"), dict)]
        assert len(usage_chunks) == 1
        assert usage_chunks[0]["usage"]["compaction"]["compacted"] is True
        assert usage_chunks[0]["usage"]["compaction"]["epoch_reused"] is True

        req_1 = captured_requests[-1]
        assert req_1["cache_prompt"] is True
        assert req_1["id_slot"] == 0
        assert req_1["stream"] is True
        assert req_1["messages"][: len(req_0["messages"])] == req_0["messages"]

        # 3. Studio native /api/rp/chat SSE relay
        rp_lines = _post_sse("/api/rp/chat", {"messages": msgs_t2, "max_tokens": 64})
        rp_evs = [json.loads(x) for x in rp_lines]
        assert any(e["type"] == "think_delta" and "記憶照合" in e["text"] for e in rp_evs)
        assert rp_evs[-1]["type"] == "done"
        assert rp_evs[-1]["content"] == "「北の灯台でお待ちしています。」"
        assert rp_evs[-1]["stats"]["compacted"] is True
        assert rp_evs[-1]["stats"]["prompt_tokens"] < 4096
    finally:
        srv.shutdown()
        srv.server_close()
        mock_srv.shutdown()
        mock_srv.server_close()
