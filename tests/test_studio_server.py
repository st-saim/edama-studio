from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import torch
from transformers import NemotronHConfig, NemotronHForCausalLM

from edama_ft.engram import EdamaEngramSidecar
from edama_ft.schema import EngramHyperConfig
from edama_studio.generation import ThinkContentSplitter
from edama_studio.runtime import RuntimeManager
from edama_studio.server import create_studio_server


class _TinyTok:
    def __init__(self) -> None:
        base = ["<|padding|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "\n", " "]
        chars = list(
            "systemuserassistantYouareedama"
            "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
            "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽゃゅょっー"
            "私あなた雨夜星図紅茶琥珀堂東京日本水化学式H2O蒼葉セリナ口癖真鍮星辰儀、。！？「」『』0123456789"
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ:.,()-/"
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

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self.tokens[tid]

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
        out = []
        for i in ids:
            t = self.tokens[int(i)]
            if skip_special_tokens and t.startswith("<|") and t.endswith("|>"):
                continue
            out.append(t)
        return "".join(out)

    def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = False):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def save_pretrained(self, out_dir) -> None:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def _tiny_model(vocab_size: int) -> NemotronHForCausalLM:
    cfg = NemotronHConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=5,
        layers_block_type=["mamba", "moe", "attention", "moe", "moe"],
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
    torch.manual_seed(17)
    return NemotronHForCausalLM(cfg).to(dtype=torch.float32)


def test_think_content_splitter_boundaries() -> None:
    sp = ThinkContentSplitter(start_in_think=True)
    evs = []
    for ch in ("プロット", "案</th", "ink>\n\n", "本文で", "す。<|im_", "end|>"):
        evs.extend(sp.feed(ch))
    evs.extend(sp.flush())
    think = "".join(t for k, t in evs if k == "think_delta")
    content = "".join(t for k, t in evs if k == "content_delta")
    assert think == "プロット案"
    assert content == "本文です。"


def test_studio_server_end_to_end(tmp_path: Path) -> None:
    tok = _TinyTok()
    model = _tiny_model(len(tok))
    ecfg = EngramHyperConfig(
        tokenizer_name_or_path="tiny",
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
    sidecar = EdamaEngramSidecar.from_tokenizer(ecfg, tokenizer=tok, cpu_offload=False)
    base_engram_dir = tmp_path / "base_engram"
    sidecar.save_pretrained(base_engram_dir, dtype=torch.float32)

    mgr = RuntimeManager(work_dir=tmp_path / "studio_work")
    mgr.attach_preloaded_model(model, tok, model_id="tiny-edama", sidecar=sidecar, engram_path=str(base_engram_dir))
    srv = create_studio_server(mgr, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "Edama Studio" in html

        howto = urllib.request.urlopen(f"{base}/api/docs/AI_AGENT_HOWTO_JA.md").read().decode("utf-8")
        assert "ラウンド 1" in howto

        status = json.loads(urllib.request.urlopen(f"{base}/api/status").read().decode("utf-8"))
        assert status["state"] == "ready"
        assert len(status["layer_map"]) == 5
        assert status["layer_map"][1]["engram_hook"] is True

        presets = json.loads(urllib.request.urlopen(f"{base}/api/presets").read().decode("utf-8"))
        assert len(presets["models"]) == 10
        assert {
            "rp-ternary-abliterated",
            "novel-bf16-abliterated",
            "rp-gguf-abliterated",
            "novel-gguf-abliterated",
        } <= {m["id"] for m in presets["models"]}

        def _post_json(path: str, payload: dict) -> dict:
            req = urllib.request.Request(
                f"{base}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            return json.loads(urllib.request.urlopen(req).read().decode("utf-8"))

        def _post_sse(path: str, payload: dict) -> list[str]:
            req = urllib.request.Request(
                f"{base}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            raw = urllib.request.urlopen(req).read().decode("utf-8")
            return [ln[6:] for ln in raw.splitlines() if ln.startswith("data: ")]

        oai_models = json.loads(urllib.request.urlopen(f"{base}/v1/models").read().decode("utf-8"))
        assert any(m["id"] == "tiny-edama" for m in oai_models["data"])

        oai_sync = _post_json(
            "/v1/chat/completions",
            {
                "model": "tiny-edama",
                "stream": False,
                "max_tokens": 6,
                "messages": [{"role": "user", "content": "あいう"}],
            },
        )
        assert oai_sync["object"] == "chat.completion"
        assert oai_sync["choices"][0]["message"]["role"] == "assistant"
        assert oai_sync["usage"]["completion_tokens"] >= 1

        oai_sse = _post_sse(
            "/v1/chat/completions",
            {
                "model": "tiny-edama",
                "stream": True,
                "max_tokens": 6,
                "messages": [{"role": "user", "content": "あいう"}],
            },
        )
        assert oai_sse[-1] == "[DONE]"
        assert json.loads(oai_sse[0])["object"] == "chat.completion.chunk"

        novel_sse = _post_sse(
            "/api/novel/write",
            {
                "system": "私",
                "prompt": "雨の夜",
                "plot": "構成案",
                "previous_chapters": ["前の文章"],
                "max_tokens": 6,
                "repetition_penalty": 1.08,
            },
        )
        assert json.loads(novel_sse[-1])["type"] == "done"

        edit_res = _post_json(
            "/api/rp/engram-edit",
            {
                "base_engram_dir": str(base_engram_dir),
                "output_name": "test_char_engram",
                "steps": 4,
                "lr": 0.05,
                "lambda_anchor": 0.1,
                "lore_data": {
                    "edits": [{"system": "私", "prompt": "口癖", "answer": "東京"}],
                    "eval_paraphrases": [{"system": "私", "prompt": "口癖", "answer": "東京"}],
                    "unrelated_controls": [{"system": "一般", "prompt": "日本", "answer": "東京"}],
                },
            },
        )
        assert Path(edit_res["output_dir"]).is_dir()
        assert "best_step" in edit_res["report"]
        assert "rolled_back" in edit_res["report"]

        # Hot-swap back to base_engram_dir without reloading model
        swap_res = _post_json("/api/adapters", {"lora_path": "", "engram_path": str(base_engram_dir)})
        assert swap_res["engram_path"] == str(base_engram_dir)

        examples_dir = Path(__file__).resolve().parents[1] / "examples"
        imp_res = _post_json(
            "/api/characters/import",
            {
                "slug": "selina_test",
                "files": [
                    {
                        "name": "character_profile_template.json",
                        "content": (examples_dir / "character_profile_template.json").read_text(encoding="utf-8"),
                    },
                    {
                        "name": "sample_character_dialogues.csv",
                        "content": (examples_dir / "sample_character_dialogues.csv").read_text(encoding="utf-8"),
                    },
                ],
            },
        )
        assert imp_res["dataset_report"]["train_count"] >= 1
        assert any(c["slug"] == "selina_test" for c in imp_res["characters"])
    finally:
        srv.shutdown()
        srv.server_close()


def test_is_prime_and_engram_self_healing_offload() -> None:
    from edama_ft.engram import _find_next_prime, _is_prime
    from edama_studio import cpu_moe, server

    def _trial_is_prime(n: int) -> bool:
        if n < 2:
            return False
        if n in (2, 3):
            return True
        if n % 2 == 0 or n % 3 == 0:
            return False
        d = 5
        while d * d <= n:
            if n % d == 0 or n % (d + 2) == 0:
                return False
            d += 6
        return True

    for n in range(0, 5001):
        assert _is_prime(n) == _trial_is_prime(n), f"primality mismatch at {n}"
    assert _find_next_prime(131071, set()) == 131101

    tok = _TinyTok()
    ecfg = EngramHyperConfig(
        tokenizer_name_or_path="tiny",
        layer_ids=(1,),
        hidden_size=64,
        max_ngram_size=3,
        n_embed_per_ngram=16,
        n_head_per_ngram=4,
        engram_vocab_size=(128, 128),
        kernel_size=4,
        pad_id=0,
        vocab_size=len(tok),
    )
    sidecar = EdamaEngramSidecar.from_tokenizer(ecfg, tokenizer=tok, cpu_offload=True)
    # Call forward without move_to_device; verifies self-healing device alignment works.
    hidden = torch.randn(1, 3, 64, dtype=torch.float32)
    raw_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out = sidecar.layers["1"](hidden, raw_ids, session=None, use_session=False)
    assert out.shape == hidden.shape
    assert sidecar.layers["1"].multi_head_embedding.embedding.weight.device.type == "cpu"

    if torch.cuda.is_available():
        sidecar_cuda = EdamaEngramSidecar.from_tokenizer(ecfg, tokenizer=tok, cpu_offload=True)
        h_cuda = hidden.to("cuda:0")
        ids_cuda = raw_ids.to("cuda:0")
        out_cuda = sidecar_cuda.layers["1"](h_cuda, ids_cuda, session=None, use_session=False)
        assert out_cuda.device.type == "cuda"
        assert sidecar_cuda.layers["1"].multi_head_embedding.embedding.weight.device.type == "cpu"

    pkg_dir = Path(server.__file__).resolve().parent
    assert (pkg_dir / "csrc" / "edama_cpu_moe.cpp").is_file()
    assert cpu_moe._CSRC_PATH == (pkg_dir / "csrc" / "edama_cpu_moe.cpp")
    for doc_name, doc_path in server._DOCS_ALLOWLIST.items():
        assert doc_path == (pkg_dir / "docs" / doc_name)
        assert doc_path.is_file()


def test_community_fixes_kernel_guard_optional_lore_autodetect_and_sse_error(tmp_path: Path, monkeypatch) -> None:
    import shutil
    import sys

    from edama_ft import character_dataset, train_lora

    # 1. Windows and missing-compiler Triton kernel guards must fall back cleanly instead of raising.
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "is_available", lambda: True)
        m.setattr(sys, "platform", "win32")
        assert train_lora.activate_hub_mamba_kernels() == {}

        m.setattr(sys, "platform", "linux")
        m.setattr(shutil, "which", lambda _name: None)
        assert train_lora.activate_hub_mamba_kernels() == {}

    # 2. Minimal {"edits": [...]} lore JSON must validate and auto-fill probes/controls.
    minimal_lore = {"edits": [{"prompt": "ご主人様の呼び方は？", "answer": "坊ちゃまとお呼びします。"}]}
    check = character_dataset.validate_lore_data(minimal_lore)
    assert check["valid"] is True
    assert check["num_edits"] == 1
    assert check["num_eval_paraphrases"] == 1
    assert check["num_unrelated_controls"] == 2

    # 3. Auto-detect bundled adapters/edama-rp-engram from resolved_model_dir and recover after SSE error.
    tok = _TinyTok()
    model = _tiny_model(len(tok))
    ecfg = EngramHyperConfig(
        tokenizer_name_or_path="tiny",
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
    sidecar = EdamaEngramSidecar.from_tokenizer(ecfg, tokenizer=tok, cpu_offload=False)
    fake_model_dir = tmp_path / "cached_model"
    bundled_engram = fake_model_dir / "adapters" / "edama-rp-engram"
    sidecar.save_pretrained(bundled_engram, dtype=torch.float32)

    mgr = RuntimeManager(work_dir=tmp_path / "studio_work_comm")
    mgr.attach_preloaded_model(model, tok, model_id="tiny-edama")
    mgr.resolved_model_dir = fake_model_dir
    srv = create_studio_server(mgr, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        status = json.loads(urllib.request.urlopen(f"{base}/api/status").read().decode("utf-8"))
        assert status["default_base_engram_dir"] == str(bundled_engram)

        def _post_json(path: str, payload: dict) -> dict:
            req = urllib.request.Request(
                f"{base}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            return json.loads(urllib.request.urlopen(req).read().decode("utf-8"))

        def _post_sse(path: str, payload: dict) -> list[dict]:
            req = urllib.request.Request(
                f"{base}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            raw = urllib.request.urlopen(req).read().decode("utf-8")
            return [json.loads(ln[6:]) for ln in raw.splitlines() if ln.startswith("data: ")]

        edit_res = _post_json(
            "/api/rp/engram-edit",
            {
                "base_engram_dir": None,
                "output_name": "auto_minimal",
                "steps": 2,
                "lr": 0.05,
                "lambda_anchor": 0.1,
                "lore_data": minimal_lore,
            },
        )
        assert Path(edit_res["output_dir"]).is_dir()
        assert edit_res["report"]["num_probes"] == 1
        assert edit_res["report"]["num_unrelated"] == 2

        orig_generate = model.generate

        def _boom_generate(*_args, **_kwargs):
            raise RuntimeError("simulated triton boom")

        model.generate = _boom_generate
        err_evs = _post_sse(
            "/api/rp/chat",
            {"messages": [{"role": "user", "content": "あいう"}], "max_tokens": 4},
        )
        assert any(ev.get("type") == "error" and "simulated triton boom" in ev.get("error", "") for ev in err_evs)
        st_after_err = json.loads(urllib.request.urlopen(f"{base}/api/status").read().decode("utf-8"))
        assert st_after_err["state"] == "ready"

        model.generate = orig_generate
        ok_evs = _post_sse(
            "/api/rp/chat",
            {"messages": [{"role": "user", "content": "あいう"}], "max_tokens": 4},
        )
        assert ok_evs[-1]["type"] == "done"
        assert "ttft_s" in ok_evs[-1]["stats"]
        assert "decode_tok_per_s" in ok_evs[-1]["stats"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_prequantized_model_ref_and_preset_quant_kind(tmp_path: Path, monkeypatch) -> None:
    import huggingface_hub
    from edama_ft.train_lora import _is_prequantized_model_ref
    from edama_studio.presets import get_preset

    assert get_preset("rp-ternary").quant_kind == "ternary"
    assert get_preset("rp-ternary-abliterated").quant_kind == "ternary"
    assert get_preset("rp-w4a8").quant_kind == "w4a8"
    assert get_preset("rp-bf16").quant_kind == "bf16"
    assert get_preset("novel-bf16").quant_kind == "bf16"
    assert get_preset("novel-bf16-abliterated").quant_kind == "bf16"
    assert get_preset("rp-gguf-abliterated").quant_kind == "gguf"

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *_a, **_kw: None)
    assert _is_prequantized_model_ref("StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary") == "ternary"
    assert _is_prequantized_model_ref("StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary-abliterated") == "ternary"
    assert _is_prequantized_model_ref("StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-w4a8") == "w4a8"
    assert _is_prequantized_model_ref("StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-abliterated") is None
    assert _is_prequantized_model_ref("StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-novel-ja-abliterated") is None
    assert _is_prequantized_model_ref("StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-abliterated-gguf") is None

    # Local HF cache metadata hit detects prequantized repos regardless of naming.
    cached_cfg = tmp_path / "ternary_quant_config.json"
    cached_cfg.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo, fn: str(cached_cfg) if (repo == "org/custom-name" and fn == "ternary_quant_config.json") else None,
    )
    assert _is_prequantized_model_ref("org/custom-name") == "ternary"
