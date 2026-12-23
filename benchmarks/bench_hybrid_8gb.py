from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from pathlib import Path

# Single-GPU enforcement: caller should set CUDA_VISIBLE_DEVICES to an idle GPU index (e.g. 1).
vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
assert vis and "," not in vis, f"Set single GPU CUDA_VISIBLE_DEVICES=<idx>, got {vis!r}"

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from edama_ft.engram import EdamaEngramSidecar
from edama_ft.schema import ChatTurn
from edama_ft.ternary_moe import load_ternary_edama_model
from edama_studio.cpu_moe import install_hybrid_cpu_moe_patches, remove_hybrid_cpu_moe_patches
from edama_studio.generation import collect_chat_completion, stream_chat_events
from edama_studio.runtime import RuntimeManager
from edama_studio.server import create_studio_server

REPO_ID = "StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary"
HARD_CAP_GIB = 8.0
VRAM_BUDGET_GIB = 7.2
HEADROOM_GIB = 2.2
MAX_NEW_TOKENS = 48
OUT_PATH = Path(__file__).resolve().parent / "hybrid_8gb_verification.json"


def _timed_decode(model, tokenizer, sidecar, label: str) -> dict:
    turns = [
        ChatTurn(role="system", content="あなたは自由な設定のオリジナルキャラクターです。一人称は「私」、落ち着いた敬語混じりで話してください。"),
        ChatTurn(role="user", content="雨の夜ですね。温かいお茶でも飲みながら、今夜の気分を三文くらいで聞かせてください。"),
    ]
    torch.cuda.reset_peak_memory_stats(0)
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    # Warmup 4 tokens
    _ = collect_chat_completion(
        stream_chat_events(model, tokenizer, turns, max_new_tokens=4, temperature=0.7, sidecar=sidecar)
    )
    torch.cuda.synchronize(0)
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    content = ""
    st: dict = {}
    for ev in stream_chat_events(model, tokenizer, turns, max_new_tokens=MAX_NEW_TOKENS, temperature=0.7, sidecar=sidecar):
        if ev["type"] == "content_delta" and first_tok_t is None:
            first_tok_t = time.perf_counter()
        elif ev["type"] == "error":
            raise RuntimeError(ev["error"])
        elif ev["type"] == "done":
            content = ev["content"]
            st = ev["stats"]
    torch.cuda.synchronize(0)
    t_end = time.perf_counter()
    wall_s = t_end - t0
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else wall_s
    decode_s = max(1e-6, t_end - (first_tok_t if first_tok_t is not None else t0))
    n_tok = int(st.get("completion_tokens", 0))
    decode_tok_s = max(0, n_tok - 1) / decode_s if n_tok > 1 else n_tok / wall_s
    print(
        f"[{label}] tok={n_tok} ttft={ttft_s:.2f}s wall={wall_s:.2f}s "
        f"wall_tok/s={n_tok/max(1e-6, wall_s):.2f} decode_tok/s={decode_tok_s:.2f} "
        f"peak_alloc={st['peak_alloc_gib']}GiB peak_res={st['peak_reserved_gib']}GiB",
        flush=True,
    )
    print(f"[{label}] reply={content!r}", flush=True)
    return {
        "tokens": n_tok,
        "ttft_seconds": round(ttft_s, 3),
        "wall_seconds": round(wall_s, 3),
        "tok_per_s": round(n_tok / max(1e-6, wall_s), 2),
        "decode_tok_per_s": round(decode_tok_s, 2),
        "peak_alloc_gib": st["peak_alloc_gib"],
        "peak_reserved_gib": st["peak_reserved_gib"],
        "reply": content,
    }


def main() -> int:
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    free_b, total_b = torch.cuda.mem_get_info(0)
    total_gib = total_b / (1024**3)
    frac = HARD_CAP_GIB / total_gib
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    print(
        f"[bench] gpu={torch.cuda.get_device_name(0)} vis={vis} free={free_b/1024**3:.2f}GiB "
        f"total={total_gib:.2f}GiB hard_cap={HARD_CAP_GIB}GiB frac={frac:.5f}",
        flush=True,
    )

    t_dl = time.perf_counter()
    model_dir = Path(
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="model",
            allow_patterns=[
                "*.json",
                "*.jinja",
                "model-*.safetensors",
                "adapters/edama-rp-engram/**",
            ],
        )
    )
    dl_s = time.perf_counter() - t_dl
    print(f"[bench] resolved {model_dir} in {dl_s:.1f}s", flush=True)

    t_ld = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    model = load_ternary_edama_model(
        str(model_dir),
        vram_budget_gib=VRAM_BUDGET_GIB,
        headroom_gib=HEADROOM_GIB,
        device_index=0,
    )
    sidecar = EdamaEngramSidecar.from_pretrained(model_dir / "adapters" / "edama-rp-engram", cpu_offload=True)
    sidecar.move_to_device(torch.device("cuda:0"), dtype=torch.bfloat16)
    sidecar.eval()
    load_s = time.perf_counter() - t_ld
    ternary_info = dict(getattr(model, "_ternary_moe_info", {}))
    print(f"[bench] loaded in {load_s:.1f}s info={ternary_info}", flush=True)

    legacy = _timed_decode(model, tokenizer, sidecar, "legacy_pytorch_offload")

    hybrid_info = install_hybrid_cpu_moe_patches(model, max_cpu_batch_tokens=1024)
    print(
        f"[bench] installed hybrid kernel: backend={hybrid_info['backend']} "
        f"gpu_moe={hybrid_info['gpu_moe_layers']} cpu_moe={hybrid_info['cpu_moe_layers']}",
        flush=True,
    )
    native = _timed_decode(model, tokenizer, sidecar, "native_cpu_simd_hybrid")

    mgr = RuntimeManager(work_dir=model_dir.parent / "_edama_bench_work")
    mgr.attach_preloaded_model(model, tokenizer, model_id=REPO_ID, model_format="ternary_q2_0", sidecar=sidecar)
    srv = create_studio_server(mgr, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": REPO_ID,
                    "stream": True,
                    "max_tokens": 24,
                    "temperature": 0.7,
                    "messages": [
                        {"role": "system", "content": "あなたは丁寧な古書店の店主です。"},
                        {"role": "user", "content": "雨宿りさせてください。"},
                    ],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        raw_sse = urllib.request.urlopen(req, timeout=180).read().decode("utf-8")
        events = [ln[6:] for ln in raw_sse.splitlines() if ln.startswith("data: ")]
        streamed = "".join(
            json.loads(e)["choices"][0]["delta"].get("content", "")
            for e in events
            if e != "[DONE]"
        )
        assert events[-1] == "[DONE]"
        print(f"[bench] SSE /v1/chat/completions OK: {streamed!r}", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()
        remove_hybrid_cpu_moe_patches(model)

    speedup = round(native["tok_per_s"] / max(1e-6, legacy["tok_per_s"]), 2)
    report = {
        "model_repo": REPO_ID,
        "gpu_name": torch.cuda.get_device_name(0),
        "cuda_visible_devices": vis,
        "hard_cap_gib": HARD_CAP_GIB,
        "vram_budget_gib": VRAM_BUDGET_GIB,
        "headroom_gib": HEADROOM_GIB,
        "engram_attached": True,
        "engram_cpu_offload": True,
        "load_seconds": round(load_s, 2),
        "ternary_moe_info": {k: v for k, v in ternary_info.items() if k != "model_dir"},
        "hybrid_backend": hybrid_info["backend"],
        "has_avx2_fma": hybrid_info["has_avx2_fma"],
        "has_multithread": hybrid_info["has_multithread"],
        "max_cpu_batch_tokens": hybrid_info["max_cpu_batch_tokens"],
        "legacy_pytorch_offload": legacy,
        "native_cpu_simd_hybrid": native,
        "decode_speedup_x": speedup,
        "openai_sse_sample": streamed,
    }
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE:", OUT_PATH, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
