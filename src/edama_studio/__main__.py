from __future__ import annotations

import argparse
import os
import webbrowser


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="edama-studio",
        description="Edama Studio: Hybrid GPU + CPU-SIMD MoE engine and Japanese novel & character RP web app.",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--gpu", type=int, default=0, help="Single GPU index (multi-GPU is disabled).")
    p.add_argument("--cpu-only", action="store_true", help="Disable GPU (CUDA/MPS) and run fully on CPU.")
    p.add_argument("--preload", default=None, help="Optional HF repo ID, preset ID, or local model directory to preload.")
    p.add_argument("--vram-budget-gib", type=float, default=None, help="Target VRAM budget in GiB (e.g. 7.3 for 8GB GPUs).")
    p.add_argument("--headroom-gib", type=float, default=2.2)
    p.add_argument("--lora", default=None, help="Optional LoRA / Looped LoRA adapter directory.")
    p.add_argument("--engram", default=None, help="Optional EdamaEngramSidecar directory.")
    p.add_argument("--cpu-moe-threads", type=int, default=None)
    p.add_argument("--rp-max-context", type=int, default=4096, help="Max input tokens for RP/OpenAI requests before compaction.")
    p.add_argument("--novel-max-context", type=int, default=6144, help="Max input tokens for novel continuation before compaction.")
    p.add_argument("--compaction-mode", choices=("extractive", "sliding", "off"), default="extractive")
    p.add_argument(
        "--llama-server-url",
        default=None,
        help="Optional external llama-server base URL for compacted GGUF proxy mode.",
    )
    p.add_argument("--no-kv-cache", action="store_true", help="Disable Hybrid KV and Mamba-2 prefix caching.")
    p.add_argument("--kv-cache-slots", type=int, default=4, help="Number of LRU prefix cache slots (default 4).")
    p.add_argument(
        "--kv-snapshot-int8",
        action="store_true",
        help="Quantize CPU-offloaded Attention KV snapshots to symmetric per-head-token int8.",
    )
    p.add_argument("--work-dir", default="./work_edama_studio")
    p.add_argument("--open-browser", action="store_true")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    # Set CUDA_VISIBLE_DEVICES before importing torch so only one physical GPU is exposed.
    if args.cpu_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(args.gpu))

    from edama_ft.device_utils import is_mps_available
    from edama_studio.runtime import RuntimeManager
    from edama_studio.server import create_studio_server

    manager = RuntimeManager(work_dir=args.work_dir)
    manager.update_compaction_config(
        mode=args.compaction_mode,
        rp_max_input_tokens=args.rp_max_context,
        novel_max_input_tokens=args.novel_max_context,
    )
    manager.update_kv_cache_config(
        enabled=not bool(args.no_kv_cache),
        max_slots=args.kv_cache_slots,
        compress_kv_int8=bool(args.kv_snapshot_int8),
    )
    if args.llama_server_url:
        upstream = manager.set_upstream_openai_url(args.llama_server_url)
        print(f"[edama-studio] upstream llama-server proxy active ({upstream})", flush=True)
    if args.preload:
        print(f"[edama-studio] preloading {args.preload} (vram_budget={args.vram_budget_gib}, cpu_only={args.cpu_only})", flush=True)
        status = manager.load_model(
            args.preload,
            vram_budget_gib=args.vram_budget_gib,
            headroom_gib=args.headroom_gib,
            lora_path=args.lora,
            engram_path=args.engram,
            engram_cpu_offload=args.cpu_only or not is_mps_available(),
            cpu_moe_threads=args.cpu_moe_threads,
            cpu_only=args.cpu_only,
        )
        print(
            f"[edama-studio] ready: backend={status['hybrid_engine'].get('backend')} "
            f"gpu_moe={status['hybrid_engine'].get('gpu_moe_layers')} "
            f"cpu_moe={status['hybrid_engine'].get('cpu_moe_layers')}",
            flush=True,
        )

    server = create_studio_server(manager, host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"[edama-studio] Studio UI: {url}", flush=True)
    print(f"[edama-studio] OpenAI API: {url}/v1/chat/completions", flush=True)
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[edama-studio] shutting down.", flush=True)
    finally:
        server.server_close()
        manager.unload_model()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
