from __future__ import annotations

import argparse
import functools
import json
import math
import os
import random
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from edama_ft.collator import EncodedSample, collate_encoded_batch, encode_sample_for_edama
from edama_ft.device_utils import (
    accelerator_autocast,
    accelerator_budget_gib,
    accelerator_memory_info,
    default_accelerator_device,
    empty_accelerator_cache,
    is_mps_available,
)
from edama_ft.looped_lora import (
    LoopedLoraConfig,
    attach_looped_lora,
    get_looped_lora_controller,
    load_lora_adapter,
    save_looped_lora,
)
from edama_ft.schema import LoraTrainConfig, read_jsonl_samples


def enforce_single_gpu0() -> None:
    # Enforce strictly one visible CUDA device (multi-GPU forbidden); any single GPU index maps to cuda:0.
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if "," in vis:
        raise RuntimeError(
            f"Only a single CUDA device is permitted in CUDA_VISIBLE_DEVICES (got {vis!r}). Multi-GPU usage is forbidden."
        )
    count = torch.cuda.device_count()
    if count != 1:
        raise RuntimeError(
            f"Expected exactly 1 visible CUDA device, got {count}. Set CUDA_VISIBLE_DEVICES=<index> on multi-GPU hosts."
        )


def assert_gpu0_preflight(min_free_gib: float) -> None:
    enforce_single_gpu0()
    name = torch.cuda.get_device_name(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    free_gib = free_bytes / (1024**3)
    total_gib = total_bytes / (1024**3)
    print(f"[preflight] cuda:0={name} free={free_gib:.2f} GiB / {total_gib:.2f} GiB")
    if free_gib < min_free_gib:
        raise RuntimeError(
            f"Insufficient free VRAM on cuda:0: {free_gib:.2f} GiB < required {min_free_gib:.1f} GiB."
        )


def assert_accelerator_preflight(min_free_gib: float) -> torch.device:
    if torch.cuda.is_available():
        assert_gpu0_preflight(min_free_gib)
        return torch.device("cuda:0")
    if is_mps_available():
        dev = torch.device("mps:0")
        rec_gib = accelerator_budget_gib(dev, 0)
        print(f"[preflight] mps=Apple Silicon (MPS) recommended_max={rec_gib:.2f} GiB", flush=True)
        if rec_gib < min_free_gib:
            raise RuntimeError(
                f"Insufficient recommended memory on MPS: {rec_gib:.2f} GiB < required {min_free_gib:.1f} GiB."
            )
        return dev
    raise RuntimeError("No GPU accelerator available (neither CUDA nor MPS).")


def _start_cache_dropper(interval: float = 20.0) -> threading.Event:
    # Periodic empty_cache avoids temporary dtype-conversion fragments piling up during 62 GB shard loads.
    stop = threading.Event()

    def _loop() -> None:
        while not stop.wait(interval):
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    threading.Thread(target=_loop, daemon=True, name="cuda-cache-dropper").start()
    return stop


def _enable_grad_checkpointing(model: torch.nn.Module) -> None:
    gc_fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except ValueError:
        target = model.base_model.model if hasattr(model, "base_model") else model
        target._set_gradient_checkpointing(enable=True, gradient_checkpointing_func=gc_fn)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


def _encode_dataset(path: Path, tokenizer, max_seq_len: int) -> list[EncodedSample]:
    samples = read_jsonl_samples(path)
    encoded: list[EncodedSample] = []
    for sample in samples:
        item = encode_sample_for_edama(sample, tokenizer, max_seq_len=max_seq_len)
        if item is not None:
            encoded.append(item)
    return encoded


def _make_length_grouped_batches(
    samples: list[EncodedSample],
    batch_size: int,
    rng: random.Random,
) -> list[list[EncodedSample]]:
    order = list(samples)
    rng.shuffle(order)
    chunk_size = max(batch_size * 16, batch_size)
    batches: list[list[EncodedSample]] = []
    for start in range(0, len(order), chunk_size):
        chunk = sorted(order[start : start + chunk_size], key=lambda x: len(x.input_ids), reverse=True)
        for j in range(0, len(chunk), batch_size):
            batches.append(chunk[j : j + batch_size])
    rng.shuffle(batches)
    return batches


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.parent / f".tmp_{path.name}"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _save_adapter_atomic(model: torch.nn.Module, tokenizer, output_dir: Path) -> None:
    staging = output_dir.parent / f".tmp_{output_dir.name}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(staging))
    save_looped_lora(model, staging)
    tokenizer.save_pretrained(str(staging))
    output_dir.mkdir(parents=True, exist_ok=True)
    for item in staging.iterdir():
        target = output_dir / item.name
        if item.is_file():
            os.replace(item, target)
    shutil.rmtree(staging)


def _save_resume_checkpoint(
    model: torch.nn.Module,
    tokenizer,
    output_dir: Path,
    state: dict[str, Any],
) -> None:
    ckpt_dir = output_dir / "last_checkpoint"
    staging = output_dir / ".tmp_last_checkpoint"
    backup = output_dir / ".bak_last_checkpoint"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(staging))
    save_looped_lora(model, staging)
    tokenizer.save_pretrained(str(staging))
    torch.save(state, staging / "trainer_state.pt")
    if backup.exists():
        shutil.rmtree(backup)
    if ckpt_dir.exists():
        os.replace(ckpt_dir, backup)
    os.replace(staging, ckpt_dir)
    if backup.exists():
        shutil.rmtree(backup)


def _unwrap_backbone_and_lm_head(model: torch.nn.Module) -> tuple[torch.nn.Module, torch.nn.Module]:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model, base.lm_head


def compute_chunked_causal_lm_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    labels: torch.Tensor,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, int]:
    # Materialize logits only for supervised tokens in chunks to keep WSL2 WDDM VRAM below paging thresholds.
    backbone, lm_head = _unwrap_backbone_and_lm_head(model)
    outputs = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden = outputs[0]
    shift_h = hidden[:, :-1, :]
    shift_y = labels[:, 1:]
    mask = shift_y != -100
    sup_count = int(mask.sum().item())
    if sup_count <= 0:
        return hidden.sum() * 0.0, 0
    valid_h = shift_h[mask]
    valid_y = shift_y[mask]

    def _chunk_ce(h_chunk: torch.Tensor, y_chunk: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(lm_head(h_chunk).float(), y_chunk, reduction="sum")

    use_ckpt = torch.is_grad_enabled() and valid_h.requires_grad
    total_nll: torch.Tensor | None = None
    for start in range(0, sup_count, chunk_size):
        end = start + chunk_size
        h_slice = valid_h[start:end]
        y_slice = valid_y[start:end]
        if use_ckpt:
            chunk_nll = torch.utils.checkpoint.checkpoint(
                _chunk_ce, h_slice, y_slice, use_reentrant=False
            )
        else:
            chunk_nll = _chunk_ce(h_slice, y_slice)
        total_nll = chunk_nll if total_nll is None else total_nll + chunk_nll
    assert total_nll is not None
    return total_nll, sup_count


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    val_samples: list[EncodedSample],
    batch_size: int,
    pad_token_id: int,
    pad_to_multiple_of: int,
    max_batches: int,
    device: torch.device,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    limit = max_batches * batch_size
    if len(val_samples) > limit:
        chosen = random.Random(42).sample(val_samples, limit)
    else:
        chosen = list(val_samples)
    chosen.sort(key=lambda x: len(x.input_ids), reverse=True)

    total_nll = 0.0
    total_tokens = 0
    empty_accelerator_cache(device)
    eval_bs = 1
    for b_idx in range(0, len(chosen), eval_bs):
        batch_items = chosen[b_idx : b_idx + eval_bs]
        batch = collate_encoded_batch(
            batch_items,
            pad_token_id=pad_token_id,
            pad_to_multiple_of=pad_to_multiple_of,
        )
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with accelerator_autocast(device, dtype=torch.bfloat16):
            nll_sum, supervised = compute_chunked_causal_lm_loss(
                model,
                batch["input_ids"],
                batch.get("attention_mask"),
                batch["labels"],
                chunk_size=512,
            )
        if b_idx == 0:
            mem = accelerator_memory_info(device)
            if mem.get("available"):
                print(
                    f"[eval b=0] seq={batch['input_ids'].shape[1]} alloc={mem['allocated_gib']:.2f}GiB "
                    f"res={mem['reserved_gib']:.2f}GiB free={mem['free_gib']:.2f}GiB",
                    flush=True,
                )
        if supervised <= 0:
            del nll_sum, batch
            continue
        total_nll += float(nll_sum.detach().float().item())
        total_tokens += supervised
        del nll_sum, batch
    empty_accelerator_cache(device)
    if was_training:
        model.train()
    mean_loss = total_nll / max(1, total_tokens)
    return {
        "val_loss": mean_loss,
        "val_ppl": math.exp(min(mean_loss, 20.0)),
        "val_tokens": float(total_tokens),
        "val_samples_scored": float(len(chosen)),
    }


def activate_hub_mamba_kernels() -> dict[str, str]:
    """Bind prebuilt Linux causal-conv1d/mamba-ssm hub kernels before modeling_nemotron_h is imported."""
    import shutil
    import sys
    import sysconfig

    if sys.platform != "linux" or not torch.cuda.is_available():
        return {}
    mh_name = "transformers.models.nemotron_h.modeling_nemotron_h"
    if mh_name in sys.modules and "mamba_ssm" not in sys.modules:
        return {}

    compiler = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    inc_dir = sysconfig.get_paths().get("include") or ""
    has_python_h = bool(inc_dir) and (Path(inc_dir) / "Python.h").is_file()
    if compiler is None or not has_python_h:
        print(
            "[kernels] skipping hub Triton Mamba kernels "
            "(missing C compiler or Python.h; install build-essential python3-dev on Ubuntu/WSL2)",
            flush=True,
        )
        return {}

    added_modules: list[str] = []
    try:
        import kernels

        loaded: dict[str, str] = {}
        if "causal_conv1d" not in sys.modules:
            sys.modules["causal_conv1d"] = kernels.get_kernel("kernels-community/causal-conv1d", version=4)
            added_modules.append("causal_conv1d")
        loaded["causal_conv1d"] = "hub:v4"
        if "mamba_ssm" not in sys.modules:
            ms = kernels.get_kernel("kernels-community/mamba-ssm", version=7)
            sys.modules["mamba_ssm"] = ms
            added_modules.append("mamba_ssm")
        else:
            ms = sys.modules["mamba_ssm"]
        for sub_path in (
            "ops",
            "ops.triton",
            "ops.triton.ssd_combined",
            "ops.triton.selective_state_update",
        ):
            full_name = f"mamba_ssm.{sub_path}"
            if full_name in sys.modules:
                continue
            obj = ms
            for part in sub_path.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is not None:
                sys.modules[full_name] = obj
                added_modules.append(full_name)
        loaded["mamba_ssm"] = "hub:v7"
        return loaded
    except Exception as exc:
        for mod_name in added_modules:
            sys.modules.pop(mod_name, None)
        print(f"[kernels] falling back to PyTorch Mamba reference ({exc})", flush=True)
        return {}


def _is_prequantized_model_ref(model_name: str) -> str | None:
    import re

    local_dir = Path(model_name)
    if local_dir.is_dir():
        if (local_dir / "ternary_quant_config.json").is_file():
            return "ternary"
        if (local_dir / "w4a8_quant_config.json").is_file():
            return "w4a8"
        return None
    lower = model_name.lower()
    if lower.endswith(".gguf") or lower.endswith("-gguf"):
        return None
    if "/" in model_name:
        try:
            from huggingface_hub import try_to_load_from_cache

            for cfg_file, kind in (
                ("ternary_quant_config.json", "ternary"),
                ("w4a8_quant_config.json", "w4a8"),
            ):
                cached = try_to_load_from_cache(model_name, cfg_file)
                if isinstance(cached, str) and Path(cached).is_file():
                    return kind
        except Exception:
            pass
    repo_tail = model_name.rsplit("/", 1)[-1].lower()
    if re.search(r"(?:^|[-_])ternary(?:$|[-_])", repo_tail):
        return "ternary"
    if re.search(r"(?:^|[-_])w4a8(?:$|[-_])", repo_tail):
        return "w4a8"
    return None


def load_base_model(
    model_name: str,
    device_index: int = 0,
    low_vram: bool = False,
    vram_budget_gib: float | None = None,
    headroom_gib: float | None = None,
) -> torch.nn.Module:
    target_dev = default_accelerator_device(device_index)
    if target_dev.type == "cuda":
        enforce_single_gpu0()
        if device_index != 0:
            raise RuntimeError(f"Only device_index=0 is permitted, got {device_index}.")
    prequant = _is_prequantized_model_ref(model_name)
    hr_kwargs = {"headroom_gib": headroom_gib} if headroom_gib is not None else {}
    if prequant == "ternary":
        from edama_ft.ternary_moe import load_ternary_edama_model

        return load_ternary_edama_model(
            model_name,
            vram_budget_gib=vram_budget_gib,
            device_index=device_index,
            compute_device=target_dev,
            **hr_kwargs,
        )
    if prequant == "w4a8":
        from edama_ft.w4a8_moe import load_w4a8_edama_model

        return load_w4a8_edama_model(
            model_name,
            vram_budget_gib=vram_budget_gib,
            device_index=device_index,
            compute_device=target_dev,
            **hr_kwargs,
        )
    if low_vram or vram_budget_gib is not None:
        from edama_ft.compact_moe import load_compact_edama_model

        return load_compact_edama_model(
            model_name,
            vram_budget_gib=vram_budget_gib,
            low_vram=True,
            device_index=device_index,
            compute_device=target_dev,
            **hr_kwargs,
        )
    active_kernels = activate_hub_mamba_kernels() if target_dev.type == "cuda" else {}
    stop = _start_cache_dropper() if target_dev.type == "cuda" else None
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            device_map={"": str(target_dev)},
            low_cpu_mem_usage=True,
            experts_implementation="grouped_mm" if target_dev.type == "cuda" else "eager",
            attn_implementation="sdpa",
            trust_remote_code=False,
        )
    finally:
        if stop is not None:
            stop.set()
    empty_accelerator_cache(target_dev)
    mem = accelerator_memory_info(target_dev)
    print(
        f"[model] loaded {model_name} | dev={target_dev} | kernels={active_kernels or 'reference'} "
        f"| experts_impl={getattr(model.config, '_experts_implementation', None)} "
        f"| free_vram={mem.get('free_gib', 0.0):.2f} GiB"
    )
    return model


def _build_metrics_payload(
    cfg: LoraTrainConfig,
    trainable: int,
    total: int,
    lora_modules: int,
    baseline: dict[str, float],
    best_val_loss: float,
    best_step: int,
    opt_step: int,
    elapsed_s: float,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    if torch.cuda.is_available():
        peak_vram_gib = torch.cuda.max_memory_allocated(0) / (1024**3)
    else:
        peak_vram_gib = float(accelerator_memory_info().get("allocated_gib", 0.0))
    return {
        "config": cfg.to_dict(),
        "trainable_params": trainable,
        "total_params": total,
        "lora_modules": lora_modules,
        "baseline_val_loss": baseline["val_loss"],
        "baseline_val_ppl": baseline["val_ppl"],
        "best_val_loss": best_val_loss,
        "best_val_ppl": math.exp(min(best_val_loss, 20.0)),
        "best_step": best_step,
        "total_opt_steps": opt_step,
        "elapsed_seconds": elapsed_s,
        "peak_vram_gib": peak_vram_gib,
        "history": history,
    }


def _run_token_weighted_window(
    model: torch.nn.Module,
    window_micros: list[list[EncodedSample]],
    pad_token_id: int,
    pad_to_multiple_of: int,
    device: torch.device,
) -> tuple[float, int, int]:
    collated: list[dict[str, torch.Tensor]] = []
    mb_sup_counts: list[int] = []
    for micro in window_micros:
        batch = collate_encoded_batch(
            micro,
            pad_token_id=pad_token_id,
            pad_to_multiple_of=pad_to_multiple_of,
        )
        sup = int((batch["labels"][:, 1:] != -100).sum().item())
        if sup <= 0:
            continue
        collated.append(batch)
        mb_sup_counts.append(sup)
    window_sup = sum(mb_sup_counts)
    if window_sup <= 0:
        return 0.0, 0, 0
    window_nll = 0.0
    window_attn = 0
    for batch_cpu, mb_sup in zip(collated, mb_sup_counts):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}
        with accelerator_autocast(device, dtype=torch.bfloat16):
            loss_sum, sup_actual = compute_chunked_causal_lm_loss(
                model,
                batch["input_ids"],
                batch.get("attention_mask"),
                batch["labels"],
                chunk_size=512,
            )
        if not torch.isfinite(loss_sum):
            raise RuntimeError(f"Non-finite training loss sum: {loss_sum}")
        if sup_actual > 0:
            (loss_sum / float(window_sup)).backward()
            window_nll += float(loss_sum.detach().float().item())
            window_attn += int(batch["attention_mask"].sum().item())
        del loss_sum, batch
    return window_nll / window_sup, window_attn, window_sup


def train_lora(
    cfg: LoraTrainConfig,
    resume: bool = False,
    preloaded_model: torch.nn.Module | None = None,
) -> dict[str, Any]:
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    elif is_mps_available() and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(cfg.seed)

    is_prequant = _is_prequantized_model_ref(cfg.base_model) is not None
    is_low_vram = bool(cfg.low_vram or cfg.vram_budget_gib is not None or is_prequant)
    req_free = min(cfg.min_free_vram_gib, max(12.0, (cfg.vram_budget_gib or 15.5) - 1.5)) if is_low_vram else cfg.min_free_vram_gib
    device = assert_accelerator_preflight(req_free)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "last_checkpoint"
    state_path = ckpt_dir / "trainer_state.pt"
    can_resume = resume and state_path.is_file() and (ckpt_dir / "adapter_config.json").is_file()

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 1
    pad_token_id = int(tokenizer.pad_token_id)

    train_encoded = _encode_dataset(Path(cfg.train_file), tokenizer, cfg.max_seq_len)
    val_encoded = _encode_dataset(Path(cfg.val_file), tokenizer, cfg.max_seq_len)
    if not train_encoded or not val_encoded:
        raise ValueError(f"Empty encoded dataset: train={len(train_encoded)}, val={len(val_encoded)}")
    print(f"[data] train={len(train_encoded)} val={len(val_encoded)} max_seq_len={cfg.max_seq_len}")

    model = (
        preloaded_model
        if preloaded_model is not None
        else load_base_model(
            cfg.base_model,
            device_index=0,
            low_vram=cfg.low_vram,
            vram_budget_gib=cfg.vram_budget_gib,
        )
    )
    if can_resume:
        model = load_lora_adapter(model, ckpt_dir, is_trainable=True)
        if cfg.lora_loops > 1 and get_looped_lora_controller(model) is None:
            attach_looped_lora(
                model,
                LoopedLoraConfig(
                    num_loops=cfg.lora_loops,
                    assoc_rank=cfg.lora_r,
                    assoc_alpha=float(cfg.lora_alpha),
                ),
                is_trainable=True,
            )
        print(f"[resume] loaded adapter from {ckpt_dir}")
    else:
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(cfg.target_modules),
        )
        model = get_peft_model(model, lora_cfg)
        if cfg.lora_loops > 1:
            attach_looped_lora(
                model,
                LoopedLoraConfig(
                    num_loops=cfg.lora_loops,
                    assoc_rank=cfg.lora_r,
                    assoc_alpha=float(cfg.lora_alpha),
                ),
                is_trainable=True,
            )
    _enable_grad_checkpointing(model)
    model.config.use_cache = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    lora_modules = sum(1 for n, _ in model.named_modules() if n.endswith(".lora_A.default"))
    print(f"[lora] trainable={trainable:,} / {total:,} ({100.0 * trainable / total:.3f}%) modules={lora_modules} loops={cfg.lora_loops}")

    rng = random.Random(cfg.seed)
    steps_per_epoch = math.ceil(math.ceil(len(train_encoded) / cfg.per_device_batch_size) / cfg.grad_accum_steps)
    total_opt_steps = cfg.max_steps if cfg.max_steps > 0 else max(1, round(steps_per_epoch * cfg.num_epochs))
    warmup_steps = max(1, round(total_opt_steps * cfg.warmup_ratio))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    use_fused = device.type == "cuda" and len({p.dtype for p in trainable_params}) == 1
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.lr,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
        fused=use_fused,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    resume_state: dict[str, Any] | None = None
    if can_resume:
        resume_state = torch.load(state_path, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        baseline = dict(resume_state["baseline"])
        history = list(resume_state["history"])
        best_val_loss = float(resume_state["best_val_loss"])
        best_step = int(resume_state["best_step"])
        opt_step = int(resume_state["opt_step"])
        elapsed_offset = float(resume_state.get("elapsed_seconds", 0.0))
        epoch = int(resume_state.get("epoch", 0))
        resume_epoch_rng = resume_state.get("epoch_rng_state")
        resume_post_epoch_rng = resume_state.get("post_epoch_rng_state")
        resume_next_win = int(resume_state.get("next_win_start", 0))
        if resume_state.get("torch_rng_state") is not None:
            torch.set_rng_state(resume_state["torch_rng_state"])
        if resume_state.get("cuda_rng_state") is not None and device.type == "cuda":
            torch.cuda.set_rng_state(resume_state["cuda_rng_state"], device=0)
        print(
            f"[resume] step={opt_step}/{total_opt_steps} epoch={epoch} next_win={resume_next_win} "
            f"best_val={best_val_loss:.4f} (step={best_step})"
        )
    else:
        baseline = evaluate_loss(
            model,
            val_encoded,
            batch_size=cfg.per_device_batch_size,
            pad_token_id=pad_token_id,
            pad_to_multiple_of=cfg.pad_to_multiple_of,
            max_batches=cfg.max_eval_batches,
            device=device,
        )
        print(
            f"[eval step=0] val_loss={baseline['val_loss']:.4f} val_ppl={baseline['val_ppl']:.2f} "
            f"(scored={int(baseline['val_samples_scored'])})"
        )
        history = [{"step": 0, **baseline}]
        best_val_loss = baseline["val_loss"]
        best_step = 0
        opt_step = 0
        elapsed_offset = 0.0
        epoch = 0
        resume_epoch_rng = None
        resume_post_epoch_rng = None
        resume_next_win = 0

    model.train()
    running_tokens = 0
    t_start = time.perf_counter()
    t_window = t_start

    first_resumed_epoch = can_resume and resume_epoch_rng is not None and resume_next_win > 0
    while opt_step < total_opt_steps:
        if first_resumed_epoch:
            first_resumed_epoch = False
            rng.setstate(resume_epoch_rng)
            epoch_rng_state = resume_epoch_rng
            batches = _make_length_grouped_batches(train_encoded, cfg.per_device_batch_size, rng)
            post_epoch_rng_state = rng.getstate()
            if resume_post_epoch_rng is not None:
                rng.setstate(resume_post_epoch_rng)
            start_win = resume_next_win
            if start_win >= len(batches):
                continue
        else:
            epoch += 1
            epoch_rng_state = rng.getstate()
            batches = _make_length_grouped_batches(train_encoded, cfg.per_device_batch_size, rng)
            post_epoch_rng_state = rng.getstate()
            start_win = 0

        for win_start in range(start_win, len(batches), cfg.grad_accum_steps):
            window = batches[win_start : win_start + cfg.grad_accum_steps]
            optimizer.zero_grad(set_to_none=True)
            mean_loss, win_attn, win_sup = _run_token_weighted_window(
                model,
                window,
                pad_token_id=pad_token_id,
                pad_to_multiple_of=cfg.pad_to_multiple_of,
                device=device,
            )
            if win_sup <= 0:
                continue
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm).item())
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            reserve_cap_gib = ((cfg.vram_budget_gib or 15.5) - 1.0) if is_low_vram else 74.0
            if torch.cuda.is_available() and torch.cuda.memory_reserved(0) > reserve_cap_gib * (1024**3):
                torch.cuda.empty_cache()
            opt_step += 1
            running_tokens += win_attn

            if opt_step == 1 or opt_step % 10 == 0 or opt_step == total_opt_steps:
                now = time.perf_counter()
                tok_s = running_tokens / max(1e-6, now - t_window)
                if device.type == "cuda":
                    peak_gib = torch.cuda.max_memory_allocated(0) / (1024**3)
                    res_gib = torch.cuda.memory_reserved(0) / (1024**3)
                else:
                    mem = accelerator_memory_info(device)
                    peak_gib = float(mem.get("allocated_gib", 0.0))
                    res_gib = float(mem.get("reserved_gib", 0.0))
                print(
                    f"[step {opt_step:04d}/{total_opt_steps:04d}] ep={epoch} "
                    f"loss={mean_loss:.4f} grad={grad_norm:.3f} lr={scheduler.get_last_lr()[0]:.2e} "
                    f"tok/s={tok_s:,.0f} res={res_gib:.1f}GiB peak={peak_gib:.1f}GiB",
                    flush=True,
                )
                running_tokens = 0
                t_window = now

            if opt_step % cfg.eval_every_steps == 0 or opt_step == total_opt_steps:
                ev = evaluate_loss(
                    model,
                    val_encoded,
                    batch_size=cfg.per_device_batch_size,
                    pad_token_id=pad_token_id,
                    pad_to_multiple_of=cfg.pad_to_multiple_of,
                    max_batches=cfg.max_eval_batches,
                    device=device,
                )
                rec = {"step": opt_step, "train_loss": mean_loss, **ev}
                history.append(rec)
                print(
                    f"[eval step={opt_step}] val_loss={ev['val_loss']:.4f} val_ppl={ev['val_ppl']:.2f} "
                    f"(scored={int(ev['val_samples_scored'])})",
                    flush=True,
                )
                if ev["val_loss"] < best_val_loss:
                    best_val_loss = ev["val_loss"]
                    best_step = opt_step
                    _save_adapter_atomic(model, tokenizer, output_dir)
                    print(f"[save] new best adapter at step={opt_step} -> {output_dir}", flush=True)
                elapsed_now = elapsed_offset + (time.perf_counter() - t_start)
                _write_json_atomic(
                    output_dir / "training_metrics.json",
                    _build_metrics_payload(
                        cfg, trainable, total, lora_modules, baseline,
                        best_val_loss, best_step, opt_step, elapsed_now, history,
                    ),
                )
                _save_resume_checkpoint(
                    model,
                    tokenizer,
                    output_dir,
                    {
                        "opt_step": opt_step,
                        "epoch": epoch,
                        "next_win_start": win_start + cfg.grad_accum_steps,
                        "epoch_rng_state": epoch_rng_state,
                        "post_epoch_rng_state": post_epoch_rng_state,
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_state": torch.cuda.get_rng_state(0) if device.type == "cuda" else None,
                        "best_val_loss": best_val_loss,
                        "best_step": best_step,
                        "baseline": baseline,
                        "history": history,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "elapsed_seconds": elapsed_now,
                    },
                )
                print(f"[ckpt] saved last_checkpoint at step={opt_step}", flush=True)

            if opt_step >= total_opt_steps:
                break

    if best_step == 0:
        _save_adapter_atomic(model, tokenizer, output_dir)

    metrics = _build_metrics_payload(
        cfg, trainable, total, lora_modules, baseline,
        best_val_loss, best_step, opt_step, elapsed_offset + (time.perf_counter() - t_start), history,
    )
    _write_json_atomic(output_dir / "training_metrics.json", metrics)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PEFT LoRA adapter on edama-petit-0.1-31b-a3b.")
    parser.add_argument("--base-model", default="third-intelligence/edama-petit-0.1-31b-a3b")
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-loops",
        type=int,
        default=None,
        help="Number of Looped LoRA recurrent passes per MoE/adapter layer; defaults to 3 on ternary models and 1 otherwise.",
    )
    parser.add_argument("--max-seq-len", type=int, default=2560)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--num-epochs", type=float, default=1.5)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--max-eval-batches", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-free-vram-gib", type=float, default=70.0)
    parser.add_argument("--low-vram", action="store_true")
    parser.add_argument("--vram-budget-gib", type=float, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    eff_loops = (
        args.lora_loops
        if args.lora_loops is not None
        else (3 if _is_prequantized_model_ref(args.base_model) == "ternary" else 1)
    )
    cfg = LoraTrainConfig(
        base_model=args.base_model,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_loops=eff_loops,
        max_seq_len=args.max_seq_len,
        per_device_batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        num_epochs=args.num_epochs,
        max_steps=args.max_steps,
        eval_every_steps=args.eval_every,
        max_eval_batches=args.max_eval_batches,
        seed=args.seed,
        min_free_vram_gib=args.min_free_vram_gib,
        low_vram=args.low_vram,
        vram_budget_gib=args.vram_budget_gib,
    )
    train_lora(cfg, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
