from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

PEFT_LORA_RE = re.compile(
    r"^(?:base_model\.model\.)?(?P<module>.+?)\.lora_(?P<side>A|B)(?:\.default)?\.weight$"
)


@dataclass(frozen=True)
class LoraSpec:
    path: Path
    weight: float


@dataclass(frozen=True)
class LoraDelta:
    adapter_name: str
    scale: float
    a: torch.Tensor
    b: torch.Tensor


def parse_lora_spec(raw: str) -> LoraSpec:
    if ":" in raw and not re.match(r"^[A-Za-z]:[/\\]", raw):
        path_part, weight_part = raw.rsplit(":", 1)
        try:
            weight = float(weight_part)
            return LoraSpec(path=Path(path_part), weight=weight)
        except ValueError:
            pass
    return LoraSpec(path=Path(raw), weight=1.0)


def _normalize_target_key(peft_module: str, available_keys: set[str]) -> str:
    candidates = [f"{peft_module}.weight"]
    if peft_module.startswith("model."):
        candidates.append("backbone." + peft_module[len("model.") :] + ".weight")
    elif peft_module.startswith("backbone."):
        candidates.append("model." + peft_module[len("backbone.") :] + ".weight")
    else:
        candidates.append(f"backbone.{peft_module}.weight")
        candidates.append(f"model.{peft_module}.weight")
    for cand in candidates:
        if cand in available_keys:
            return cand
    return candidates[0]


def load_lora_deltas(
    specs: list[LoraSpec],
    available_keys: set[str],
) -> tuple[dict[str, list[LoraDelta]], int]:
    deltas_by_key: dict[str, list[LoraDelta]] = {}
    total_pairs = 0
    for spec in specs:
        cfg_path = spec.path / "adapter_config.json"
        weights_path = spec.path / "adapter_model.safetensors"
        if not cfg_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(f"Missing adapter_config.json or adapter_model.safetensors in {spec.path}")
        if (spec.path / "looped_lora_config.json").is_file():
            print(
                f"[merge] warning: {spec.path} contains looped_lora_config.json; static linear merge folds "
                "only the k=0 adapter_model.safetensors pairs. Use edama_ft.infer --lora to keep recurrent loops active.",
                flush=True,
            )
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for unsupported in ("use_rslora", "rank_pattern", "alpha_pattern"):
            if cfg.get(unsupported):
                raise ValueError(f"Unsupported PEFT option {unsupported!r}={cfg[unsupported]!r} in {cfg_path}")
        r = float(cfg["r"])
        alpha = float(cfg["lora_alpha"])
        scale = spec.weight * (alpha / r)
        sd = load_file(str(weights_path))
        grouped: dict[str, dict[str, torch.Tensor]] = {}
        for k, v in sd.items():
            m = PEFT_LORA_RE.match(k)
            if not m:
                raise ValueError(f"Unrecognized LoRA key in {weights_path}: {k}")
            grouped.setdefault(m.group("module"), {})[m.group("side")] = v
        for module_name, sides in grouped.items():
            if "A" not in sides or "B" not in sides:
                raise ValueError(f"Incomplete LoRA pair for {module_name} in {spec.path}")
            target_key = _normalize_target_key(module_name, available_keys)
            deltas_by_key.setdefault(target_key, []).append(
                LoraDelta(
                    adapter_name=spec.path.name,
                    scale=scale,
                    a=sides["A"],
                    b=sides["B"],
                )
            )
            total_pairs += 1
    return deltas_by_key, total_pairs


def resolve_base_snapshot(base_model: str) -> Path:
    path = Path(base_model)
    if path.is_dir():
        return path
    return Path(snapshot_download(repo_id=base_model, repo_type="model"))


def merge_loras_streaming(
    base_model: str,
    lora_specs: list[LoraSpec],
    output_dir: Path,
    device: str = "cuda:0",
) -> dict[str, Any]:
    if not lora_specs:
        raise ValueError("At least one --lora spec is required.")
    base_dir = resolve_base_snapshot(base_model)
    resolved_base = base_dir.resolve()
    resolved_out = output_dir.resolve()
    if resolved_out == resolved_base or resolved_base in resolved_out.parents:
        raise ValueError(f"output_dir ({resolved_out}) must not point into base_model snapshot ({resolved_base}).")
    output_dir.mkdir(parents=True, exist_ok=True)

    index_path = base_dir / "model.safetensors.index.json"
    single_path = base_dir / "model.safetensors"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_data["weight_map"]
        shards = sorted(set(weight_map.values()))
        metadata = index_data.get("metadata", {})
    elif single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}
        shards = ["model.safetensors"]
        metadata = {}
    else:
        raise FileNotFoundError(f"No model.safetensors or index found in {base_dir}")

    available_keys = set(weight_map.keys())
    deltas_by_key, total_pairs = load_lora_deltas(lora_specs, available_keys)
    unmatched = sorted(k for k in deltas_by_key if k not in available_keys)
    if unmatched:
        raise AssertionError(f"Unmatched LoRA target keys ({len(unmatched)}): {unmatched[:10]}")

    compute_device = torch.device(device if torch.cuda.is_available() and device.startswith("cuda") else "cpu")
    if compute_device.type == "cuda":
        from edama_ft.train_lora import enforce_single_gpu0

        enforce_single_gpu0()
    modified_keys: list[str] = []
    delta_norms: dict[str, float] = {}

    for shard_name in shards:
        src_shard = base_dir / shard_name
        dst_shard = output_dir / shard_name
        tensors: dict[str, torch.Tensor] = {}
        shard_modified = 0
        with safe_open(str(src_shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if key in deltas_by_key:
                    base_fp32 = tensor.to(device=compute_device, dtype=torch.float32)
                    total_delta = torch.zeros_like(base_fp32)
                    for d in deltas_by_key[key]:
                        a = d.a.to(device=compute_device, dtype=torch.float32)
                        b = d.b.to(device=compute_device, dtype=torch.float32)
                        total_delta.add_(torch.matmul(b, a), alpha=d.scale)
                    merged = (base_fp32 + total_delta).to(dtype=tensor.dtype).cpu().contiguous()
                    delta_norms[key] = float(torch.linalg.norm(total_delta).item())
                    tensors[key] = merged
                    modified_keys.append(key)
                    shard_modified += 1
                    del base_fp32, total_delta
                else:
                    tensors[key] = tensor
        save_file(tensors, str(dst_shard), metadata={"format": "pt"})
        del tensors
        if compute_device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[merge] wrote {shard_name} (modified={shard_modified})", flush=True)

    skip_names = {".gitattributes", "README.md"}
    skip_exts = {".safetensors", ".png", ".webp", ".jpg", ".jpeg", ".gif"}
    for item in base_dir.iterdir():
        if item.is_file() and item.name not in skip_names and item.suffix.lower() not in skip_exts:
            shutil.copy2(item, output_dir / item.name)

    manifest = {
        "base_model": base_model,
        "base_snapshot": str(base_dir),
        "output_dir": str(output_dir),
        "loras": [{"path": str(s.path), "weight": s.weight} for s in lora_specs],
        "shards_written": len(shards),
        "total_lora_pairs": total_pairs,
        "modified_tensors": len(modified_keys),
        "unmatched_keys": 0,
        "mean_delta_frobenius": sum(delta_norms.values()) / max(1, len(delta_norms)),
        "max_delta_frobenius": max(delta_norms.values()) if delta_norms else 0.0,
        "metadata": metadata,
    }
    (output_dir / "merge_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[merge] complete: {len(modified_keys)} tensors modified across {len(shards)} shards "
        f"(pairs={total_pairs}, mean_frob={manifest['mean_delta_frobenius']:.4f})",
        flush=True,
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Memory-safe shard-by-shard BF16 LoRA merger.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--lora", action="append", required=True, help="Adapter path or path:weight")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    specs = [parse_lora_spec(raw) for raw in args.lora]
    merge_loras_streaming(args.base_model, specs, args.output_dir, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
