from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Role = Literal["system", "user", "assistant"]
Domain = Literal["novel", "rp"]


@dataclass(frozen=True)
class ChatTurn:
    role: Role
    content: str
    reasoning_content: str = ""

    def to_dict(self) -> dict[str, str]:
        data = {"role": self.role, "content": self.content}
        if self.reasoning_content:
            data["reasoning_content"] = self.reasoning_content
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ChatTurn:
        role = raw["role"]
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"Unsupported role: {role!r}")
        return cls(
            role=role,
            content=str(raw.get("content", "")),
            reasoning_content=str(raw.get("reasoning_content", "")),
        )


@dataclass(frozen=True)
class TrainingSample:
    sample_id: str
    source: str
    domain: Domain
    turns: tuple[ChatTurn, ...]
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.turns:
            raise ValueError(f"Sample {self.sample_id} has no turns")
        if not any(t.role == "assistant" and t.content.strip() for t in self.turns):
            raise ValueError(f"Sample {self.sample_id} has no non-empty assistant turn")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "source": self.source,
            "domain": self.domain,
            "turns": [t.to_dict() for t in self.turns],
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TrainingSample:
        domain = raw["domain"]
        if domain not in ("novel", "rp"):
            raise ValueError(f"Unsupported domain: {domain!r}")
        return cls(
            sample_id=str(raw["sample_id"]),
            source=str(raw["source"]),
            domain=domain,
            turns=tuple(ChatTurn.from_dict(t) for t in raw["turns"]),
            tags=tuple(str(x) for x in raw.get("tags", ())),
        )


@dataclass(frozen=True)
class LoraTrainConfig:
    base_model: str = "third-intelligence/edama-petit-0.1-31b-a3b"
    output_dir: str = "adapters/edama-lora"
    train_file: str = ""
    val_file: str = ""
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_loops: int = 1
    # PEFT rejects out_proj/conv1d on nemotron_h because Mamba fused kernels read raw weights directly.
    target_modules: tuple[str, ...] = (
        "in_proj",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "up_proj",
        "down_proj",
    )
    max_seq_len: int = 2560
    per_device_batch_size: int = 2
    grad_accum_steps: int = 8
    lr: float = 1.5e-4
    weight_decay: float = 0.01
    num_epochs: float = 1.5
    max_steps: int = -1
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    pad_to_multiple_of: int = 128
    eval_every_steps: int = 50
    max_eval_batches: int = 128
    seed: int = 42
    min_free_vram_gib: float = 70.0
    low_vram: bool = False
    vram_budget_gib: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EngramHyperConfig:
    tokenizer_name_or_path: str = "third-intelligence/edama-petit-0.1-31b-a3b"
    layer_ids: tuple[int, ...] = (2, 16)
    hidden_size: int = 2688
    max_ngram_size: int = 3
    n_embed_per_ngram: int = 512
    n_head_per_ngram: int = 8
    engram_vocab_size: tuple[int, ...] = (131072, 131072)
    kernel_size: int = 4
    norm_eps: float = 1e-5
    pad_id: int = 1
    seed: int = 42
    vocab_size: int = 65280

    def __post_init__(self) -> None:
        expected_ngrams = self.max_ngram_size - 1
        if len(self.engram_vocab_size) != expected_ngrams:
            raise ValueError(
                f"engram_vocab_size length {len(self.engram_vocab_size)} != max_ngram_size - 1 ({expected_ngrams})"
            )
        if self.n_embed_per_ngram % self.n_head_per_ngram != 0:
            raise ValueError("n_embed_per_ngram must be divisible by n_head_per_ngram")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["layer_ids"] = list(self.layer_ids)
        data["engram_vocab_size"] = list(self.engram_vocab_size)
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EngramHyperConfig:
        return cls(
            tokenizer_name_or_path=str(raw["tokenizer_name_or_path"]),
            layer_ids=tuple(int(x) for x in raw["layer_ids"]),
            hidden_size=int(raw["hidden_size"]),
            max_ngram_size=int(raw["max_ngram_size"]),
            n_embed_per_ngram=int(raw["n_embed_per_ngram"]),
            n_head_per_ngram=int(raw["n_head_per_ngram"]),
            engram_vocab_size=tuple(int(x) for x in raw["engram_vocab_size"]),
            kernel_size=int(raw["kernel_size"]),
            norm_eps=float(raw.get("norm_eps", 1e-5)),
            pad_id=int(raw.get("pad_id", 1)),
            seed=int(raw.get("seed", 42)),
            vocab_size=int(raw.get("vocab_size", 65280)),
        )


def read_jsonl_samples(path: Path) -> list[TrainingSample]:
    import json

    samples: list[TrainingSample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            samples.append(TrainingSample.from_dict(json.loads(line)))
    return samples


def write_jsonl_samples(path: Path, samples: list[TrainingSample]) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
