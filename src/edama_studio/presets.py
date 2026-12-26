from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelPreset:
    id: str
    label: str
    domain: str
    runtime: str
    hf_repo_id: str
    format_label: str
    disk_gib: float
    recommended_min_vram_gib: float
    supports_engram: bool
    supports_looped_lora: bool
    summary: str
    quant_kind: str = "bf16"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL_PRESETS: tuple[ModelPreset, ...] = (
    ModelPreset(
        id="rp-ternary",
        label="ロールプレイ特化 厳密3値化 (推奨)",
        domain="rp",
        runtime="edama_hybrid",
        hf_repo_id="StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary",
        format_label="PyTorch Q2_0 Ternary {-1, 0, +1}",
        disk_gib=12.2,
        recommended_min_vram_gib=6.0,
        supports_engram=True,
        supports_looped_lora=True,
        summary="6-8 GiB VRAM でハイブリッド CPU-SIMD 実行、12 GiB 以上で 23/23 MoE 層を全 GPU 常駐できます。",
        quant_kind="ternary",
    ),
    ModelPreset(
        id="rp-w4a8",
        label="ロールプレイ特化 W4A8",
        domain="rp",
        runtime="edama_hybrid",
        hf_repo_id="StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-w4a8",
        format_label="PyTorch Group-64 INT4 x FP8/INT8",
        disk_gib=19.04,
        recommended_min_vram_gib=8.0,
        supports_engram=True,
        supports_looped_lora=True,
        summary="3値化より表現精度を重視したい 8-24 GiB VRAM 環境向けの 4bit 版です。",
        quant_kind="w4a8",
    ),
    ModelPreset(
        id="rp-bf16",
        label="ロールプレイ特化 BF16 フル + キット",
        domain="rp",
        runtime="edama_hybrid",
        hf_repo_id="StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja",
        format_label="BF16 (低VRAM時は自動INT4変換)",
        disk_gib=59.57,
        recommended_min_vram_gib=8.0,
        supports_engram=True,
        supports_looped_lora=True,
        summary="フル精度 BF16 本体に加え、未編集 Engram と個別キャラ LoRA 作成キットを含みます。",
        quant_kind="bf16",
    ),
    ModelPreset(
        id="novel-bf16",
        label="日本語小説特化 BF16",
        domain="novel",
        runtime="edama_hybrid",
        hf_repo_id="StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-novel-ja",
        format_label="BF16 (低VRAM時は自動INT4変換)",
        disk_gib=58.34,
        recommended_min_vram_gib=8.0,
        supports_engram=False,
        supports_looped_lora=True,
        summary="日本語の情景描写と <think> 構成思考に特化した小説執筆モデルです。",
        quant_kind="bf16",
    ),
    ModelPreset(
        id="rp-gguf",
        label="ロールプレイ特化 GGUF (llama.cpp 用)",
        domain="rp",
        runtime="gguf_external",
        hf_repo_id="StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-gguf",
        format_label="GGUF TQ2_0 / MXFP4_MOE / Q4_0 / Q8_0",
        disk_gib=9.55,
        recommended_min_vram_gib=6.0,
        supports_engram=False,
        supports_looped_lora=False,
        summary="llama.cpp・LM Studio・KoboldCpp で使う方向けの外部ランタイム用バンドルです。",
        quant_kind="gguf",
    ),
    ModelPreset(
        id="novel-gguf",
        label="日本語小説特化 GGUF Q8_0 (llama.cpp 用)",
        domain="novel",
        runtime="gguf_external",
        hf_repo_id="StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-novel-ja-gguf",
        format_label="GGUF Q8_0 (8.51 bpw)",
        disk_gib=30.93,
        recommended_min_vram_gib=12.0,
        supports_engram=False,
        supports_looped_lora=False,
        summary="高精度 Q8_0 で小説執筆したい方向けの llama.cpp 用モデルです。",
        quant_kind="gguf",
    ),
    ModelPreset(
        id="rp-ternary-abliterated",
        label="ロールプレイ特化 厳密3値化 低拒否版",
        domain="rp",
        runtime="edama_hybrid",
        hf_repo_id="StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary-abliterated",
        format_label="PyTorch Q2_0 Ternary {-1, 0, +1} (Abliterated)",
        disk_gib=12.2,
        recommended_min_vram_gib=6.0,
        supports_engram=True,
        supports_looped_lora=True,
        summary="OR-Bench 拒否 -31.1%・Teacher KL 0.00246 の低拒否 3値化 RP 版です。6-8 GiB VRAM で Engram と併用できます。",
        quant_kind="ternary",
    ),
    ModelPreset(
        id="novel-bf16-abliterated",
        label="日本語小説特化 BF16 低拒否版",
        domain="novel",
        runtime="edama_hybrid",
        hf_repo_id="StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-novel-ja-abliterated",
        format_label="BF16 (低VRAM時は自動INT4変換, Abliterated)",
        disk_gib=58.34,
        recommended_min_vram_gib=8.0,
        supports_engram=False,
        supports_looped_lora=True,
        summary="文学 PPL 差分 +0.144% に抑えた低拒否 BF16 小説執筆モデルです。",
        quant_kind="bf16",
    ),
    ModelPreset(
        id="rp-gguf-abliterated",
        label="ロールプレイ特化 GGUF TQ2_0 低拒否版 (llama.cpp 用)",
        domain="rp",
        runtime="gguf_external",
        hf_repo_id="StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-abliterated-gguf",
        format_label="GGUF TQ2_0-Ternary (2.63 bpw, Abliterated)",
        disk_gib=9.55,
        recommended_min_vram_gib=6.0,
        supports_engram=False,
        supports_looped_lora=False,
        summary="llama.cpp 向けの厳密3値化 TQ2_0 低拒否 RP 版です。--llama-server-url プロキシにも対応します。",
        quant_kind="gguf",
    ),
    ModelPreset(
        id="novel-gguf-abliterated",
        label="日本語小説特化 GGUF Q8_0 低拒否版 (llama.cpp 用)",
        domain="novel",
        runtime="gguf_external",
        hf_repo_id="StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-novel-ja-abliterated-gguf",
        format_label="GGUF Q8_0 (8.51 bpw, Abliterated)",
        disk_gib=30.92,
        recommended_min_vram_gib=12.0,
        supports_engram=False,
        supports_looped_lora=False,
        summary="llama.cpp 向けの高精度 Q8_0 低拒否小説執筆版です。--llama-server-url プロキシにも対応します。",
        quant_kind="gguf",
    ),
)

VRAM_TIERS: tuple[dict[str, Any], ...] = (
    {"id": "6gb", "label": "6 GiB (ノートGPU向け)", "vram_budget_gib": 5.5, "headroom_gib": 1.8},
    {"id": "8gb", "label": "8 GiB (RTX 4060等)", "vram_budget_gib": 7.3, "headroom_gib": 2.1},
    {"id": "12gb", "label": "12 GiB (3値化 全GPU)", "vram_budget_gib": 11.4, "headroom_gib": 2.2},
    {"id": "16gb", "label": "16 GiB (T4 / RTX 4080)", "vram_budget_gib": 15.0, "headroom_gib": 2.6},
    {"id": "24gb", "label": "24 GiB (RTX 4090 / L4)", "vram_budget_gib": 22.8, "headroom_gib": 3.0},
    {"id": "auto", "label": "自動 (空きVRAM基準)", "vram_budget_gib": None, "headroom_gib": 2.6},
)

NOVEL_TEMPLATES: tuple[dict[str, str], ...] = (
    {
        "id": "literary",
        "label": "純文学・余韻",
        "system": "あなたは情景描写と人物心理の機微に優れた日本の小説家です。与えられた設定に従い、自然で読み応えのある日本語の小説本文を書いてください。",
        "prompt": "冬の終わりに、海辺の無人駅で十年ぶりに再会した幼馴染二人の場面を一人称で書いてください。雨の匂いと錆びた券売機の描写を含め、400字程度で余韻を残してください。",
    },
    {
        "id": "fantasy",
        "label": "幻想譚",
        "system": "あなたは静謐で幻想的な物語を得意とする日本の小説家です。五感に訴える比喩と抑制された会話で場面を描いてください。",
        "prompt": "時計修理屋の青年が、針のない懐中時計を差し出した見知らぬ女性と交わす導入シーンを三人称で書いてください。",
    },
    {
        "id": "mystery",
        "label": "ミステリ導入",
        "system": "あなたは伏線と違和感の配置に優れた日本のミステリ作家です。冷静な観察描写から謎を立ち上げてください。",
        "prompt": "雨の夜、閉店直前の古書店に一冊だけ濡れたまま返却されていた辞書から始まる導入を、一人称で500字程度書いてください。",
    },
    {
        "id": "historical",
        "label": "時代小説",
        "system": "あなたは端正な語彙と季節感に富む時代小説家です。現代スラングを避け、所作と空気感で人物を描き分けてください。",
        "prompt": "夕立の上がった長屋の軒先で、研ぎ師と若い侍が短い言葉を交わす場面を書いてください。",
    },
    {
        "id": "dark",
        "label": "ダークファンタジー",
        "system": "あなたは重厚で退廃的な世界観を描く日本の小説家です。過度な説明を省き、光と影・音・匂いで緊張感を演出してください。",
        "prompt": "灰が降り積もる廃教会の地下室で、封印を解くか迷う旅の騎士の独白と行動を書いてください。",
    },
)


def list_presets_payload() -> dict[str, Any]:
    return {
        "models": [p.to_dict() for p in MODEL_PRESETS],
        "vram_tiers": list(VRAM_TIERS),
        "novel_templates": list(NOVEL_TEMPLATES),
    }


def get_preset(preset_id: str) -> ModelPreset | None:
    for p in MODEL_PRESETS:
        if p.id == preset_id or p.hf_repo_id == preset_id:
            return p
    return None
