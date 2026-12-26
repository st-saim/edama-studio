# Edama Studio（Apple Silicon / macOS MPS 対応フォーク）

> このリポジトリ（`st-saim/edama-studio`）は、本家 [`yebisu0529-ship-it/edama-studio`](https://github.com/yebisu0529-ship-it/edama-studio)（commit `71719fd` 同期済み）に対する **非公式の Apple Silicon（macOS / PyTorch MPS + Fused Metal）対応フォーク** です。
>
> このブロックにフォークの変更点・Mac 特有の注意点・導入手順・実測結果をまとめています。区切り線（`---`）以下に **本家 README 原文をそのまま** 収録しています。

---

## 1. 本家からの主な変更点

- **Apple Silicon（MPS）共通対応**
  - `src/edama_ft/device_utils.py` を追加し、`compact_moe.py`・`ternary_moe.py`・`w4a8_moe.py`・`train_lora.py`・`engram_edit.py`・`infer.py`・`runtime.py`・`cpu_moe.py`・`generation.py`・`__main__.py` の CUDA ハードコードを解除しました（`edama_ft.infer` / `edama_ft.engram_edit` / `edama_ft.train_lora` の各 CLI も MPS で動作します）。
- **Fused Metal カーネル（`torch.mps.compile_shader`・Xcode / ビルドツール不要）**
  - `src/edama_ft/mps_ternary_kernel.py`: 厳密 3 値化 MoE（`Q2_0`）
  - `src/edama_ft/mps_int4_kernel.py`: `INT4` / `W4A8` MoE
  - `src/edama_ft/mps_mamba2_kernel.py`: Mamba-2 `T=1` デコード
- **ユニファイドメモリ最適化**
  - MPS 実行時の GPU→CPU 同期を除去し、`engram_cpu_offload` を自動で無効化して全層 GPU 常駐させます。
- **テスト追加・arm64 対応**
  - `tests/test_mps_support.py` を追加し、`tests/test_cpu_moe_kernel.py` の Rust AVX2+FMA チェックを arm64（`has_avx2_fma == False`）に対応させました。
  - macOS（Apple M4 Pro / MPS）で `pytest -v tests/` 全 **`36 passed`** を確認済みです。

## 2. Mac 特有の注意点・非対応・制限事項（公式 CUDA 版との差異）

- **初回プリフィル時のフォールバック警告は正常**
  - 起動後の初回生成時に `causal_conv1d_fn` / `mamba_chunk_scan_combined` が PyTorch リファレンス実装へフォールバックする通知が出ますが、**正常** です（1 トークンずつのデコード側は Fused Metal Mamba-2 カーネルで高速処理されます）。
- **Python バージョン注意**
  - Homebrew の `python3` が `3.15` など新しく PyTorch arm64 ホイール解決に失敗する場合は、`python3.14 -m venv .venv` のように **`3.11〜3.14`** を指定してください。
- **16 GB Mac での PyTorch MPS 推論は非推奨**
  - `rp-ternary`（`12.2 GiB`）でも OS メモリと合わせて上限ギリギリになりやすいため、PyTorch MPS はユニファイドメモリ **24 GB 以上** を推奨します。16 GB 環境では GGUF `TQ2_0`（`9.55 GiB`）+ `llama.cpp`（Metal）を使用してください。
- **BF16 非量子化（約 60 GiB）のままのロード不可**
  - 96〜128 GB 級 Mac 以外ではメモリ不足になります。`Edama Studio` は起動時に自動で `compact_moe` による Group-64 INT4 化を行います。
- **ARM NEON オフロード非採用**
  - Apple Silicon は CPU / GPU がユニファイドメモリを共有するため、CPU オフロードではなく **全層 GPU 常駐 + Metal カーネル** で高速化する設計です。
- **NVIDIA CUDA 専用機能（macOS 非対応 / 自動フォールバック）**
  - `mamba-ssm` / `causal-conv1d` CUDA カーネル（プリフィル・学習は PyTorch 参照実装）
  - `W4A8` の FP8 Tensor Core（`torch._scaled_mm`）→ 自動で `dynamic_int8_per_token` にフォールバック
  - `pin_memory`、CUDA `fused` AdamW、マルチ GPU（`CUDA_VISIBLE_DEVICES`）
- **対象アーキテクチャ**: `NemotronHForCausalLM`（`edama-petit-0.1-31b-a3b` ファミリー）専用です。Llama / Qwen 等は非対応です。
- **動作切り分け・フォールバック用オプション / 環境変数**
  - `--cpu-only`: MPS を無効化し CPU + C++17 `.dylib` で実行
  - `EDAMA_DISABLE_MPS_METAL_KERNEL=1`: Fused Metal MoE カーネルを無効化
  - `EDAMA_DISABLE_MPS_MAMBA2_KERNEL=1`: Fused Metal Mamba-2 デコードカーネルを無効化

## 3. macOS（Apple Silicon）導入・起動手順

### インストール

- **推奨環境**: Apple Silicon（M1/M2/M3/M4）、ユニファイドメモリ **24 GB 以上**、Python `3.11〜3.14`、MPS / `torch.mps.compile_shader` 対応 PyTorch

```bash
git clone https://github.com/st-saim/edama-studio.git
cd edama-studio
python3.14 -m venv .venv   # Python 3.11〜3.14 を推奨
source .venv/bin/activate
pip install -e .
```

### 起動（MPS GPU + Fused Metal カーネル）

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 edama-studio --preload rp-ternary --open-browser
# 低拒否版を使う場合:
PYTORCH_ENABLE_MPS_FALLBACK=1 edama-studio --preload rp-ternary-abliterated --open-browser
```

- 起動すると `adapters/edama-rp-engram` を自動検出し、MPS では `engram_cpu_offload` を自動で無効化して GPU 常駐させます。
- ステータス API の `backend` が `metal_ternary+mamba2_fused`（W4A8 は `metal_w4a8+mamba2_fused`、INT4 は `metal_int4+mamba2_fused`）になっていれば有効です。

### Mac ローカルでの `Looped LoRA` 学習例（MPS）

```bash
# 1. 口調データセットを変換
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m edama_ft.character_dataset \
  --input ./char_dialogues.jsonl \
  --profile ./character_profile.json \
  --output-dir ./work_char/my_char \
  --tokenizer StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary \
  --max-seq-len 512

# 2. Looped LoRA を MPS で学習
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m edama_ft.train_lora \
  --base-model StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary \
  --train-file ./work_char/my_char/char_train.jsonl \
  --val-file ./work_char/my_char/char_val.jsonl \
  --output-dir ./work_char/my_char/lora \
  --low-vram --vram-budget-gib 32.0 \
  --lora-r 32 --lora-alpha 64 --lora-loops 3 --max-seq-len 512 \
  --batch-size 1 --grad-accum 4 --lr 2.5e-4 --max-steps 60 --eval-every 30 --resume
```

### `llama.cpp`（Metal GPU）とのプロキシ併用

`EngramEdit` や `Looped LoRA` が不要で最高速のチャット・小説生成のみ使いたい場合は、`llama.cpp` の Metal バックエンドを `Edama Studio` のコンテキスト圧縮プロキシ越しに利用できます。

```bash
# ターミナル 1: llama-server (Metal GPU)
llama-server -m edama-petit-0.1-31b-a3b-roleplay-ja-MXFP4_MOE.gguf \
  -ngl 99 -c 4096 --no-context-shift -ctk f16 -ctv f16 --port 8080 --jinja

# ターミナル 2: Edama Studio 圧縮プロキシ
edama-studio --cpu-only --llama-server-url http://127.0.0.1:8080
```

## 4. 実測ベンチマーク（Apple M4 Pro 48 GB）& 全 10 プリセット対応状況

### 速度ベンチマーク（`roleplay-ja-ternary` + 初期 `Engram`）

macOS arm64、Python `3.14`、PyTorch `2.16.0`、23/23 MoE 常駐、`EdamaEngramSidecar`（`535 MB`）での実測です。

| 構成 | バックエンド | TTFT | デコード速度 | 合計（お茶プロンプト） | ピークメモリ |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU（C++17 `.dylib`） | `cpp17+multithread` | — | ~0.23 tok/s (wall) | `51.21 s` | — |
| MPS（素の PyTorch） | BF16 展開 | `5.01 s` | `2.27 tok/s` | `9.42 s` | `13.04 GiB` |
| MPS + Metal 3 値化 MoE | `metal_ternary_fused` | `0.246 s` | `19.89〜22.11 tok/s` | `0.65 s` | `12.07 GiB` |
| **MPS + MoE 同期除去 + Metal Mamba-2** | **`metal_ternary+mamba2_fused`** | **`0.292 s`** | **`42.53〜42.63 tok/s`** | **`0.48 s`** | **`12.06 GiB`** |

- **Greedy（`temperature=0`）出力一致**: 2 プロンプト（お茶・古書店）で `metal_ternary+mamba2_fused` vs PyTorch 参照実装が **2/2 完全一致**（`40.51〜40.76 tok/s` vs `2.26〜2.29 tok/s`、TTFT `0.260〜0.324 s` vs `4.894〜5.211 s`）
- **ライブ `EngramEdit`（MPS, 5 step）**: `235.35 s`（`lm_loss: 3.1085 → 0.5343` / `probe_nll: 2.0721 → 1.3787`）
- **ローカル `Looped LoRA` 学習（MPS, `r=16, loops=3, seq=512`, 2 step）**: `59.05 s`、ピーク `11.55 GiB`（`train_loss: 2.6491 → 2.2888` / `val_loss: 2.7977 → 2.7617`）
- **4 スロット Hybrid プレフィックスキャッシュ**: マルチターン 2 ターン目で `46/81` トークンヒット（`hit_rate=0.5974`）

### 全 10 モデルプリセット対応状況マトリクス（macOS / Apple Silicon）

| プリセット / モデル | 形式 | macOS での実行方式 | Metal カーネル | 推奨メモリ | 実測 / 状態 |
| --- | --- | --- | --- | --- | --- |
| **`rp-ternary`**（厳密3値化・推奨） | `Q2_0` (`12.2 GiB`) | `Edama Studio` MPS（23/23 MoE 常駐） | `metal_ternary+mamba2_fused` | **24 GB+** | **実機 31B 検証済**（`42.5〜42.6 tok/s`, ピーク `12.06 GiB`, `EngramEdit` / `Looped LoRA` 可） |
| **`rp-ternary-abliterated`**（低拒否版） | `Q2_0` (`12.2 GiB`) | `Edama Studio` MPS（23/23 MoE 常駐） | `metal_ternary+mamba2_fused` | **24 GB+** | **実機 31B 検証済**（`40.82 tok/s`, TTFT `0.24 s`, ピーク `11.93 GiB`） |
| **`rp-w4a8`** | Group-64 `INT4 × INT8` (`19.0 GiB`) | `Edama Studio` MPS（23/23 MoE 常駐） | `metal_w4a8+mamba2_fused` | **32 GB+**（24 GB では一部 CPU 退避） | **単層ベンチ検証済**（実サイズ 1 層 `T=1`: `10.76 → 0.35 ms`, **`31.0×`**, `T=43`: `193.76 → 6.73 ms`, **`28.8×`**, `rel_err=0.0083`）※実機 31B 重み DL 未計測 |
| **`rp-bf16`**（フル + キット） | BF16 (`59.6 GiB`) → 起動時 `INT4` 化 | `Edama Studio` MPS（`compact_moe` 逐次 INT4 化） | `metal_int4+mamba2_fused` | **32 GB+** + 空きディスク `65 GB+` | **単層ベンチ検証済**（実サイズ 1 層 `T=1`: `10.98 → 0.33 ms`, **`33.0×`**, `T=43`: `197.71 → 6.58 ms`, **`30.0×`**, `rel_err=0.0055`）※実機 31B 重み DL 未計測 |
| **`novel-bf16`**（小説） | BF16 (`58.3 GiB`) → 起動時 `INT4` 化 | `Edama Studio` MPS（`compact_moe` 逐次 INT4 化） | `metal_int4+mamba2_fused` | **32 GB+** + 空きディスク `65 GB+` | `rp-bf16` と同じ `Int4NemotronHExperts` 経路（※実機 31B 重み DL 未計測） |
| **`novel-bf16-abliterated`**（低拒否版） | BF16 (`58.3 GiB`) → 起動時 `INT4` 化 | `Edama Studio` MPS（`compact_moe` 逐次 INT4 化） | `metal_int4+mamba2_fused` | **32 GB+** + 空きディスク `65 GB+` | `novel-bf16` と同じ `Int4NemotronHExperts` 経路（※実機 31B 重み DL 未計測） |
| **`rp-gguf`** | GGUF (`9.55〜30.9 GiB`) | `llama-server`（Metal）+ `--llama-server-url` プロキシ | `llama.cpp` Metal | **16 GB+**（`Q8_0` は 48 GB+ 推奨） | **実機検証済**（`MXFP4_MOE`: **`50.5 tok/s`**, Prompt `73.4 tok/s`）※`EngramEdit` / `Looped LoRA` 非対応 |
| **`rp-gguf-abliterated`**（低拒否版） | GGUF `TQ2_0` (`9.55 GiB`) | `llama-server`（Metal）+ `--llama-server-url` プロキシ | `llama.cpp` Metal | **16 GB+** | `rp-gguf` と同一ランタイム（※実機 31B 重み DL 未計測、`EngramEdit` / `Looped LoRA` 非対応） |
| **`novel-gguf`** | GGUF `Q8_0` (`30.9 GiB`) | `llama-server`（Metal）+ `--llama-server-url` プロキシ | `llama.cpp` Metal | **48 GB+** | **実機動作検証済**（`Q8_0`、`llama.cpp` Metal）※`EngramEdit` / `Looped LoRA` 非対応 |
| **`novel-gguf-abliterated`**（低拒否版） | GGUF `Q8_0` (`30.92 GiB`) | `llama-server`（Metal）+ `--llama-server-url` プロキシ | `llama.cpp` Metal | **48 GB+** | **実機検証済**（`Q8_0`: **`47.8 tok/s`**, Prompt `109.6 tok/s`、`llama.cpp` Metal）※`EngramEdit` / `Looped LoRA` 非対応 |

---

<!-- 以下、本家 yebisu0529-ship-it/edama-studio の README 原文（commit 71719fd） -->

# Edama Studio

<p align="center"><img src="src/edama_studio/assets/hero_novel_ja.png" alt="日本語小説特化" width="49%"> <img src="src/edama_studio/assets/hero_rp_character_kit_ja.png" alt="日本語ロールプレイ特化" width="49%"></p>

`Edama Studio` は、`third-intelligence/edama-petit-0.1-31b-a3b`（52 層 Hybrid Mamba-2 + Attention + 128-expert MoE、総パラメータ 31.2B / 活性 3.2B）向けの、**省 VRAM ハイブリッド推論エンジン + OpenAI 互換サーバー + 日本語小説・キャラクターロールプレイ Web スタジオ** です。

`llama.cpp` や `vLLM` では動かない **外付け条件付きメモリ `EdamaEngramSidecar`（`EngramEdit`）** と **厳密 3 値化モデルの記憶保持を支える `Looped LoRA`（`num_loops=3`）** を、**`6〜8 GiB` 級の単一 GPU VRAM** で動かすために設計しました。外部 Web フレームワーク（FastAPI や Gradio）は使わず、Python 標準ライブラリ `ThreadingHTTPServer` と SSE ストリーミングだけで構成しています。

---

## なぜ 31.2B モデルが 5〜8 GiB VRAM で動くのか

`edama-petit-0.1-31b-a3b` は、総パラメータの **94.08%**（`29.37B`、23 層 × 128 個）がルーテッド MoE Expert で構成されています。

- 常時計算する非 Expert 層（Mamba-2 SSM・Attention・Shared Expert・埋め込み層）は、BF16 フル精度でも実測 **`3.46 GiB`** です。
- 52 層の大半が定数状態の Mamba-2 層（23 層）であり、Full Attention は 6 層だけのため、文脈を伸ばしても KV キャッシュが増えにくい構造です。
- 1 トークンごとに発火する Expert は 128 個中 6 個だけです。オフロードした MoE 層は CPU RAM 上に置いたまま **C++17（OpenMP + AVX2/FMA）** または **Rust（常駐スレッドプール）** のネイティブ SIMD カーネルで直接計算し、GPU へは隠れ状態ベクトル（`2688` 次元・約 `5.4 KB`）だけを戻します。

```mermaid
flowchart LR
  U["Web Studio / SillyTavern"] -->|"HTTP / SSE (/api/*, /v1/chat/completions)"| S["Edama Studio Server (stdlib)"]
  S --> R["RuntimeManager (hot-swap LoRA & Engram)"]
  R --> G["Single GPU (3.46 GiB BF16 + 4 MoE layers + Looped LoRA)"]
  G -->|"5.4 KB hidden / token"| C["Native CPU-SIMD MoE (19 offloaded layers, 0 B temp VRAM)"]
  C -->|"5.4 KB delta / token"| G
  G <-->|"Layer 2 & 16 hooks"| E["EdamaEngramSidecar (560 MB pinned CPU RAM)"]
```

---

## 実測ベンチマーク（8.0 GiB ハード上限・単一 GPU 1）

実機で `torch.cuda.set_per_process_memory_fraction(8.0 / total_gib, 0)` を先頭で適用し、`StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary`（`moe_gpu=4/23`・`moe_cpu_pinned=19/23`、`EdamaEngramSidecar(cpu_offload=True)` 装着、`max_cpu_batch_tokens=1024`）を計測した結果です（ログは [benchmarks/hybrid_8gb_verification.json](benchmarks/hybrid_8gb_verification.json)）。

- 測定環境は単一 GPU（`NVIDIA RTX PRO 6000 Blackwell Max-Q`, `CUDA_VISIBLE_DEVICES=1`, `8.0 GiB` 上限）、CPU は Ryzen 9 7950X3D（WSL2, `OMP_PROC_BIND=close OMP_PLACES=cores`）、バックエンドは `cpp17+avx2+fma+multithread`（自動既定 8 物理スレッド）、各 1 試行（4 トークンウォームアップ後に 15 トークン生成）です。

| 実行方式 | TTFT（初回応答） | 全体速度 (`wall_tok/s`) | デコード速度 (`decode_tok/s`) | ピーク VRAM (Alloc / Reserved) | 出力一致 |
| --- | ---: | ---: | ---: | ---: | --- |
| 従来 PyTorch PCIe オフロード | `1.59 s` | `3.83 tok/s` (`3.91 s`) | `6.02 tok/s` | `5.175` / `5.221 GiB` | 基準 |
| **Native C++17 AVX2/FMA ハイブリッド** | **`0.83 s`** (`1.92×`) | **`9.08 tok/s`** (`2.37×`) | **`16.93 tok/s`** (`2.81×`) | **`5.100`** / **`5.221 GiB`** | 完全一致 |

両方式とも同一シードで `'雨の夜、温かいお茶を飲みながら、私は静かに自分を見つめる。'` を完全一致で出力しました。OpenAI 互換 SSE `/v1/chat/completions` も同じプロセス上で `'雨の中で、どうぞ本を見つけてください。'` をストリーミング返却しています。

- **律速要因と限界。** 19 層の CPU-MoE 単体マイクロベンチマークでは、デフォルト 32 スレッド（SMT + デュアル CCD 跨ぎ）だと `38.59 ms/層` まで悪化し、物理 8 スレッドで `1.38 ms/層`（CUDA 転送込み `26.2 ms/tok`）、16 スレッドピン留めで `1.42 ms/層` が上限でした。そのため自動既定スレッド数は `(cores / 2).clamp(1, 8)` に固定しています。なお上記速度はハイエンドワークステーションのメモリ帯域と Blackwell 非 Expert 層の値を含むため、一般 PC の DDR4/DDR5 環境ではこれより低くなる点に注意してください。

---

## 主な機能

1. **小説執筆スタジオ（`小説執筆スタジオ`）**
   - ジャンル別テンプレート（純文学・幻想譚・ミステリ・時代小説・ダークファンタジー）を内蔵しています。
   - **2 段階 `<think>` 構成執筆** により、「1. プロット構成を生成」で出た日本語構成案を人間が編集してから「2. この構成で本文を執筆」できます。
   - 連作時の冒頭再出力を防ぐ直前本文抜粋コンテキストと `repetition_penalty=1.08`、**縦書き / 横書き切替**、Markdown / TXT 保存に対応しています。
2. **キャラ RP・Engram スタジオ（`キャラRP・Engramスタジオ`）**
   - モデル本体と未編集 `adapters/edama-rp-engram/` には特定キャラクターの人格は固定されていません。
   - `AI_AGENT_HOWTO_JA.md` 開始プロンプトのワンクリックコピーと、AI エージェントが作った 3 ファイル（`character_profile.json`・`char_dialogues.jsonl`・`char_lore.json`、CSV/Markdown 台本可）の一括インポート・品質検査・`Looped LoRA` 学習起動を備えています。
   - ベース 31B モデルを再読み込みせずに **`LoRA` / `Engram` を即時切替** でき、ライブ `EngramEdit` ボタンで口癖や固有名詞を書き込めます（`--lora` 装着時は自動で `steps=30 / lr=0.02 / lambda_anchor=2.0` と `eval_paraphrases` NLL 最良時点へのロールバックが有効）。
3. **エンジン設定・OpenAI 互換 API（`エンジン設定・OpenAI API`）**
   - 10 種類の `StudioYebisu-ship-it` プリセット（通常版 6 種と低拒否版 4 種）、VRAM バジェット選択（`6 GiB` / `8 GiB` / `12 GiB` / `16 GiB` / `24 GiB` / `自動`）、52 層ハイブリッド配置マップ（`linear_attention` / `full_attention` / `moe` GPU / `moe` CPU-SIMD / Engram Hook）を表示します。
   - `EpochAnchorStore` 自動コンテキスト圧縮、`HybridPrefixCache` ヒット統計、および外部 `llama-server` 向け `--llama-server-url` プロキシ設定を管理できます（`POST /api/compaction`・`POST /api/rp/compact`・`POST /api/kv-cache`・`POST /api/upstream`）。
   - SillyTavern や OpenWebUI からそのまま接続できる `/v1/models` と `/v1/chat/completions`（`stream: true` SSE・`reasoning_content`・`repetition_penalty` 対応）を提供します。

---

## 長文コンテキスト圧縮と Hybrid KV + Mamba-2 + Engram キャッシュ

### 2 万トークン超で文脈が崩れる原因

`NemotronHForCausalLM`（52 層）は 23 層の Mamba-2 SSM 層（固定約 `47.3 MiB` の再帰状態）と 6 層の Full Attention 層（`num_key_value_heads=2`、`head_dim=128`、RoPE なしの NoPE）で構成されています。Full Attention 6 層全体の BF16/FP16 KV キャッシュは `6 KiB/token`（`4,096` トークンで `24.0 MiB`、`8,192` トークンで `48.0 MiB`）しか消費しません。

- GGUF メタデータは `context_length = 262144` を宣言していますが、`llama.cpp` で `--context-shift` を有効にすると Attention KV の中間トークンだけが捨てられ、巻き戻せない Mamba-2 再帰状態と不整合が起きます。
- `-ctk q4_0` や `-ctk q8_0` による KV 量子化は、削減量が `24 MiB` 未満である一方、2 KV ヘッドの NoPE 精度を落とします。
- 2 万トークン超の生ログをそのまま流すと、学習時の `<= 4,096` トークン分布を超えて Mamba-2 の固定状態が薄まります。
- SillyTavern の Author's Note のように履歴途中へ `role: "system"` を挟むと、`chat_template.jinja` が `System message must be at the beginning.` で失敗します。

### Epoch-Anchored Hysteresis 圧縮（`src/edama_studio/compaction.py`）

- RP と `/v1/chat/completions` は既定 `4,096` トークン（`--rp-max-context 4096`）、小説続きは既定 `6,144` トークン（`--novel-max-context 6144`）で自動圧縮します。圧縮モードは `--compaction-mode extractive|sliding|off` で選べます。
- 上限超過時に `target_ratio=0.72` まで古いターンを退避し、`EpochAnchorStore` が要約アンカーを 8 から 12 ターン連続で固定してプレフィックス一致率を維持します。
- 履歴途中の `role: "system"` メッセージは `[場面・進行メモ]` へ折り畳みます。過去ターンの `<think>...</think>` ブロックは除去し、OpenAI 配列形式の `content` も正規化します。単一のキャラカードが予算を超えた場合は先頭 `70%` と末尾 `30%` を保持します。

### 4 スロット Hybrid KV + Mamba-2 + Engram プレフィックスキャッシュ（`src/edama_studio/kv_cache.py`）

- `DynamicCache`（Attention KV 6 層と Mamba-2 23 層の `conv_states` / `recurrent_states`）および `EdamaEngramSidecar` のスライディング履歴を同期した状態で CPU RAM に保持します（`--kv-cache-slots 4`、`--no-kv-cache` で無効化）。
- `--kv-snapshot-int8` を指定すると、CPU へ退避した Attention KV スナップショットをヘッド・トークン単位の対称 INT8 で圧縮します。
- プロンプトを `<|im_start|>assistant\n` の直後で分割し（`len(prefix) <= len(full_ids) - 1`）、増分トークンだけを分割チャンク（CPU-MoE は `16` トークン、GPU は `512` トークン）でプリフィルします。

### 外部 `llama.cpp`（`Q8_0.gguf` / `TQ2_0.gguf`）の推奨起動とプロキシ

`llama-server` 単体で GGUF 版を使う場合は、コンテキスト長を絞ってシフトを無効化し、KV キャッシュを `f16` で固定します。長編小説では `-c 8192` を指定してください。

```bash
llama-server -m edama-petit-0.1-31b-a3b-roleplay-ja-Q8_0.gguf -c 4096 --no-context-shift -ctk f16 -ctv f16 --port 8080
```

モデル重みを二重に読み込まず圧縮だけを通すには、`--cpu-only --llama-server-url` を付けて起動します。`EpochAnchorStore` 圧縮、履歴途中 `system` の折り畳み、および `cache_prompt: true` / `id_slot: 0` のスロット再利用が有効になります。

```bash
edama-studio --cpu-only --llama-server-url http://127.0.0.1:8080
```

### 8.0 GiB ハード上限での実測（圧縮 + `HybridPrefixCache`）

[`benchmarks/kv_compaction_8gb_verification.json`](benchmarks/kv_compaction_8gb_verification.json) に、`edama-petit-0.1-31b-a3b-roleplay-ja-ternary-abliterated`（`moe_gpu=5/23`, `moe_cpu_pinned=18`, `max_cpu_batch_tokens=16`）を `8.0 GiB` 上限で計測した結果を収めています。

- `18,101` トークンの長文ログを `42.95 ms` で `2,669` トークン（退避 `194` ターン、維持 `29` ターン、履歴途中 `system` 1 件折り畳み）へ圧縮し、初期約束の 3 項目（`銀の懐中時計`・`北の灯台`・`金曜`）をすべて想起しました。
- 全ターンで `peak_reserved_gib` は `5.822 GiB`、2 スロットの CPU スナップショット合計は `210.1 MiB` でした。
- TTFT は初回コールド（`2,665` 新規プリフィル）の `66.823 s` から、2 ターン目（`hit_rate=96.84%`、`epoch_reused=true`、増分 `87` トークン）で `2.133 s`（`31.3×`）、同一ターンのリトライ（`hit_rate=100.0%`、増分 `0` トークン）で `0.242 s`（`276.1×`）へ短縮されました。初回コールドの `66.823 s` は CPU 側 18 層の `max_cpu_batch_tokens=16` が律速要因です。

---

## クイックスタート

### 1. インストール

#### Ubuntu / WSL2 / Google Colab（推奨）

C++17 ネイティブ CPU-MoE カーネルと Triton Mamba カーネルに必要なビルドツールを先に入れてからインストールします。

```bash
sudo apt-get update && sudo apt-get install -y build-essential python3-dev
git clone https://github.com/yebisu0529-ship-it/edama-studio.git
cd edama-studio
pip install -e .
```

`uv` を使う場合も同じ環境で `uv pip install -e .` を実行できます。

#### Windows（PowerShell）

通常の `uv pip install -e .` や `pip install -e .` では CPU 専用版の PyTorch が入ることがあるため、必ず CUDA 版（例 `cu128`）を明示指定してインストールします。

```powershell
git clone https://github.com/yebisu0529-ship-it/edama-studio.git
cd edama-studio
uv pip install --torch-backend=cu128 -e .
```

`pip` を使う場合は先に CUDA 版 PyTorch を入れます。

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

Windows ネイティブでは Linux 専用の `kernels-community/causal-conv1d` および `mamba-ssm` ハブカーネルを自動でスキップし、PyTorch 参照実装へ安全にフォールバックします。また x86_64 Windows 向けに静的 CRT リンク済みのネイティブ AVX2+FMA CPU-MoE DLL（`src/edama_studio/prebuilt/edama_cpu_moe_win_amd64.dll`、`rust-cdylib+avx2+fma+multithread`）を同梱しているため、Rust や C++ コンパイラを入れずにそのまま高速動作します。

- `EDAMA_CPU_MOE_BACKEND=pytorch` はフォールバックの計測用です。通常利用時は未設定（または `auto`）にしてください。`pytorch` を指定したまま CUDA / ROCm GPU で実行した場合も、CPU FP32 展開ではなく pinned PCIe 経由のアクティブ Expert GPU `bmm` へ委譲します。
- モデルを再ダウンロード・更新する場合は、`huggingface_hub >= 1.0` に同梱される `hf` コマンドを使います（Windows は `hf.exe`）。例として `hf download StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary --force-download` を実行します。
- `EngramEdit` の編集元パスは、ロードしたモデル（Hugging Face キャッシュ内のスナップショットを含む）に同梱された `adapters/edama-rp-engram` を自動検出します。
- `EngramEdit` の記憶 JSON は `{"edits": [{"system": "...", "prompt": "...", "answer": "..."}]}` だけでも実行できます。`eval_paraphrases` と `unrelated_controls` を省略すると、自動で `edits` と既定の一般知識コントロール 2 件を補完します。
- Gemini 4 Neon でのキャラ会話合成スクリプトも使う場合は `pip install -e ".[neon]"` を実行します。

### 2. 起動

8 GiB GPU で厳密 3 値化モデルを自動プリロードしてブラウザを開く例です。

```bash
edama-studio --preload rp-ternary --vram-budget-gib 7.3 --open-browser
```

起動後にブラウザで `http://127.0.0.1:7860` を開きます。OpenAI 互換 API のベース URL は `http://127.0.0.1:7860/v1` です。

- 複数 GPU 環境では `--gpu <番号>` で **必ず単一 GPU** を指定します（マルチ GPU 分散は使用しません）。
- GPU を使わず確認したい場合は `--cpu-only` を指定します。
- ネイティブ CPU-MoE バックエンドを明示切替したい場合は環境変数 `EDAMA_CPU_MOE_BACKEND=cpp|rust|pytorch` を指定します。

### 3. SillyTavern / OpenAI Python SDK からの接続

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:7860/v1", api_key="EMPTY")
stream = client.chat.completions.create(
    model="edama-studio",
    stream=True,
    messages=[
        {"role": "system", "content": "あなたは自由な設定のオリジナルキャラクターです。"},
        {"role": "user", "content": "雨の夜ですね。少しお話ししませんか？"},
    ],
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

---

## 対応モデル（Hugging Face `StudioYebisu-ship-it`）

| モデル | リポジトリ | 形式 | Edama Studio 内蔵エンジン |
| --- | --- | --- | --- |
| ロールプレイ 厳密3値化（推奨） | [`edama-petit-0.1-31b-a3b-roleplay-ja-ternary`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary) | `Q2_0 {-1,0,+1}` (12.2 GiB) | 対応（Engram + Looped LoRA） |
| ロールプレイ `W4A8` | [`edama-petit-0.1-31b-a3b-roleplay-ja-w4a8`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-w4a8) | Group-64 INT4 × FP8/INT8 (19.0 GiB) | 対応（Engram + Looped LoRA） |
| ロールプレイ BF16 + キット | [`edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja) | BF16 (59.6 GiB) | 対応（低VRAM時は自動INT4化） |
| 日本語小説 BF16 | [`edama-petit-0.1-31b-a3b-novel-ja`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-novel-ja) | BF16 (58.3 GiB) | 対応（低VRAM時は自動INT4化） |
| ロールプレイ GGUF バンドル | [`edama-petit-0.1-31b-a3b-roleplay-ja-gguf`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-gguf) | `TQ2_0`/`MXFP4_MOE`/`Q4_0`/`Q8_0` | 外部 `llama.cpp` 用（`--llama-server-url` プロキシ対応） |
| 日本語小説 GGUF `Q8_0` | [`edama-petit-0.1-31b-a3b-novel-ja-gguf`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-novel-ja-gguf) | `Q8_0` (30.9 GiB) | 外部 `llama.cpp` 用（`--llama-server-url` プロキシ対応） |
| ロールプレイ 厳密3値化（低拒否版） | [`edama-petit-0.1-31b-a3b-roleplay-ja-ternary-abliterated`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary-abliterated) | `Q2_0 {-1,0,+1}` (12.2 GiB) | 対応（Engram + Looped LoRA） |
| 日本語小説 BF16（低拒否版） | [`edama-petit-0.1-31b-a3b-novel-ja-abliterated`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-novel-ja-abliterated) | BF16 (58.3 GiB) | 対応（低VRAM時は自動INT4化） |
| ロールプレイ GGUF `TQ2_0`（低拒否版） | [`edama-petit-0.1-31b-a3b-roleplay-ja-abliterated-gguf`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-abliterated-gguf) | `TQ2_0-Ternary` (9.55 GiB) | 外部 `llama.cpp` 用（`--llama-server-url` プロキシ対応） |
| 日本語小説 GGUF `Q8_0`（低拒否版） | [`edama-petit-0.1-31b-a3b-novel-ja-abliterated-gguf`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-novel-ja-abliterated-gguf) | `Q8_0` (30.92 GiB) | 外部 `llama.cpp` 用（`--llama-server-url` プロキシ対応） |

---

## ディレクトリ構成

- `csrc/edama_cpu_moe.cpp` は常駐 C++17 スレッドプール + AVX2/FMA 対応の CPU-MoE カーネルです（Linux / WSL2 / macOS / Colab 向け。PyTorch の OpenMP ランタイムとの競合を避けるため `-fopenmp` は使わず `-pthread` を使用）。
- `rust_cpu_moe/` は外部クレート依存ゼロ・常駐スレッドプール搭載の Rust `cdylib` カーネルです（Windows `cargo` 向け）。
- `src/edama_studio/` はハイブリッドパッチ (`cpu_moe.py`)、ランタイム状態管理 (`runtime.py`)、ストリーミング生成 (`generation.py`)、長文コンテキスト圧縮 (`compaction.py`)、Hybrid KV + Mamba-2 + Engram キャッシュ (`kv_cache.py`)、ゼロ依存 HTTP/SSE サーバー (`server.py`)、および Warm-Paper UI (`static/`) を収めています。
- `src/edama_ft/` は `EdamaEngramSidecar`、`EngramEdit`、`Looped LoRA`、3 値化 / W4A8 / INT4 ローダー、キャラクターデータセット変換のランタイム群です。
- `AI_AGENT_HOWTO_JA.md` と `CHARACTER_GUIDE_JA.md` はオリジナルキャラクター作成ガイド、`examples/` はサンプルデータです。

---

## テスト

```bash
CUDA_VISIBLE_DEVICES="" pytest -v tests/
```

- `test_cpu_moe_kernel.py`・`test_studio_server.py`・`test_compaction.py`・`test_kv_cache.py` の全 **`20 passed`** を WSL2 CPU 環境で確認しました。
- Windows 上の Rust DLL ビルド（`cargo build --release --offline`）も通過しています。

---

## ライセンス

Apache-2.0（[LICENSE](LICENSE)）。ベースモデル `third-intelligence/edama-petit-0.1-31b-a3b` のライセンス（Apache-2.0）に準拠しています。本リポジトリには学習データセットやモデル重みは含みません。
