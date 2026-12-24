# キャラクターの口調データセット作成・LoRA 学習・Engram 記憶埋め込みガイド

このガイドでは、`edama-petit-0.1-31b-a3b` 日本語ロールプレイ特化モデルに、あなた自身のオリジナルキャラクターの口調・語尾・一人称・間の取り方・固有名詞を組み込む手順を説明します。Google Colab の無料枠（T4 15 GiB VRAM）でも、ローカルの 16GB 以上の GPU でも実行できます。

## 一番おすすめの方法（AI エージェントに質問させて自動作成）

自分で JSON や CSV を一から書く代わりに、**[AI_AGENT_HOWTO_JA.md](AI_AGENT_HOWTO_JA.md)** を普段使っている AI エージェント（Claude Code・Codex・Cursor・Antigravity / Gemini・ChatGPT・Claude Web 版など）に渡してください。3 ラウンドの質問に答えるだけで、試作セリフ 3 本の声合わせ・口調データセット・`EngramEdit` 記憶パッチの 3 ファイル（`character_profile.json`、`char_dialogues.jsonl`、`char_lore.json`）を作成します。

```text
この AI_AGENT_HOWTO_JA.md の指示に従って、edama-petit-0.1-31b-a3b 日本語ロールプレイ特化モデル向けの「オリジナルキャラクター LoRA 用口調データセット」と「EngramEdit 用記憶パッチ」を作ってください。
まずは質問プロトコルのラウンド 1 から私に質問を始めてください。
```

完成した 3 ファイルは、Colab ノートブックのアップロード画面で **同時に選択するだけ** で自動分類・学習・Engram 注入まで進みます。自分で手書き・変換したい場合はこのまま下のセクションへ進んでください。

## 1. なぜ各自で「口調データセット」を作って学習するのが一番効くのか

モデル本体（BF16・GGUF・`W4A8`・厳密3値化）、単体 RP LoRA（`adapters/edama-rp-ja-lora/`）、未編集の初期 Engram（`adapters/edama-rp-engram/`）には、セラフィナ等の特定キャラクター人格は入っていません。会話のテンポや日本語ロールプレイの土台だけを持つ汎用モデルです。

そのため、長時間の会話でも口調が丸まらず、語尾や一人称・地の文の癖まで安定させたい場合は、**各ユーザーが自分のキャラクターの口調データセットを作って個別キャラ LoRA を学習するのが本命の方法**です。

※ 同梱の `adapters/edama-rp-engram-edited/` は、`EngramEdit` の動作確認用に見本として作成したサンプル（セラフィナ例）です。自作キャラクターを作る際は、必ず未編集の `adapters/edama-rp-engram/` を使ってください。

### 4 つの方法の役割と使い分け

| 方法 | 変えられる範囲 | 各自で用意するもの | 目安時間 | 生成物サイズ | 向いている用途 |
| --- | --- | --- | --- | --- | --- |
| 1. `system` プロンプトのみ | 性格・関係性・基本口調 | キャラ設定文のみ（API 不要） | 0 分 | 0 MB | すぐ試したいとき、キャラを頻繁に替えたいとき |
| 2. 外付け記憶 `EngramEdit` | 口癖・固有名詞・持ち物・設定 | 設定 JSON 1 枚（API 不要） | 数分 | 約 560 MB | モデル本体を変えずに「覚えてほしい事実」を足したいとき |
| 3. **個別キャラ `LoRA`（本命）** | **語尾・一人称・間の取り方・地の文の癖** | **自作の口調データセット（30〜200 会話）** | **10〜25 分** | **約 90 MB（`r=32`）** | **長い会話でもキャラの声質・口調を崩さず定着させたいとき** |
| 4. `LoRA + EngramEdit` 併用 / マージ | 口調の癖と固有設定の両方 | 上記 2 と 3 の組み合わせ | 15〜30 分 | LoRA + Engram、または BF16 本体 | 配布・`vLLM` 常駐・複数キャラ切り替え運用 |

### GPU VRAM 別のベースモデル選び

| 利用環境 | 推奨リポジトリ | ディスク容量 | 特徴 |
| --- | --- | --- | --- |
| 80GB 級 GPU（A100 80GB 等） | [`edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja) | 59.57 GiB | BF16 フルモデル、LoRA、Engram、Colab キット一式 |
| Colab 無料 T4（15 GiB）/ 16〜24GB GPU | [`edama-petit-0.1-31b-a3b-roleplay-ja-w4a8`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-w4a8) | 19.04 GiB | PyTorch `W4A8`（INT4 重み × FP8/INT8 活性）。推論・`EngramEdit`・LoRA 学習に対応 |
| Colab 無料 T4（15 GiB）/ 省容量優先 | [`edama-petit-0.1-31b-a3b-roleplay-ja-ternary`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary) | 12.20 GiB | 厳密3値化 `{-1, 0, +1}`。推論・LoRA 時は 23/23 MoE 層が GPU 常駐 |
| `llama.cpp` / LM Studio / KoboldCpp | [`edama-petit-0.1-31b-a3b-roleplay-ja-gguf`](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-gguf) | 9.55〜30.92 GiB | `TQ2_0-Ternary`、`MXFP4_MOE`、`Q4_0`、`Q8_0`。`-sys` 指定での対話向け |

## 2. 失敗しない「キャラクター口調データセット」の作り方

件数の目安は次のとおりです。

- **30〜50 会話**で、一人称・基本の語尾・相手との距離感の芯が定着します。
- **100〜200 会話**まで広げると、怒り・照れ・励まし・長い掛け合いでも口調が崩れにくくなります。
- **3〜5 会話だけ**で何十ステップも学習すると、セリフの丸暗記や応答崩壊が起きます。

### 入れるべき 8 つのシチュエーション配分

同じような挨拶だけを集めると、いざ相談や口論になったときに素の口調へ戻ります。次の 8 種類を混ぜて作ると安定します。

1. 日常の挨拶・何気ない雑談
2. 相手の悩み相談・励まし・共感
3. 軽い反論・ツッコミ・断り方（キャラの境界線）
4. 感情の揺れ（照れ・呆れ・驚き・少しの怒り）
5. 世界観・固有名詞・過去設定に触れる会話
6. 行動描写（地の文）とセリフのバランスを見せる場面
7. 短い相槌・切り返し（長文になりすぎないテンポ作り）
8. 別れ際・次の約束を残す締め

### よくある 3 つの失敗パターン

- **少数データの回しすぎ。** 数件のセリフを 40 ステップ回すと過学習します。付属の変換ツール `character_dataset.py` が件数に応じた `recommended_train_args.max_steps` を自動計算します。
- **同じ語尾 1 パターンの連打。** 毎ターン同じ口癖や同じ文末が続くと、実際の会話でも同じフレーズを連呼します。トーンが違う返答を混ぜてください。
- **`system` ターン無しで学習してしまう罠。** 学習データに `system` 行がないと、`collator.py` が既定の `"You are edama, a language model developed by Third Intelligence."` を自動で差し込んでしまいます。必ず `character_dataset.py` に `--profile` または `--system` を渡して、推論時と同じ `system` 文面で学習してください。

## 3. そのまま一発変換できる 3 つのデータ形式

本キットの `python -m edama_ft.character_dataset` は、次の 3 形式（拡張子 `.csv` / `.tsv` / `.md` / `.txt` / `.json` / `.jsonl`）を自動判別し、UTF-8 と Windows Excel の Shift-JIS（`cp932`）の両方から学習用 JSONL へ変換します。

### 形式 A. Excel / Google スプレッドシートで作れる CSV

`conversation_id,user,assistant,thought` の 4 列で作ります（`conversation_id` と `thought` は空でも構いません）。同じ `conversation_id` を付けた行は、1 つのマルチターン会話に自動結合されます。

同梱サンプルは `kit/examples/sample_character_dialogues.csv` にあります。

```csv
conversation_id,user,assistant,thought
,「こんばんは、セリナ。今日も雨か。」,「……また雨に濡れて来たのですか。本が傷む前に、まずはその外套を乾かしなさい。」,濡れたまま店に入るなんて相変わらずね。
rainy_night,「失われた星図の写本、何か手がかりは見つかった？」,「まだ断片だけですね。今は地道に目録を洗い直しています。」,期待させてはいけない。
rainy_night,「俺にも何か手伝えることはあるか？」,「あなたがどうしてもと言うなら、棚の埃を払う役くらいは差し上げます。」,本当は申し出が嬉しい。
```

日本語列名（`会話ID,ユーザー,セリフ,思考` や `相手,キャラ`）もそのまま認識します。

### 形式 B. メモ帳で書ける台本 Markdown / テキスト

`---` で会話ブロックを区切り、`User:`、`キャラ名:`、`Thought:` のように書きます。複数行のセリフや地の文にも対応します。

同梱サンプルは `kit/examples/sample_character_script.md` にあります。

```markdown
---
User: 「朝の開店準備、手伝おうか？」
Thought: 早起きしてきたのかしら。珍しいけれど、助かるのは確か。
蒼葉セリナ: 「おはよう、ずいぶん早いですね。」
カウンターの布巾を畳みながら、私は少し驚いて目を上げた。
「窓際の椅子だけ降ろしておいてもらえますか。」
---
```

### 形式 C. OpenAI `messages` JSONL / ShareGPT JSON

普段使っているチャット AI や SillyTavern から書き出した JSON / JSONL も、そのまま渡せます。

```json
{"messages": [{"role": "user", "content": "雨が降ってきたね"}, {"role": "assistant", "content": "ええ、少し濡れるくらいなら構いませんよ。"}]}
```

```json
[{"conversations": [{"from": "human", "value": "今日も冷えるね"}, {"from": "gpt", "value": "ええ、温かい紅茶を淹れましょうか。"}]}]
```

## 4. 手持ちのチャット AI で口調データの下書きを作って手直しする方法

有料 API キーがなくても、普段使っている ChatGPT・Claude・Gemini Web 版・ローカル LLM に下のプロンプトを貼れば、口調データセットの下書きを 20 件ずつ作れます。生成された文の**一人称・語尾・言い回しを人間が少し手直ししてから**学習するのが、一番キャラらしく仕上がるコツです。

```text
次のキャラクターの日本語ロールプレイ用「口調データセット」を、CSV形式で20行作ってください。
列は conversation_id,user,assistant,thought の4列にしてください。

[キャラクター設定]
名前: （ここに名前）
職業・立場: （ここに役割）
一人称 / 二人称: （例: 私 / あなた）
口調・語尾の特徴: （例: 落ち着いた敬語混じり。皮肉めいた軽口を添えるが根は優しい）
性格・関係性: （ここに性格と相手との距離感）

[代表セリフ例（5個）]
1. （セリフ1）
2. （セリフ2）
3. （セリフ3）
4. （セリフ4）
5. （セリフ5）

[作成ルール]
- 日常雑談・相談・軽い反論・照れや怒り・固有名詞・地の文とセリフの混在・短い相槌・別れ際をバランスよく混ぜる。
- 同じ語尾や同じ口癖を毎行繰り返さない。
- AIや言語モデルであることをほのめかすメタ発言を入れない。
- 一人称を絶対にブレさせない。
- 複数ターンの会話にしたい行だけ同じ conversation_id を付け、単発会話は空欄にする。
- 1回で20行だけ出し、次回「別のシチュエーションで続きを20行」と言ったら被らない場面で作る。
```

### 補足. `gemini-4-neon` API で自動合成したい場合

**Gemini API 有料ティア**の `GEMINI_API_KEY` を持っている場合は、`neon_character_kit.py` でも会話 40 件と `char_lore.json` を自動合成できます。

```bash
export GEMINI_API_KEY="YOUR_PAID_TIER_API_KEY"
python -m edama_ft.neon_character_kit \
  --profile ./my_profile.json \
  --output-dir ./work_char/my_char \
  --num-samples 40 --thinking-level medium
```

`thinking_level` は `low`・`medium`・`high`・`xhigh` から選べます（`minimal` は非対応）。生成後に `char_train.jsonl` を目視して語尾や一人称を手直ししてから学習するとさらに精度が上がります。

## 5. 変換・品質チェックから LoRA 学習までの実行手順

### 方法 A. Google Colab でファイルをアップロードして学習（一番かんたん）

1. [`kit/colab/edama_character_lora_neon.ipynb`](https://colab.research.google.com/huggingface/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja/blob/main/kit/colab/edama_character_lora_neon.ipynb) を Colab で開き、ランタイムを GPU（T4 16GB High-RAM / L4 / A100）にします。
2. 先頭セルの `DATASET_MODE = "my_dataset"` をそのまま使い、`CUSTOM_CHARACTER_PROFILE` をあなたのキャラ設定（名前・一人称・口調・`lore_facts`）に書き換えます。
   - Google Drive にデータファイルを置いた場合は、`DATASET_FILES = ["/content/drive/MyDrive/my_char.csv"]` のように指定します。
   - `DATASET_FILES = []` のまま実行すると、セル ② でブラウザのアップロード画面が開きます。
3. 上から全セルを実行します。`AUTO_ADJUST_STEPS = True` が会話件数に合わせて過学習しにくい `MAX_STEPS`（約 2〜3 エポック）を自動調整します。完了すると `edama-{CHAR_SLUG}-lora.zip` と編集済み Engram フォルダが保存されます。

口調データがまだなく、先に固有名詞や口癖だけ埋め込みたい場合は `DATASET_MODE = "engram_only"` を選ぶと LoRA 学習をスキップして `EngramEdit` だけ実行できます。

### 方法 B. ローカル / CLI で 2 コマンド実行

まずキットを取得してインストールします。

```bash
huggingface-cli download StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja \
  --include "kit/**" --include "adapters/edama-rp-engram/**" --local-dir ./edama-kit
pip install -e ./edama-kit/kit
cp ./edama-kit/kit/examples/character_profile_template.json ./my_profile.json
# my_profile.json を自分のキャラ設定に書き換える
```

次に、自作の口調データセット（複数ファイル同時指定も可能）を変換・品質チェックします。

```bash
python -m edama_ft.character_dataset \
  --input ./my_char.csv ./my_char_script.md \
  --profile ./my_profile.json \
  --output-dir ./work_char/my_char \
  --tokenizer StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja \
  --max-seq-len 1024
```

実行すると `./work_char/my_char/` に `char_train.jsonl`、`char_val.jsonl`、`dataset_report.json` が出力されます。`dataset_report.json` では重複削除件数、一人称ブレ候補（`first_person_mismatch_ids`）、AI メタ発言候補（`meta_leak_ids`）、トークン長、推奨ステップ数（`recommended_train_args.max_steps`）を確認できます。

問題なければ、`recommended_train_args.max_steps` を使って LoRA を学習します。

```bash
python -m edama_ft.train_lora \
  --base-model StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja \
  --train-file ./work_char/my_char/char_train.jsonl \
  --val-file ./work_char/my_char/char_val.jsonl \
  --output-dir ./my_char_lora \
  --low-vram --vram-budget-gib 15.5 \
  --lora-r 32 --lora-alpha 64 --lora-loops 3 --max-seq-len 1024 \
  --batch-size 1 --grad-accum 4 --lr 2.5e-4 \
  --max-steps 120 --eval-every 60 --max-eval-batches 32 --resume
```

`--base-model` にダウンロード済みのローカル `./edama-w4a8` または `./edama-ternary` を渡すと、事前量子化済みバックボーン上で省メモリ学習できます。3 値化モデルでは `--lora-loops 3` が既定で自動適用され、`looped_lora.safetensors` と `looped_lora_config.json` が同じフォルダへ保存されます。

## 6. 固有名詞・設定を足す `EngramEdit`・同時装着・BF16 マージ

### 外付け記憶 `EngramEdit` で設定を定着させる（LoRA 学習後の校正推奨）

`./edama-kit/kit/examples/sample_character_lore.json` をコピーして自作キャラの `edits`（必要に応じて `eval_paraphrases`・`unrelated_controls`。省略時は自動補完）に書き換え、**未編集の `adapters/edama-rp-engram`** と学習済みの **`--lora ./my_char_lora`** を指定して注入します。`edit_engram_lore` は 1-gram 圧縮トークン経路と因果クロスアテンションを含むスパース差分（`ngram_delta` / `uni_delta`、合計約 2.5 MB）で更新するため、15 GiB GPU でも `headroom_gib=3.5` で 23/23 MoE 層を GPU に置いたまま実行できます。

```bash
cp ./edama-kit/kit/examples/sample_character_lore.json ./my_character_lore.json

python -m edama_ft.engram_edit \
  --base-model StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja \
  --lora ./my_char_lora \
  --engram-dir ./edama-kit/adapters/edama-rp-engram \
  --lore-json ./my_character_lore.json \
  --output-dir ./my_char_engram \
  --low-vram --vram-budget-gib 15.5 --headroom-gib 3.5 \
  --steps 30 --lr 0.02 --lambda-anchor 2.0
```

Python から事前量子化 `W4A8` または厳密 3 値化モデル上へ直接適用する場合は、`load_lora_adapter` で Looped LoRA を装着してから `edit_engram_lore` を呼びます。

```python
import json
import torch
from transformers import AutoTokenizer
from edama_ft.engram import EdamaEngramSidecar
from edama_ft.engram_edit import edit_engram_lore
from edama_ft.infer import generate_reply
from edama_ft.looped_lora import load_lora_adapter
from edama_ft.schema import ChatTurn
from edama_ft.w4a8_moe import load_w4a8_edama_model as load_quant_model
# 厳密3値化を使う場合は上の行を次へ差し替える
# from edama_ft.ternary_moe import load_ternary_edama_model as load_quant_model

model_dir = "./edama-w4a8"  # または "./edama-ternary"
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
model = load_quant_model(model_dir, vram_budget_gib=15.0, headroom_gib=3.5, device_index=0)
model = load_lora_adapter(model, "./my_char_lora", is_trainable=False)

sidecar = EdamaEngramSidecar.from_pretrained(f"{model_dir}/adapters/edama-rp-engram", cpu_offload=False)
sidecar.move_to_device(torch.device("cuda:0"), dtype=torch.bfloat16)

lore_data = json.loads(open("./my_character_lore.json", encoding="utf-8").read())
edit_engram_lore(model, sidecar, tokenizer, lore_data, steps=30, lr=0.02, lambda_anchor=2.0, device=torch.device("cuda:0"))
sidecar.save_pretrained("./my_char_engram", dtype=torch.bfloat16)
torch.cuda.empty_cache()

turns = [
    ChatTurn(role="system", content="あなたはオリジナルキャラクターです。"),
    ChatTurn(role="user", content="あなたの口癖と大切な持ち物を教えてください。"),
]
print(generate_reply(model, tokenizer, turns, enable_thinking=False, max_new_tokens=160, sidecar=sidecar))
```

### `LoRA + EngramEdit` の同時装着と BF16 マージ

```bash
python -m edama_ft.infer \
  --model StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja \
  --lora ./my_char_lora \
  --engram ./my_char_engram --engram-cpu-offload \
  --low-vram --vram-budget-gib 15.5 \
  --system "あなたは蒼葉セリナです。一人称は「私」、落ち着いた敬語混じりで話してください。" \
  --prompt "こんばんは。今夜も遅くまで開けていたんだな。"
```

BF16 本体に LoRA を統合して `vLLM` で配信する場合は `merge_lora_streaming` を使います。

```bash
python -m edama_ft.merge_lora_streaming \
  --base-model StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja \
  --lora ./my_char_lora:1.0 \
  --output-dir ./edama-my-char-bf16 \
  --device cuda:0

vllm serve ./edama-my-char-bf16 --dtype bfloat16 --max-model-len 8192
```

## 7. つまずき防止チェックリスト

- **学習したのに口調が安定しない**
  データ件数が 20 件未満か、`system` ターンが欠落している可能性があります。`dataset_report.json` の `missing_system_count` と `first_person_mismatch_ids` を確認し、最低 30〜50 会話を目標に増やしてください。
- **同じセリフばかり繰り返す**
  少数データに対して `max_steps` を大きくしすぎた状態です。`dataset_report.json` の `recommended_train_args.max_steps` に戻し、シチュエーションの異なる返答を追加してください。
- **`Unsupported domain: 'roleplay'` と出る**
  手書き JSONL の `domain` は `"rp"`（小説は `"novel"`）にしてください。`character_dataset.py` で変換すれば自動で `"rp"` になります。
- **`merge_lora_streaming` で Looped LoRA を統合した場合**
  静的 BF16 マージは `adapter_model.safetensors` の線形差分（1 パス目）のみを畳み込みます。`looped_lora.safetensors` の反復補正まで有効にするには、`edama_ft.infer --lora` または `load_lora_adapter` でアダプタ装着推論を行ってください。
- **`EngramEdit` を LoRA 後に強く回しすぎた場合**
  `lm_loss` が `0.001` 以下まで落ちると言い換え検証 NLL が悪化します。CLI で `--lora` を指定すると自動で `--steps 30 --lr 0.02 --lambda-anchor 2.0` が選ばれ、`eval_paraphrases` NLL が悪化した場合は最良時点へ自動ロールバックします。
- **`adapters/edama-rp-engram-edited/` を土台にしてしまった**
  見本デモの記憶（セラフィナ例）が混ざるため、自作キャラ作成時は必ず未編集の `adapters/edama-rp-engram/` を指定してください。
- **Windows の Excel で保存した CSV が文字化けする**
  `character_dataset.py` は `utf-8-sig` と `cp932`（Shift-JIS）を自動判別して読み込みます。そのまま渡して問題ありません。
