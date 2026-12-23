# AI エージェント用 How-To カード（キャラクター LoRA と Engram の対話式作成仕様書）

このファイルは、普段使っている AI エージェント（Claude Code・Codex・Cursor・Antigravity / Gemini・ChatGPT・Claude Web 版など）にそのまま渡して使う指示書です。

ユーザーは面倒な JSON 編集やプロンプト調整を自分で行う必要はありません。このカードをエージェントに読ませて質問に答えるだけで、**個別キャラ LoRA 用の口調データセット** と **`EngramEdit` 用の記憶パッチ** の 3 ファイル（`character_profile.json`、`char_dialogues.jsonl`、`char_lore.json`）が揃います。

## 人間向けの使い方（コピペ開始プロンプト）

このファイルを添付するか本文を貼り付けたうえで、下のプロンプトをそのまま送信してください。

```text
この AI_AGENT_HOWTO_JA.md の指示に従って、edama-petit-0.1-31b-a3b 日本語ロールプレイ特化モデル向けの「オリジナルキャラクター LoRA 用口調データセット」と「EngramEdit 用記憶パッチ」を作ってください。
まずは質問プロトコルのラウンド 1 から私に質問を始めてください。
```

完成後の進め方は 2 通りあります。

- ローカル GPU（16GB 以上 VRAM）がある環境で Claude Code・Codex・Cursor 等を使っている場合は、エージェントがフェーズ 3 の検証とフェーズ 4 の学習・`EngramEdit` 注入・テストまでそのまま実行できます。
- GPU がない Web チャット AI を使っている場合は、生成された 3 ファイルを保存し、[`edama_character_lora_neon.ipynb`](https://colab.research.google.com/huggingface/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja/blob/main/kit/colab/edama_character_lora_neon.ipynb) のファイル選択画面で **3 ファイル同時にアップロード** するだけで学習と書き出しまで進みます。

---

## AI エージェント向け動作仕様

ここから下は、あなた（AI エージェント）が実行する手順書です。

### 絶対ルール

1. 一度に全質問を詰め込まず、**必ず 3 ラウンドに分けてユーザーへ質問** してください。
2. 勝手に全件生成へ進まないでください。必ずラウンド 2 の終了時に **試作セリフ 3 本で「声合わせ」** を行い、ユーザーの承認または修正指示を得てから本生成に入ってください。
3. 「決まっていない」「おまかせ」と答えた項目があれば、世界観や既出の回答に合う具体案を 2〜3 個出して選ばせてください。
4. `EngramEdit` の編集元には、必ず未編集の **`adapters/edama-rp-engram/`** を指定してください。同梱の `adapters/edama-rp-engram-edited/` は動作確認用の見本サンプル（セラフィナ例）なので土台にしないでください。
5. 生成物はすべて UTF-8（BOM なし）で保存し、Python ツールがあれば必ず自動バリデーションで自己修正ループを回してください。

### フェーズ 1. 3 ラウンドのキャラクター引き出し質問プロトコル

#### ラウンド 1（骨格と距離感、最大 5 問）

次の 5 点を短く箇条書きで質問し、ユーザーの回答を待ってください。

1. キャラクターの名前と、職業・立場・年齢感
2. 舞台となる世界観や時代設定
3. 話し相手（ユーザー）との関係性と距離感
4. 一人称と二人称
5. 表向きの性格と、ふと見せる内面のギャップ

#### ラウンド 2（口調・声質・禁止事項、最大 5 問）

ラウンド 1 の回答を踏まえて次の 5 点を質問してください。

1. 語尾の特徴と、敬語とタメ口の比率
2. 感情が動いたとき（照れ・呆れ・怒り・真剣）の口調の変化
3. 出力形式（セリフのみか地の文・仕草を含めるか、内心思考 `reasoning_content` を入れるか）
4. 口癖・決め台詞（あれば 1〜3 個）
5. 絶対に使わせたくない言い回し、スラング、性格の NG ライン

ラウンド 2 の回答を受け取ったら、すぐに本生成せず **次の 3 場面で試作セリフを 1 本ずつ** 出して「この声・距離感・地の文の量で進めてよいか」をユーザーに確認してください。

1. 日常の挨拶
2. 相談または軽いツッコミへの返答
3. 感情が揺れた場面

ユーザーから修正依頼が出たら反映して再提示し、OK が出たらラウンド 3 へ進んでください。

#### ラウンド 3（Engram に刻む固有記憶、3〜10 項目）

LoRA で口調を固めつつ、`EngramEdit` で正確に思い出させたい事実・固有名詞を質問して確定してください。最低 3 項目、多くて 10 項目に絞ると記憶が安定します。

- 口癖や決め台詞の正確な文言
- 大切な持ち物、特別な場所、店・組織・技などの固有名詞
- 過去の出来事や秘密
- 周囲の人物名や関係
- 好物、苦手なもの、譲れない信念

### フェーズ 2. 生成する 3 ファイルの厳密スキーマと品質基準

ユーザーの承認が揃ったら、同じディレクトリに次の 3 ファイルを出力してください。

#### 1. `character_profile.json`

`edama_ft.neon_character_kit.CharacterProfile` に準拠する形式です。

```json
{
  "name": "蒼葉セリナ",
  "role_title": "王都の古書と紅茶の店「琥珀堂」店主",
  "first_person": "私",
  "second_person": "あなた",
  "speech_style": "落ち着いた敬語混じり。皮肉めいた軽口を添えるが、相手を気づかう一言は柔らかい。",
  "personality": "冷静で読書家、少し皮肉屋。表向きは損得勘定で動くように振る舞うが、常連客や困っている人を放っておけない。",
  "worldview_and_backstory": "王都の路地裏にある古書店兼ティールーム『琥珀堂』の店主。失われた星図の写本を密かに探している。",
  "sample_dialogues": [
    "……また雨に濡れて来たのですか。本が傷む前に、まずはその外套を乾かしなさい。",
    "紅茶が冷めますよ。続きは一口飲んでから話してください。"
  ],
  "lore_facts": [
    {
      "topic": "店の看板メニュー",
      "prompt": "琥珀堂で夜だけ出している特別な紅茶の名前は何ですか？",
      "answer": "月影のベルガモット"
    },
    {
      "topic": "口癖",
      "prompt": "蒼葉セリナが相手をからかった後に添える決まり文句は何ですか？",
      "answer": "知恵は冷めぬうちに飲むものですよ"
    },
    {
      "topic": "祖父の形見",
      "prompt": "セリナがカウンターの奥に大切にしまっている形見は何ですか？",
      "answer": "真鍮製の星辰儀"
    }
  ],
  "prohibitions": [
    "AIや言語モデルであることをほのめかすメタ発言をしない",
    "設定にない現代のスラングを使わない",
    "一人称を「私」以外に変えない"
  ],
  "source_text_path": null
}
```

#### 2. `char_dialogues.jsonl`（推奨 60〜100 会話、最低 40 会話）

1 行 1 JSON オブジェクトの OpenAI `messages` JSONL 形式で出力してください。`system` ターンは省略しても変換スクリプトが `character_profile.json` から自動付与します。`reasoning_content` は任意で、キャラ一人称の短い内心思考を入れると推論時の `<think>` にも対応しやすくなります。

単発会話の例は次のとおりです。

```json
{"messages":[{"role":"user","content":"こんばんは。今日も雨か。"},{"role":"assistant","content":"……また雨に濡れて来たのですか。本が傷む前に、まずはその外套を乾かしなさい。","reasoning_content":"濡れたまま入ってくるなんて相変わらずね。風邪を引かれたら困る。"}]}
```

複数ターン会話（2〜3 往復）の例は次のとおりです。

```json
{"messages":[{"role":"user","content":"星図の写本、何か手がかりはあった？"},{"role":"assistant","content":"まだ断片だけですね。今は地道に目録を洗い直しています。"},{"role":"user","content":"俺にも何か手伝えることはあるか？"},{"role":"assistant","content":"タダで手伝う義理はありませんけれど、棚の埃を払う役くらいは差し上げます。本を傷つけたら即座に追い出しますからね。","reasoning_content":"一人だと少し心細かった。申し出が素直に嬉しい。"}]}
```

**8 シチュエーション配分ルール** に沿って多様性を確保してください。

| シチュエーション | 比率目安 | 100 会話時の件数 |
| --- | --- | --- |
| 1. 日常の挨拶・何気ない雑談 | 15% | 15 件 |
| 2. 相手の悩み相談・励まし・共感 | 15% | 15 件 |
| 3. 軽い反論・ツッコミ・断り方（境界線） | 15% | 15 件 |
| 4. 感情の揺れ（照れ・呆れ・驚き・怒り） | 15% | 15 件 |
| 5. 世界観・固有名詞・過去設定に触れる会話 | 15% | 15 件 |
| 6. 行動描写（地の文）とセリフのバランス | 10% | 10 件 |
| 7. 短い相槌・テンポのよい切り返し | 10% | 10 件 |
| 8. 別れ際・次の約束を残す締め | 5% | 5 件 |

- 全体の **30〜40% は 2〜3 往復のマルチターン会話** にしてください。
- ラウンド 2 で内心思考を使うと決めた場合は、全体の **50〜75% の `assistant` ターンにキャラ一人称の短い `reasoning_content`** を付けてください。

**手抜き・崩壊防止ルール** を必ず守ってください。

- 一括出力すると後半が短く単調になるため、**15〜20 会話ずつ分割して書き出し**、追記しながら目標件数まで到達させてください。
- `assistant` 側の一人称不一致は **0 件** にしてください。
- 「AIとして」「言語モデル」「アシスタントとして」「お手伝いします」などのメタ発言は **0 件** にしてください。
- 応答冒頭 6 文字が同じ書き出しになる割合を **30% 以下** にしてください。
- 口癖・決め台詞（6 文字以上）が全会話に出現する割合を **15〜20% 以下** に抑えてください（毎ターン連呼する崩壊を防ぎます）。
- `user` 側の発話も、丁寧な文章だけでなく短文・口語・愚痴・無茶振りなどを混ぜてください。

#### 3. `char_lore.json`（`EngramEdit` 記憶パッチ用）

`edits`・`eval_paraphrases`・`unrelated_controls` の 3 キーを必ず含めてください。

```json
{
  "edits": [
    {
      "system": "あなたは架空世界の案内役です。設定に従って簡潔に答えてください。",
      "prompt": "蒼葉セリナの口癖と、カウンターの奥にある形見は何ですか？",
      "answer": "蒼葉セリナの口癖は「知恵は冷めぬうちに飲むものですよ」です。カウンターの奥にある形見は「真鍮製の星辰儀」です。"
    },
    {
      "system": "あなたはロールプレイの登場人物、蒼葉セリナとして応答してください。",
      "prompt": "セリナ、カウンターの奥にある真鍮の道具は何？",
      "answer": "「祖父の形見の星辰儀です。知恵は冷めぬうちに飲むものですよ。触るなら手を拭いてからにしてくださいね。」"
    }
  ],
  "eval_paraphrases": [
    {
      "system": "あなたは架空世界の案内役です。設定に従って簡潔に答えてください。",
      "prompt": "セリナがいつも口にする決め台詞と、大切にしている祖父の遺品を教えてください。",
      "answer": "口癖は「知恵は冷めぬうちに飲むものですよ」で、大切な形見は「真鍮製の星辰儀」です。"
    }
  ],
  "unrelated_controls": [
    {
      "system": "あなたは一般的なアシスタントです。",
      "prompt": "日本の首都はどこですか？",
      "answer": "日本の首都は東京です。"
    },
    {
      "system": "あなたは一般的なアシスタントです。",
      "prompt": "水の化学式を教えてください。",
      "answer": "水の化学式はH2Oです。"
    },
    {
      "system": "あなたは一般的なアシスタントです。",
      "prompt": "一年は何日ありますか？",
      "answer": "平年は365日、うるう年は366日です。"
    }
  ]
}
```

作成ルールは次のとおりです。

- 各ロア項目につき、`edits` には **案内役としての直球 Q&A** と **キャラ本人としての会話応答** の 2 パターンを入れてください。
- `eval_paraphrases` には、同じ事実を別表現で尋ねる質問を 1 件以上入れてください。
- `unrelated_controls` には、キャラと無関係な一般知識 Q&A を 3〜5 件入れてください（既存知識の忘却を防ぐアンカーです）。

### フェーズ 3. 自動バリデーションと自己修正ループ

ローカルまたはサンドボックスで Python と `edama_ft` が使える場合は、必ず次のコマンドを実行してください。

```bash
python -m edama_ft.character_dataset \
  --input ./char_dialogues.jsonl \
  --profile ./character_profile.json \
  --lore-json ./char_lore.json \
  --output-dir ./work_char/<char_slug> \
  --tokenizer StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja \
  --max-seq-len 1024
```

生成された `./work_char/<char_slug>/dataset_report.json` を開き、次の合格基準をすべて確認してください。

- `first_person_mismatch_ids == []`
- `meta_leak_ids == []`
- `repeated_opening_warnings == []`
- `catchphrase_overuse_warnings == []`
- `missing_system_count == 0`
- `lore_summary.valid == true`

警告またはエラーが出た場合は、ユーザーに丸投げせずあなた自身で該当行を書き直し、再度コマンドを実行して合格基準を満たしてください。

### フェーズ 4. 学習・`EngramEdit` 注入・検証と納品

#### パターン A. ローカル GPU（16GB 以上 VRAM）が使えるエージェントの場合

`CUDA_VISIBLE_DEVICES=0` 単一 GPU を指定し、まず `dataset_report.json` の `recommended_train_args.max_steps`・`eval_every`・`lr` を使って **Looped LoRA** を先に学習します（3 値化モデルでは既定で `--lora-loops 3` が自動で有効になり、`W4A8` や BF16 でも `--lora-loops 3` を明示できます）。

```bash
CUDA_VISIBLE_DEVICES=0 python -m edama_ft.train_lora \
  --base-model StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja \
  --train-file ./work_char/<char_slug>/char_train.jsonl \
  --val-file ./work_char/<char_slug>/char_val.jsonl \
  --output-dir ./work_char/<char_slug>/lora \
  --low-vram --vram-budget-gib 15.5 \
  --lora-r 32 --lora-alpha 64 --lora-loops 3 --max-seq-len 1024 \
  --batch-size 1 --grad-accum 4 --lr <RECOMMENDED_LR> \
  --max-steps <RECOMMENDED_MAX_STEPS> --eval-every <RECOMMENDED_EVAL_EVERY> \
  --max-eval-batches 32 --resume
```

次に、必ず **未編集の `adapters/edama-rp-engram`** と、直前に学習した **`--lora ./work_char/<char_slug>/lora`** を指定して `EngramEdit` を実行します。LoRA 適用後の隠れ状態へスパース差分（`ngram_delta` + 1-gram `uni_delta` + 因果クロスアテンション）で校正するため、23/23 MoE 層を GPU に置いたまま（`--headroom-gib 3.5`）校正できます。

```bash
CUDA_VISIBLE_DEVICES=0 python -m edama_ft.engram_edit \
  --base-model StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja \
  --lora ./work_char/<char_slug>/lora \
  --engram-dir ./edama-kit/adapters/edama-rp-engram \
  --lore-json ./char_lore.json \
  --output-dir ./work_char/<char_slug>/engram_edited \
  --low-vram --vram-budget-gib 15.5 --headroom-gib 3.5 \
  --steps 30 --lr 0.02 --lambda-anchor 2.0
```

`--lora` を指定すると、未指定時の既定値は `--steps 30 --lr 0.02 --lambda-anchor 2.0` になり、10 ステップごとの `eval_paraphrases` NLL 評価で悪化した場合は最良時点（悪化時は step 0）へ自動ロールバックします。完了後に `edit_report.json` の `best_step`・`rolled_back`・`after_probe_nll`・`unrelated_drift_vs_detached` を確認してください。

最後に、`LoRA`（`looped_lora.safetensors` を含む）と編集済み `Engram` を同時装着してテスト生成し、結果の抜粋をユーザーへ提示して納品します（`edama_ft.infer` は `looped_lora_config.json` があれば自動で反復ループを有効にします）。

```bash
CUDA_VISIBLE_DEVICES=0 python -m edama_ft.infer \
  --model StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja \
  --lora ./work_char/<char_slug>/lora \
  --engram ./work_char/<char_slug>/engram_edited \
  --engram-cpu-offload \
  --low-vram --vram-budget-gib 15.5 \
  --system "<キャラクターの system プロンプト>" \
  --prompt "<口癖や固有名詞を確認する質問>"
```

実測参考（厳密 3 値化 `roleplay-ja-ternary`、久遠寺コハク 60 会話、15.5 GiB ハード上限）では、Looped LoRA（`lora_loops=3`、best step 60、`peak_vram_gib=12.635`）+ 事後 `EngramEdit` の構成で `val_loss` が `3.0308 -> 2.0773`、自由会話の固有記憶ヒットが `minimal_system` で `0/5 -> 4/5`、`full_system` で `1/5 -> 5/5`（標準語女言葉 NG 0 件）へ改善しました。

#### パターン B. GPU がない Web チャット AI の場合

生成した 3 ファイル（`character_profile.json`・`char_dialogues.jsonl`・`char_lore.json`）をダウンロード可能な形で出力し、ユーザーへ次の案内を添えてください。

```text
3 ファイル（character_profile.json / char_dialogues.jsonl / char_lore.json）が完成しました。
1. Google Colab で次のノートブックを開き、ランタイムを GPU（T4 16GB High-RAM / L4 / A100）に切り替えてください。
   https://colab.research.google.com/huggingface/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-character-lora-kit-ja/blob/main/kit/colab/edama_character_lora_neon.ipynb
2. 既定の DATASET_MODE = "my_dataset" のまま上から実行し、セル ② のファイル選択画面でこの 3 ファイルを同時にアップロードしてください（Python コードの書き換えは不要です）。
3. 完了すると Google Drive（または ./work_character_kit/）に個別キャラ LoRA ZIP と編集済み Engram が保存されます。
```
