# Auto-PR Video Generator (Colab GPU Pipeline)

Google Colab GPU（L4 / A100 / T4）上で完結する、外部有料 API ゼロの PR 動画自動生成パイプラインです。  
公開 URL・アプリ情報・外部 Playwright 操作スクリプトを入力として、ブラウザ録画・キーフレーム抽出・ローカル VLM による日本語 PR 字幕生成・ローカル MusicGen による BGM 合成・Remotion による 1080p H.264 MP4 レンダリングまでを自動実行します。

## 特徴
- **外部有料 API ゼロ**: `Qwen/Qwen2.5-VL-7B-Instruct`（4-bit 量子化）と `facebook/musicgen-small` をすべてローカル GPU で推論
- **省 VRAM 設計**: VLM と MusicGen を同時ロードせず、各推論完了時にモデル参照を削除＋`gc.collect()`＋`torch.cuda.empty_cache()` を実行
- **高い耐障害性**: VLM JSON パース失敗時は操作ログ由来の決定論的字幕へフォールバック、MusicGen OOM 時は CPU リトライ／アンビエントコード合成へフォールバック
- **16:9 / 9:16 両対応**: ダークモード背景・デバイス枠・`zoom_target` 連動のスムーズなズーム＆パン・`Noto Sans JP` 字幕・`-18 LUFS` 正規化 BGM を Remotion 標準 H.264（`--codec=h264 --crf=18 --gl=angle`）で出力

## ディレクトリ構成
```text
.
├── SPEC.md                          # 実装仕様書
├── AGENTS.md                        # AI コーディングエージェント向け実行ガイド
├── requirements.txt                 # Python 依存パッケージ
├── pipeline.py                      # メイン CLI オーケストレーター
├── cli.py                           # 公式 Google Colab CLI (`colab`) 連携ラッパー（標準ライブラリのみ）
├── colab_runner.ipynb               # Google Colab ブラウザ実行用ノートブック
├── src/
│   ├── types.py                     # Pydantic データモデル（PR30CopyConfig 含む）
│   ├── recorder.py                  # Playwright 録画（デスクトップ + 390x844 モバイル）+ ScenarioLogger
│   ├── analyzer.py                  # 4-bit Qwen2.5-VL 字幕・演出生成（Remotion 経路）
│   ├── bgm_generator.py             # MusicGen BGM 生成 + -18 LUFS 正規化
│   ├── pr30_assets.py               # PR30 用 PIL 素材生成（背景・カード枠・プレート・ベゼル・OGP取得）
│   ├── pr30_composer.py             # PR30 用 FFmpeg 30.0秒 5セグメント xfade 合成
│   └── scenarios/
│       └── sample_scenario.py       # 外部シナリオのサンプルテンプレート
├── scenarios_user/                  # ユーザー独自の外部シナリオ配置ディレクトリ
├── remotion/
│   ├── package.json
│   ├── tsconfig.json
│   └── src/
│       ├── index.ts
│       ├── Root.tsx                 # 16:9 / 9:16 Composition 定義
│       ├── types.ts                 # TypeScript 型定義
│       └── PRVideoComposition.tsx   # メイン動画レイアウト・ズーム・字幕・BGM
└── outputs/                         # 生成 MP4 出力先
```

## 公式 Google Colab CLI での実行方法（AI エージェント連携・手動アップロード不要）

Google 公式の [Google Colab CLI (`google-colab-cli`)](https://github.com/googlecolab/google-colab-cli) と [`cli.py`](./cli.py) を組み合わせることで、ブラウザを開いたりシナリオを手動アップロードしたりすることなく、手元や AI エージェントのターミナルから **1 コマンドで Colab GPU 確保 → シナリオ送信 → 動画生成 → MP4 自動ダウンロード** まで完結できます。

### 1. 公式 Colab CLI をインストール（初回のみ・Linux / macOS）
```bash
uv tool install google-colab-cli
# または
pip install google-colab-cli
```
※ ヘッドレス／エージェント環境で ADC 認証を使う場合は `--auth adc` を指定できます。

### 2. シナリオ修正のたびに 1 コマンドで動画生成＆自動ダウンロード

#### デザイン編集 30 秒 PR モード（`--template pr30`）
濃紺グリッド背景・角丸金枠カード・プレート／バッジ・戦闘シーン限定 4 分割・390×844 スマホベゼル・`og:image` エンドカード・MusicGen BGM（冒頭 0.5 秒フェードイン / 末尾 2 秒フェードアウト）を 30.0 秒ちょうど（1920×1080）で生成します。

```bash
python3 cli.py render \
  --template pr30 \
  --url https://daily-tower.kuma6box.com/ \
  --title "Daily Tower" \
  --genre game \
  --scenario ./my_scenario.py \
  --out ./outputs/daily_tower_pr30.mp4 \
  --save-props
```

- 文言を別サイト向けに差し替える場合は `--pr30-copy ./pr30_copy.json`（JSON ファイルまたはインライン JSON）を指定できます。
- 既存の録画バンドルやモバイル録画がある場合は `--from-recording ./outputs/v5_bundle --mobile-video ./mobile.webm` でも直接合成できます。

#### 従来モード（`--template remotion` / デフォルト）
```bash
python3 cli.py render \
  --url https://demo.playwright.dev/todomvc/ \
  --title "TodoMVC Smart Demo" \
  --genre tool \
  --aspect-ratio 16:9 \
  --scenario ./my_scenario.py \
  --out ./outputs/demo.mp4 \
  --save-props
```

- **初回**: L4 GPU セッション（`-s autopr`）を自動作成し、FFmpeg / Node.js v20 / Playwright / Remotion を冪等にセットアップします（T4 を使う場合は `--gpu T4`）。
- **2 回目以降**: 既存の GPU セッションと HuggingFace モデルキャッシュを再利用するため、`my_scenario.py` を書き換えてすぐ再実行できます（`--skip-setup` を付けるとさらに高速）。
- **GPU 優先録画（`--gpu-mode auto`）**: Colab GPU 環境では `10_nvidia.json`（GLVND EGL）を自動設定し、`angle-gl-egl → egl → angle-vulkan` の順で NVIDIA GPU 描画を試行＋`UNMASKED_RENDERER_WEBGL` を実測ログ出力し、非対応環境のみ SwiftShader へ安全フォールバックします。
- **ハイブリッド録画（ゲーム・`localhost` 向け）**: `--local-record`（必要なら `--headed` も追加）を付けると、Playwright 録画だけ手元マシンのハードウェア描画で行い、録画バンドルを Colab GPU に送って後段処理のみリモート実行します（`--template pr30` 時は 390×844 モバイル録画も自動同梱）。
- **ハング防止**: リモート処理は Colab VM 上でデタッチ起動し、短いタイムアウト付きポーリングで増分ログを取得するため、長時間実行中に `colab exec` の WebSocket が固まる問題を防ぎます。
- **字幕タイミング同期**: VLM は実測 `ActionLogEntry.timestamp_sec` に 1 対 1 で固定された `slot_id` ごとに文言のみを生成するため、映像と字幕の時刻ズレが発生しません。

### 3. 作業終了時に GPU セッションを停止（課金・コンピュートユニット節約）
```bash
python3 cli.py stop
```
（単発実行で終了後に自動停止したい場合は `render` に `--stop` を付けてください。）

## Google Colab ブラウザ（ノートブック）での実行方法
1. `colab_runner.ipynb` を Google Colab で開きます。
2. メニューの **「ランタイム」→「ランタイムのタイプを変更」** から GPU（推奨: **L4** または **A100**）を選択します。
3. **Cell 1**（環境セットアップ）→ **Cell 2**（Google Drive マウント）→ **Cell 3**（URL・アプリ名・ジャンル・アスペクト比・シナリオパス設定）→ **Cell 4**（実行＆インラインプレビュー）の順に実行します。

## ローカル / CLI での実行方法

### 1. 依存パッケージのインストール
```bash
pip install -r requirements.txt
playwright install chromium
playwright install-deps chromium
cd remotion && npm install && cd ..
```

### 2. CLI 実行例
```bash
python pipeline.py \
  --job-id demo_todomvc_01 \
  --url https://demo.playwright.dev/todomvc/ \
  --title "TodoMVC Smart Demo" \
  --genre tool \
  --aspect-ratio 16:9 \
  --scenario src/scenarios/sample_scenario.py \
  --output-dir ./outputs
```

JSON 設定ファイル（`JobConfig` 形式）を渡すことも可能です:
```bash
python pipeline.py --config job.json
```

GPU がない環境でのスモークテスト用に、AI 推論をスキップしてフォールバック動作を確認できます:
```bash
python pipeline.py \
  --job-id smoke_test \
  --url https://demo.playwright.dev/todomvc/ \
  --title "Smoke Test" \
  --genre tool \
  --scenario src/scenarios/sample_scenario.py \
  --skip-vlm \
  --skip-musicgen
```

## 外部 Playwright シナリオの作成ルール
`scenarios_user/` に任意の `.py` ファイルを作成し、以下の関数シグネチャを定義します（システム側からは動的インポートのみ行い、ファイルは改変しません）。

```python
from playwright.async_api import Page
from src.recorder import ScenarioLogger

async def run_scenario(page: Page, logger: ScenarioLogger) -> None:
    await page.wait_for_timeout(800)
    await logger.log("navigate", "トップ画面を表示")

    await page.click("#start-btn")
    await logger.log("click", "ワンクリックで診断スタート", selector="#start-btn")

    await logger.smooth_scroll(y_delta=400, duration_ms=800)
    await logger.log("highlight", "結果カードを表示！", selector=".result-card")
```
