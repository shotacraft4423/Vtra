# ぶいとら！ (Vtra)

VRChat 内の音声をリアルタイムに認識・翻訳するデスクトップツールです。

- **相手の声** → WASAPIループバックでVRChatの音声をキャプチャ → Whisperで認識 → AI翻訳 → ローカルウィンドウに表示
- **自分の声** → マイクの声をWhisperで認識 → AI翻訳 → OSC経由でVRChatのチャットボックスへ原文+翻訳文の2言語で送信
- 翻訳エンジンは **DeepL / Gemini / Claude(Anthropic) / OpenAI** の4種類から選択可能
- 最大10言語への同時送信、UIカスタマイズ（配色・背景画像）に対応

VRChat公式とは無関係の非公式ツールです。

## リポジトリ構成

```
src/                    アプリ本体（Python / tkinter）
  vrc_translator.py       メインアプリケーション
  install_packages.py     手動セットアップ用パッケージインストーラー（開発者/上級者向け）
  start.bat                手動セットアップ用起動スクリプト
  requirements.txt         必要パッケージ一覧
  README.pdf                セットアップ&使い方ガイド（同梱の取扱説明書）

installer/               Windows用インストーラーのビルド一式
  vtra.spec                PyInstallerビルド設定
  vtra.iss                 Inno Setupスクリプト（VtraSetup.exe を生成）
  assets/vtra.ico           アプリアイコン
  README.md                 ビルド手順

.github/workflows/
  build-installer.yml       Windows上でVtraSetup.exeを自動ビルドするCI

marketing/booth/          Booth販売用素材
  sales_copy.md              販売ページ用テキスト（キャッチコピー・説明文・タグ案）
  thumbnail.png               サムネイル（1200x1200）
  feature_overview.png        機能紹介画像
  screenshots/                実際のアプリ画面のスクリーンショット
```

## エンドユーザー向け配布物

一般ユーザー向けには、Pythonのインストールやコマンド操作が一切不要な
**`VtraSetup.exe`**（ダブルクリックでインストール完了・スタートメニュー/デスクトップに
ショートカット作成・アンインストーラー付き）を配布します。

`VtraSetup.exe` はこのリポジトリのソースからは直接生成されていません
（Windows専用ビルドのため、Linux環境ではビルドできません）。
GitHub Actions（`.github/workflows/build-installer.yml`）が `windows-latest` 上で
自動的にビルドします。詳細は [`installer/README.md`](installer/README.md) を参照してください。

- **Actionsタブから手動実行** → 生成された `VtraSetup` アーティファクトをダウンロード
- または `v*` 形式のタグ（例: `v5.1.0`）をpush → GitHub Releaseに `VtraSetup.exe` が自動添付

## Booth販売用素材

[`marketing/booth/`](marketing/booth/) に、Boothの商品ページにそのまま使える
販売文・サムネイル・スクリーンショット・機能紹介画像をまとめています。
詳しくは [`marketing/booth/sales_copy.md`](marketing/booth/sales_copy.md) を参照してください。
