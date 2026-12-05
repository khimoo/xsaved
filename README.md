# xsaved

X のいいねとブックマークを、本文・返信先・引用元・画像・動画とともに保存します。ブラウザから日本語の全文検索、意味検索、類似検索を使えます。

## 単一ノードで始める

同じホストに PostgreSQL 17（pgvector と PGroonga 付き）、gallery-dl、Python 3.11 以降を用意します。DB とデータディレクトリを作成し、取得に使うブラウザで X にログインします。

`~/.config/xsaved/config.toml` の例です。

```toml
database_url = "dbname=xsaved"
data_dir = "/var/lib/xsaved"
x_user = "your_x_handle"
cookies_from_browser = "firefox"
gpu_lock = "/var/lib/xsaved/gpu.lock"
gpu_idle_seconds = 600
```

別の設定ファイルは `XSAVED_CONFIG` で指定できます。各キーは `XSAVED_` を付けた大文字の環境変数で上書きできます。相対パスの `data_dir` と `gpu_lock` は設定ファイルのディレクトリを基準にします。ロックファイルは先に作成してください。バッチと Web は同じファイルを指定します。

```sh
uv sync --no-dev
uv run --no-dev xsaved migrate
uv run --no-dev xsaved doctor
uv run --no-dev xsaved sync
uv run --no-dev xsaved serve
```

ブラウザで http://127.0.0.1:8765/ を開きます。両方のソースチップを選ぶと、いいねとブックマークを合わせて検索します。OCR と PixAI タグの入力欄で結果を絞れます。`/` で検索欄、`j` / `k` でカード移動、`Enter` で詳細、`s` で類似検索、`v` で統合グリッドとモデル比較を切り替えます。

全文検索とタグ検索は推論なしで使えます。モデルを使う検索はバックグラウンドで準備し、GPU 使用中は利用可能な結果を表示します。推論が止まってから設定した時間が経つと、検索モデルをアンロードしてロックを解放します。

## 定期処理

- `xsaved sync` で新着とその返信先・引用元を取得します。
- `xsaved ocr` で画像に含まれる文字を全文検索に加えます。
- `xsaved embed text`、`xsaved embed images`、`xsaved frames` で意味検索用のベクトルを作ります。
- `xsaved tag` と `xsaved tag-names` で PixAI タグと別名を登録します。
- `xsaved doctor` で DB、拡張、Cookie、GPU、未処理・再取得件数を確認します。`xsaved retry` は取得失敗やメディア不足を再試行します。

モデルや OCR を使う場合は、ROCm に対応する FHS 環境で `uv run --extra ml --no-dev xsaved …` と実行します。既存の CPU 用依存は `--extra ml-cpu` で導入できます。

## 開発

```sh
nix develop
pytest -q
nix flake check
```

開発シェルは専用の一時ディレクトリと Unix ソケットを設定します。pytest は別の一時 DB を起動します。CLI を手動で試す場合は、シェル内で開発用 DB を起動します。

```sh
initdb -D "$XSAVED_DEV_ROOT/pg" -U postgres --auth=trust
pg_ctl -D "$XSAVED_DEV_ROOT/pg" -l "$XSAVED_DEV_ROOT/postgres.log" \
  -o "-c listen_addresses='' -c unix_socket_directories=$XSAVED_DEV_ROOT" -w start
xsaved migrate
xsaved serve
pg_ctl -D "$XSAVED_DEV_ROOT/pg" -m fast -w stop
```

## 任意の 2 ホスト構成

取得ホストとデータを参照するホストが異なる場合は、`XSAVED_PUBLISH` に転送コマンドを設定します。取得直後と取り込み前に呼び出され、`XSAVED_DATA_DIR` を環境変数から読みます。`XSAVED_UNPUBLISH` は削除対象を先に参照ホストから消すコマンドです。標準入力からデータディレクトリ基準の相対パスを 1 行ずつ受け取ります。

[設計](docs/design.md) · [既知の課題](TODO.md) · [MIT License](LICENSE)
