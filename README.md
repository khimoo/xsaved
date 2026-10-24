# x-likes-archive

X でいいね・ブックマークしたツイートを、本文、画像、動画、引用元ごと手元に保存し、意味検索と似たツイートの検索をできるようにするツール。設計は [docs/design.md](docs/design.md) にある。

## コマンド

設定は環境変数で渡す。

- `XLIKES_DATA_DIR`：データのディレクトリ。
- `XLIKES_DATABASE_URL`：Postgres への接続文字列（psycopg の conninfo）。設定しなければ、libpq の `PG*` 環境変数が使われる。
- `XLIKES_X_USER`：いいね欄を取得する X のユーザー名。
- `XLIKES_COOKIES_FROM_BROWSER`：X のログイン状態を読むブラウザ。既定は `firefox`。
- `XLIKES_GALLERY_DL`：gallery-dl の実行ファイル。既定は PATH の `gallery-dl`。
- `XLIKES_GPU_LOCK`：`xlikes embed` が排他ロックを取るファイル。設定すると、同じファイルを指すほかの `xlikes embed` と順番に GPU を使う。ファイルは読み取りで開くので、あらかじめ作っておく。設定しなければロックを取らない。検索はロックを取らない。

```
python -m xlikes migrate               スキーマを適用する
python -m xlikes sync                  いいね欄とブックマーク欄の新しい分と、まだ辿っていない返信先と引用元を取得して登録する
python -m xlikes fetch likes           いいね欄を、いいねで取得済みのツイートが 20 件続くまで取得する
python -m xlikes fetch bookmarks       ブックマーク欄を、ブックマークで取得済みのツイートが 20 件続くまで取得する
python -m xlikes fetch quotes          引用元を取得し直して、その先の引用を辿る
python -m xlikes fetch replies         保存した返信の返信先を、ルートまで取得して登録する。取得できなかった返信先は記録し、取り直さない
python -m xlikes fetch likejs <path>   公式アーカイブの like.js にあるいいねのうち、未登録のものを取得する。--limit で件数を区切る。取得を試したものは記録し、取り直さない
python -m xlikes ingest                gallery-dl が書き出したメタデータとメディアを DB に登録する
python -m xlikes delete <ID>...        保存ツイートを、引用元、返信先、メディア、メタデータごとローカルから削除する
python -m xlikes status                処理が終わっていない件数と、最後の実行の結果を出す
python -m xlikes ocr                   まだ読んでいない画像の文字を読む（CPU）
python -m xlikes embed text            本文の埋め込みを、ないものと入力が変わったものについて計算する（GPU）
python -m xlikes embed images          画像の埋め込みを同じように計算する（GPU）
python -m xlikes search <文章>          保存ツイートを検索する。--mode で rrf（既定）、ruri、qwen3vl-text、qwen3vl-image、fulltext を選ぶ
python -m xlikes similar <ID>          保存したツイートに似た保存ツイートを探す
python -m xlikes serve                 検索と似たツイートの検索を、ブラウザから使う Web UI を http://127.0.0.1:8765/ で開く（--port で変える）。結果は検索方法ごとの列に並ぶ
```

いいねとブックマークの両方を「保存ツイート」と呼ぶ。`search` と `similar` の `--source` と、Web UI の「検索対象」で、`all`（すべて、既定）、`likes`（いいね）、`bookmarks`（ブックマーク）から選ぶ。
両方に入っているツイートは、本文、メディア、OCR、ベクトルを共有する。X でいいねやブックマークを外しても、手元の保存は消さない。

ブックマーク欄の取得は、X が一覧で返す分で終わる。公式アーカイブにはブックマークが含まれないので、一覧に出ない古いブックマークは取得できていない（[TODO](TODO.md)）。

Web UI の各列は独立してスクロールでき、「もっと表示」で20件ずつ追加する。全順位は検索時に保持するため、追加表示で検索やモデル計算は繰り返さない。古いページは結果が保持されなくなり、再検索が必要になる場合がある。

`ocr`、`embed`、`search`、`serve` は、`ml` の追加の依存（ROCm 版の torch、sentence-transformers、RapidOCR）を使う。uv が取得する Python と wheel を動かすため、FHS 環境の中で実行する。

```
uv run --extra ml python -m xlikes search "鶏肉の焼き方"
```

## テスト

テストは一時的な Postgres を起動して使う。pgvector と PGroonga を入れた Postgres の `bin` を `XLIKES_TEST_PG_BIN` で渡す。

```
pg=$(nix build --impure --no-link --print-out-paths --expr \
  'let pkgs = (builtins.getFlake "nixpkgs").legacyPackages.x86_64-linux; in pkgs.postgresql_17.withPackages (p: [ p.pgvector p.pgroonga ])')
py=$(nix build --impure --no-link --print-out-paths --expr \
  'let pkgs = (builtins.getFlake "nixpkgs").legacyPackages.x86_64-linux; in pkgs.python3.withPackages (ps: [ ps.psycopg ps.pytest ])')
XLIKES_TEST_PG_BIN=$pg/bin $py/bin/python -m pytest -q
```
