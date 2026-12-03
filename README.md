# xsaved

X でいいね・ブックマークしたツイートを、本文、画像、動画、引用元ごと手元に保存し、意味検索と似たツイートの検索をできるようにするツール。設計は [docs/design.md](docs/design.md) にある。

## コマンド

設定は環境変数で渡す。

- `XSAVED_DATA_DIR`：データのディレクトリ。
- `XSAVED_DATABASE_URL`：Postgres への接続文字列（psycopg の conninfo）。設定しなければ、libpq の `PG*` 環境変数が使われる。
- `XSAVED_X_USER`：いいね欄を取得する X のユーザー名。
- `XSAVED_COOKIES_FROM_BROWSER`：X のログイン状態を読むブラウザ。既定は `firefox`。
- `XSAVED_GALLERY_DL`：gallery-dl の実行ファイル。既定は PATH の `gallery-dl`。
- `XSAVED_PUBLISH`：gallery-dl の終了直後と `ingest` の直前に、データを別ホストへ送るコマンド。コマンドは `XSAVED_DATA_DIR` を環境変数から読み、引数は受け取らない。失敗すると、取得結果の記録や取り込みに進まず、取得したファイルは手元に残る。
- `XSAVED_UNPUBLISH`：`delete` で、写しのファイルを先に消すコマンド。標準入力で `XSAVED_DATA_DIR` からの相対パスを 1 行に 1 件受け取る。区切りは `/` で、末尾にも改行が付く。失敗すると手元のファイルと DB の行は残る。
- `XSAVED_GPU_LOCK`：`xsaved embed`、`xsaved tag`、`xsaved frames` が排他ロックを取るファイル。設定すると、同じファイルを指すほかの実行と順番に GPU を使う。ファイルは読み取りで開くので、あらかじめ作っておく。設定しなければロックを取らない。`search` と `serve` は、モデルを読み込むときにロックを待たずに試し、取れなければモデルを使う検索をせずに失敗する。取れたら、終了するまでロックを持つ。

```
python -m xsaved migrate               スキーマを適用する
python -m xsaved sync                  いいね欄とブックマーク欄の新しい分と、まだ辿っていない返信先と引用元を取得して登録する
python -m xsaved fetch likes           いいね欄を、いいねで取得済みのツイートが 20 件続くまで取得する
python -m xsaved fetch bookmarks       ブックマーク欄を、ブックマークで取得済みのツイートが 20 件続くまで取得する
python -m xsaved fetch quotes          引用元を取得し直して、その先の引用を辿る
python -m xsaved fetch replies         保存した返信の返信先を、ルートまで取得して登録する。取得できなかった返信先は記録し、`retry` まで取り直さない
python -m xsaved fetch likejs <path>   公式アーカイブの like.js にあるいいねのうち、未登録のものを取得する。--limit で件数を区切る。取得を試したものは記録し、取得できなかったものは `retry` まで取り直さない
python -m xsaved ingest                gallery-dl が書き出したメタデータとメディアを DB に登録する。登録済みのファイルが欠けたか変わった場合は止まる。--accept-changed を付けると、手元のファイルに合わせて DB のメディア行を更新または削除する
python -m xsaved retry                 取得できなかったいいね、返信先、引用元と、欠けたメディアを取得し直して登録する
python -m xsaved delete <ID>...        保存ツイートを、引用元、返信先、メディア、メタデータごとローカルから削除する
python -m xsaved status                処理が終わっていない件数と、最後の実行の結果を出す
python -m xsaved ocr                   まだ読んでいない画像の文字を読む（CPU）
python -m xsaved embed text            本文の埋め込みを、ないものと入力が変わったものについて計算する（GPU）
python -m xsaved embed images          画像の埋め込みを同じように計算する（GPU）
python -m xsaved tag                   まだかけていない画像に PixAI Tagger をかけ、作品とキャラクターのタグを付ける（GPU）
python -m xsaved tag-names             別名をまだ持たないタグについて、別名を Danbooru から取得する
python -m xsaved frames                動画からフレームを取り出し、粗い間隔から順に埋め込みとタグ付けをする（GPU）。すべての位置を終えるまで続ける
python -m xsaved search <文章>          保存ツイートを検索する。--mode で rrf（既定）、ruri、qwen3vl-text、qwen3vl-image、fulltext、tags を選ぶ。tags は作品とキャラクターのタグで探し、rrf には入らない
python -m xsaved similar <ID>          保存したツイートに似た保存ツイートを探す
python -m xsaved serve                 検索と似たツイートの検索を、ブラウザから使う Web UI を http://127.0.0.1:8765/ で開く（--port で変える）。結果は検索方法ごとの列に並ぶ
```

いいねとブックマークの両方を「保存ツイート」と呼ぶ。`search` と `similar` の `--source` と、Web UI の「検索対象」で、`all`（すべて、既定）、`likes`（いいね）、`bookmarks`（ブックマーク）から選ぶ。
両方に入っているツイートは、本文、メディア、OCR、ベクトルを共有する。X でいいねやブックマークを外しても、手元の保存は消さない。

ブックマーク欄の取得は、X が一覧で返す分で終わる。公式アーカイブにはブックマークが含まれないので、一覧に出ない古いブックマークは取得できていない（[TODO](TODO.md)）。

Web UI の各列は独立してスクロールでき、「もっと表示」で20件ずつ追加する。全順位は検索時に保持するため、追加表示で検索やモデル計算は繰り返さない。古いページは結果が保持されなくなり、再検索が必要になる場合がある。

`ocr`、`embed`、`tag`、`frames`、`search`、`serve` は、`ml` の追加の依存（ROCm 版の torch、sentence-transformers、RapidOCR、timm）を使う。uv が取得する Python と wheel を動かすため、FHS 環境の中で実行する。

```
uv run --extra ml python -m xsaved search "鶏肉の焼き方"
```

## テスト

テストは一時的な Postgres を起動して使う。pgvector と PGroonga を入れた Postgres の `bin` を `XSAVED_TEST_PG_BIN` で渡す。

```
pg=$(nix build --impure --no-link --print-out-paths --expr \
  'let pkgs = (builtins.getFlake "nixpkgs").legacyPackages.x86_64-linux; in pkgs.postgresql_17.withPackages (p: [ p.pgvector p.pgroonga ])')
py=$(nix build --impure --no-link --print-out-paths --expr \
  'let pkgs = (builtins.getFlake "nixpkgs").legacyPackages.x86_64-linux; in pkgs.python3.withPackages (ps: [ ps.psycopg ps.pytest ])')
XSAVED_TEST_PG_BIN=$pg/bin $py/bin/python -m pytest -q
```
