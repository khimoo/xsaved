# x-likes-archive 設計

未実装。2026-10-20 時点の設計案。

X でいいねしたツイートを、本文、メタデータ、画像、動画ごと手元に保存し、意味検索と「似たツイート」の検索ができるようにする。

## 要件

- いいねを外したツイートは、DB と保存したメディアから削除する。
- 投稿者による削除、アカウントの凍結や消滅で見られなくなったツイートは、保存済みの内容を残す。
- 検索は、文章による意味検索、全文検索、指定したツイートに似たツイートの検索に対応する。
- 埋め込みモデルはローカルで動かし、いいねの本文を外部のサービスに送らない。
- 操作は CLI から作り、その上に Web UI を作る。Web UI は ponytail スキルを使って作り、最初は検索と似たツイートの検索に必要な機能だけを持たせる。

## 処理の流れ

取得、状態の判定、埋め込み、検索の四つの処理に分ける。取得と判定は定期実行し、埋め込みは取得した新しいツイートにだけかける。

## 取得

gallery-dl（nixpkgs の 1.32.1）の `https://x.com/<user>/likes` を使う。ブラウザのクッキー（`--cookies-from-browser firefox`）で認証し、`--download-archive` で取得済みの記録を残す。メディアの保存も gallery-dl に任せる。

ツイートの JSON は、`--write-metadata` ではなく、`event` を `post` にした `metadata` ポストプロセッサで、ツイートごとに `{tweet_id}.json` として書き出す。あわせて `extractor.twitter.text-tweets` を `true` にする。`--write-metadata` はメディアのファイルごとに書き出すので、本文だけのツイートの JSON が残らない。2026-10-20 に先頭 125 件で試したところ、71 件が本文だけのツイートだった。

gallery-dl のメタデータには、いいねした日時が入らない（`date` はツイートの投稿日時）。いいねの順序は要件で使わないので記録しない。

Likes タイムラインは全件を返さない。旧 API の `favorites/list` は直近 4,000 件しか返さなかった（[Micah Lee, 2019](https://micahflee.com/with-semiphemeral-you-can-delete-your-old-twitter-likes-but-its-noisy/)）。現在の Web 版のいいねタブも 3,200 件前後で止まるという報告がある（未検証）。そのため初回だけ、公式のデータアーカイブの `like.js` から全期間のいいねの ID を取り出し、`https://x.com/i/status/<id>` の形で gallery-dl の `-i` に渡して取得する。

動画は、指定ビットレートが 10,368 kbps の変種（多くは 1080p）までを保存し、25,128 kbps の 4K の変種は保存しない。gallery-dl は既定で最も高いビットレートの変種を選ぶ。1080p の動画でも 2,176 kbps の変種までしかないものがある。

## いいねの状態の判定

Likes タイムラインに現れないことは判定に使わない。タイムラインが全件を返さないので、現れないツイートを「いいねを外した」と扱うと、古いいいねを誤って削除する。

前回の取得で Likes タイムラインにあったのに今回なかったツイートと、`gone` のツイートを、GraphQL の `TweetResultByRestId` で一件ずつ自分の認証付きで取得し、返った型で判定する。型の定義は [fa0311/twitter-openapi](https://github.com/fa0311/twitter-openapi) `3f78364` の `src/openapi/schemas/tweet.yaml` に従う。

- `Tweet`（または `TweetWithVisibilityResults` の中の `tweet`）で `legacy.favorited` が `false` なら、いいねを外している。`unliked` として削除する。
- `Tweet` で `legacy.favorited` が `true` なら、Likes タイムラインの取得漏れなので `active` のまま残す。
- `TweetTombstone` なら `gone` として残す。理由は `tombstone.text.text` の文言で分かる。文言の例は [prinsss/twitter-web-exporter](https://github.com/prinsss/twitter-web-exporter) `ddf2b0c` の `src/types/tweet.ts` にあり、投稿者による削除、凍結、アカウントの消滅、鍵アカウントの 4 種類が記録されている。
- `TweetUnavailable` なら `gone` として残す。`reason` が返らないことがある。

gallery-dl のメタデータには `favorited` が入らない（mikf/gallery-dl `7f226f7` で確認）。判定は自前のスクリプトで行い、gallery-dl をライブラリとして読み込んで `TwitterAPI.tweet_result_by_rest_id` を呼ぶ。GraphQL の query ID の追従は gallery-dl の更新に任せられるが、gallery-dl の内部 API なので、版を上げると壊れることがある。

凍結、休止、鍵アカウント化は元に戻ることがあるので、`gone` のツイートは定期的に再確認する。`Tweet` が返ったら `legacy.favorited` で判定し直す。

巡回の間にいいねの解除と削除の両方が起きると、どちらが先かは分からない。この場合は `gone` として残る。巡回の間隔を短くすると、この取り違えは減る。

## 保存

DB は nixos-desktop の Postgres に置き、pgvector（nixpkgs の 0.8.2）と PGroonga（nixpkgs の 4.0.5）を入れる。ツイートごとに状態（`active`、`unliked`、`gone`）、取り込み処理が初めてそのいいねを見た日時（`first_seen_at`）、`gone` の理由と確認日時、gallery-dl のメタデータの JSON を持つ。

メディアは SATA のデータディスクに専用の btrfs subvol を作って置く。`@mimikopi` と同じく `nofail` でマウントし、マウントされていないときは取得を止めて、ルートのファイルシステムに書き込まない。保存先のパスは設定から渡す。

DB は Google Drive の同期フォルダに置かない。Drive のバックアップには `pg_dump` の出力とメディアだけを送る。

## 埋め込み

二つのモデルを使い、モデルごとに別の列（または別のテーブル）に保存して、それぞれに HNSW 索引を張る。モデルの違うベクトルは一つの列に混ぜない。各ベクトルにはモデル名とリビジョンを記録し、モデルを差し替えるときは全件を埋め込み直す。

- [cl-nagoya/ruri-v3-310m](https://huggingface.co/cl-nagoya/ruri-v3-310m)：日本語の文章用。768 次元。文書には `検索文書: `、クエリには `検索クエリ: ` の接頭辞を付ける。
- [Qwen/Qwen3-VL-Embedding-2B](https://github.com/QwenLM/Qwen3-VL-Embedding)：本文と画像をまとめて一つのベクトルにする。出力は最大 2048 次元で、64 次元から 2048 次元まで切り詰められる（MRL）。pgvector の HNSW 索引は `vector` 型だと 2,000 次元までなので、2048 次元のまま持つなら `halfvec` 型にする。

両モデルは nixos-desktop の Radeon RX 6600（VRAM 8 GB、gfx1032）で、ROCm 版の PyTorch で動かす。`mimikopi-env` と同じく、uv と ROCm 版の torch を FHS 環境で動かし、`HSA_OVERRIDE_GFX_VERSION=10.3.0` を付ける。

## 検索

検索の方式は、`rrf`（既定）、`ruri`、`qwen3vl`、`fulltext` から選ぶ。

`rrf` は、クエリを各モデルで埋め込んで各列から上位を取り、PGroonga の全文検索の上位と合わせて、Reciprocal Rank Fusion で並べ直す。スコアは各リストでの順位から `1/(k + 順位)` を足し合わせたもので、`k` は 60 とする。モデルごとの類似度スコアは比べられないので、合成には順位だけを使う。

似たツイートの検索では、元のツイートについて保存済みのベクトルをそのまま使い、クエリの埋め込みは行わない。

検索結果では、`gone` のツイートに理由を添えて示す。

## 実行環境

このリポジトリにツール本体を置く。flake_public には、パッケージの取り込み、nixos-desktop の Postgres の設定、データディスクの subvol、systemd の user timer による定期実行を置く。

## 未決事項

- 巡回の間隔
- 動画の長さの上限と、上限を超えた動画の扱い
- Qwen3-VL-Embedding の次元を 2048 のまま `halfvec` で持つか、MRL で 2,000 次元以下に切り詰めるか
- 動画を埋め込みの対象にする方法（サムネイルで代えるか、動画を入力にするか）
- Google Drive へのバックアップの方法と、Google AI Plus の学生無料枠が終わる 2027-09 以降の置き場所

## リスク

- X の規約は、許可のない自動取得を禁止している。認証付きで自動巡回すると、アカウントが制限されることがある。
- 判定の処理は gallery-dl の内部 API に依存するので、gallery-dl の更新で壊れることがある。
- 2019 年の semiphemeral は、古いいいねを外すために、いいねし直してから外していた。古いいいねで `legacy.favorited` が実態と合わないことがあるかもしれない。現行の GraphQL で起きるかは確かめていない。
