# TODO

- [ ] ブックマーク欄に出ない古いブックマークを取得できるか調べる。
  - gallery-dl 1.32.1 でブックマーク欄を辿ると、2,387 件でエラーなく終わった。ブックマークは約 10,000 件あるはずで、差の理由は分かっていない。
  - 2026-10-25 にブラウザでブックマーク欄を一番下までスクロールしても、gallery-dl と同じ位置（2022-02-04 投稿の 1489552236892258309）で読み込みが止まった。X のサーバーがブックマーク欄をそこまでしか返していない。gallery-dl はブックマーク欄では、結果が空のページが 128 回続くか、次のカーソルが返らなくなるまで読むので、gallery-dl の打ち切りではない。twitter-web-exporter のように Web 画面の通信を記録する方法でも、同じ件数しか取れない。
  - 2026-10-21 に取得した公式アーカイブには、ブックマークのデータも目録の項目もなかった。
  - 公式 X API（v2）のブックマークの取得は、新しい順に 800 件までしか返さない（https://docs.x.com/x-api/posts/bookmarks/introduction.md）。ブックマーク欄より少ないので試さない。
- [ ] テストを uv の依存で動かす。
  - 今のテストは Nix の python3 の psycopg と pytest で動き、uv.lock の psycopg と版がずれる。
  - pytest を uv の dev 依存グループに入れ、本番の `xsaved` コマンドは dev グループを入れないようにする。テスト用の Postgres（pgvector と PGroonga）の渡し方は未定（Astra の案は flake_public の devShell）。
- [ ] 開発用の checkout で CLI を動かすときに、本番の venv と DB を使わないようにする。
  - flake_public の `xsaved-env` は本番の venv、DB、データの場所を設定するので、開発用の checkout をその中で動かすと本番のデータに書き込む。
