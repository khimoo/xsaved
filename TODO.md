# TODO

- [ ] ブックマーク欄に出ない古いブックマークを取得できるか調べる。
  - gallery-dl 1.32.1 でブックマーク欄を辿ると、2,387 件でエラーなく終わった。ブックマークは約 10,000 件あるはずで、差の理由は分かっていない。
  - 2026-10-21 に取得した公式アーカイブには、ブックマークのデータも目録の項目もなかった。
  - 公式 X API にはブックマークを返すエンドポイントがある。App とユーザー認証が要り、従量課金なので、少数件で権限と料金を確かめてからページ送りを試す。
- [ ] テストを uv の依存で動かす。
  - 今のテストは Nix の python3 の psycopg と pytest で動き、uv.lock の psycopg と版がずれる。
  - pytest を uv の dev 依存グループに入れ、本番の `xsaved` コマンドは dev グループを入れないようにする。テスト用の Postgres（pgvector と PGroonga）の渡し方は未定（Astra の案は flake_public の devShell）。
- [ ] 開発用の checkout で CLI を動かすときに、本番の venv と DB を使わないようにする。
  - flake_public の `xsaved-env` は本番の venv、DB、データの場所を設定するので、開発用の checkout をその中で動かすと本番のデータに書き込む。
