-- like.js から取得を試したいいねを記録する。数万件を何度かに分けて取り込むので、取得できなかったもの（削除済みなど）を毎回取り直さないため。
-- いいねを DB から削除しても記録は残し、like.js をもう一度取り込んだときに取り直さないようにする。
CREATE TABLE likejs_fetches (
    tweet_id bigint PRIMARY KEY,
    fetched_at timestamptz NOT NULL DEFAULT now(),
    ok boolean NOT NULL
);
