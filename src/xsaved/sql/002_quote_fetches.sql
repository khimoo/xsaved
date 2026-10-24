-- 引用元を取得し直して、さらに先の引用を辿り終えたかを記録する。取得できなかった引用元（削除済みなど）を毎回取り直さないため。
CREATE TABLE quote_fetches (
    tweet_id bigint PRIMARY KEY REFERENCES tweets (id) ON DELETE CASCADE,
    fetched_at timestamptz NOT NULL DEFAULT now(),
    ok boolean NOT NULL
);
