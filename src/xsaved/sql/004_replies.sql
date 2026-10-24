-- いいねしたツイートが返信なら、返信先をルートまで辿って保存する。返信先は一つだけなので、返信する側が主キーになる。
CREATE TABLE replies (
    replying_id bigint PRIMARY KEY REFERENCES tweets (id) ON DELETE CASCADE,
    replied_id bigint NOT NULL REFERENCES tweets (id) ON DELETE CASCADE
);
CREATE INDEX replies_replied_id ON replies (replied_id);

-- 取得を試した返信先を記録する。取得できなかった返信先（削除済みなど）を毎回取り直さないため。
-- 取得する前の返信先は tweets にないので、外部キーは付けない。
CREATE TABLE reply_fetches (
    tweet_id bigint PRIMARY KEY,
    fetched_at timestamptz NOT NULL DEFAULT now(),
    ok boolean NOT NULL
);
