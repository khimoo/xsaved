CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgroonga;

CREATE TABLE tweets (
    id bigint PRIMARY KEY,
    liked boolean NOT NULL,
    first_seen_at timestamptz NOT NULL DEFAULT now(),
    metadata jsonb NOT NULL,
    media_count integer NOT NULL,
    -- 本文、引用の連鎖の本文、画像の OCR の文字を続けたもの。ruri の入力と全文検索の対象を一つにそろえる。
    search_text text NOT NULL DEFAULT ''
);
CREATE INDEX tweets_search_text ON tweets USING pgroonga (search_text);

-- X ではツイートが引用できるのは一つだけなので、引用する側が主キーになる。
CREATE TABLE quotes (
    quoting_id bigint PRIMARY KEY REFERENCES tweets (id) ON DELETE CASCADE,
    quoted_id bigint NOT NULL REFERENCES tweets (id) ON DELETE CASCADE
);
CREATE INDEX quotes_quoted_id ON quotes (quoted_id);

CREATE TABLE media (
    tweet_id bigint NOT NULL REFERENCES tweets (id) ON DELETE CASCADE,
    num integer NOT NULL,
    path text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('photo', 'video')),
    sha256 text NOT NULL,
    size bigint NOT NULL,
    PRIMARY KEY (tweet_id, num)
);
CREATE INDEX media_sha256 ON media (sha256);

-- 同じ内容の画像は、OCR と埋め込みを一度だけ行う。
CREATE TABLE images (
    sha256 text PRIMARY KEY,
    ocr_text text,
    ocr_engine text,
    ocr_at timestamptz
);

CREATE TABLE tweet_ruri (
    tweet_id bigint PRIMARY KEY REFERENCES tweets (id) ON DELETE CASCADE,
    embedding vector(768) NOT NULL,
    model text NOT NULL,
    input_hash text NOT NULL,
    embedded_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE tweet_qwen (
    tweet_id bigint PRIMARY KEY REFERENCES tweets (id) ON DELETE CASCADE,
    embedding vector(2048) NOT NULL,
    model text NOT NULL,
    input_hash text NOT NULL,
    embedded_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE image_qwen (
    sha256 text PRIMARY KEY REFERENCES images (sha256) ON DELETE CASCADE,
    embedding vector(2048) NOT NULL,
    model text NOT NULL,
    input_hash text NOT NULL,
    embedded_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE runs (
    id bigserial PRIMARY KEY,
    kind text NOT NULL,
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    ok boolean,
    error text
);
