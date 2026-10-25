-- PixAI Tagger が画像に付けた作品とキャラクターのタグ。確率がカテゴリごとのしきい値を超えたものだけを残す。
CREATE TABLE image_tags (
    sha256 text NOT NULL REFERENCES images (sha256) ON DELETE CASCADE,
    tag text NOT NULL,
    category text NOT NULL CHECK (category IN ('copyright', 'character')),
    prob real NOT NULL,
    PRIMARY KEY (sha256, tag)
);
CREATE INDEX image_tags_tag ON image_tags (tag);

-- タガーにかけた画像。タグが一つも付かなかった画像も、かけ直さないよう記録する。
CREATE TABLE image_taggings (
    sha256 text PRIMARY KEY REFERENCES images (sha256) ON DELETE CASCADE,
    model text NOT NULL,
    tagged_at timestamptz NOT NULL DEFAULT now()
);

-- Danbooru の wiki に登録されたタグの別名（日本語名を含む）。検索語をタグに照合するのに使う。
-- wiki のないタグは空の配列で記録し、毎回問い合わせ直さない。
CREATE TABLE tag_names (
    tag text PRIMARY KEY,
    names text[] NOT NULL,
    fetched_at timestamptz NOT NULL DEFAULT now()
);
