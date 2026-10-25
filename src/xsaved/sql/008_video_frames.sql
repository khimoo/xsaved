-- 同じ内容の動画は、フレームの埋め込みとタグ付けを一度だけ行う。長さと、フレームを取り出す位置の数（slots）は、
-- frames が動画を初めて開いたときに入れる。
CREATE TABLE videos (
    sha256 text PRIMARY KEY,
    duration real,
    slots integer
);
INSERT INTO videos (sha256) SELECT DISTINCT sha256 FROM media WHERE kind = 'video';

-- slot は、動画を slots 個に等分した区間の番号。フレームはその区間の中央の時刻から取り出す。
CREATE TABLE frame_qwen (
    sha256 text NOT NULL REFERENCES videos (sha256) ON DELETE CASCADE,
    slot integer NOT NULL,
    embedding vector(2048) NOT NULL,
    model text NOT NULL,
    input_hash text NOT NULL,
    embedded_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (sha256, slot)
);

-- タガーにかけたフレーム。タグが一つも付かなかったフレームも記録し、動画のタグの割合の分母にする。
CREATE TABLE frame_taggings (
    sha256 text NOT NULL REFERENCES videos (sha256) ON DELETE CASCADE,
    slot integer NOT NULL,
    model text NOT NULL,
    tagged_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (sha256, slot)
);

CREATE TABLE frame_tags (
    sha256 text NOT NULL,
    slot integer NOT NULL,
    tag text NOT NULL,
    category text NOT NULL CHECK (category IN ('copyright', 'character')),
    prob real NOT NULL,
    PRIMARY KEY (sha256, slot, tag),
    FOREIGN KEY (sha256, slot) REFERENCES frame_taggings (sha256, slot) ON DELETE CASCADE
);
CREATE INDEX frame_tags_tag ON frame_tags (tag);
