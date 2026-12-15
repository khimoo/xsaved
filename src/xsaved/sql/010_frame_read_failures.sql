CREATE TABLE frame_read_failures (
    sha256 text NOT NULL REFERENCES videos (sha256) ON DELETE CASCADE,
    slot integer NOT NULL,
    failed_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (sha256, slot)
);
