import math
from collections.abc import Callable

import psycopg

from .embed import RURI_QUERY_PREFIX, vector_literal
from .ingest import load_chains

# Reciprocal Rank Fusion の定数。元の論文と多くの実装が使う値。
K = 60
CANDIDATES = 100
SEARCH_MODES = ("rrf", "ruri", "qwen3vl-text", "qwen3vl-image", "fulltext")
SIMILAR_MODES = ("rrf", "ruri", "qwen3vl-text", "qwen3vl-image")


def rrf(lists: list[list[int]], k: int = K) -> list[int]:
    scores: dict[int, float] = {}
    for ranked in lists:
        for rank, tweet_id in enumerate(ranked, start=1):
            scores[tweet_id] = scores.get(tweet_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda t: (-scores[t], t))


def nearest_tweets(conn: psycopg.Connection, table: str, vector: str, exclude: int = 0) -> list[int]:
    rows = conn.execute(
        f"SELECT tweet_id FROM {table} WHERE tweet_id <> %s ORDER BY embedding <=> %s::vector, tweet_id LIMIT %s",
        (exclude, vector, CANDIDATES),
    )
    return [tweet_id for (tweet_id,) in rows]


def image_owners(conn: psycopg.Connection) -> dict[str, list[int]]:
    """画像の sha256 ごとに、その画像を自身か引用の連鎖に持つ、いいねしたツイートを返す。"""
    _, chains = load_chains(conn)
    liked_by_member: dict[int, list[int]] = {}
    for liked, chain in chains.items():
        for member in chain:
            liked_by_member.setdefault(member, []).append(liked)
    owners: dict[str, list[int]] = {}
    for tweet_id, sha256 in conn.execute(
        "SELECT tweet_id, sha256 FROM media WHERE kind = 'photo' ORDER BY tweet_id, num"
    ):
        for liked in liked_by_member.get(tweet_id, []):
            if liked not in owners.setdefault(sha256, []):
                owners[sha256].append(liked)
    return owners


def nearest_image_tweets(conn: psycopg.Connection, vectors: list[str], exclude: int = 0) -> list[int]:
    owners = image_owners(conn)
    # ツイートの順位は、そのツイートの画像のうち最も近いものの順位で決める。
    best: dict[int, int] = {}
    for vector in vectors:
        rows = conn.execute(
            "SELECT sha256 FROM image_qwen ORDER BY embedding <=> %s::vector, sha256 LIMIT %s",
            (vector, CANDIDATES),
        )
        for rank, (sha256,) in enumerate(rows, start=1):
            for tweet_id in owners.get(sha256, []):
                if tweet_id != exclude and rank < best.get(tweet_id, math.inf):
                    best[tweet_id] = rank
    return sorted(best, key=lambda t: (best[t], t))


def fulltext(conn: psycopg.Connection, query: str) -> list[int]:
    # pgroonga_score は索引を使わない走査では 0 を返すので、このクエリでは逐次走査を使わせない。
    with conn.transaction():
        conn.execute("SET LOCAL enable_seqscan = off")
        rows = conn.execute(
            "SELECT id FROM tweets WHERE liked AND search_text &@~ pgroonga_query_escape(%s)"
            " ORDER BY pgroonga_score(tableoid, ctid) DESC, id LIMIT %s",
            (query, CANDIDATES),
        ).fetchall()
    return [tweet_id for (tweet_id,) in rows]


def search(conn: psycopg.Connection, query: str, mode: str,
           encode_ruri: Callable[[str], list[float]], encode_qwen: Callable[[str], list[float]]) -> list[int]:
    lists = []
    if mode in ("rrf", "ruri"):
        lists.append(nearest_tweets(conn, "tweet_ruri", vector_literal(encode_ruri(RURI_QUERY_PREFIX + query))))
    if mode in ("rrf", "qwen3vl-text", "qwen3vl-image"):
        qwen = vector_literal(encode_qwen(query))
        if mode in ("rrf", "qwen3vl-text"):
            lists.append(nearest_tweets(conn, "tweet_qwen", qwen))
        if mode in ("rrf", "qwen3vl-image"):
            lists.append(nearest_image_tweets(conn, [qwen]))
    if mode in ("rrf", "fulltext"):
        lists.append(fulltext(conn, query))
    return rrf(lists)


def stored_vector(conn: psycopg.Connection, table: str, tweet_id: int) -> str | None:
    row = conn.execute(f"SELECT embedding::text FROM {table} WHERE tweet_id = %s", (tweet_id,)).fetchone()
    return row[0] if row else None


def similar(conn: psycopg.Connection, tweet_id: int, mode: str) -> list[int]:
    lists = []
    for table, table_mode in (("tweet_ruri", "ruri"), ("tweet_qwen", "qwen3vl-text")):
        if mode in ("rrf", table_mode) and (vector := stored_vector(conn, table, tweet_id)) is not None:
            lists.append(nearest_tweets(conn, table, vector, exclude=tweet_id))
    if mode in ("rrf", "qwen3vl-image"):
        vectors = [v for (v,) in conn.execute(
            "SELECT q.embedding::text FROM media m JOIN image_qwen q USING (sha256)"
            " WHERE m.tweet_id = %s AND m.kind = 'photo' ORDER BY m.num",
            (tweet_id,),
        )]
        if vectors:
            lists.append(nearest_image_tweets(conn, vectors, exclude=tweet_id))
    return rrf(lists)


def describe(conn: psycopg.Connection, tweet_ids: list[int]) -> list[str]:
    rows = dict((t, (author, content)) for t, author, content in conn.execute(
        "SELECT id, metadata->'author'->>'name', metadata->>'content' FROM tweets WHERE id = ANY(%s)",
        (tweet_ids,),
    ))
    lines = []
    for rank, tweet_id in enumerate(tweet_ids, start=1):
        author, content = rows[tweet_id]
        snippet = " ".join((content or "").split())[:80]
        lines.append(f"{rank:>3}. https://x.com/{author or 'i'}/status/{tweet_id}  {snippet}")
    return lines
