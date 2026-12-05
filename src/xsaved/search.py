import math
from collections.abc import Callable

import psycopg

from .embed import RURI_QUERY_PREFIX, vector_literal
from .frames import STEPS
from .ingest import load_chains, root_condition

# Reciprocal Rank Fusion の定数。元の論文と多くの実装が使う値。
K = 60
CANDIDATES = 100
SEARCH_MODES = ("rrf", "ruri", "qwen3vl-text", "qwen3vl-image", "fulltext", "tags")
SIMILAR_MODES = ("rrf", "ruri", "qwen3vl-text", "qwen3vl-image")


def rrf(lists: list[list[int]], k: int = K) -> list[int]:
    scores: dict[int, float] = {}
    for ranked in lists:
        for rank, tweet_id in enumerate(ranked, start=1):
            scores[tweet_id] = scores.get(tweet_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda t: (-scores[t], t))


def chain_owners(chains: dict[int, list[int]]) -> dict[int, list[int]]:
    """ツイートごとに、そのツイートを自身か引用の連鎖に持つ、保存ツイートを返す。"""
    owners: dict[int, list[int]] = {}
    for liked, chain in chains.items():
        for member in chain:
            owners.setdefault(member, []).append(liked)
    return owners


def media_owners(conn: psycopg.Connection, by_tweet: dict[int, list[int]]) -> dict[str, list[int]]:
    """画像と動画の sha256 ごとに、それを自身か引用の連鎖に持つ、保存ツイートを返す。"""
    owners: dict[str, list[int]] = {}
    for tweet_id, sha256 in conn.execute("SELECT tweet_id, sha256 FROM media ORDER BY tweet_id, num"):
        for liked in by_tweet.get(tweet_id, []):
            if liked not in owners.setdefault(sha256, []):
                owners[sha256].append(liked)
    return owners


def rank_owners(conn: psycopg.Connection, sql: str, vectors: list[str], owners: dict, exclude: int,
                *, candidates: int | None = CANDIDATES) -> list[int]:
    """vectors に近い順に並べたツイートか画像を、それを持つ保存ツイートの順位に置き換える。

    保存ツイートの順位は、持っているもののうち最も近いものの順位で決める。
    """
    best: dict[int, int] = {}
    for vector in vectors:
        for rank, (key,) in enumerate(conn.execute(sql, (list(owners), vector, candidates)), start=1):
            for liked in owners.get(key, []):
                if liked != exclude and rank < best.get(liked, math.inf):
                    best[liked] = rank
    return sorted(best, key=lambda t: (best[t], t))


def nearest_tweets(conn: psycopg.Connection, table: str, vectors: list[str], owners: dict[int, list[int]],
                   exclude: int = 0, *, candidates: int | None = CANDIDATES) -> list[int]:
    # 本文のベクトルは保存ツイートと引用元のそれぞれにあるので、当たったツイートを連鎖に持つ
    # 保存ツイートを結果にする。
    sql = f"SELECT tweet_id FROM {table} WHERE tweet_id = ANY(%s) ORDER BY embedding <=> %s::vector, tweet_id LIMIT %s"
    return rank_owners(conn, sql, vectors, owners, exclude, candidates=candidates)


def nearest_media_tweets(conn: psycopg.Connection, vectors: list[str], owners: dict[str, list[int]],
                         exclude: int = 0, *, candidates: int | None = CANDIDATES) -> list[int]:
    # 動画は、フレームのうち最も近いものの距離で画像と並べる。フレームごとに並べると、一つの動画の
    # 似たフレームが候補の枠を埋める。
    sql = """
        WITH q AS (SELECT %s::text[] AS keys, %s::vector AS v)
        SELECT sha256 FROM (
            SELECT i.sha256, i.embedding <=> q.v AS distance FROM image_qwen i, q WHERE i.sha256 = ANY(q.keys)
            UNION ALL
            SELECT f.sha256, min(f.embedding <=> q.v) FROM frame_qwen f, q WHERE f.sha256 = ANY(q.keys)
            GROUP BY f.sha256
        ) AS nearest ORDER BY distance, sha256 LIMIT %s
    """
    return rank_owners(conn, sql, vectors, owners, exclude, candidates=candidates)


def fulltext(conn: psycopg.Connection, query: str, *, source: str = "all", candidates: int | None = CANDIDATES) -> list[int]:
    condition = root_condition(source)
    # pgroonga_score は索引を使わない走査では 0 を返すので、このクエリでは逐次走査を使わせない。
    with conn.transaction():
        conn.execute("SET LOCAL enable_seqscan = off")
        rows = conn.execute(
            f"SELECT id FROM tweets WHERE {condition} AND search_text &@~ pgroonga_query_escape(%s)"
            " ORDER BY pgroonga_score(tableoid, ctid) DESC, id LIMIT %s",
            (query, candidates),
        ).fetchall()
    return [tweet_id for (tweet_id,) in rows]


def ocr_filter(conn: psycopg.Connection, query: str, source: str) -> set[int]:
    owners = chain_owners(load_chains(conn, source=source)[1])
    media = media_owners(conn, owners)
    return {tweet for (sha,) in conn.execute(
        "SELECT sha256 FROM images WHERE ocr_text ILIKE %s", (like_pattern(query),))
        for tweet in media.get(sha, ())}


def like_pattern(word: str) -> str:
    """word を含む文字列に当たる ILIKE のパターンを返す。word の中の % と _ はそのままの文字として扱う。"""
    escaped = word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def tag_search(conn: psycopg.Connection, query: str, owners: dict[str, list[int]]) -> list[int]:
    """PixAI Tagger のタグで探す。空白で区切ったすべての語に当たるタグを持つ画像か動画の、保存ツイートを返す。

    語は、タグの名前か、Danbooru の wiki の別名（日本語名を含む）の一部に当たればよい。画像と動画のフレームは、
    語ごとに当たったタグの確率のうち、最も低いものを点数にする。動画の点数は、タグを付けたフレームの点数の平均
    （当たらなかったフレームは 0）にする。一部のフレームにだけ誤って付いたタグの動画は、下位に並ぶ。
    """
    patterns = [like_pattern(word) for word in query.split()]
    if not patterns:
        return []
    rows = conn.execute(
        """
        WITH words AS (SELECT * FROM unnest(%s::text[]) WITH ORDINALITY AS w (pattern, ord)),
        tags AS (SELECT tag FROM image_tags UNION SELECT tag FROM frame_tags),
        hits AS (
            SELECT w.ord, t.tag FROM words w JOIN tags t ON t.tag ILIKE w.pattern OR EXISTS (
                SELECT 1 FROM tag_names n, unnest(n.names) AS name WHERE n.tag = t.tag AND name ILIKE w.pattern)
        ),
        matched AS (
            SELECT h.ord, i.sha256, -1 AS slot, max(i.prob) AS prob FROM hits h JOIN image_tags i USING (tag)
            GROUP BY h.ord, i.sha256
            UNION ALL
            SELECT h.ord, f.sha256, f.slot, max(f.prob) FROM hits h JOIN frame_tags f USING (tag)
            GROUP BY h.ord, f.sha256, f.slot
        ),
        scored AS (SELECT sha256, slot, min(prob) AS score FROM matched GROUP BY sha256, slot HAVING count(*) = %s)
        SELECT s.sha256, sum(s.score) / coalesce(max(g.frames), 1) AS score
        FROM scored s
        LEFT JOIN (SELECT sha256, count(*) AS frames FROM frame_taggings GROUP BY sha256) g
            ON g.sha256 = s.sha256 AND s.slot >= 0
        GROUP BY s.sha256 ORDER BY score DESC, s.sha256
        """,
        (patterns, len(patterns)),
    )
    found: dict[int, None] = {}
    for sha256, _ in rows:
        for tweet_id in owners.get(sha256, []):
            found.setdefault(tweet_id)
    return list(found)


def search(conn: psycopg.Connection, query: str, mode: str,
           encode_ruri: Callable[[str], list[float]], encode_qwen: Callable[[str], list[float]],
           *, source: str = "all", candidates: int | None = CANDIDATES) -> list[int]:
    lists = []
    owners = chain_owners(load_chains(conn, source=source)[1]) if mode != "fulltext" else {}
    if mode == "tags":
        # 意味検索と違い、モデルも GPU も使わない。RRF の合算には入れない。
        return tag_search(conn, query, media_owners(conn, owners))
    if mode in ("rrf", "ruri"):
        ruri = vector_literal(encode_ruri(RURI_QUERY_PREFIX + query))
        lists.append(nearest_tweets(conn, "tweet_ruri", [ruri], owners, candidates=candidates))
    if mode in ("rrf", "qwen3vl-text", "qwen3vl-image"):
        qwen = vector_literal(encode_qwen(query))
        if mode in ("rrf", "qwen3vl-text"):
            lists.append(nearest_tweets(conn, "tweet_qwen", [qwen], owners, candidates=candidates))
        if mode in ("rrf", "qwen3vl-image"):
            lists.append(nearest_media_tweets(conn, [qwen], media_owners(conn, owners), candidates=candidates))
    if mode in ("rrf", "fulltext"):
        lists.append(fulltext(conn, query, source=source, candidates=candidates))
    return rrf(lists)


def similar(conn: psycopg.Connection, tweet_id: int, mode: str,
            *, source: str = "all", candidates: int | None = CANDIDATES) -> list[int]:
    """tweet_id とその引用の連鎖の、どれかの本文や画像に近いものを持つ、source の保存ツイートを返す。"""
    _, chains = load_chains(conn)
    owners = chain_owners(chains if source == "all" else load_chains(conn, source=source)[1])
    members = chains.get(tweet_id, [tweet_id])
    lists = []
    for table, table_mode in (("tweet_ruri", "ruri"), ("tweet_qwen", "qwen3vl-text")):
        if mode in ("rrf", table_mode):
            vectors = [v for (v,) in conn.execute(
                f"SELECT embedding::text FROM {table} WHERE tweet_id = ANY(%s)", (members,))]
            if vectors:
                lists.append(nearest_tweets(conn, table, vectors, owners, exclude=tweet_id, candidates=candidates))
    if mode in ("rrf", "qwen3vl-image"):
        # 動画は、最初に計算する最も粗い間隔のフレームだけを使う。全フレームを使うと、検索の回数が動画 1 本で
        # 最大 64 回になり、隣り合うフレームはほとんど同じ結果を返す。
        vectors = [v for (v,) in conn.execute(
            "SELECT embedding::text FROM ("
            " SELECT m.tweet_id, m.num, 0 AS slot, q.embedding FROM media m JOIN image_qwen q USING (sha256)"
            " WHERE m.tweet_id = ANY(%s)"
            " UNION ALL"
            " SELECT m.tweet_id, m.num, f.slot, f.embedding FROM media m JOIN frame_qwen f USING (sha256)"
            " WHERE m.tweet_id = ANY(%s) AND f.slot %% %s = 0"
            ") AS own ORDER BY tweet_id, num, slot",
            (members, members, STEPS[0]),
        )]
        if vectors:
            lists.append(nearest_media_tweets(
                conn, vectors, media_owners(conn, owners), exclude=tweet_id, candidates=candidates))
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
