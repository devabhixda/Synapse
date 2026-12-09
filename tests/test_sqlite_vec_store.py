"""Tests for the SQLite vector store that replaced pgvector.

The store is the one piece of the SQLite move that is new code rather than a
type substitution, and Mem0 reaches it through an interface rather than
through Synapse, so nothing else in this suite would notice if it broke.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from synapse.memory import sqlite_vec_store
from synapse.memory.sqlite_vec_store import SqliteVecStore


def payload(text: str, user: str, status: str = "active") -> dict[str, object]:
    return {"data": text, "text_lemmatized": text, "user_id": user, "status": status}


@pytest.fixture
def store(tmp_path: Path) -> SqliteVecStore:
    store = SqliteVecStore(
        path=str(tmp_path / "memory.db"), collection_name="c", embedding_model_dims=4
    )
    store.insert(
        vectors=[[1, 0, 0, 0], [0, 1, 0, 0], [0.9, 0.1, 0, 0], [1, 0, 0, 0]],
        payloads=[
            payload("gateway timeout error", "acme"),
            payload("deploy pipeline green", "acme"),
            payload("gateway latency spike", "acme"),
            payload("gateway timeout error", "globex"),
        ],
        ids=["a", "b", "c", "d"],
    )
    return store


def test_search_is_ordered_by_similarity(store: SqliteVecStore) -> None:
    results = store.search("gateway", [1, 0, 0, 0], top_k=3, filters={"user_id": "acme"})

    assert [r.id for r in results] == ["a", "c", "b"]
    assert results[0].score == pytest.approx(1.0)
    assert results[0].score > results[1].score > results[2].score


def test_search_never_crosses_a_user_boundary(store: SqliteVecStore) -> None:
    """The identical vector under another user must not come back."""
    results = store.search("gateway", [1, 0, 0, 0], top_k=10, filters={"user_id": "acme"})

    assert "d" not in [r.id for r in results]


def test_search_with_no_matching_filter_is_empty(store: SqliteVecStore) -> None:
    assert store.search("gateway", [1, 0, 0, 0], filters={"user_id": "nobody"}) == []


def test_scores_are_similarities_not_distances(store: SqliteVecStore) -> None:
    """The base class requires higher to mean more similar, in [0, 1]."""
    results = store.search("x", [1, 0, 0, 0], top_k=10, filters={"user_id": "acme"})

    assert all(0.0 <= r.score <= 1.0 for r in results)


def test_keyword_search_ranks_by_bm25(store: SqliteVecStore) -> None:
    results = store.keyword_search("gateway timeout", top_k=5, filters={"user_id": "acme"})

    assert results is not None
    assert [r.id for r in results][0] == "a"
    # Mem0 discards non-positive scores before normalizing, so the sign of
    # FTS5's negated BM25 has to be flipped back on the way out.
    assert all(r.score > 0 for r in results)


def test_keyword_search_is_scoped_by_filters(store: SqliteVecStore) -> None:
    results = store.keyword_search("gateway timeout", top_k=10, filters={"user_id": "acme"})

    assert results is not None
    assert "d" not in [r.id for r in results]


def test_keyword_search_filters_before_taking_top_k(store: SqliteVecStore) -> None:
    """The best match overall is another user's; the one slot still goes to acme."""
    store.insert(
        vectors=[[1, 0, 0, 0]],
        payloads=[payload("gateway gateway gateway timeout timeout", "globex")],
        ids=["e"],
    )
    results = store.keyword_search("gateway timeout", top_k=1, filters={"user_id": "acme"})

    assert results is not None
    assert [r.id for r in results] == ["a"]


def test_keyword_search_matches_every_filter(store: SqliteVecStore) -> None:
    store.insert(
        vectors=[[1, 0, 0, 0]],
        payloads=[payload("gateway timeout retired", "acme", status="deleted")],
        ids=["f"],
    )
    results = store.keyword_search(
        "gateway timeout", top_k=10, filters={"user_id": "acme", "status": "active"}
    )

    assert results is not None
    assert "f" not in [r.id for r in results]
    assert store.keyword_search("gateway", filters={"user_id": "nobody"}) == []


def test_keyword_search_survives_punctuation(store: SqliteVecStore) -> None:
    """FTS5 operator characters in a query must not blow up the BM25 leg."""
    results = store.keyword_search('gateway "OR" (timeout)*', top_k=5)

    assert results is not None


def test_keyword_search_with_no_hits_is_empty(store: SqliteVecStore) -> None:
    assert store.keyword_search("nonexistentterm", filters={"user_id": "acme"}) == []


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"user_id": "acme"}, {"a", "b", "c"}),
        ({"user_id": {"ne": "acme"}}, {"d"}),
        ({"user_id": {"in": ["acme", "globex"]}}, {"a", "b", "c", "d"}),
        ({"user_id": {"nin": ["acme"]}}, {"d"}),
        ({"data": {"icontains": "GATEWAY"}}, {"a", "c", "d"}),
        ({"data": {"contains": "pipeline"}}, {"b"}),
        ({"status": "*"}, {"a", "b", "c", "d"}),
        ({"$or": [{"user_id": "globex"}, {"data": {"icontains": "pipeline"}}]}, {"b", "d"}),
        ({"$not": [{"user_id": "acme"}]}, {"d"}),
    ],
)
def test_filter_operators(
    store: SqliteVecStore, filters: dict[str, object], expected: set[str]
) -> None:
    assert {r.id for r in store.list(filters=filters)[0]} == expected


def test_list_is_wrapped_the_way_mem0_unpacks_it(store: SqliteVecStore) -> None:
    results = store.list()

    assert isinstance(results, list)
    assert isinstance(results[0], list)


def test_get_returns_none_for_an_unknown_id(store: SqliteVecStore) -> None:
    assert store.get("a") is not None
    assert store.get("nope") is None


def test_update_moves_the_vector_and_the_keyword_index(store: SqliteVecStore) -> None:
    store.update("a", vector=[0, 0, 1, 0], payload=payload("entirely unrelated", "acme"))

    moved = store.search("x", [0, 0, 1, 0], top_k=1, filters={"user_id": "acme"})
    assert [r.id for r in moved] == ["a"]
    # The old text must stop matching, or the FTS index is serving a stale row.
    assert store.keyword_search("timeout", filters={"user_id": "acme"}) == []


def test_reinserting_an_id_does_not_strand_index_rows(store: SqliteVecStore) -> None:
    """Both indexes are rowid-keyed, so a re-insert must reuse the rowid."""
    store.insert(vectors=[[0, 0, 0, 1]], payloads=[payload("replaced text", "acme")], ids=["a"])

    assert store.col_info()["count"] == 4
    assert _index_counts(store) == (4, 4)
    hits = store.keyword_search("replaced", filters={"user_id": "acme"})
    assert hits is not None and [r.id for r in hits] == ["a"]


def test_delete_clears_every_index(store: SqliteVecStore) -> None:
    store.delete("b")

    assert store.col_info()["count"] == 3
    assert _index_counts(store) == (3, 3)
    assert store.get("b") is None


def test_reset_empties_the_collection(store: SqliteVecStore) -> None:
    store.reset()

    assert store.col_info()["count"] == 0
    assert store.list()[0] == []


def test_data_survives_reopening_the_file(tmp_path: Path) -> None:
    path = str(tmp_path / "memory.db")
    first = SqliteVecStore(path=path, collection_name="c", embedding_model_dims=4)
    first.insert(vectors=[[1, 0, 0, 0]], payloads=[payload("persisted", "acme")], ids=["a"])
    first.close()

    reopened = SqliteVecStore(path=path, collection_name="c", embedding_model_dims=4)
    assert reopened.get("a") is not None


def test_numpy_fallback_matches_the_extension(tmp_path: Path) -> None:
    """The fallback exists for interpreters that cannot load extensions, so it
    has to rank identically rather than merely return something."""
    path = str(tmp_path / "memory.db")
    with_vec = SqliteVecStore(path=path, collection_name="c", embedding_model_dims=4)
    if not with_vec._vec_available:
        pytest.skip("sqlite-vec did not load, so there is nothing to compare against")
    with_vec.insert(
        vectors=[[1, 0, 0, 0], [0, 1, 0, 0], [0.9, 0.1, 0, 0]],
        payloads=[payload(t, "acme") for t in ("one", "two", "three")],
        ids=["a", "b", "c"],
    )

    fallback = SqliteVecStore(path=path, collection_name="c", embedding_model_dims=4)
    fallback._vec_available = False

    query = [1, 0, 0, 0]
    expected = with_vec.search("q", query, top_k=3, filters={"user_id": "acme"})
    actual = fallback.search("q", query, top_k=3, filters={"user_id": "acme"})

    assert [r.id for r in actual] == [r.id for r in expected]
    for got, want in zip(actual, expected, strict=True):
        assert got.score == pytest.approx(want.score, abs=1e-6)


def _index_counts(store: SqliteVecStore) -> tuple[int, int]:
    """Row counts of the two derived indexes, which must track the items table."""
    items = store._conn.execute('SELECT COUNT(*) FROM "c"').fetchone()[0]
    fts = store._conn.execute('SELECT COUNT(*) FROM "c_fts"').fetchone()[0]
    return items, fts


def test_keyword_search_matches_across_word_forms(store: SqliteVecStore) -> None:
    """Without stemming, a search for "deployment" misses a memory that says
    "deployments", which is most of what a question phrased in prose asks for."""
    store.insert(
        vectors=[[0, 0, 1, 0]],
        payloads=[payload("the deployments were running all week", "acme")],
        ids=["e"],
    )

    for query in ("deployment", "run", "deploy"):
        assert store.keyword_search(query, top_k=5, filters={"user_id": "acme"}), (
            f"{query!r} matched nothing"
        )


def test_an_index_written_without_stemming_is_rebuilt_on_open(tmp_path: Path) -> None:
    """The tokenizer is fixed at creation and ``IF NOT EXISTS`` will not change
    it, so reopening an older file has to notice and replay the items table."""
    path = str(tmp_path / "memory.db")
    store = SqliteVecStore(path=path, collection_name="c", embedding_model_dims=4)
    store.insert(
        vectors=[[1, 0, 0, 0]],
        payloads=[payload("the deployments were running", "acme")],
        ids=["a"],
    )

    # Put the keyword index back the way a pre-stemming version left it.
    with store._conn:
        store._conn.execute('DROP TABLE "c_fts"')
        store._conn.execute('CREATE VIRTUAL TABLE "c_fts" USING fts5(content)')
        store._conn.execute(
            'INSERT INTO "c_fts"(rowid, content) VALUES (1, ?)',
            ("the deployments were running",),
        )
    assert store.keyword_search("deployment", top_k=5) == []

    reopened = SqliteVecStore(path=path, collection_name="c", embedding_model_dims=4)

    assert reopened.keyword_search("deployment", top_k=5)
    # Replayed from the items table, so the rebuilt index has content in it
    # rather than being merely present and empty.
    assert reopened.keyword_search("running", top_k=5)


def test_a_stemmed_index_is_left_alone_on_reopen(tmp_path: Path) -> None:
    path = str(tmp_path / "memory.db")
    SqliteVecStore(path=path, collection_name="c", embedding_model_dims=4).insert(
        vectors=[[1, 0, 0, 0]], payloads=[payload("deploying", "acme")], ids=["a"]
    )

    reopened = SqliteVecStore(path=path, collection_name="c", embedding_model_dims=4)
    sql = reopened._conn.execute(
        "SELECT sql FROM sqlite_master WHERE name = 'c_fts'"
    ).fetchone()[0]

    assert "porter" in sql
    assert reopened.keyword_search("deploy", top_k=5)


def test_a_filter_every_row_matches_searches_without_a_rowid_list(tmp_path: Path) -> None:
    store = SqliteVecStore(
        path=str(tmp_path / "m.db"), collection_name="c", embedding_model_dims=4
    )
    store.insert(
        vectors=[[1, 0, 0, 0], [0, 1, 0, 0]],
        payloads=[payload("one", "team"), payload("two", "team")],
        ids=["a", "b"],
    )

    assert store._candidate_rowids({"user_id": "team"}) is None
    results = store.search("q", [1, 0, 0, 0], top_k=2, filters={"user_id": "team"})
    assert [r.id for r in results] == ["a", "b"]


def test_the_rowid_cache_follows_writes_through_the_store(store: SqliteVecStore) -> None:
    acme = {"user_id": "acme"}
    found = store.search("q", [1, 0, 0, 0], top_k=10, filters=acme)
    assert {r.id for r in found} == {"a", "b", "c"}

    store.insert(vectors=[[1, 0, 0, 0]], payloads=[payload("new", "acme")], ids=["e"])
    assert "e" in {r.id for r in store.search("q", [1, 0, 0, 0], top_k=10, filters=acme)}

    store.update("a", payload=payload("moved", "globex"))
    assert "a" not in {r.id for r in store.search("q", [1, 0, 0, 0], top_k=10, filters=acme)}

    store.delete("c")
    assert "c" not in {r.id for r in store.search("q", [1, 0, 0, 0], top_k=10, filters=acme)}


def test_the_rowid_cache_follows_another_connections_writes(tmp_path: Path) -> None:
    # A CLI run alongside the app writes to the same file; the app's cached
    # rowids must not hide what it wrote.
    path = str(tmp_path / "m.db")
    app = SqliteVecStore(path=path, collection_name="c", embedding_model_dims=4)
    app.insert(vectors=[[1, 0, 0, 0]], payloads=[payload("one", "acme")], ids=["a"])
    app.insert(vectors=[[0, 1, 0, 0]], payloads=[payload("two", "globex")], ids=["b"])
    acme = {"user_id": "acme"}
    assert [r.id for r in app.search("q", [1, 0, 0, 0], top_k=10, filters=acme)] == ["a"]

    cli = SqliteVecStore(path=path, collection_name="c", embedding_model_dims=4)
    cli.insert(vectors=[[1, 0, 0, 0]], payloads=[payload("three", "acme")], ids=["c"])

    assert {r.id for r in app.search("q", [1, 0, 0, 0], top_k=10, filters=acme)} == {"a", "c"}


def test_the_numpy_path_uses_the_same_rowids(tmp_path: Path) -> None:
    store = SqliteVecStore(
        path=str(tmp_path / "m.db"), collection_name="c", embedding_model_dims=4
    )
    store._vec_available = False
    store.insert(
        vectors=[[1, 0, 0, 0], [1, 0, 0, 0]],
        payloads=[payload("one", "acme"), payload("two", "globex")],
        ids=["a", "b"],
    )
    acme = store.search("q", [1, 0, 0, 0], top_k=5, filters={"user_id": "acme"})
    anyone = store.search("q", [1, 0, 0, 0], top_k=5, filters={"user_id": "*"})
    assert [r.id for r in acme] == ["a"]
    assert {r.id for r in anyone} == {"a", "b"}


# -- the int8 index and the pool of readers ------------------------------------


def _int8_count(store: SqliteVecStore) -> int:
    return store._conn.execute('SELECT COUNT(*) FROM "c_vec_i8"').fetchone()[0]


def test_the_int8_index_follows_every_write(store: SqliteVecStore) -> None:
    if not store._vec_available:
        pytest.skip("sqlite-vec did not load")
    assert _int8_count(store) == 4
    store.insert(vectors=[[0, 0, 1, 0]], payloads=[payload("new", "acme")], ids=["e"])
    store.update("a", vector=[0, 0, 0, 1])
    store.delete("b")
    assert _int8_count(store) == store.col_info()["count"] == 4
    assert store.search("q", [0, 0, 0, 1], top_k=1)[0].id == "a"


def test_a_file_without_the_int8_index_gets_it_on_open(tmp_path: Path) -> None:
    path = str(tmp_path / "m.db")
    first = SqliteVecStore(path=path, collection_name="c", embedding_model_dims=4)
    if not first._vec_available:
        pytest.skip("sqlite-vec did not load")
    first.insert(
        vectors=[[1, 0, 0, 0], [0, 1, 0, 0]],
        payloads=[payload("one", "acme"), payload("two", "acme")],
        ids=["a", "b"],
    )
    # As a file written before the index existed.
    with first._conn:
        first._conn.execute('DROP TABLE "c_vec_i8"')
    first.close()

    reopened = SqliteVecStore(path=path, collection_name="c", embedding_model_dims=4)
    assert _int8_count(reopened) == 2
    assert [r.id for r in reopened.search("q", [0, 1, 0, 0], top_k=1)] == ["b"]


def test_rescoring_returns_the_exact_float_order(tmp_path: Path) -> None:
    import numpy as np

    store = SqliteVecStore(
        path=str(tmp_path / "m.db"), collection_name="c", embedding_model_dims=64
    )
    if not store._vec_available:
        pytest.skip("sqlite-vec did not load")
    rng = np.random.default_rng(7)
    vectors = rng.standard_normal((600, 64)).astype(np.float32)
    store.insert(
        vectors=vectors.tolist(),
        payloads=[payload(f"m{i}", "team") for i in range(600)],
        ids=[f"m{i}" for i in range(600)],
    )
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    for query in rng.standard_normal((20, 64)).astype(np.float32):
        sims = unit @ (query / np.linalg.norm(query))
        exact = [f"m{i}" for i in np.argsort(-sims)[:10]]
        found = store.search("q", query.tolist(), top_k=10, filters={"user_id": "team"})
        assert [r.id for r in found] == exact
        assert found[0].score == pytest.approx(float(sims.max()), abs=1e-5)


def test_concurrent_readers_see_what_the_store_writes(tmp_path: Path) -> None:
    import threading

    store = SqliteVecStore(
        path=str(tmp_path / "m.db"), collection_name="c", embedding_model_dims=4
    )
    store.insert(vectors=[[1, 0, 0, 0]], payloads=[payload("first", "acme")], ids=["a"])
    seen: list[set[str]] = []
    errors: list[BaseException] = []
    go = threading.Barrier(8)

    def read() -> None:
        try:
            go.wait()
            for _ in range(20):
                store.search("q", [1, 0, 0, 0], top_k=5, filters={"user_id": "acme"})
                store.keyword_search("first", top_k=5, filters={"user_id": "acme"})
            seen.append({r.id for r in store.search("q", [1, 0, 0, 0], top_k=5)})
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=read) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert 1 <= len(store._readers) <= sqlite_vec_store._READERS
    assert sorted(map(id, store._idle)) == sorted(map(id, store._readers))


def test_threads_that_come_and_go_share_the_same_readers(tmp_path: Path) -> None:
    """Mem0 starts a new thread pool for the entity lookups of every search. A
    connection kept for each thread that ever read was never closed, so a store
    searched all day held thousands of them."""
    from concurrent.futures import ThreadPoolExecutor

    store = SqliteVecStore(
        path=str(tmp_path / "m.db"), collection_name="c", embedding_model_dims=4
    )
    store.insert(vectors=[[1, 0, 0, 0]], payloads=[payload("first", "acme")], ids=["a"])

    def lookup(_: int) -> set[str]:
        found = store.search("q", [1, 0, 0, 0], top_k=5, filters={"user_id": "acme"})
        store.keyword_search("first", top_k=5, filters={"user_id": "acme"})
        return {r.id for r in found}

    for _ in range(50):
        with ThreadPoolExecutor(max_workers=4) as pool:  # new threads each time
            assert list(pool.map(lookup, range(8))) == [{"a"}] * 8
    assert len(store._readers) <= sqlite_vec_store._READERS
    assert sorted(map(id, store._idle)) == sorted(map(id, store._readers))


def test_a_read_that_raises_hands_its_reader_back(tmp_path: Path) -> None:
    store = SqliteVecStore(
        path=str(tmp_path / "m.db"), collection_name="c", embedding_model_dims=4
    )
    store.insert(vectors=[[1, 0, 0, 0]], payloads=[payload("first", "acme")], ids=["a"])
    with pytest.raises(RuntimeError), store._reading():
        raise RuntimeError("the read failed")
    assert len(store._readers) == len(store._idle) == 1
    assert [r.id for r in store.search("q", [1, 0, 0, 0], top_k=1)] == ["a"]
    assert len(store._readers) == 1



def test_a_reader_already_open_sees_a_later_write(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    store = SqliteVecStore(
        path=str(tmp_path / "m.db"), collection_name="c", embedding_model_dims=4
    )
    store.insert(vectors=[[1, 0, 0, 0]], payloads=[payload("first", "acme")], ids=["a"])

    def ids() -> tuple[set[str], set[str]]:
        found = store.search("q", [1, 0, 0, 0], top_k=5, filters={"user_id": "acme"})
        vector = {r.id for r in found}
        keyword = {r.id for r in store.keyword_search("first second", top_k=5) or []}
        return vector, keyword

    # One read at a time, so both run on the same open connection.
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(ids).result() == ({"a"}, {"a"})
        reader = len(store._readers)
        store.insert(vectors=[[1, 0, 0, 0]], payloads=[payload("second", "acme")], ids=["b"])
        assert pool.submit(ids).result() == ({"a", "b"}, {"a", "b"})
        assert len(store._readers) == reader == 1


def test_an_in_memory_store_reads_through_its_one_connection() -> None:
    store = SqliteVecStore(path=":memory:", collection_name="c", embedding_model_dims=4)
    store.insert(
        vectors=[[1, 0, 0, 0], [0, 1, 0, 0]],
        payloads=[payload("gateway timeout", "acme"), payload("deploy green", "acme")],
        ids=["a", "b"],
    )
    assert [r.id for r in store.search("q", [1, 0, 0, 0], top_k=1)] == ["a"]
    assert [r.id for r in store.keyword_search("deploy", top_k=5) or []] == ["b"]
    assert store._readers == []


def test_close_closes_every_reader(tmp_path: Path) -> None:
    import sqlite3

    store = SqliteVecStore(
        path=str(tmp_path / "m.db"), collection_name="c", embedding_model_dims=4
    )
    store.insert(vectors=[[1, 0, 0, 0]], payloads=[payload("x", "acme")], ids=["a"])
    store.search("q", [1, 0, 0, 0], top_k=1)
    (reader,) = store._readers
    store.close()
    with pytest.raises(sqlite3.ProgrammingError):
        reader.execute("SELECT 1")
