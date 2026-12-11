"""Integración contra un Postgres con pgvector (PGVH_TEST_DSN). Sin esa variable
se saltean. Crea un esquema propio con una tabla de vectores aleatorios y lo
borra al terminar."""

import os
import random

import pytest

from pgvector_health import checks
from pgvector_health.db import connect
from pgvector_health.discover import vector_columns
from pgvector_health.target import Target

DSN = os.environ.get("PGVH_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="definí PGVH_TEST_DSN para correrlos")
SCHEMA = "pgvh_test"
TABLE = f"{SCHEMA}.items"


@pytest.fixture(scope="module")
def conn():
    rng = random.Random(7)
    with connect(DSN) as connection:
        connection.autocommit = True
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        connection.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        connection.execute(f"CREATE SCHEMA {SCHEMA}")
        connection.execute(f"CREATE TABLE {TABLE} (id bigint PRIMARY KEY, embedding vector(8))")
        with connection.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {TABLE} VALUES (%s, %s::vector)",
                [(i, str([rng.gauss(0, 1) for _ in range(8)])) for i in range(1, 501)],
            )
        connection.execute(
            f"CREATE INDEX items_hnsw ON {TABLE} USING hnsw (embedding vector_cosine_ops)"
        )
        connection.execute(f"ALTER TABLE {TABLE} ADD COLUMN grp int")
        connection.execute(f"UPDATE {TABLE} SET grp = id % 10")
        connection.execute(f"ANALYZE {TABLE}")
        connection.autocommit = False
        yield connection
        connection.rollback()
        connection.autocommit = True
        connection.execute(f"DROP SCHEMA {SCHEMA} CASCADE")


TARGET = Target(TABLE)


def test_discover_finds_the_column_and_its_metric(conn):
    found = [c for c in vector_columns(conn) if c.table == TABLE]

    assert found and found[0].dimensions == 8
    assert (found[0].index_metric, found[0].primary_key) == ("cosine", "id")


def test_inventory_lists_the_vector_index(conn):
    inv = checks.inventory(conn, TARGET)

    assert inv.rows == 500
    assert any(i.method == "hnsw" and i.opclasses == ["vector_cosine_ops"] for i in inv.indexes)


def test_healthy_index_is_reachable_and_has_high_recall(conn):
    ids = checks.sample_ids(conn, TARGET, 50)

    reach = checks.reachability(conn, TARGET, ids)
    (result,) = checks.sweep(conn, TARGET, ids, k=5, efs=[100])

    assert reach.reachable_ratio > 0.95
    assert result.recall > 0.9


def test_a_mismatched_metric_cannot_use_the_index(conn):
    ids = checks.sample_ids(conn, TARGET, 5)

    with pytest.raises(checks.IndexNotUsedError):
        checks.reachability(conn, Target(TABLE, metric="l2"), ids)


def test_sample_is_reproducible(conn):
    assert checks.sample_ids(conn, TARGET, 10, 0.3) == checks.sample_ids(conn, TARGET, 10, 0.3)


def test_distance_profile_grows_with_rank(conn):
    ids = checks.sample_ids(conn, TARGET, 20)
    profile = checks.distance_profile(conn, TARGET, ids)

    assert profile.ranks == list(checks.DISTANCE_RANKS)
    assert profile.median == sorted(profile.median)
    assert sum(count for _, count in profile.histogram) == 20 * checks.PROFILE_K


def test_optimal_k_by_cosine_threshold(conn):
    ids = checks.sample_ids(conn, TARGET, 30)
    relevance = checks.Relevance("distance", threshold=0.3)
    report = checks.optimal_k(conn, TARGET, ids, [1, 5, 10, 50], relevance, ef_search=40)

    assert [r.k for r in report.results] == [1, 5, 10, 50]
    assert report.ef_search == 50  # se sube al K más grande
    assert report.best is not None
    for r in report.results:
        assert 0 <= r.f1 <= r.exact_f1 + 0.05  # el índice sano queda cerca del techo exacto
    # Con más K el recall no baja y la precisión no sube.
    recalls = [r.recall for r in report.results]
    assert recalls == sorted(recalls)


def test_optimal_k_by_shared_column(conn):
    ids = checks.sample_ids(conn, TARGET, 10)
    relevance = checks.Relevance("same", column="grp")
    report = checks.optimal_k(conn, TARGET, ids, [5, 50], relevance)

    assert report.avg_relevant == 49  # 50 filas por grupo, menos la consulta
    assert report.queries_without_relevant == 0


def test_retriever_grid_respects_k_and_threshold(conn):
    ids = checks.sample_ids(conn, TARGET, 12)
    grid = checks.retriever_grid(
        conn, TARGET, ids, [3, 10], [0.3, 2.0], relevant_same="grp", latency_sample=3
    )

    by_key = {(c.threshold, c.k): c for c in grid.cells}
    assert len(grid.cells) == 4
    # Umbral 2 (el máximo del coseno) no filtra nada: vuelven K.
    assert by_key[(2.0, 3)].returned == 3 and by_key[(2.0, 10)].returned == 10
    # Un umbral más estricto nunca devuelve más; K es un techo.
    assert by_key[(0.3, 10)].returned <= by_key[(2.0, 10)].returned
    assert by_key[(0.3, 3)].returned <= 3
    assert all(0 <= c.precision <= 1 and c.distinct >= 0 for c in grid.cells)
    assert [w.threshold for w in grid.where_latency] == [0.3, 2.0]
    assert "hnsw.max_scan_tuples" in grid.settings
