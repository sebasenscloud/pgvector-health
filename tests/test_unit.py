"""Lógica pura de pgvector-health (sin base de datos)."""

import pytest

from pgvector_health import advice, checks
from pgvector_health.cli import build_parser, format_table
from pgvector_health.db import normalize_dsn
from pgvector_health.target import Target


def test_metric_maps_to_operator_and_opclass():
    target = Target("chunks", metric="l2")

    assert target.operator == "<->"
    assert target.opclass_matches("vector_l2_ops")
    assert target.opclass_matches("halfvec_l2_ops")
    assert not target.opclass_matches("vector_cosine_ops")
    with pytest.raises(ValueError):
        Target("chunks", metric="manhattan")


def test_normalize_dsn_drops_the_sqlalchemy_driver():
    assert normalize_dsn("postgresql+asyncpg://u:p@h/db") == "postgresql://u:p@h/db"
    assert normalize_dsn("postgresql://u:p@h/db") == "postgresql://u:p@h/db"


def result(ef, recall, ms=1.0):
    return checks.RecallResult(ef_search=ef, k=10, recall=recall, index_ms=ms, exact_ms=100.0)


def test_recommend_picks_the_smallest_ef_past_the_knee():
    sweep = [result(10, 0.80), result(40, 0.97), result(80, 0.972), result(200, 0.973)]

    assert checks.recommend(sweep) == 40
    assert checks.recommend([]) is None


def inventory(**overrides):
    values = dict(
        rows=1000,
        heap_bytes=10,
        toast_bytes=1000,
        settings={"random_page_cost": "4"},
        indexes=[checks.IndexInfo("idx", "hnsw", 1, 0, ["vector_l2_ops"], "")],
    )
    return checks.Inventory(**{**values, **overrides})


def test_inventory_warnings_catch_the_silent_problems():
    warnings = " ".join(checks.inventory_warnings(inventory(), Target("t", metric="cosine")))

    assert "operator class" in warnings  # índice l2, consultas coseno
    assert "idx_scan = 0" in warnings
    assert "TOAST" in warnings
    assert "discos mecánicos" in warnings


def test_toast_is_fine_with_ssd_random_page_cost():
    inv = inventory(
        settings={"random_page_cost": "1.1"},
        indexes=[checks.IndexInfo("idx", "hnsw", 1, 5, ["vector_cosine_ops"], "")],
    )

    assert checks.inventory_warnings(inv, Target("t")) == []


def test_advice_flags_unreachable_nodes_and_low_recall():
    report = {
        "reachability": checks.Reachability(60, list(range(39)), 40, "idx"),
        "sweep": [result(10, 0.43), result(200, 0.56)],
    }

    levels = [item.level for item in advice.from_report(report)]

    assert levels == ["alerta", "alerta"]


def test_advice_recommends_ef_search_when_healthy():
    report = {"sweep": [result(10, 0.90), result(40, 0.99), result(80, 0.99)]}

    (item,) = advice.from_report(report)

    assert item.level == "ok"
    assert "40" in item.title


def test_cli_parser_and_table():
    args = build_parser().parse_args(["sweep", "--table", "t", "--efs", "10,20"])

    assert (args.check, args.table, args.efs) == ("sweep", "t", "10,20")
    assert format_table(["a", "b"], [["1", "22"]]).splitlines()[1] == "-  --"
