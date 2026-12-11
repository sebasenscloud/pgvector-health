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


def test_f1_is_the_harmonic_mean():
    assert checks.f1_score(1.0, 1.0) == 1.0
    assert checks.f1_score(0.0, 0.0) == 0.0
    assert checks.f1_score(0.5, 1.0) == pytest.approx(2 / 3)
    assert checks.f1_score(0.1, 0.9) == pytest.approx(0.18)  # castiga el desequilibrio


def test_precision_and_recall_at_k():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"a", "c", "x"}

    assert checks.precision_recall_at(retrieved, relevant, 1) == (1.0, pytest.approx(1 / 3))
    assert checks.precision_recall_at(retrieved, relevant, 4) == (0.5, pytest.approx(2 / 3))
    assert checks.precision_recall_at(retrieved, set(), 2) == (0.0, 0.0)


def topk_report(*rows):
    results = [checks.TopKResult(k, p, r, f1, f1) for k, p, r, f1 in rows]
    return checks.TopKReport("distancia <= 0.3", 40, 10, 0, 3.0, results)


def test_best_k_maximizes_f1_and_prefers_the_smaller_on_ties():
    report = topk_report((1, 1.0, 0.3, 0.46), (3, 0.8, 0.8, 0.8), (5, 0.6, 1.0, 0.75))
    assert report.best.k == 3

    tied = topk_report((3, 0.8, 0.8, 0.8), (5, 0.8, 0.8, 0.8))
    assert tied.best.k == 3


def test_relevance_needs_its_parameter():
    with pytest.raises(ValueError):
        checks.Relevance("distance")
    with pytest.raises(ValueError):
        checks.Relevance("same")
    assert checks.Relevance("distance", threshold=0.6).describe() == "distancia < 0.6"


def test_valley_between_two_groups():
    distances = [0.1] * 30 + [0.12] * 40 + [0.3] * 5 + [0.5] * 60 + [0.52] * 50
    valley = checks.find_valley(checks.histogram(distances))

    assert valley is not None and 0.2 <= valley <= 0.45


def test_no_valley_with_a_single_group():
    assert checks.find_valley(checks.histogram([0.4] * 50 + [0.42] * 60 + [0.44] * 40)) is None


def test_topk_advice_flags_the_index_when_exact_does_much_better():
    report = checks.TopKReport(
        "distancia <= 0.19", 40, 60, 3, 2.7, [checks.TopKResult(2, 0.35, 0.29, 0.31, 0.87)]
    )
    items = advice.from_report({"topk": report})

    assert items[0].level == "alerta" and "K=2" in items[0].title
    assert "0.87" in items[0].detail
    assert any("sin relevantes" in item.title for item in items)


def test_topk_options_parse():
    args = build_parser().parse_args(
        ["topk", "--table", "chunks", "--threshold", "0.6", "--ks", "1,5,10"]
    )
    assert (args.threshold, args.ks, args.relevant_same) == (0.6, "1,5,10", None)


def cell(k, threshold, returned, low_confidence=0.0, f1=None):
    return checks.RetrieverCell(k, threshold, returned, low_confidence, 1.0, f1=f1, precision=f1)


def grid(cells, where=()):
    settings = {"hnsw.iterative_scan": "strict_order", "hnsw.max_scan_tuples": "20000"}
    return checks.RetrieverGrid("document_id", 40, 60, cells, list(where), settings)


def test_retriever_best_prefers_smaller_k_and_stricter_threshold_on_ties():
    best = grid([cell(10, 0.6, 5, f1=0.5), cell(5, 0.6, 4, f1=0.5), cell(5, 0.5, 3, f1=0.5)]).best
    assert (best.k, best.threshold) == (5, 0.5)


def test_retriever_detects_thresholds_that_filter_nothing():
    assert checks.retriever_filters_nothing(grid([cell(3, 0.5, 3.0), cell(10, 0.5, 10.0)]))
    assert not checks.retriever_filters_nothing(grid([cell(10, 0.3, 4.2, 0.1)]))


def test_slow_where_form_raises_an_alert():
    slow = checks.WhereLatency(
        threshold=0.2, k=10, where_ms=600.0, where_max_ms=1000.0, subquery_ms=2.0
    )
    fast = checks.WhereLatency(threshold=0.5, k=10, where_ms=1.6, where_max_ms=2.6, subquery_ms=1.3)
    assert slow.slow and not fast.slow

    items = advice.from_report({"retriever": grid([cell(10, 0.2, 1.0, 0.6)], [slow, fast])})
    assert items[0].level == "alerta" and "WHERE" in items[0].title
    assert "strict_order" in items[0].detail


def test_retriever_options_default_to_the_course_ranges():
    args = build_parser().parse_args(["retriever", "--table", "chunks"])
    assert (args.retriever_ks, args.thresholds) == ("3,5,10,20,30", "0.5,0.6,0.7,0.8")
