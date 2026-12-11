"""CLI: pgvector-health <chequeo> --dsn ... --table ...

Chequeos:
  inventory     índices, tamaños (tabla vs TOAST), uso y configuración relevante
  planner       ¿una búsqueda k-NN usa el índice vectorial sin forzarlo?
  reachability  ¿cada vector de la muestra se encuentra a sí mismo por el índice?
  recall        recall@k del índice contra búsqueda exacta, con un ef_search
  sweep         recall y latencia para varios ef_search, con recomendación
  topk          el top-K óptimo por F1 (precisión vs recall), con el perfil de
                distancias para elegir el umbral de relevancia
  retriever     simula el retriever de la sesión 9 (umbral en el WHERE, K en el LIMIT)
                para una grilla de K × umbral: chunks devueltos, low_confidence,
                latencia y, con --relevant-same, precisión, F1 y diversidad
  all           todo lo anterior (topk solo si se definió --threshold o --relevant-same)

El DSN sale de --dsn o de las variables PGVH_DSN / DATABASE_URL. Acepta URLs de
SQLAlchemy (postgresql+asyncpg://...) y les quita el driver.
"""

import argparse
import json
import os
import sys
from dataclasses import asdict

from pgvector_health import advice, checks
from pgvector_health.db import connect
from pgvector_health.target import METRICS, Target


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headers)]

    def line(cells: list[str]) -> str:
        return "  ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True))

    return "\n".join([line(headers), line(["-" * w for w in widths]), *map(line, rows)])


def _mb(n: int) -> str:
    return f"{n / 1024 / 1024:.1f} MB"


def render_inventory(inv: checks.Inventory) -> str:
    lines = [
        f"Filas: {inv.rows} · tabla {_mb(inv.heap_bytes)} · TOAST y otros {_mb(inv.toast_bytes)}",
        "Configuración: " + ", ".join(f"{k}={v}" for k, v in inv.settings.items()),
        "",
        format_table(
            ["índice", "método", "tamaño", "scans", "operator class"],
            [
                [i.name, i.method, _mb(i.size_bytes), str(i.scans), ",".join(i.opclasses)]
                for i in inv.indexes
            ],
        ),
    ]
    lines += ["", *[f"⚠ {w}" for w in inv.warnings]] if inv.warnings else ["", "Sin alertas."]
    return "\n".join(lines)


def render_planner(check: checks.PlannerCheck) -> str:
    verdict = (
        f"✅ usa el índice vectorial {check.index_name}"
        if check.uses_vector_index
        else "⚠ NO usa ningún índice vectorial (sequential scan): revisá operador, "
        "operator class y random_page_cost"
    )
    return verdict + "\nPlan: " + " → ".join(check.plan_nodes)


def render_reachability(result: checks.Reachability) -> str:
    text = (
        f"Muestra: {result.checked} · alcanzables {result.reachable_ratio:.1%} · "
        f"inalcanzables {len(result.unreachable)} "
        f"(índice {result.index_name}, ef_search={result.ef_search})"
    )
    if result.unreachable:
        preview = ", ".join(map(str, result.unreachable[:20]))
        text += f"\n⚠ ids inalcanzables: {preview}{' …' if len(result.unreachable) > 20 else ''}"
    return text


def render_sweep(results: list[checks.RecallResult]) -> str:
    best = checks.recommend(results)
    rows = [
        [
            str(r.ef_search),
            f"{r.recall:.3f}",
            f"{r.index_ms:.2f}",
            f"{r.exact_ms:.2f}",
            "★" if r.ef_search == best else "",
        ]
        for r in results
    ]
    k = results[0].k if results else "?"
    return format_table(["ef_search", f"recall@{k}", "índice_ms", "exacto_ms", "recomendado"], rows)


def _bar(count: int, top: int, width: int = 40) -> str:
    return "█" * max(1 if count else 0, round(width * count / top)) if top else ""


def render_profile(profile: checks.DistanceProfile) -> str:
    rows = [
        [str(rank), f"{median:.4f}", f"{p90:.4f}"]
        for rank, median, p90 in zip(profile.ranks, profile.median, profile.p90, strict=True)
    ]
    lines = [format_table(["vecino n°", "distancia mediana", "distancia p90"], rows), ""]
    top = max((c for _, c in profile.histogram), default=0)
    lines.append("Distribución de las distancias de los 50 vecinos más cercanos (coseno: 0-2):")
    for start, count in profile.histogram:
        mark = (
            "  ← umbral sugerido (valle)"
            if profile.suggested_threshold is not None
            and start < profile.suggested_threshold <= start + checks.HISTOGRAM_BIN
            else ""
        )
        lines.append(f"  {start:4.2f} {_bar(count, top)} {count}{mark}")
    if profile.suggested_threshold is None:
        lines.append(
            "No se ve un valle claro entre dos grupos: elegí el umbral a mano (en embeddings "
            "de OpenAI, con consultas reales, suele caer entre 0.5 y 0.7)."
        )
    else:
        lines.append(f"Umbral sugerido (--threshold): {profile.suggested_threshold}")
    return "\n".join(lines)


def render_topk(report: checks.TopKReport) -> str:
    best = report.best
    rows = [
        [
            str(r.k),
            f"{r.precision:.3f}",
            f"{r.recall:.3f}",
            f"{r.f1:.3f}",
            f"{r.exact_f1:.3f}",
            "★" if best and r.k == best.k else "",
        ]
        for r in report.results
    ]
    header = (
        f"Relevancia: {report.relevance} · consultas evaluadas "
        f"{report.queries - report.queries_without_relevant}/{report.queries} · "
        f"relevantes por consulta (media) {report.avg_relevant:.1f} · ef_search {report.ef_search}"
    )
    return (
        header
        + "\n"
        + format_table(["K", "precision@K", "recall@K", "F1", "F1 exacto", "óptimo"], rows)
    )


def _matrix(grid: checks.RetrieverGrid, value, best=None) -> str:
    """Filas = umbral, columnas = K: se lee cómo cambia cada métrica al mover cada palanca."""
    ks = sorted({c.k for c in grid.cells})
    thresholds = sorted({c.threshold for c in grid.cells})
    by_key = {(c.threshold, c.k): c for c in grid.cells}
    rows = []
    for threshold in thresholds:
        row = [f"< {threshold:g}"]
        for k in ks:
            cell = by_key[(threshold, k)]
            row.append(value(cell) + (" ★" if best is cell else ""))
        rows.append(row)
    return format_table(["umbral \\ K", *[f"K={k}" for k in ks]], rows)


def render_retriever(grid: checks.RetrieverGrid) -> str:
    best = grid.best
    lines = [
        "Simula el retriever del curso: los K más cercanos que además están por debajo del",
        "umbral. K es un techo; el umbral decide cuántos entran.",
        f"Muestra: {grid.queries} consultas · ef_search {grid.ef_search} · "
        + ", ".join(f"{k}={v}" for k, v in grid.settings.items())
        + ". Filas = umbral, columnas = K.",
        "",
        "① Chunks devueltos (media). Si es igual a K en toda la fila, ese umbral no filtra",
        "  nada; si baja, el umbral está descartando chunks poco parecidos.",
        _matrix(grid, lambda c: f"{c.returned:.1f}"),
        "",
        "② Consultas en low_confidence (cero resultados): el endpoint devolvería una lista",
        "  vacía con low_confidence=true y no se llamaría al generador.",
        _matrix(grid, lambda c: f"{c.low_confidence:.0%}"),
    ]
    if grid.relevance_column:
        col = grid.relevance_column
        lines += [
            "",
            f"③ Precisión: de lo devuelto, qué fracción comparte {col} con la consulta (el",
            "  «% del sector correcto» del curso). El curso la prioriza: mejor un «no sé»",
            "  honesto que una estimación apoyada en chunks que no corresponden.",
            _matrix(grid, lambda c: f"{c.precision:.2f}"),
            "",
            f"④ F1 = 2·P·R/(P+R), con recall = de todos los que comparten {col}, cuántos se",
            "  devolvieron. Una consulta sin resultados suma F1 = 0. ★ = el mayor.",
            _matrix(grid, lambda c: f"{c.f1:.2f}", best),
            "",
            f"⑤ Diversidad: valores distintos de {col} entre lo devuelto (media). Si con K=10",
            "  da ~1, los diez resultados salen del mismo documento («resultados clónicos»).",
            _matrix(grid, lambda c: f"{c.distinct:.1f}"),
        ]
    lines += [
        "",
        "⑥ Latencia mediana (ms), primero los K y después el umbral (subconsulta).",
        _matrix(grid, lambda c: f"{c.latency_ms:.1f}"),
        "",
        "⑦ ¿Dónde va el umbral en el SQL? Forma WHERE (la del curso) contra subconsulta, con "
        f"K={grid.where_latency[0].k if grid.where_latency else '?'}:",
        format_table(
            ["umbral", "WHERE mediana ms", "WHERE máx ms", "subconsulta ms", ""],
            [
                [
                    f"< {w.threshold:g}",
                    f"{w.where_ms:.1f}",
                    f"{w.where_max_ms:.1f}",
                    f"{w.subquery_ms:.1f}",
                    "⚠ lenta" if w.slow else "",
                ]
                for w in grid.where_latency
            ],
        ),
        "  Con el umbral en el WHERE, si pasan menos de K, el índice sigue buscando (iterative",
        "  scan) hasta hnsw.max_scan_tuples: las consultas sin resultados son las más lentas.",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pgvector-health", description="Salud de índices vectoriales de pgvector."
    )
    parser.add_argument(
        "check",
        choices=[
            "inventory",
            "planner",
            "reachability",
            "recall",
            "sweep",
            "topk",
            "retriever",
            "all",
        ],
    )
    parser.add_argument(
        "--dsn", default=os.environ.get("PGVH_DSN") or os.environ.get("DATABASE_URL")
    )
    parser.add_argument("--table", required=True, help="tabla (o esquema.tabla)")
    parser.add_argument("--column", default="embedding")
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--metric", choices=sorted(METRICS), default="cosine")
    parser.add_argument("--where", default=None, help="filtro SQL para la muestra")
    parser.add_argument("--sample", type=int, default=100, help="vectores de la muestra")
    parser.add_argument("--seed", type=float, default=0.42, help="semilla de la muestra (-1 a 1)")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ef", type=int, default=40, help="ef_search para recall/reachability")
    parser.add_argument("--efs", default="10,20,40,80,120,200", help="valores para sweep")
    parser.add_argument("--ks", default="1,3,5,10,15,20,30,50", help="valores de K para topk")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="topk: distancia máxima para que un resultado sea relevante (coseno: 1 - similitud)",
    )
    parser.add_argument(
        "--relevant-same",
        default=None,
        help="topk (alternativa): relevante = comparte el valor de esta columna (ej. document_id)",
    )
    parser.add_argument(
        "--retriever-ks",
        default=",".join(map(str, checks.RETRIEVER_KS)),
        help="retriever: valores de K (el techo del LIMIT)",
    )
    parser.add_argument(
        "--thresholds",
        default=",".join(map(str, checks.RETRIEVER_THRESHOLDS)),
        help="retriever: umbrales de distancia coseno a probar (los del curso: 0.5-0.8)",
    )
    parser.add_argument("--json", action="store_true", help="salida JSON")
    return parser


def run(args: argparse.Namespace) -> dict:
    target = Target(args.table, args.column, args.id_column, args.metric, args.where)
    report: dict = {}
    with connect(args.dsn) as conn:
        relevance = None
        if args.relevant_same:
            relevance = checks.Relevance("same", column=args.relevant_same)
        elif args.threshold is not None:
            relevance = checks.Relevance("distance", threshold=args.threshold)
        wanted = {"inventory", "planner", "reachability", "recall", "sweep", "topk", "retriever"}
        selected = wanted if args.check == "all" else {args.check}
        if args.check == "all" and relevance is None:
            selected = (selected - {"topk"}) | {"profile"}
        if "inventory" in selected:
            report["inventory"] = checks.inventory(conn, target)
        ids = (
            checks.sample_ids(conn, target, args.sample, args.seed)
            if selected - {"inventory"}
            else []
        )
        if not ids and selected - {"inventory"}:
            raise SystemExit("La muestra quedó vacía: ¿la tabla o el --where devuelven filas?")
        if "retriever" in selected and target.metric != "ip":
            report["retriever"] = checks.retriever_grid(
                conn,
                target,
                ids,
                [int(v) for v in args.retriever_ks.split(",")],
                [float(v) for v in args.thresholds.split(",")],
                args.relevant_same,
                args.ef,
                reference_k=args.k,
            )
        if "planner" in selected:
            report["planner"] = checks.planner(conn, target, ids[0], args.k)
        try:
            if "reachability" in selected and target.metric != "ip":
                report["reachability"] = checks.reachability(conn, target, ids, args.ef)
            if "recall" in selected:
                truth, exact_ms = checks.exact_neighbors(conn, target, ids, args.k)
                report["recall"] = checks.recall_at(conn, target, truth, args.k, args.ef, exact_ms)
            if "sweep" in selected:
                efs = [int(v) for v in args.efs.split(",")]
                report["sweep"] = checks.sweep(conn, target, ids, args.k, efs)
            if "topk" in selected or "profile" in selected:
                report["profile"] = checks.distance_profile(conn, target, ids)
            if "topk" in selected:
                if relevance is None:
                    # Sin umbral no hay F1: se muestra el perfil para elegirlo.
                    report["notice"] = (
                        "Para el top-K óptimo definí el umbral de relevancia: --threshold "
                        "(distancia coseno máxima, ej. 0.3) o --relevant-same COLUMNA. Elegilo "
                        "con el perfil de distancias de arriba."
                    )
                else:
                    ks = [int(v) for v in args.ks.split(",")]
                    report["topk"] = checks.optimal_k(conn, target, ids, ks, relevance, args.ef)
        except checks.IndexNotUsedError as error:
            # Medir sin el índice daría un recall engañoso (exacto disfrazado).
            report["error"] = str(error)
    return report


def render_advice(report: dict) -> str:
    icons = {"alerta": "⚠", "atención": "•", "ok": "✅"}
    lines = []
    for item in advice.from_report(report):
        lines.append(f"{icons[item.level]} {item.title}")
        if item.detail:
            lines.append(f"  {item.detail}")
    return "\n".join(lines)


def render(report: dict) -> str:
    renderers = {
        "inventory": render_inventory,
        "planner": render_planner,
        "reachability": render_reachability,
        "recall": lambda r: render_sweep([r]),
        "sweep": render_sweep,
        "profile": render_profile,
        "topk": render_topk,
        "retriever": render_retriever,
        "error": lambda message: f"⚠ {message}",
        "notice": lambda message: f"• {message}",
    }
    titles = {
        "inventory": "Inventario",
        "planner": "Planificador",
        "reachability": "Alcanzabilidad",
        "recall": "Recall",
        "sweep": "Barrido de ef_search",
        "profile": "Perfil de distancias",
        "topk": "Top-K óptimo (F1)",
        "retriever": "Modo retriever: K × umbral (sesión 9)",
        "error": "No se pudo medir el índice",
        "notice": "Falta el umbral de relevancia",
    }
    sections = [f"== {titles[k]} ==\n{renderers[k](v)}" for k, v in report.items()]
    sections.append(f"== Recomendaciones ==\n{render_advice(report)}")
    return "\n\n".join(sections)


def to_json(report: dict) -> str:
    def plain(value):
        if isinstance(value, list):
            return [plain(v) for v in value]
        return asdict(value) if hasattr(value, "__dataclass_fields__") else value

    data = {k: plain(v) for k, v in report.items()}
    if "sweep" in report:
        data["sweep_recommended_ef_search"] = checks.recommend(report["sweep"])
    if "topk" in report and report["topk"].best:
        data["topk_optimal_k"] = report["topk"].best.k
    if "retriever" in report and report["retriever"].best:
        best = report["retriever"].best
        data["retriever_best"] = {"k": best.k, "threshold": best.threshold}
    return json.dumps(data, indent=2, default=str)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.dsn:
        print("ERROR: pasá --dsn o definí PGVH_DSN / DATABASE_URL.", file=sys.stderr)
        return 2
    report = run(args)
    print(to_json(report) if args.json else render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
