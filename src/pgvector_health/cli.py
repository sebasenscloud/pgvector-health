"""CLI: pgvector-health <chequeo> --dsn ... --table ...

Chequeos:
  inventory     índices, tamaños (tabla vs TOAST), uso y configuración relevante
  planner       ¿una búsqueda k-NN usa el índice vectorial sin forzarlo?
  reachability  ¿cada vector de la muestra se encuentra a sí mismo por el índice?
  recall        recall@k del índice contra búsqueda exacta, con un ef_search
  sweep         recall y latencia para varios ef_search, con recomendación
  all           todo lo anterior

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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pgvector-health", description="Salud de índices vectoriales de pgvector."
    )
    parser.add_argument(
        "check", choices=["inventory", "planner", "reachability", "recall", "sweep", "all"]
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
    parser.add_argument("--json", action="store_true", help="salida JSON")
    return parser


def run(args: argparse.Namespace) -> dict:
    target = Target(args.table, args.column, args.id_column, args.metric, args.where)
    report: dict = {}
    with connect(args.dsn) as conn:
        wanted = {"inventory", "planner", "reachability", "recall", "sweep"}
        selected = wanted if args.check == "all" else {args.check}
        if "inventory" in selected:
            report["inventory"] = checks.inventory(conn, target)
        ids = (
            checks.sample_ids(conn, target, args.sample, args.seed)
            if selected - {"inventory"}
            else []
        )
        if not ids and selected - {"inventory"}:
            raise SystemExit("La muestra quedó vacía: ¿la tabla o el --where devuelven filas?")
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
        "error": lambda message: f"⚠ {message}",
    }
    titles = {
        "inventory": "Inventario",
        "planner": "Planificador",
        "reachability": "Alcanzabilidad",
        "recall": "Recall",
        "sweep": "Barrido de ef_search",
        "error": "No se pudo medir el índice",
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
