"""Recomendaciones a partir de los resultados: qué significa y qué hacer.

Compartidas por la CLI y la interfaz. Cada una trae un nivel (alerta,
atención, ok) y una explicación accionable.
"""

from dataclasses import dataclass

from pgvector_health import checks


@dataclass
class Advice:
    level: str  # "alerta" | "atención" | "ok"
    title: str
    detail: str


UNREACHABLE_ALERT = 0.05  # más de 5% de inalcanzables es un problema serio
RECALL_TARGET = 0.95


def from_report(report: dict) -> list[Advice]:
    advice: list[Advice] = []
    inventory = report.get("inventory")
    if inventory:
        advice += [Advice("atención", "Configuración e índices", w) for w in inventory.warnings]

    planner = report.get("planner")
    if planner and not planner.uses_vector_index:
        advice.append(
            Advice(
                "alerta",
                "El planificador no usa el índice",
                "Una búsqueda normal hace sequential scan. Revisá que el operador de tus "
                "consultas coincida con la operator class del índice, y si los vectores viven "
                "en TOAST, bajá random_page_cost a ~1.1 (SSD).",
            )
        )

    reach = report.get("reachability")
    if reach:
        lost = 1 - reach.reachable_ratio
        if lost > UNREACHABLE_ALERT:
            advice.append(
                Advice(
                    "alerta",
                    f"{len(reach.unreachable)} de {reach.checked} vectores son inalcanzables",
                    "Ninguna búsqueda los devuelve, aunque sean el mejor resultado. Pasa cuando "
                    "un bloque denso de vectores casi iguales domina el grafo HNSW y las "
                    "conexiones hacia los demás se podan. Opciones: reconstruir con más m y "
                    "ef_construction (ayuda poco si la distribución es muy desigual), quitar "
                    "casi duplicados, o un índice parcial por segmento (WHERE tipo = ...) para "
                    "la minoría que importa.",
                )
            )
        elif reach.unreachable:
            advice.append(
                Advice(
                    "atención",
                    f"{len(reach.unreachable)} vectores inalcanzables",
                    "Pocos, pero conviene vigilarlo cuando el corpus crece.",
                )
            )
        else:
            advice.append(Advice("ok", "Todos los vectores de la muestra son alcanzables", ""))

    sweep = report.get("sweep")
    if sweep:
        best = checks.recommend(sweep)
        chosen = next(r for r in sweep if r.ef_search == best)
        if chosen.recall < RECALL_TARGET:
            advice.append(
                Advice(
                    "alerta",
                    f"Recall bajo: {chosen.recall:.2f} con el mejor ef_search ({best})",
                    "Subir ef_search no alcanza: el problema es del grafo, no de la "
                    "exploración. Mirá la alcanzabilidad y la distribución de los datos.",
                )
            )
        else:
            advice.append(
                Advice(
                    "ok",
                    f"ef_search sugerido: {best} (recall {chosen.recall:.2f}, "
                    f"{chosen.index_ms:.1f} ms)",
                    "Es el valor más chico pasado el codo del recall. Aplicalo por sesión "
                    f"(SET hnsw.ef_search = {best}) o por rol/base (ALTER ROLE ... SET).",
                )
            )
    topk = report.get("topk")
    if topk and topk.best:
        best = topk.best
        if topk.queries_without_relevant == topk.queries:
            advice.append(
                Advice(
                    "atención",
                    "Ninguna consulta tiene resultados relevantes",
                    "El umbral es demasiado estricto: subilo (mirá el perfil de distancias).",
                )
            )
        elif topk.avg_relevant > 2 * max(r.k for r in topk.results):  # recall imposible
            advice.append(
                Advice(
                    "atención",
                    "El umbral es demasiado laxo: casi todo es relevante",
                    f"Con «{topk.relevance}» hay {topk.avg_relevant:.0f} relevantes por consulta, "
                    f"más del doble del K más grande ({max(r.k for r in topk.results)}): "
                    "el recall no puede subir y el F1 queda bajo con cualquier K. Bajá el "
                    "umbral (mirá el perfil de distancias: el umbral sugerido es el valle).",
                )
            )
        else:
            detail = (
                f"Con relevancia «{topk.relevance}» hay {topk.avg_relevant:.1f} relevantes por "
                f"consulta en promedio; K={best.k} da precision {best.precision:.2f} y recall "
                f"{best.recall:.2f}. Es la cantidad de resultados a pedir en tu búsqueda (el "
                "LIMIT o el k del endpoint). Ojo: el K óptimo depende del umbral; si lo cambiás, "
                "cambia el K."
            )
            level = "ok" if best.f1 >= 0.7 else "atención"
            gap = best.exact_f1 - best.f1
            if gap > 0.1:
                level = "alerta"
                detail += (
                    f" Con búsqueda exacta el F1 sería {best.exact_f1:.2f}: el índice pierde "
                    "resultados relevantes (mirá la alcanzabilidad); no es un problema de K."
                )
            elif best.f1 < 0.7:
                detail += (
                    " F1 bajo aun con búsqueda exacta: el umbral o el modo de relevancia no "
                    "separan bien relevantes de ruido."
                )
            advice.append(Advice(level, f"Top-K óptimo: K={best.k} (F1 {best.f1:.2f})", detail))
        if topk.queries_without_relevant and topk.queries_without_relevant < topk.queries:
            advice.append(
                Advice(
                    "atención",
                    f"{topk.queries_without_relevant} consultas sin relevantes",
                    "Quedan fuera del F1. Si son muchas, el umbral es estricto para ese grupo.",
                )
            )
    grid = report.get("retriever")
    if grid:
        advice.extend(_retriever_advice(grid))
    return advice


def _retriever_advice(grid) -> list[Advice]:
    from pgvector_health.checks import retriever_filters_nothing

    items = []
    slow = [w for w in grid.where_latency if w.slow]
    if slow:
        worst = max(slow, key=lambda w: w.where_ms)
        items.append(
            Advice(
                "alerta",
                "El umbral en el WHERE vuelve lenta la búsqueda",
                f"Con umbral < {worst.threshold:g} la forma del curso tarda {worst.where_ms:.0f} "
                f"ms de mediana (máx {worst.where_max_ms:.0f}) contra {worst.subquery_ms:.1f} ms "
                "pidiendo primero los K y filtrando después. Causa: con iterative scans "
                f"(hnsw.iterative_scan={grid.settings.get('hnsw.iterative_scan', '?')}), si pasan "
                "menos de K el índice sigue recorriendo hasta hnsw.max_scan_tuples "
                f"({grid.settings.get('hnsw.max_scan_tuples', '?')}). Opciones: escribir la "
                "búsqueda como subconsulta (SELECT * FROM (... ORDER BY ... LIMIT K) top WHERE "
                "distance < umbral), o bajar hnsw.max_scan_tuples, o SET hnsw.iterative_scan = "
                "off en esa conexión.",
            )
        )
    if retriever_filters_nothing(grid):
        items.append(
            Advice(
                "atención",
                "Ningún umbral filtra: siempre vuelven K resultados",
                "Todas las distancias de la muestra quedan por debajo de los umbrales probados. "
                "Pasa con esta herramienta porque las consultas son chunks de la tabla (más "
                "parecidos entre sí que una pregunta real). Probá umbrales cerca del sugerido "
                "por el perfil de distancias para ver el efecto, y validá los del curso "
                "(0.5-0.8) con consultas reales.",
            )
        )
    best = grid.best
    if best:
        items.append(
            Advice(
                "ok" if best.f1 >= 0.7 else "atención",
                f"Mejor combinación del retriever: K={best.k}, umbral < {best.threshold:g} "
                f"(F1 {best.f1:.2f})",
                f"Devuelve {best.returned:.1f} chunks en promedio, con precisión "
                f"{best.precision:.2f} y {best.low_confidence:.0%} de consultas en "
                "low_confidence. El curso aclara que no hay parámetros «óptimos» universales: "
                "usalo para ver la sensibilidad a cada palanca, y si dudás entre dos "
                "combinaciones parecidas, elegí la de más precisión.",
            )
        )
    high_low_conf = [c for c in grid.cells if c.low_confidence >= 0.5]
    if high_low_conf and not retriever_filters_nothing(grid):
        strictest = max(high_low_conf, key=lambda c: c.threshold)
        items.append(
            Advice(
                "atención",
                f"Con umbral < {strictest.threshold:g} la mitad o más de las consultas queda sin "
                "resultados",
                "Para el curso, cero resultados es información válida (low_confidence), no un "
                "error. Pero si pasa en la mayoría, el umbral es demasiado estricto para tu "
                "corpus, o el índice pierde los vecinos cercanos (mirá la alcanzabilidad).",
            )
        )
    return items
