"""Interfaz web local (Streamlit) de pgvector-health.

Cada parámetro es un campo editable con su explicación y un valor sugerido;
la tabla, la columna, el id y la métrica se detectan de la base. Corre en tu
máquina: la base de datos nunca se expone a internet y el DSN no se guarda.

    uv run --extra ui pgvector-health-ui
"""

import pandas as pd
import streamlit as st

from pgvector_health import advice, checks
from pgvector_health.db import connect
from pgvector_health.discover import vector_columns
from pgvector_health.target import METRICS, Target

EF_CHOICES = [10, 20, 40, 80, 120, 200, 400, 800, 1000]
CHECKS = {
    "inventory": "Inventario de índices y configuración",
    "planner": "¿El planificador usa el índice?",
    "reachability": "Nodos inalcanzables",
    "sweep": "Barrido de ef_search (recall y latencia)",
    "topk": "Top-K óptimo (F1: precisión vs recall)",
    "retriever": "Modo retriever: K × umbral (sesión 9)",
}
THRESHOLD_CHOICES = [round(0.05 * i, 2) for i in range(1, 21)]
K_CHOICES = [1, 2, 3, 4, 5, 10, 15, 20, 30, 50]
# Sesión 9 del curso: con embeddings de OpenAI y consultas reales, el valle entre
# relevantes y ruido suele caer entre 0.5 y 0.7 de distancia coseno.
DEFAULT_THRESHOLD = 0.6

st.set_page_config(page_title="pgvector-health", page_icon="🩺", layout="wide")
st.title("🩺 pgvector-health")
st.caption(
    "Salud de tu índice vectorial de pgvector sobre tus propios datos. Solo lee: todo corre en "
    "transacciones READ ONLY y no se crea ni se borra nada."
)

with st.expander("¿Qué estoy midiendo? (leelo la primera vez)"):
    st.markdown(
        """
Un índice **HNSW** es un grafo: cada vector es un nodo conectado con sus vecinos parecidos,
y buscar es **saltar por ese grafo** hacia la zona de la consulta. Es mucho más rápido que
comparar contra toda la tabla, pero es **aproximado**: puede perderse vecinos.

Para medir cuánto se pierde, con cada vector de la muestra la herramienta:

1. busca sus vecinos **exactos**, recorriendo toda la tabla (la verdad de fondo);
2. busca sus vecinos **con el índice**;
3. compara las dos listas → **recall@k** (1,0 = encontró todos).

Como consulta usa **un vector que ya está en la tabla** («¿quiénes se parecen a este?»):
por eso no necesita embeddings ni API keys.

Además revisa si Postgres **usa** el índice en una búsqueda normal, si hay vectores que
**ninguna búsqueda alcanza**, y qué **ef_search** (cuántos candidatos explora cada búsqueda)
da el mejor equilibrio entre recall y velocidad.

Después, el **top-K óptimo**: cuántos resultados conviene pedir en cada búsqueda. Se
define qué es relevante (distancia coseno bajo un **umbral**) y para cada K se mide
**precisión** (cuántos de los K son relevantes), **recall** (cuántos relevantes entraron en
los K) y su equilibrio, el **F1 = 2·P·R / (P+R)**.

Y el **modo retriever** (sesión 9): simula la búsqueda del curso, que trae los K más cercanos
**que además pasan el umbral**, para una grilla de K × umbral. Muestra cuántos chunks entran
de verdad, cuántas consultas quedan sin resultados (`low_confidence`), la precisión, la
diversidad y la latencia, incluida la trampa de poner el umbral en el `WHERE`.

Cada campo de abajo tiene su explicación en **ⓘ** y un valor sugerido.
        """
    )

# --- conexión y detección -------------------------------------------------------------

with st.sidebar:
    st.header("1 · Conexión")
    dsn = st.text_input(
        "DSN de Postgres",
        type="password",
        placeholder="postgresql://usuario:clave@localhost:5432/base",
        help="La cadena de conexión a la base que tiene tus vectores. Acepta también URLs de "
        "SQLAlchemy (postgresql+asyncpg://...). No se guarda: vive solo en esta sesión.",
    )
    if st.button("Conectar y detectar columnas vectoriales", disabled=not dsn):
        try:
            with connect(dsn) as conn:
                st.session_state.columns = vector_columns(conn)
            st.success(f"Encontré {len(st.session_state.columns)} columna(s) vectorial(es).")
        except Exception as error:  # noqa: BLE001 — se muestra al usuario
            st.error(f"No pude conectar: {error}")

    columns = st.session_state.get("columns", [])
    chosen = None
    if columns:
        labels = [
            f"{c.table}.{c.column} · {c.type_name}({c.dimensions or '?'}) · ~{c.estimated_rows} "
            f"filas · índice: {c.index_metric or 'ninguno'}"
            for c in columns
        ]
        position = st.selectbox(
            "Columna a analizar",
            range(len(columns)),
            format_func=lambda i: labels[i],
            help="Columnas de tipo vector, halfvec o sparsevec encontradas en la base.",
        )
        chosen = columns[position]

# --- parámetros -----------------------------------------------------------------------

st.header("2 · Parámetros")
st.caption(
    "Los valores sugeridos salen de la base detectada. "
    "Pasá el mouse por ⓘ para ver qué es cada uno."
)

left, right = st.columns(2)
with left:
    table = st.text_input(
        "Tabla",
        value=chosen.table if chosen else "",
        help="La tabla con los vectores (esquema.tabla).",
    )
    column = st.text_input(
        "Columna del vector",
        value=chosen.column if chosen else "embedding",
        help="La columna de tipo vector que indexa tu índice HNSW o IVFFlat.",
    )
    id_column = st.text_input(
        "Columna id",
        value=(chosen.primary_key if chosen and chosen.primary_key else "id"),
        help="Identificador único de cada fila: sirve para elegir la muestra y comparar "
        "resultados.",
    )
    suggested_metric = (chosen.index_metric if chosen else None) or "cosine"
    metric = st.selectbox(
        "Métrica",
        sorted(METRICS),
        index=sorted(METRICS).index(suggested_metric),
        help="Tiene que coincidir con la operator class del índice: cosine ↔ <=> "
        "(vector_cosine_ops), l2 ↔ <-> (vector_l2_ops), ip ↔ <#> (vector_ip_ops). Si no "
        "coincide, Postgres ignora el índice sin avisar.",
    )
    if chosen and chosen.index_metric and metric != chosen.index_metric:
        st.warning(
            f"El índice {chosen.index_name} es de '{chosen.index_metric}': con '{metric}' tus "
            "consultas no pueden usarlo."
        )
    elif chosen and chosen.index_metric:
        st.caption(f"Sugerencia: **{chosen.index_metric}**, la métrica de {chosen.index_name}.")
    where = st.text_input(
        "Filtro de la muestra (WHERE, opcional)",
        placeholder="chunk_type = 'budget_component'",
        help="Para medir un subconjunto: por ejemplo, tus documentos reales cuando la tabla "
        "tiene muchos de prueba, o un tipo de documento que importa. Una muestra al azar "
        "puede esconder problemas de una minoría.",
    )
    st.caption(
        "Sugerencia: primero sin filtro; después filtrá cada segmento importante. Si un "
        "segmento minoritario da peor que el total, el índice lo está perjudicando."
    )

with right:
    sample = st.number_input(
        "Tamaño de la muestra",
        min_value=10,
        max_value=2000,
        value=100,
        step=10,
        help="Cuántos vectores de la tabla se usan como consultas. Más muestra, más confianza y "
        "más tiempo: cada consulta corre una búsqueda exacta (sequential scan) para la verdad "
        "de fondo.",
    )
    st.caption("Sugerencia: 100 para explorar, 300-500 para decidir.")
    k = st.number_input(
        "k (vecinos por consulta)",
        min_value=1,
        max_value=100,
        value=10,
        help="El recall se mide como recall@k: cuántos de los k vecinos exactos devuelve el "
        "índice.",
    )
    st.caption("Sugerencia: el k que usa tu aplicación (por ejemplo, 5 o 10).")
    ef_search = st.number_input(
        "ef_search para la alcanzabilidad",
        min_value=1,
        max_value=1000,
        value=40,
        help="Candidatos que explora HNSW en cada búsqueda. 40 es el default de pgvector.",
    )
    st.caption("Sugerencia: el valor que usa tu aplicación (default 40).")
    efs = st.multiselect(
        "Valores de ef_search para el barrido",
        EF_CHOICES,
        default=[10, 20, 40, 80, 120, 200],
        help="Para cada valor se mide recall y latencia. El recall se satura y la latencia "
        "sigue creciendo: el recomendado es el más chico pasado el codo.",
    )
    seed = st.slider(
        "Semilla de la muestra",
        -1.0,
        1.0,
        0.42,
        help="Misma semilla, misma muestra: sirve para comparar antes y después de un cambio.",
    )
    selected = st.multiselect(
        "Chequeos",
        list(CHECKS),
        default=list(CHECKS),
        format_func=CHECKS.get,
    )

st.markdown("**Top-K óptimo (F1)**")
st.caption(
    "¿Cuántos resultados conviene traer en cada búsqueda? Con K chico se pierden relevantes "
    "(baja el recall); con K grande entra ruido (baja la precisión). El F1 = 2·P·R/(P+R) "
    "equilibra las dos, y el K con mayor F1 es el óptimo."
)
topk_left, topk_right = st.columns(2)
with topk_left:
    relevance_mode = st.radio(
        "¿Qué cuenta como relevante?",
        ["distance", "same"],
        format_func={
            "distance": "Distancia coseno menor que un umbral",
            "same": "Comparte una columna con la consulta",
        }.get,
        help="Para medir precisión y recall hace falta saber qué resultados son correctos. Sin "
        "etiquetas a mano, se define por distancia (lo más común) o por un dato en común "
        "(por ejemplo, el mismo documento).",
    )
    if relevance_mode == "distance":
        threshold = st.number_input(
            "Umbral de distancia coseno",
            min_value=0.0,
            max_value=2.0,
            step=0.01,
            format="%.3f",
            value=float(st.session_state.get("suggested_threshold") or DEFAULT_THRESHOLD),
            help="Un resultado es relevante si su distancia coseno a la consulta es menor que "
            "este valor. Distancia coseno = 1 - similitud: 0 = idénticos, 1 = sin "
            "relación, 2 = opuestos. El K óptimo depende directamente de este valor.",
        )
        st.caption(
            f"Similitud equivalente: ≥ {1 - threshold:.3f}. Sugerencia: el valle de la "
            "distribución de distancias (botón «Calcular umbral sugerido»); sin datos, "
            f"{DEFAULT_THRESHOLD} (con embeddings de OpenAI suele caer entre 0.5 y 0.7)."
        )
        same_column = None
    else:
        same_column = st.text_input(
            "Columna en común",
            value="document_id",
            help="Es relevante todo vector que tenga el mismo valor que la consulta en esta "
            "columna. Ejemplo: document_id = los otros chunks del mismo documento.",
        )
        threshold = None
        st.caption("Sugerencia: el id del documento o de la entidad a la que pertenece el chunk.")
with topk_right:
    ks = st.multiselect(
        "Valores de K a evaluar",
        K_CHOICES,
        default=[1, 3, 5, 10, 15, 20, 30, 50],
        help="Para cada K se calculan precision@K, recall@K y F1. ef_search se sube al menos "
        "al K más grande: HNSW no devuelve más resultados que candidatos explora.",
    )
    st.caption("Sugerencia: incluí el k que usa hoy tu aplicación, para compararlo con el óptimo.")
    if st.button("Calcular umbral sugerido (valle)", disabled=not (dsn and table)):
        try:
            with st.spinner("Calculando la distribución de distancias..."), connect(dsn) as conn:
                profile_target = Target(table, column, id_column, metric, where or None)
                profile_ids = checks.sample_ids(conn, profile_target, int(sample), seed)
                profile = checks.distance_profile(conn, profile_target, profile_ids)
            st.session_state.profile = profile
            st.session_state.suggested_threshold = profile.suggested_threshold
            st.rerun()
        except Exception as error:  # noqa: BLE001 — se muestra al usuario
            st.error(f"No se pudo calcular: {error}")
    if (shown := st.session_state.get("profile")) is not None:
        if shown.suggested_threshold is None:
            st.warning(
                "No se ve un valle claro entre dos grupos: elegí el umbral a mano (con "
                "consultas reales de OpenAI suele caer entre 0.5 y 0.7; default "
                f"{DEFAULT_THRESHOLD})."
            )
        else:
            st.success(f"Umbral sugerido: **{shown.suggested_threshold}** (cargado en el campo)")
        st.bar_chart(
            pd.DataFrame(shown.histogram, columns=["distancia", "cantidad"]).set_index("distancia"),
            height=180,
        )
        st.caption(
            "Distancias de los 50 vecinos más cercanos de cada consulta de la muestra. Ojo: "
            "acá las consultas son vectores de la tabla (chunk contra chunk), con distancias "
            "más bajas que las de una consulta real; validá el umbral con consultas reales."
        )

st.markdown("**Modo retriever: K × umbral (sesión 9)**")
st.caption(
    "Simula la búsqueda del retriever del curso: los K más cercanos que además están por "
    "debajo del umbral. K es un techo y el umbral decide cuántos entran de verdad (a veces K, "
    "a veces 3, a veces 0 → low_confidence). Se prueba cada combinación de K y umbral."
)
retriever_left, retriever_right = st.columns(2)
with retriever_left:
    retriever_ks = st.multiselect(
        "Valores de K (techo del LIMIT)",
        K_CHOICES,
        default=list(checks.RETRIEVER_KS),
        help="Cuántos chunks como máximo pide el retriever. El curso propone un K moderado y "
        "estable (10) y que el umbral haga el resto: subir K por reflejo multiplica el costo "
        "del prompt y mete ruido («lost in the middle»).",
    )
    st.caption("Sugerencia: 3, 5, 10, 20 y 30, el rango que explora la sesión en vivo.")
    suggested = st.session_state.get("suggested_threshold")
    threshold_options = sorted(set(THRESHOLD_CHOICES) | ({suggested} if suggested else set()))
    retriever_thresholds = st.multiselect(
        "Umbrales de distancia coseno a probar",
        threshold_options,
        default=list(checks.RETRIEVER_THRESHOLDS),
        help="Cada umbral se aplica como «distancia < umbral»: los chunks más lejanos no "
        "entran al contexto aunque sobre lugar en K. Distancia coseno: 0 = idénticos, 1 = sin "
        "relación, 2 = opuestos.",
    )
    st.caption(
        "Sugerencia: 0.5, 0.6, 0.7 y 0.8 (los del curso, pensados para consultas reales)"
        + (
            f"; con esta herramienta (chunk contra chunk) sumá valores cerca del umbral "
            f"sugerido ({suggested})."
            if suggested
            else "; calculá el umbral sugerido arriba y sumá valores cerca de él."
        )
    )
with retriever_right:
    retriever_column = st.text_input(
        "Columna para precisión y diversidad (opcional)",
        value="document_id",
        help="Si la completás, un chunk devuelto «es correcto» cuando comparte el valor de "
        "esta columna con la consulta (el «% del sector correcto» del curso), y la diversidad "
        "cuenta cuántos valores distintos aparecen entre los resultados. Vacío = solo chunks "
        "devueltos, low_confidence y latencia.",
    )
    st.caption("Sugerencia: document_id (mismo presupuesto) o, si la tenés, la columna de sector.")
    st.caption(
        f"El K de referencia para comparar dónde va el umbral en el SQL es el campo «k» de "
        f"arriba ({int(k)}). La latencia se mide sobre las primeras "
        f"{checks.LATENCY_SAMPLE} consultas de la muestra."
    )

run = st.button("3 · Analizar", type="primary", disabled=not (dsn and table and selected))

# --- resultados -----------------------------------------------------------------------


def _show_advice(report: dict) -> None:
    st.subheader("Recomendaciones")
    for item in advice.from_report(report):
        show = {"alerta": st.error, "atención": st.warning, "ok": st.success}[item.level]
        show(f"**{item.title}**" + (f"\n\n{item.detail}" if item.detail else ""))


if run:
    target = Target(table, column, id_column, metric, where or None)
    report: dict = {}
    try:
        with st.spinner("Analizando (solo lectura)..."), connect(dsn) as conn:
            if "inventory" in selected:
                report["inventory"] = checks.inventory(conn, target)
            ids = checks.sample_ids(conn, target, int(sample), seed)
            if not ids:
                st.error("La muestra quedó vacía: revisá la tabla, la columna o el filtro.")
                st.stop()
            if "planner" in selected:
                report["planner"] = checks.planner(conn, target, ids[0], int(k))
            if "reachability" in selected and metric != "ip":
                report["reachability"] = checks.reachability(conn, target, ids, int(ef_search))
            if "sweep" in selected and efs:
                report["sweep"] = checks.sweep(conn, target, ids, int(k), sorted(efs))
            if "topk" in selected and ks:
                relevance = (
                    checks.Relevance("distance", threshold=float(threshold))
                    if relevance_mode == "distance"
                    else checks.Relevance("same", column=same_column)
                )
                report["topk"] = checks.optimal_k(
                    conn, target, ids, sorted(ks), relevance, int(ef_search)
                )
            if "retriever" in selected and retriever_ks and retriever_thresholds:
                report["retriever"] = checks.retriever_grid(
                    conn,
                    target,
                    ids,
                    sorted(retriever_ks),
                    sorted(retriever_thresholds),
                    retriever_column or None,
                    int(ef_search),
                    reference_k=int(k),
                )
    except checks.IndexNotUsedError as error:
        st.error(f"No se pudo medir el índice: {error}")
    except Exception as error:  # noqa: BLE001 — se muestra al usuario
        st.error(f"Falló el análisis: {error}")

    if report:
        _show_advice(report)

    if inv := report.get("inventory"):
        st.subheader("Inventario")
        a, b, c = st.columns(3)
        a.metric("Filas", f"{inv.rows:,}")
        b.metric("Tabla", f"{inv.heap_bytes / 1024 / 1024:.1f} MB")
        c.metric("TOAST y otros", f"{inv.toast_bytes / 1024 / 1024:.1f} MB")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "índice": i.name,
                        "método": i.method,
                        "tamaño MB": round(i.size_bytes / 1024 / 1024, 1),
                        "scans": i.scans,
                        "operator class": ", ".join(i.opclasses),
                    }
                    for i in inv.indexes
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption("Configuración: " + ", ".join(f"{k}={v}" for k, v in inv.settings.items()))

    if plan := report.get("planner"):
        st.subheader("Planificador")
        (st.success if plan.uses_vector_index else st.error)(
            f"Usa el índice {plan.index_name}"
            if plan.uses_vector_index
            else "No usa ningún índice vectorial"
        )
        st.code(" → ".join(plan.plan_nodes))

    if reach := report.get("reachability"):
        st.subheader("Alcanzabilidad")
        a, b = st.columns(2)
        a.metric("Alcanzables", f"{reach.reachable_ratio:.1%}")
        b.metric("Inalcanzables", len(reach.unreachable))
        if reach.unreachable:
            st.caption("ids inalcanzables: " + ", ".join(map(str, reach.unreachable[:50])))

    if sweep := report.get("sweep"):
        st.subheader("Barrido de ef_search")
        best = checks.recommend(sweep)
        frame = pd.DataFrame(
            [
                {
                    "ef_search": r.ef_search,
                    f"recall@{r.k}": round(r.recall, 3),
                    "latencia índice (ms)": round(r.index_ms, 2),
                    "latencia exacta (ms)": round(r.exact_ms, 2),
                    "recomendado": "★" if r.ef_search == best else "",
                }
                for r in sweep
            ]
        )
        st.dataframe(frame, hide_index=True, use_container_width=True)
        a, b = st.columns(2)
        a.caption("Recall: se satura")
        a.line_chart(frame.set_index("ef_search")[[f"recall@{sweep[0].k}"]])
        b.caption("Latencia del índice: sigue creciendo")
        b.line_chart(frame.set_index("ef_search")[["latencia índice (ms)"]])

    if topk := report.get("topk"):
        st.subheader("Top-K óptimo (F1)")
        best = topk.best
        a, b, c = st.columns(3)
        a.metric("K óptimo", best.k if best else "-")
        b.metric("F1 con el índice", f"{best.f1:.2f}" if best else "-")
        c.metric("F1 con búsqueda exacta", f"{best.exact_f1:.2f}" if best else "-")
        st.caption(
            f"Relevancia: {topk.relevance} · {topk.avg_relevant:.1f} relevantes por consulta en "
            f"promedio · consultas evaluadas {topk.queries - topk.queries_without_relevant}/"
            f"{topk.queries} · ef_search {topk.ef_search}. El F1 exacto es el techo: si el del "
            "índice queda muy abajo, el índice pierde resultados (no es un problema de K)."
        )
        frame = pd.DataFrame(
            [
                {
                    "K": r.k,
                    "precision@K": round(r.precision, 3),
                    "recall@K": round(r.recall, 3),
                    "F1": round(r.f1, 3),
                    "F1 exacto": round(r.exact_f1, 3),
                    "óptimo": "★" if best and r.k == best.k else "",
                }
                for r in topk.results
            ]
        )
        st.dataframe(frame, hide_index=True, use_container_width=True)
        st.line_chart(frame.set_index("K")[["precision@K", "recall@K", "F1", "F1 exacto"]])


def _pivot(grid: checks.RetrieverGrid, field: str) -> pd.DataFrame:
    """Filas = umbral, columnas = K (para leer cómo se mueve cada métrica)."""
    frame = pd.DataFrame(
        [{"umbral": f"< {c.threshold:g}", "K": c.k, field: getattr(c, field)} for c in grid.cells]
    )
    return frame.pivot(index="umbral", columns="K", values=field)


def _by_k(grid: checks.RetrieverGrid, field: str) -> pd.DataFrame:
    """Una línea por umbral, con K en el eje horizontal."""
    frame = pd.DataFrame(
        [{"K": c.k, "umbral": f"< {c.threshold:g}", field: getattr(c, field)} for c in grid.cells]
    )
    return frame.pivot(index="K", columns="umbral", values=field)


if run and (grid := report.get("retriever")):
    st.subheader("Modo retriever: K × umbral (sesión 9)")
    st.caption(
        f"{grid.queries} consultas · ef_search {grid.ef_search} · "
        + ", ".join(f"{name}={value}" for name, value in grid.settings.items())
        + ". En los gráficos, el eje horizontal es K y cada línea es un umbral; en las "
        "tablas, filas = umbral y columnas = K."
    )
    if best := grid.best:
        a, b, c, d = st.columns(4)
        a.metric("Mejor K", best.k)
        b.metric("Mejor umbral", f"< {best.threshold:g}")
        c.metric("F1", f"{best.f1:.2f}")
        d.metric("Precisión", f"{best.precision:.2f}")

    views = [
        (
            "Chunks devueltos",
            "returned",
            "Cuántos chunks entran de verdad al contexto (media). K es un techo: si la línea "
            "sigue a K (3, 5, 10...), ese umbral no filtra nada; si se aplana, el umbral está "
            "descartando los chunks poco parecidos. Es el número que pagás en tokens.",
            "{:.1f}",
        ),
        (
            "low_confidence",
            "low_confidence",
            "Fracción de consultas sin ningún resultado. Para el curso es información "
            "válida: el endpoint responde low_confidence=true y no se llama al generador "
            "(mejor un «no sé» que una estimación inventada). Si es muy alta, el umbral es "
            "demasiado estricto o el índice pierde los vecinos cercanos.",
            "{:.0%}",
        ),
    ]
    if grid.relevance_column:
        col = grid.relevance_column
        views += [
            (
                "Precisión",
                "precision",
                f"De lo devuelto, qué fracción comparte {col} con la consulta (el «% del "
                "sector correcto» del curso). Baja cuando el umbral es laxo o K es grande. El "
                "curso la prioriza sobre el recall en estimaciones.",
                "{:.2f}",
            ),
            (
                "F1",
                "f1",
                f"F1 = 2·P·R/(P+R), con recall = de todos los que comparten {col}, cuántos se "
                "devolvieron. Equilibra traer lo correcto (precisión) con no perder nada "
                "(recall). Una consulta sin resultados suma F1 = 0.",
                "{:.2f}",
            ),
            (
                "Diversidad",
                "distinct",
                f"Valores distintos de {col} entre lo devuelto (media). Si con K=10 da ~1, "
                "los diez resultados salen del mismo documento: «resultados clónicos», la "
                "estimación se apoya en un solo caso aunque parezcan diez.",
                "{:.1f}",
            ),
        ]
    views.append(
        (
            "Latencia",
            "latency_ms",
            "Mediana en milisegundos de la búsqueda «primero los K, después el umbral». La "
            "comparación con la forma WHERE está abajo.",
            "{:.1f}",
        )
    )
    for tab, (_, field, explanation, fmt) in zip(
        st.tabs([title for title, *_ in views]), views, strict=True
    ):
        with tab:
            st.caption(explanation)
            st.line_chart(_by_k(grid, field), height=260)
            st.dataframe(_pivot(grid, field).style.format(fmt), use_container_width=True)

    st.markdown("**¿Dónde va el umbral en el SQL?**")
    st.caption(
        "Las dos formas devuelven los K más cercanos por debajo del umbral, pero no tardan lo "
        "mismo. Con iterative scans (activados por defecto en pgvector 1.0), si el WHERE deja "
        "pasar menos de K, el índice sigue recorriendo el grafo hasta hnsw.max_scan_tuples: "
        "justo las consultas con pocos o ningún resultado son las más lentas."
    )
    left_sql, right_sql = st.columns(2)
    left_sql.code(
        "-- Forma WHERE (la del curso)\n"
        "SELECT id, embedding <=> :q AS distance\n"
        "FROM chunks\n"
        "WHERE embedding <=> :q < :umbral\n"
        "ORDER BY embedding <=> :q\n"
        "LIMIT :k;",
        language="sql",
    )
    right_sql.code(
        "-- Subconsulta: primero los K, después el umbral\n"
        "SELECT * FROM (\n"
        "  SELECT id, embedding <=> :q AS distance\n"
        "  FROM chunks\n"
        "  ORDER BY embedding <=> :q\n"
        "  LIMIT :k\n"
        ") top\n"
        "WHERE distance < :umbral;",
        language="sql",
    )
    where_frame = pd.DataFrame(
        [
            {
                "umbral": f"< {w.threshold:g}",
                "WHERE (mediana ms)": round(w.where_ms, 1),
                "WHERE (máx ms)": round(w.where_max_ms, 1),
                "subconsulta (mediana ms)": round(w.subquery_ms, 1),
                "": "⚠ lenta" if w.slow else "",
            }
            for w in grid.where_latency
        ]
    )
    st.bar_chart(
        where_frame.set_index("umbral")[["WHERE (mediana ms)", "subconsulta (mediana ms)"]],
        height=240,
    )
    st.dataframe(where_frame, hide_index=True, use_container_width=True)
