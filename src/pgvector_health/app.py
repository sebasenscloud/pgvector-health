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
}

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
