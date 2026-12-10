"""Los chequeos. Cada uno recibe una conexión de psycopg y un Target.

Todo corre en transacciones READ ONLY: los `SET LOCAL` (ef_search, forzar o
prohibir el índice) mueren con la transacción y nada se escribe.

Las consultas de prueba son vectores que ya están en la tabla (una muestra),
así no hacen falta embeddings ni API keys, y se mide el índice con los datos
reales.

Forzar el índice vectorial no es tan simple como `enable_seqscan = off`: con
eso Postgres puede recorrer OTRO índice (la clave primaria) y ordenar, que es
una búsqueda exacta disfrazada. INDEX_ONLY prohíbe además el Sort, así el
único plan que devuelve filas ordenadas es el del índice vectorial, y cada
chequeo verifica con EXPLAIN que realmente lo usa antes de medir.

La conexión tiene que abrirse con `prepare_threshold=None`: con sentencias
preparadas, Postgres reutiliza el plan cacheado aunque cambien los SET LOCAL.
"""

import statistics
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import psycopg
from psycopg import sql

from pgvector_health.target import Target

VECTOR_INDEX_METHODS = {"hnsw", "ivfflat"}
SETTINGS = (
    "random_page_cost",
    "shared_buffers",
    "effective_cache_size",
    "work_mem",
    "maintenance_work_mem",
    "hnsw.ef_search",
)
# Modo "solo índice vectorial": sin sequential scan y sin Sort.
INDEX_ONLY = {"enable_seqscan": "off", "enable_sort": "off"}
# Modo "exacto": sin ningún índice (sequential scan + Sort), recall = 1 por definición.
EXACT = {"enable_indexscan": "off", "enable_bitmapscan": "off", "enable_indexonlyscan": "off"}
RECALL_TOLERANCE = 0.005  # ★: el ef_search más chico a menos de esto del mejor recall


class IndexNotUsedError(RuntimeError):
    """No se pudo hacer que la consulta use el índice vectorial: medir sería engañoso."""


# --- utilidades -----------------------------------------------------------------


@contextmanager
def read_only(conn: psycopg.Connection, **settings: object) -> Iterator[psycopg.Connection]:
    """Transacción de solo lectura con `SET LOCAL` opcionales (se deshacen al salir)."""
    with conn.transaction():
        conn.execute("SET TRANSACTION READ ONLY")
        for name, value in settings.items():
            # SET no acepta parámetros: los nombres y valores son nuestros, no del usuario.
            conn.execute(sql.SQL("SET LOCAL {} = {}").format(sql.SQL(name), sql.Literal(value)))
        yield conn


def _knn_query(target: Target, k: int) -> sql.Composed:
    """Los k vecinos del vector de la fila %(qid)s, con su distancia.

    Sin `WHERE id <> qid`: un filtro así invita a Postgres a recorrer otro
    índice. Quien llama pide k+1 y descarta el propio.
    """
    t, col = target.table_sql(), sql.Identifier(target.column)
    pk, op = sql.Identifier(target.id_column), sql.SQL(target.operator)
    query_vector = sql.SQL("(SELECT {col} FROM {t} WHERE {pk} = %(qid)s)").format(
        col=col, t=t, pk=pk
    )
    return sql.SQL(
        "SELECT {pk}, {col} {op} {q} AS distance FROM {t} ORDER BY {col} {op} {q} LIMIT {k}"
    ).format(pk=pk, col=col, op=op, q=query_vector, t=t, k=sql.Literal(k))


def _neighbors(rows: list, qid, k: int) -> list:
    """Los k vecinos sin el propio vector (que en un índice sano vuelve primero)."""
    return [row[0] for row in rows if row[0] != qid][:k]


def _timed(conn: psycopg.Connection, query: sql.Composed, params: dict) -> tuple[list, float]:
    started = time.perf_counter()
    rows = conn.execute(query, params).fetchall()
    return rows, (time.perf_counter() - started) * 1000


def vector_index_names(conn: psycopg.Connection, target: Target) -> set[str]:
    rows = conn.execute(
        """SELECT c.relname FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
           JOIN pg_am am ON am.oid = c.relam
           WHERE i.indrelid = %s::regclass AND am.amname IN ('hnsw', 'ivfflat')""",
        (target.table,),
    ).fetchall()
    return {row[0] for row in rows}


def _walk(plan: dict) -> Iterator[dict]:
    yield plan
    for child in plan.get("Plans", []):
        yield from _walk(child)


def _plan(conn: psycopg.Connection, query: sql.Composed, params: dict) -> list[dict]:
    explain = sql.SQL("EXPLAIN (FORMAT JSON) ") + query
    return list(_walk(conn.execute(explain, params).fetchone()[0][0]["Plan"]))


def _used_vector_index(nodes: list[dict], names: set[str]) -> str | None:
    return next((n["Index Name"] for n in nodes if n.get("Index Name") in names), None)


def _require_vector_index(conn: psycopg.Connection, target: Target, qid, k: int) -> str:
    """Dentro de la transacción actual, ¿la consulta usa el índice vectorial?"""
    names = vector_index_names(conn, target)
    if not names:
        raise IndexNotUsedError("La tabla no tiene índice vectorial (hnsw/ivfflat).")
    used = _used_vector_index(_plan(conn, _knn_query(target, k), {"qid": qid}), names)
    if used is None:
        raise IndexNotUsedError(
            "Ni forzándolo se usa el índice vectorial: probablemente su operator class no "
            f"coincide con la métrica '{target.metric}' ({target.operator}), o el índice es "
            "sobre una expresión (por ejemplo, embedding::halfvec)."
        )
    return used


def sample_ids(conn: psycopg.Connection, target: Target, n: int, seed: float = 0.42) -> list:
    """Muestra reproducible de ids (setseed + random), con el filtro --where."""
    with read_only(conn):
        conn.execute("SELECT setseed(%s)", (seed,))
        query = sql.SQL(
            "SELECT {pk} FROM {t} {where} {and_} {col} IS NOT NULL ORDER BY random() LIMIT %s"
        ).format(
            pk=sql.Identifier(target.id_column),
            t=target.table_sql(),
            where=target.where_sql(),
            and_=sql.SQL("AND") if target.where else sql.SQL("WHERE"),
            col=sql.Identifier(target.column),
        )
        return [row[0] for row in conn.execute(query, (n,)).fetchall()]


# --- inventario -------------------------------------------------------------------


@dataclass
class IndexInfo:
    name: str
    method: str
    size_bytes: int
    scans: int
    opclasses: list[str]
    definition: str


@dataclass
class Inventory:
    rows: int
    heap_bytes: int
    toast_bytes: int
    settings: dict[str, str | None]
    indexes: list[IndexInfo]
    warnings: list[str] = field(default_factory=list)


def inventory(conn: psycopg.Connection, target: Target) -> Inventory:
    with read_only(conn):
        regclass = target.table
        rows = conn.execute(
            sql.SQL("SELECT count(*) FROM {}").format(target.table_sql())
        ).fetchone()[0]
        heap, total = conn.execute(
            "SELECT pg_relation_size(%s::regclass), pg_table_size(%s::regclass)",
            (regclass, regclass),
        ).fetchone()
        settings = {
            name: conn.execute("SELECT current_setting(%s, true)", (name,)).fetchone()[0]
            for name in SETTINGS
        }
        index_rows = conn.execute(
            """
            SELECT c.relname, am.amname, pg_relation_size(c.oid),
                   coalesce(s.idx_scan, 0),
                   array(SELECT opc.opcname FROM unnest(i.indclass) WITH ORDINALITY u(oid, n)
                         JOIN pg_opclass opc ON opc.oid = u.oid ORDER BY u.n),
                   pg_get_indexdef(c.oid)
            FROM pg_index i
            JOIN pg_class c ON c.oid = i.indexrelid
            JOIN pg_am am ON am.oid = c.relam
            LEFT JOIN pg_stat_user_indexes s ON s.indexrelid = c.oid
            WHERE i.indrelid = %s::regclass
            ORDER BY pg_relation_size(c.oid) DESC
            """,
            (regclass,),
        ).fetchall()
    result = Inventory(
        rows=rows,
        heap_bytes=heap,
        toast_bytes=total - heap,
        settings=settings,
        indexes=[IndexInfo(*row) for row in index_rows],
    )
    result.warnings = inventory_warnings(result, target)
    return result


def inventory_warnings(inv: Inventory, target: Target) -> list[str]:
    """Problemas que se detectan sin ejecutar búsquedas."""
    warnings = []
    vector_indexes = [i for i in inv.indexes if i.method in VECTOR_INDEX_METHODS]
    if not vector_indexes:
        warnings.append(
            "No hay índice vectorial (hnsw/ivfflat): cada búsqueda es un sequential scan."
        )
    matching = [i for i in vector_indexes if any(target.opclass_matches(o) for o in i.opclasses)]
    if vector_indexes and not matching:
        warnings.append(
            f"Ningún índice vectorial usa una operator class de '{target.metric}' "
            f"({target.opclass_suffix}): las consultas con {target.operator} no pueden usarlos."
        )
    for index in vector_indexes:
        if index.scans == 0:
            warnings.append(
                f"{index.name}: idx_scan = 0. Si ya hubo búsquedas, casi siempre es un operador "
                "que no coincide con la operator class, o el planificador eligiendo sequential "
                "scan (ver el chequeo planner)."
            )
    try:
        random_page_cost = float(inv.settings.get("random_page_cost") or 4)
    except ValueError:
        random_page_cost = 4.0
    # TOAST solo es un problema si además random_page_cost está en el valor de disco mecánico.
    if inv.heap_bytes and inv.toast_bytes > 5 * inv.heap_bytes and random_page_cost >= 2:
        warnings.append(
            f"Los vectores viven en TOAST ({_mb(inv.toast_bytes)} contra {_mb(inv.heap_bytes)} "
            "de tabla): el planificador puede subestimar el sequential scan. Revisá "
            "random_page_cost (en SSD, ~1.1)."
        )
    if random_page_cost >= 4:
        warnings.append(
            "random_page_cost = 4 es el valor para discos mecánicos; en SSD se usa ~1.1."
        )
    return warnings


def _mb(n: int) -> str:
    return f"{n / 1024 / 1024:.0f} MB"


# --- planificador ------------------------------------------------------------------


@dataclass
class PlannerCheck:
    uses_vector_index: bool
    index_name: str | None
    plan_nodes: list[str]


def planner(conn: psycopg.Connection, target: Target, sample_id, k: int = 10) -> PlannerCheck:
    """¿Una búsqueda k-NN usa el índice vectorial, SIN forzar nada?"""
    with read_only(conn):
        names = vector_index_names(conn, target)
        nodes = _plan(conn, _knn_query(target, k), {"qid": sample_id})
    used = _used_vector_index(nodes, names)
    return PlannerCheck(
        uses_vector_index=used is not None,
        index_name=used,
        plan_nodes=[
            n["Node Type"] + (f" ({n['Index Name']})" if "Index Name" in n else "") for n in nodes
        ],
    )


# --- alcanzabilidad ------------------------------------------------------------------


@dataclass
class Reachability:
    checked: int
    unreachable: list
    ef_search: int
    index_name: str

    @property
    def reachable_ratio(self) -> float:
        return 1 - len(self.unreachable) / self.checked if self.checked else 1.0


def reachability(
    conn: psycopg.Connection, target: Target, ids: list, ef_search: int = 40
) -> Reachability:
    """¿El índice devuelve cada vector como su propio vecino más cercano?

    Un id que no vuelve (ni otro a distancia 0, un duplicado) es un nodo
    INALCANZABLE: ninguna búsqueda lo encuentra. Solo para cosine y l2 (con
    ip, la distancia a sí mismo no es la mínima).
    """
    if target.metric == "ip":
        raise ValueError("reachability no aplica a la métrica ip")
    unreachable = []
    query = _knn_query(target, 1)
    with read_only(conn, **INDEX_ONLY, **{"hnsw.ef_search": ef_search}):
        index_name = _require_vector_index(conn, target, ids[0], 1)
        for qid in ids:
            rows = conn.execute(query, {"qid": qid}).fetchall()
            if not rows or (rows[0][0] != qid and rows[0][1] > 1e-9):
                unreachable.append(qid)
    return Reachability(len(ids), unreachable, ef_search, index_name)


# --- recall y barrido -------------------------------------------------------------------


@dataclass
class RecallResult:
    ef_search: int
    k: int
    recall: float
    index_ms: float
    exact_ms: float


def exact_neighbors(conn: psycopg.Connection, target: Target, ids: list, k: int):
    """Verdad de fondo: sin índices (sequential scan + Sort), exacto por definición."""
    truth, latencies = {}, []
    query = _knn_query(target, k + 1)
    with read_only(conn, **EXACT):
        for qid in ids:
            rows, ms = _timed(conn, query, {"qid": qid})
            truth[qid] = _neighbors(rows, qid, k)
            latencies.append(ms)
    return truth, statistics.fmean(latencies) if latencies else 0.0


def recall_at(
    conn: psycopg.Connection, target: Target, truth: dict, k: int, ef_search: int, exact_ms: float
) -> RecallResult:
    """recall@k del índice vectorial contra la verdad de fondo, con un ef_search dado."""
    recalls, latencies = [], []
    query = _knn_query(target, k + 1)
    with read_only(conn, **INDEX_ONLY, **{"hnsw.ef_search": ef_search}):
        _require_vector_index(conn, target, next(iter(truth)), k + 1)
        for qid, expected in truth.items():
            rows, ms = _timed(conn, query, {"qid": qid})
            latencies.append(ms)
            if expected:
                found = set(_neighbors(rows, qid, k))
                recalls.append(len(set(expected) & found) / len(expected))
    return RecallResult(
        ef_search=ef_search,
        k=k,
        recall=statistics.fmean(recalls) if recalls else 1.0,
        index_ms=statistics.fmean(latencies) if latencies else 0.0,
        exact_ms=exact_ms,
    )


def sweep(
    conn: psycopg.Connection, target: Target, ids: list, k: int, efs: list[int]
) -> list[RecallResult]:
    truth, exact_ms = exact_neighbors(conn, target, ids, k)
    return [recall_at(conn, target, truth, k, ef, exact_ms) for ef in efs]


def recommend(results: list[RecallResult]) -> int | None:
    """El ef_search más chico con recall a menos de RECALL_TOLERANCE del mejor (o ≥ 0,99)."""
    if not results:
        return None
    best = max(r.recall for r in results)
    threshold = min(0.99, best - RECALL_TOLERANCE)
    return next((r.ef_search for r in results if r.recall >= threshold), results[-1].ef_search)
