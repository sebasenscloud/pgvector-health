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


# --- top-K óptimo (F1) ------------------------------------------------------------------

# Tope de relevantes por consulta (umbral muy alto o grupos enormes).
MAX_RELEVANT = 10_000


@dataclass(frozen=True)
class Relevance:
    """Qué cuenta como resultado relevante para una consulta (sin etiquetas a mano).

    - mode="distance": todo vector a distancia <= threshold (búsqueda exacta).
    - mode="same": todo vector que comparte el valor de `column` con la consulta
      (por ejemplo, el mismo document_id: los otros chunks del mismo documento).
    """

    mode: str
    threshold: float | None = None
    column: str | None = None

    def __post_init__(self) -> None:
        if self.mode == "distance" and self.threshold is None:
            raise ValueError("la relevancia por distancia necesita un umbral (--threshold)")
        if self.mode == "same" and not self.column:
            raise ValueError("la relevancia por columna necesita una columna (--relevant-same)")
        if self.mode not in ("distance", "same"):
            raise ValueError(f"modo de relevancia desconocido {self.mode!r}")

    def describe(self) -> str:
        if self.mode == "distance":
            return f"distancia <= {self.threshold}"
        return f"mismo valor de {self.column}"


@dataclass
class TopKResult:
    k: int
    precision: float
    recall: float
    f1: float
    exact_f1: float  # el mismo F1 con búsqueda exacta: el techo sin pérdidas del índice


@dataclass
class TopKReport:
    relevance: str
    ef_search: int
    queries: int
    queries_without_relevant: int
    avg_relevant: float
    results: list[TopKResult]

    @property
    def best(self) -> TopKResult | None:
        """El K de mayor F1; ante empate, el más chico (menos contexto, mismo F1)."""
        if not self.results:
            return None
        return max(self.results, key=lambda r: (round(r.f1, 6), -r.k))


def f1_score(precision: float, recall: float) -> float:
    """F1 = 2 · P · R / (P + R): la media armónica castiga que una de las dos sea baja."""
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def precision_recall_at(retrieved: list, relevant: set, k: int) -> tuple[float, float]:
    """precision@k = relevantes recuperados / k; recall@k = relevantes recuperados / total."""
    hits = len(set(retrieved[:k]) & relevant)
    return hits / k, (hits / len(relevant) if relevant else 0.0)


def _relevant_ids(conn: psycopg.Connection, target: Target, qid, relevance: Relevance) -> set:
    t, pk = target.table_sql(), sql.Identifier(target.id_column)
    if relevance.mode == "same":
        group = sql.Identifier(relevance.column)
        query = sql.SQL(
            "SELECT {pk} FROM {t} WHERE {g} = (SELECT {g} FROM {t} WHERE {pk} = %(qid)s) "
            "AND {pk} <> %(qid)s LIMIT {cap}"
        ).format(pk=pk, t=t, g=group, cap=sql.Literal(MAX_RELEVANT))
        return {row[0] for row in conn.execute(query, {"qid": qid}).fetchall()}
    col, op = sql.Identifier(target.column), sql.SQL(target.operator)
    query = sql.SQL(
        "SELECT {pk} FROM {t} WHERE {pk} <> %(qid)s AND "
        "{col} {op} (SELECT {col} FROM {t} WHERE {pk} = %(qid)s) <= %(threshold)s LIMIT {cap}"
    ).format(pk=pk, t=t, col=col, op=op, cap=sql.Literal(MAX_RELEVANT))
    rows = conn.execute(query, {"qid": qid, "threshold": relevance.threshold}).fetchall()
    return {row[0] for row in rows}


def optimal_k(
    conn: psycopg.Connection,
    target: Target,
    ids: list,
    ks: list[int],
    relevance: Relevance,
    ef_search: int = 40,
) -> TopKReport:
    """El top-K que mejor equilibra precisión y recall (F1), con el índice real.

    1. Relevantes de cada consulta, con búsqueda exacta (sin índices).
    2. Top-max(K) con el índice vectorial, como lo vive la aplicación.
       ef_search se sube al menos a max(K): HNSW no devuelve más resultados que
       candidatos explora, y con K > ef_search la lista saldría recortada.
    3. Para cada K: precision@K, recall@K y F1, promediados sobre las consultas
       que tienen al menos un relevante.
    4. El mismo F1 con la búsqueda exacta (exact_f1): el techo. Si el F1 del
       índice queda muy por debajo, la pérdida es del índice, no de la elección
       de K.
    """
    if relevance.mode == "distance" and target.metric == "ip":
        raise ValueError("la relevancia por distancia no aplica a la métrica ip")
    ks = sorted(set(ks))
    max_k = ks[-1]
    effective_ef = max(ef_search, max_k)

    relevant: dict = {}
    exact: dict = {}
    query = _knn_query(target, max_k + 1)
    with read_only(conn, **EXACT):
        for qid in ids:
            relevant[qid] = _relevant_ids(conn, target, qid, relevance)
            exact[qid] = _neighbors(conn.execute(query, {"qid": qid}).fetchall(), qid, max_k)

    retrieved: dict = {}
    with read_only(conn, **INDEX_ONLY, **{"hnsw.ef_search": effective_ef}):
        _require_vector_index(conn, target, ids[0], max_k + 1)
        for qid in ids:
            rows = conn.execute(query, {"qid": qid}).fetchall()
            retrieved[qid] = _neighbors(rows, qid, max_k)

    evaluated = [qid for qid in ids if relevant[qid]]

    def mean_f1(pairs: list[tuple[float, float]]) -> float:
        return statistics.fmean(f1_score(p, r) for p, r in pairs) if pairs else 0.0

    results = []
    for k in ks:
        pairs = [precision_recall_at(retrieved[qid], relevant[qid], k) for qid in evaluated]
        exact_pairs = [precision_recall_at(exact[qid], relevant[qid], k) for qid in evaluated]
        results.append(
            TopKResult(
                k=k,
                precision=statistics.fmean(p for p, _ in pairs) if pairs else 0.0,
                recall=statistics.fmean(r for _, r in pairs) if pairs else 0.0,
                f1=mean_f1(pairs),
                exact_f1=mean_f1(exact_pairs),
            )
        )
    return TopKReport(
        relevance=relevance.describe(),
        ef_search=effective_ef,
        queries=len(ids),
        queries_without_relevant=len(ids) - len(evaluated),
        avg_relevant=statistics.fmean(len(relevant[q]) for q in evaluated) if evaluated else 0.0,
        results=results,
    )


# --- perfil de distancias (para elegir el umbral) ----------------------------------------

DISTANCE_RANKS = (1, 3, 5, 10, 20, 50)
PROFILE_K = 50  # como en la sesión 9: buscar con K=50 y sin umbral
HISTOGRAM_BIN = 0.02
MIN_PEAK_GAP = 0.10  # dos grupos tienen que estar al menos así de separados


@dataclass
class DistanceProfile:
    """Distribución de distancias de los K=50 vecinos más cercanos de cada consulta.

    Método de la sesión 9 del curso: sin umbral, mirar la distribución empírica de
    distancias. Suelen verse dos grupos: los relevantes (distancias bajas) y el
    ruido (distancias altas). El umbral va en el VALLE entre los dos.

    - ranks/median/p90: a qué distancia está el vecino n-ésimo.
    - histogram: (inicio del intervalo, cantidad) de todas las distancias.
    - suggested_threshold: el valle detectado, o None si la distribución no
      muestra dos grupos claros.

    Distancia coseno (<=>): 0 = idénticos, 1 = sin relación, 2 = opuestos.
    """

    ranks: list[int]
    median: list[float]
    p90: list[float]
    histogram: list[tuple[float, int]]
    suggested_threshold: float | None


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def histogram(distances: list[float], bin_width: float = HISTOGRAM_BIN) -> list[tuple[float, int]]:
    if not distances:
        return []
    bins = int(max(distances) / bin_width) + 1
    counts = [0] * bins
    for d in distances:
        counts[min(bins - 1, int(d / bin_width))] += 1
    return [(round(i * bin_width, 4), c) for i, c in enumerate(counts)]


def find_valley(hist: list[tuple[float, int]], min_gap: float = MIN_PEAK_GAP) -> float | None:
    """El punto más bajo entre los dos picos principales del histograma (suavizado).

    Devuelve el centro del intervalo del valle, o None si no hay dos picos
    separados al menos `min_gap` (distribución de un solo grupo).
    """
    if len(hist) < 5:
        return None
    width = hist[1][0] - hist[0][0]
    raw = [count for _, count in hist]
    smooth = [statistics.fmean(raw[max(0, i - 1) : i + 2]) for i in range(len(raw))]
    peaks = [
        i
        for i in range(len(smooth))
        if smooth[i] > 0
        and (i == 0 or smooth[i] >= smooth[i - 1])
        and (i == len(smooth) - 1 or smooth[i] >= smooth[i + 1])
    ]
    if len(peaks) < 2:
        return None
    first = max(peaks, key=lambda i: smooth[i])
    others = [i for i in peaks if abs(i - first) * width >= min_gap]
    if not others:
        return None
    second = max(others, key=lambda i: smooth[i])
    low, high = sorted((first, second))
    bottom = min(smooth[low : high + 1])
    # Si el fondo es plano (varios intervalos vacíos), el centro del fondo.
    flat = [i for i in range(low, high + 1) if smooth[i] == bottom]
    valley = flat[len(flat) // 2]
    return round(hist[valley][0] + width / 2, 3)


def distance_profile(
    conn: psycopg.Connection, target: Target, ids: list, ranks: tuple[int, ...] = DISTANCE_RANKS
) -> DistanceProfile:
    """Vecinos exactos (sin índice) de cada consulta, hasta K=50, y su distribución."""
    depth = max(max(ranks), PROFILE_K)
    query = _knn_query(target, depth + 1)
    by_rank: dict[int, list[float]] = {rank: [] for rank in ranks}
    every: list[float] = []
    with read_only(conn, **EXACT):
        for qid in ids:
            rows = [row for row in conn.execute(query, {"qid": qid}).fetchall() if row[0] != qid]
            distances = [float(row[1]) for row in rows[:depth]]
            every.extend(distances[:PROFILE_K])
            for rank in ranks:
                if len(distances) >= rank:
                    by_rank[rank].append(distances[rank - 1])
    hist = histogram(every)
    return DistanceProfile(
        ranks=list(ranks),
        median=[_quantile(by_rank[r], 0.5) for r in ranks],
        p90=[_quantile(by_rank[r], 0.9) for r in ranks],
        histogram=hist,
        suggested_threshold=find_valley(hist),
    )
