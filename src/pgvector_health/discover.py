"""Descubrimiento: qué columnas vectoriales hay y qué valores sugerir.

Sirve para que la interfaz proponga tabla, columna, id y métrica en lugar de
pedirle al usuario que los adivine.
"""

from dataclasses import dataclass

import psycopg

from pgvector_health.checks import VECTOR_INDEX_METHODS
from pgvector_health.target import METRICS


@dataclass
class VectorColumn:
    table: str  # esquema.tabla
    column: str
    type_name: str  # vector, halfvec, sparsevec
    dimensions: int | None
    estimated_rows: int
    primary_key: str | None
    index_metric: str | None  # métrica del índice vectorial existente, si hay
    index_name: str | None


def vector_columns(conn: psycopg.Connection) -> list[VectorColumn]:
    """Columnas de tipo vector/halfvec/sparsevec de las tablas del usuario."""
    rows = conn.execute(
        """
        SELECT n.nspname || '.' || c.relname, a.attname, t.typname,
               nullif(a.atttypmod, -1), greatest(c.reltuples, 0)::bigint,
               (SELECT pa.attname FROM pg_index pi
                JOIN pg_attribute pa ON pa.attrelid = pi.indrelid AND pa.attnum = pi.indkey[0]
                WHERE pi.indrelid = c.oid AND pi.indisprimary AND pi.indnatts = 1)
        FROM pg_attribute a
        JOIN pg_class c ON c.oid = a.attrelid AND c.relkind = 'r'
        JOIN pg_namespace n ON n.oid = c.relnamespace
        JOIN pg_type t ON t.oid = a.atttypid
        WHERE t.typname IN ('vector', 'halfvec', 'sparsevec') AND a.attnum > 0
          AND NOT a.attisdropped
          AND n.nspname NOT IN ('pg_catalog', 'information_schema')
        ORDER BY 5 DESC
        """
    ).fetchall()
    columns = []
    for table, column, type_name, dims, estimated, pk in rows:
        metric, index_name = index_metric(conn, table, column)
        columns.append(
            VectorColumn(table, column, type_name, dims, estimated, pk, metric, index_name)
        )
    return columns


def index_metric(
    conn: psycopg.Connection, table: str, column: str
) -> tuple[str | None, str | None]:
    """Métrica (cosine/l2/ip) del primer índice vectorial sobre la columna, si existe."""
    rows = conn.execute(
        """
        SELECT c.relname, opc.opcname, am.amname
        FROM pg_index i
        JOIN pg_class c ON c.oid = i.indexrelid
        JOIN pg_am am ON am.oid = c.relam
        JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0]
        JOIN pg_opclass opc ON opc.oid = i.indclass[0]
        WHERE i.indrelid = %s::regclass AND a.attname = %s
        """,
        (table, column),
    ).fetchall()
    for name, opclass, method in rows:
        if method in VECTOR_INDEX_METHODS:
            for metric, (_, suffix) in METRICS.items():
                if opclass.endswith(suffix):
                    return metric, name
    return None, None
