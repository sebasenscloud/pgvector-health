"""Qué se mide: tabla, columnas y métrica de distancia.

La métrica define el operador de las consultas y las operator classes con las
que un índice puede servirlas. Si el operador de la consulta no coincide con
la operator class del índice, Postgres ignora el índice sin avisar.
"""

from dataclasses import dataclass

from psycopg import sql

# métrica → (operador, sufijo de la operator class de pgvector)
METRICS: dict[str, tuple[str, str]] = {
    "cosine": ("<=>", "cosine_ops"),
    "l2": ("<->", "l2_ops"),
    "ip": ("<#>", "ip_ops"),
}


@dataclass(frozen=True)
class Target:
    table: str
    column: str = "embedding"
    id_column: str = "id"
    metric: str = "cosine"
    where: str | None = None  # filtro SQL opcional para la muestra (lo escribe quien opera)

    def __post_init__(self) -> None:
        if self.metric not in METRICS:
            raise ValueError(f"métrica desconocida {self.metric!r}; usá {sorted(METRICS)}")

    @property
    def operator(self) -> str:
        return METRICS[self.metric][0]

    @property
    def opclass_suffix(self) -> str:
        return METRICS[self.metric][1]

    def table_sql(self) -> sql.Composable:
        # "schema.tabla" o "tabla"
        return sql.Identifier(*self.table.split("."))

    def where_sql(self) -> sql.Composable:
        return sql.SQL("WHERE {}").format(sql.SQL(self.where)) if self.where else sql.SQL("")

    def opclass_matches(self, opclass: str) -> bool:
        """¿La operator class sirve esta métrica? (vector_, halfvec_, sparsevec_...)"""
        return opclass.endswith(self.opclass_suffix)
