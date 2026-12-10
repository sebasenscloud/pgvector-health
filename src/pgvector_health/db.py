"""Conexión a Postgres, compartida por la CLI y la interfaz."""

import psycopg


def normalize_dsn(dsn: str) -> str:
    """postgresql+asyncpg://... → postgresql://... (psycopg no entiende el driver)."""
    scheme, sep, rest = dsn.partition("://")
    return f"{scheme.split('+')[0]}{sep}{rest}" if sep else dsn


def connect(dsn: str) -> psycopg.Connection:
    """prepare_threshold=None: sin sentencias preparadas. Si no, psycopg prepara la
    consulta k-NN después de 5 ejecuciones y Postgres reutiliza su plan aunque
    cambien los SET LOCAL: el modo "índice" heredaba el plan exacto (seq scan)."""
    return psycopg.connect(normalize_dsn(dsn), prepare_threshold=None, connect_timeout=10)
