# pgvector-health

Salud de índices vectoriales de **pgvector** sobre **tus propios datos**.

Los benchmarks de bases vectoriales usan datasets públicos, y las herramientas de evaluación de RAG miden la respuesta final. Ninguna te dice *por qué* tu búsqueda se degradó: un índice que el planificador ignora, un operador que no coincide con la operator class, nodos del grafo HNSW que ninguna búsqueda alcanza o un `ef_search` mal calibrado para tu distribución. Esta herramienta mide eso, directamente sobre tu tabla.

- **Solo lee.** Todo corre en transacciones `READ ONLY`; los `SET LOCAL` (forzar o prohibir el índice, `ef_search`) mueren con la transacción.
- **Sin embeddings ni API keys.** Usa como consultas una muestra de vectores que ya están en la tabla.
- **Genérica.** Cualquier tabla y columna de pgvector, con métrica coseno, L2 o producto interno.

## Instalación rápida (sin clonar)

Con [uv](https://docs.astral.sh/uv/) instalado:

```bash
uv tool install "pgvector-health[ui] @ git+https://github.com/sebasenscloud/pgvector-health"
pgvector-health-ui                                   # interfaz web en http://localhost:8501
pgvector-health all --dsn postgresql://... --table chunks   # o desde la terminal
```

## Instalación y uso (desde el repo)

Con la interfaz web (recomendado para empezar):

```bash
uv sync --extra ui
uv run pgvector-health-ui        # abre http://localhost:8501
```

1. Pegás el DSN y la herramienta **detecta las columnas vectoriales** de la base (tabla, dimensiones, clave primaria y la métrica del índice existente).
2. Revisás los parámetros: cada campo es editable, tiene su explicación (ⓘ) y un **valor sugerido**.
3. «Analizar» muestra el inventario, el plan, la alcanzabilidad, el barrido de `ef_search` con gráficos y **recomendaciones** concretas.

La interfaz corre en tu máquina y escucha solo en `localhost`: la base nunca se expone a internet y el DSN no se guarda.

Desde la terminal:

```bash
uv sync
uv run pgvector-health all --dsn postgresql://usuario:clave@host:5432/base --table chunks
uv run pgvector-health sweep --table chunks --where "tipo = 'real'" --sample 300 --k 5 --json
```

| Chequeo | Qué responde |
|---|---|
| `inventory` | Índices (método, tamaño, `idx_scan`, operator class), tabla contra TOAST, configuración relevante y alertas |
| `planner` | ¿Una búsqueda k-NN usa el índice vectorial **sin forzarlo**? |
| `reachability` | ¿Cada vector de la muestra se encuentra a sí mismo por el índice? Los que no, son **nodos inalcanzables** |
| `recall` | recall@k del índice contra búsqueda exacta (sequential scan forzado), con un `ef_search` |
| `sweep` | recall y latencia para varios `ef_search`, con el valor recomendado (★) |
| `all` | Todo lo anterior |

Opciones: `--table` (o `esquema.tabla`), `--column` (`embedding`), `--id-column` (`id`), `--metric` (`cosine`, `l2`, `ip`), `--where` (filtro SQL para la muestra), `--sample` (100), `--seed`, `--k` (10), `--ef` (40), `--efs` (`10,20,40,80,120,200`) y `--json`. El DSN también se toma de `PGVH_DSN` o `DATABASE_URL`, y acepta URLs de SQLAlchemy (`postgresql+asyncpg://...`).

## Qué detecta, y por qué importa

- **El planificador ignora el índice.** Los vectores grandes (por ejemplo, 1536 dimensiones ≈ 6 KB) se guardan en TOAST, fuera de la tabla principal. El planificador estima el sequential scan sobre la tabla chica y lo cree barato; con `random_page_cost = 4` (el valor para discos mecánicos) elige no usar el índice. En SSD se usa ~1,1.
- **Operador desalineado.** Un índice `vector_cosine_ops` solo sirve consultas con `<=>`. Con `<->`, Postgres hace sequential scan sin ningún error. Se delata con `idx_scan = 0`.
- **Nodos inalcanzables.** HNSW poda conexiones al construir el grafo; con datos de distribución muy desigual (por ejemplo, un bloque denso de casi duplicados junto a una minoría distinta), algunos nodos quedan sin aristas de entrada y ninguna búsqueda los devuelve, aunque sean el mejor resultado. Subir `ef_search` no lo arregla.
- **`ef_search` mal calibrado.** El recall se satura y la latencia sigue creciendo: el barrido marca el valor más chico pasado el codo.

## Cómo elegir la muestra

Una muestra al azar refleja a la **mayoría** de la tabla. Si tenés segmentos muy distintos (documentos reales y de prueba, varios clientes, tipos de documento), medí cada uno con `--where`: un índice puede andar perfecto para la mayoría y muy mal para una minoría. En el caso de abajo, la muestra al azar daba recall 0,99 y la de los documentos reales, 0,43.

## El caso que la motivó

Sobre una tabla de 30.060 chunks (60 reales y 30.000 sintéticos casi duplicados, generados con 5 plantillas), en el estimador de presupuestos del curso de AI Engineering:

- el índice HNSW recién creado no se usaba (`idx_scan = 0`): los vectores ocupaban 238 MB de TOAST contra 11 MB de tabla, y con `random_page_cost = 1.1` pasó a usarse (~141 ms → ~3,6 ms);
- **39 de los 60 chunks reales eran inalcanzables** (20 aun con `ef_search = 1000`), incluido el mejor resultado de una consulta;
- el recall@5 de los chunks reales iba de 0,43 a 0,68 con `ef_search` de 10 a 400, mientras que una muestra al azar (casi toda sintética) daba 0,99: el problema solo aparecía midiendo el segmento correcto.

## Trampas que la herramienta evita (y que conviene conocer)

- **Forzar el índice no es solo `enable_seqscan = off`.** Con eso, Postgres puede recorrer otro índice (la clave primaria) y ordenar: una búsqueda exacta disfrazada, que da recall 1,0 falso. Por eso también se prohíbe el `Sort` y se verifica con `EXPLAIN` que el plan usa el índice vectorial antes de medir.
- **Los planes cacheados.** Con sentencias preparadas (psycopg las activa sola tras 5 ejecuciones), Postgres reutiliza el plan aunque cambien los `SET LOCAL`: la medición «con índice» heredaba el plan exacto. La conexión se abre con `prepare_threshold=None`.
- **Filtrar el propio vector con `WHERE id <> ...`** también invita a recorrer otro índice: se piden k+1 vecinos y se descarta el propio en Python.

## Desarrollo

```bash
uv run pytest            # unitarios; los de integración necesitan PGVH_TEST_DSN
PGVH_TEST_DSN=postgresql://... uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Los tests de integración crean una tabla temporal con vectores aleatorios en la base de `PGVH_TEST_DSN` (que necesita la extensión `vector`) y la borran al terminar.
