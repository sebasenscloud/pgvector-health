# pgvector-health

**Diagnóstico de índices vectoriales de pgvector sobre tus propios datos.**

¿Tu búsqueda semántica en Postgres devuelve lo que debería? Los benchmarks usan datasets públicos y las herramientas de evaluación de RAG miden la respuesta final, pero ninguna te dice *por qué* se degradó la búsqueda. pgvector-health lo mide directamente sobre tu tabla:

- **¿Postgres usa tu índice?** O lo ignora sin avisar (operador desalineado, planificador mal calibrado).
- **¿Hay vectores que ninguna búsqueda encuentra?** Nodos inalcanzables del grafo HNSW.
- **¿Cuánto recall real tiene tu índice?** Comparado contra la búsqueda exacta.
- **¿Qué `ef_search` conviene?** Barrido de recall contra latencia, con un valor recomendado.

Todo con **recomendaciones concretas** de qué hacer.

> **Es segura para usar sobre tus datos:** solo lee (transacciones `READ ONLY`), no crea ni borra nada, no necesita embeddings ni API keys y corre en tu máquina. La interfaz escucha solo en `localhost` y no guarda tu cadena de conexión.

---

## 1. Requisitos

- **Python 3.11 o más** y **[uv](https://docs.astral.sh/uv/getting-started/installation/)** (instalador de paquetes de Python):
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh      # macOS / Linux
  ```
- **Un Postgres con la extensión pgvector** y una tabla con una columna `vector` (o `halfvec`). Puede ser local (Docker), en la nube (Supabase, Neon, RDS...) o el del curso.
- Un **usuario con permiso de lectura** sobre esa tabla. No hace falta ser administrador.

## 2. Instalación

**Opción A, recomendada: instalar como herramienta** (sin clonar nada):

```bash
uv tool install "pgvector-health[ui] @ git+https://github.com/sebasenscloud/pgvector-health"
```

Eso deja disponibles dos comandos: `pgvector-health-ui` (interfaz web) y `pgvector-health` (terminal). Para actualizar más adelante: `uv tool upgrade pgvector-health`.

**Opción B: clonar el repo** (si querés ver o modificar el código):

```bash
git clone https://github.com/sebasenscloud/pgvector-health.git
cd pgvector-health
uv sync --extra ui
uv run pgvector-health-ui
```

Sin uv también funciona: `pip install "pgvector-health[ui] @ git+https://github.com/sebasenscloud/pgvector-health"`.

## 3. Tu primer análisis, con la interfaz

```bash
pgvector-health-ui
```

Abrí **http://localhost:8501** en el navegador.

1. **Conexión (barra lateral).** Pegá tu cadena de conexión (DSN) y tocá «Conectar y detectar columnas vectoriales». Ejemplos:
   - Docker local: `postgresql://usuario:clave@localhost:5432/base`
   - URL de SQLAlchemy del proyecto: `postgresql+asyncpg://...` (también se acepta)
   - Nube: la cadena que te da el proveedor (en Supabase, *Project Settings → Database*).
2. **Elegí la columna.** La herramienta detecta las columnas vectoriales y completa sola la **tabla**, la **columna**, la **columna id** y la **métrica** del índice existente.
3. **Revisá los parámetros.** Cada campo tiene su explicación (ⓘ) y un valor sugerido. Para empezar, dejá los sugeridos (la sección 4 explica cada uno en detalle).
4. **«Analizar».** En unos segundos tenés las recomendaciones, el inventario, el plan, la alcanzabilidad y el barrido de `ef_search` con gráficos.

## 4. Qué hace cada parámetro

Antes de los parámetros, la idea de fondo. Un índice HNSW es un **grafo**: cada vector es un nodo conectado con sus vecinos parecidos, y buscar es **saltar por ese grafo** hacia la zona de la consulta. Es mucho más rápido que comparar contra toda la tabla, pero es **aproximado**: puede perderse vecinos. Para medir cuánto se pierde, la herramienta hace esto con cada vector de la muestra:

1. busca sus vecinos **exactos**, recorriendo toda la tabla (la verdad de fondo);
2. busca sus vecinos **con el índice**;
3. compara las dos listas.

Como consulta usa **un vector que ya está en la tabla** («¿quiénes se parecen a este?»): por eso no necesita embeddings ni API keys.

### Qué medir

**Tabla, columna del vector y columna id.** Dónde están los vectores y cómo se identifica cada fila. La interfaz los detecta sola; en la terminal, `--table`, `--column` y `--id-column`. La columna id tiene que ser única: con ella se arma la muestra y se comparan las listas de resultados.

**Métrica** (`--metric`: `cosine`, `l2` o `ip`). La forma de medir la distancia entre vectores:

| Métrica | Operador en SQL | Operator class del índice | Cuándo |
|---|---|---|---|
| `cosine` | `<=>` | `vector_cosine_ops` | Lo más común en embeddings de texto (OpenAI, etc.) |
| `l2` | `<->` | `vector_l2_ops` | Distancia euclidiana |
| `ip` | `<#>` | `vector_ip_ops` | Producto interno (vectores normalizados) |

Tiene que ser **la misma que usa tu índice**: un índice de coseno no sirve consultas L2 y Postgres lo ignora sin avisar. *Sugerencia:* la que detecta la interfaz; si dudás, `cosine`.

**Filtro de la muestra** (`--where`, opcional). Una condición SQL que restringe **de dónde se toman los vectores de prueba**, por ejemplo `tipo = 'real'` o `cliente_id = 42`. No cambia el índice ni la búsqueda: solo **qué grupo estás evaluando**. Una muestra al azar refleja a la **mayoría** de la tabla; si tenés grupos muy distintos (documentos reales y de prueba, varios clientes, tipos de documento), el índice puede andar bien para la mayoría y mal para una minoría, y solo lo ves filtrando. *Sugerencia:* primero sin filtro; después, un análisis por cada grupo importante.

### Cuánto medir

**Tamaño de la muestra** (`--sample`, default 100). Cuántos vectores se usan como consultas de prueba. Más muestra, resultados más confiables, pero más tiempo: cada uno corre una búsqueda exacta (que recorre toda la tabla) más una con el índice por cada `ef_search`. *Sugerencia:* 100 para explorar, 300-500 para tomar una decisión.

**k** (`--k`, default 10). Cuántos vecinos se piden en cada búsqueda. El recall se mide como **recall@k**: de los k vecinos exactos, cuántos devuelve el índice (1,0 = todos). Un k más grande es una exigencia más dura. *Sugerencia:* **el mismo k que usa tu aplicación** (si tu RAG trae 5 chunks, usá 5), así medís exactamente lo que vive tu usuario.

**Semilla** (`--seed`, default 0.42). Fija qué vectores entran en la muestra al azar: **misma semilla, misma muestra**. Sirve para comparar **antes y después** de un cambio (recrear el índice, cambiar un parámetro) sobre los mismos vectores. Cambiala si querés otra muestra.

### Cómo buscar

**ef_search** (`--ef`, default 40, el de pgvector). Cuántos **candidatos** explora el índice en cada búsqueda mientras salta por el grafo. Con pocos candidatos va rápido, pero puede quedarse con un vecino «bueno» y no con el mejor; con más, encuentra más vecinos verdaderos (más recall) y tarda más. Se usa en el chequeo de alcanzabilidad y en el de recall. *Sugerencia:* el valor que usa tu aplicación (si no lo cambiaste, 40).

**Valores para el barrido** (`--efs`, default `10,20,40,80,120,200`). La lista de `ef_search` que se prueban uno por uno, midiendo recall y latencia en cada uno. Lo típico: el recall sube rápido y después **se aplana** (ya encontró casi todo), mientras la latencia **sigue subiendo**. La ★ marca el valor más chico pasado ese «codo»: el mejor equilibrio. *Sugerencia:* el rango por defecto; si el recall no se aplana, agregá valores más altos (400, 800, 1000, el máximo de pgvector).

**Chequeos** (en la terminal, el primer argumento). Qué análisis correr: `inventory`, `planner`, `reachability`, `recall`, `sweep` o `all`. Están explicados en la sección 5.

### Cómo se aplica lo que recomienda

El barrido te sugiere un `ef_search`. Para usarlo en tu aplicación:

```sql
SET hnsw.ef_search = 80;                          -- para la sesión actual
ALTER ROLE mi_usuario SET hnsw.ef_search = 80;    -- para todas las sesiones de ese usuario
```

Y si la alcanzabilidad sale mal, subir `ef_search` **no alcanza**: el problema está en cómo se construyó el grafo (ver la sección 8).

## 5. Cómo leer los resultados

| Sección | Qué mirar | Si sale mal |
|---|---|---|
| **Recomendaciones** | Lo primero. Rojo = alerta, amarillo = atención, verde = bien | Cada alerta dice qué hacer |
| **Planificador** | «Usa el índice ...» | Si dice «No usa ningún índice vectorial», cada búsqueda recorre la tabla entera: revisá la métrica y `random_page_cost` |
| **Alcanzabilidad** | % de alcanzables (ideal: ~100%) | Vectores que **ninguna búsqueda devuelve**, aunque sean el mejor resultado. Subir `ef_search` no lo arregla: es el grafo |
| **Barrido de ef_search** | La fila con ★ | Si el recall del ★ es bajo (menos de 0,95), el problema no es `ef_search` |
| **Inventario** | Tamaños, `scans`, operator class | `scans = 0` en un índice vectorial que ya recibió búsquedas = no se está usando |

Los chequeos:

| Chequeo | Qué responde | Cómo lo mide |
|---|---|---|
| `inventory` | ¿Qué índices hay y cómo está configurada la base? | Lee el catálogo de Postgres: tamaños, uso (`scans`), operator class, tabla contra TOAST |
| `planner` | ¿Una búsqueda normal usa el índice vectorial? | `EXPLAIN` de una búsqueda sin forzar nada |
| `reachability` | ¿Hay vectores que ninguna búsqueda encuentra? | Busca cada vector con **su propio vector**: debería volver él mismo, a distancia 0 |
| `recall` | ¿Cuántos vecinos verdaderos devuelve el índice? | recall@k contra la búsqueda exacta, con un `ef_search` |
| `sweep` | ¿Qué `ef_search` conviene? | El chequeo `recall` repetido para cada valor de la lista |

**Glosario rápido**
- **recall@k:** de los k resultados exactos, cuántos devuelve el índice. 1,0 es perfecto.
- **Latencia:** cuánto tarda la búsqueda en la base, en milisegundos (sin contar la red ni tu aplicación).
- **Operator class:** el «modo» del índice (`vector_cosine_ops`, etc.). Tiene que coincidir con el operador de tus consultas.
- **TOAST:** donde Postgres guarda los valores grandes (como los vectores), fuera de la tabla principal.
- **`random_page_cost`:** cuánto cree Postgres que cuesta una lectura «al azar», como las de un índice. El default (4) es para discos mecánicos; en SSD se usa ~1,1.

## 6. Desde la terminal

```bash
pgvector-health all --dsn postgresql://usuario:clave@host:5432/base --table chunks
pgvector-health sweep --table chunks --where "tipo = 'real'" --sample 300 --k 5
pgvector-health all --table chunks --json > reporte.json      # para guardar o automatizar
```

El DSN también se toma de las variables `PGVH_DSN` o `DATABASE_URL`.

| Opción | Default | Resumen (detalle en la sección 4) |
|---|---|---|
| `--table` | (obligatoria) | Tabla, o `esquema.tabla` |
| `--column` | `embedding` | Columna del vector |
| `--id-column` | `id` | Identificador único de cada fila |
| `--metric` | `cosine` | `cosine`, `l2` o `ip`: la de tu índice |
| `--where` | (ninguno) | Analizar un grupo de la tabla |
| `--sample` | 100 | Vectores usados como consultas de prueba |
| `--seed` | 0.42 | Misma semilla, misma muestra |
| `--k` | 10 | Vecinos por búsqueda (recall@k) |
| `--ef` | 40 | `ef_search` para `reachability` y `recall` |
| `--efs` | `10,20,40,80,120,200` | Valores de `ef_search` para `sweep` |
| `--json` | | Salida en JSON |

## 7. Cuánto tarda y qué carga genera

Cada vector de la muestra corre **una búsqueda exacta** (recorre toda la tabla) más una con el índice por cada `ef_search` del barrido. Con 30.000 vectores de 1536 dimensiones, una búsqueda exacta tarda ~150-200 ms: una muestra de 100 lleva unos 20 segundos. En tablas grandes, empezá con una muestra chica y **no lo corras en el pico de uso de una base de producción**.

## 8. Qué detecta, en detalle

- **El planificador ignora el índice.** Los vectores grandes (por ejemplo, 1536 dimensiones ≈ 6 KB) se guardan en TOAST, fuera de la tabla principal. El planificador estima el sequential scan sobre la tabla chica, lo cree barato y, con `random_page_cost = 4`, no usa el índice. En SSD se usa ~1,1.
- **Operador desalineado.** Un índice `vector_cosine_ops` solo sirve consultas con `<=>`. Con `<->`, Postgres recorre la tabla entera sin ningún error.
- **Nodos inalcanzables.** HNSW poda conexiones al construir el grafo. Con datos de distribución muy desigual (por ejemplo, un bloque denso de casi duplicados junto a una minoría distinta), algunos nodos quedan sin conexiones que lleguen a ellos y ninguna búsqueda los devuelve. Opciones: quitar casi duplicados, reconstruir el índice con más `m` y `ef_construction` (ayuda poco si la distribución es muy desigual) o un índice parcial por grupo (`CREATE INDEX ... WHERE tipo = 'real'`) para la minoría que importa.
- **`ef_search` mal calibrado.** El recall se satura y la latencia sigue creciendo: el barrido marca el valor más chico pasado el codo.

### El caso que la motivó

Sobre una tabla de 30.060 chunks (60 reales y 30.000 sintéticos casi duplicados), en el estimador de presupuestos del curso de AI Engineering de LIDR:

- el índice HNSW recién creado no se usaba (`scans = 0`): 238 MB de vectores en TOAST contra 11 MB de tabla; con `random_page_cost = 1.1` pasó a usarse (~141 ms → ~3,6 ms);
- **39 de los 60 chunks reales eran inalcanzables** (20 aun con `ef_search = 1000`), incluido el mejor resultado de una consulta;
- el recall@5 de los chunks reales iba de 0,43 a 0,68, mientras que una muestra al azar (casi toda sintética) daba 0,99: el problema solo aparecía midiendo el grupo correcto.

## 9. Problemas frecuentes

| Síntoma | Causa y solución |
|---|---|
| «No pude conectar» | Revisá host, puerto, usuario y clave. En la nube, que tu IP esté permitida y, si lo exige el proveedor, agregá `?sslmode=require` al DSN |
| «La muestra quedó vacía» | La tabla, la columna o el filtro no devuelven filas con vector |
| «No se pudo medir el índice» | La métrica elegida no coincide con la operator class del índice, o el índice es sobre una expresión (por ejemplo, `embedding::halfvec`); probá con la métrica que detecta la interfaz |
| `relation ... does not exist` | Escribí la tabla como `esquema.tabla` si no está en `public` |
| No aparece ninguna columna vectorial | La extensión pgvector no está instalada en esa base, o tu usuario no ve la tabla |

## 10. Para desarrollar

```bash
git clone https://github.com/sebasenscloud/pgvector-health.git && cd pgvector-health
uv sync --extra ui
uv run pytest                                   # unitarios
PGVH_TEST_DSN=postgresql://... uv run pytest    # + integración (crea y borra un esquema pgvh_test)
uv run ruff check . && uv run ruff format --check .
```

Trampas que la herramienta evita al medir, por si extendés el código:

- **Forzar el índice no es solo `enable_seqscan = off`:** Postgres puede recorrer la clave primaria y ordenar (una búsqueda exacta disfrazada, con recall 1,0 falso). Por eso también se prohíbe el `Sort` y se verifica con `EXPLAIN` que el plan usa el índice vectorial.
- **Planes cacheados:** con sentencias preparadas, Postgres reutiliza el plan aunque cambien los `SET LOCAL`. La conexión se abre con `prepare_threshold=None`.
- **`WHERE id <> ...`** también invita a recorrer otro índice: se piden k+1 vecinos y se descarta el propio en Python.

## Licencia

MIT. Ver [LICENSE](LICENSE).
