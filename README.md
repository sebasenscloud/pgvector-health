# pgvector-health

**Diagnóstico de índices vectoriales de pgvector sobre tus propios datos.**

¿Tu búsqueda semántica en Postgres devuelve lo que debería? Los benchmarks usan datasets públicos y las herramientas de evaluación de RAG miden la respuesta final, pero ninguna te dice *por qué* se degradó la búsqueda. pgvector-health lo mide directamente sobre tu tabla:

- **¿Postgres usa tu índice?** O lo ignora sin avisar (operador desalineado, planificador mal calibrado).
- **¿Hay vectores que ninguna búsqueda encuentra?** Nodos inalcanzables del grafo HNSW.
- **¿Cuánto recall real tiene tu índice?** Comparado contra la búsqueda exacta.
- **¿Qué `ef_search` conviene?** Barrido de recall contra latencia, con un valor recomendado.
- **¿Cuántos resultados conviene pedir (top-K)?** El K que mejor equilibra precisión y recall (F1), con un umbral de distancia coseno sugerido a partir de tus datos.
- **¿Cómo se comporta tu retriever con top-K + umbral?** Una grilla de K × umbral, como la sesión 9 del curso: chunks devueltos, consultas sin resultados (`low_confidence`), precisión, diversidad y latencia, incluida la trampa de poner el umbral en el `WHERE`.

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

**Chequeos** (en la terminal, el primer argumento). Qué análisis correr: `inventory`, `planner`, `reachability`, `recall`, `sweep`, `topk`, `retriever` o `all`. Están explicados en la sección 6.

### Cuántos resultados pedir: top-K óptimo (F1)

Toda búsqueda semántica tiene un **K**: cuántos resultados devuelve (el `LIMIT`, el `k` del endpoint). Con K chico se pierden resultados útiles; con K grande entra ruido que confunde al modelo. Este chequeo busca el K que mejor equilibra las dos cosas.

Para medirlo hace falta saber **qué resultados son relevantes**. Sin etiquetas a mano, se define así:

**Umbral de distancia coseno** (`--threshold`; en la interfaz, «Umbral de distancia coseno»). Un resultado es relevante si su distancia coseno a la consulta es **menor** que el umbral (estricto, como el `WHERE embedding <=> :q < :distance_threshold` del curso). La distancia coseno (operador `<=>`) va de **0** (idénticos) a **1** (sin relación) y **2** (opuestos); es `1 - similitud`. El umbral es el filtro que decide qué chunk merece entrar en el contexto del modelo.

*Cómo elegirlo* (el método de la sesión 9 del curso): buscar con K=50 **sin umbral** y mirar la distribución de las distancias. Suelen verse **dos grupos**: los relevantes, con distancias bajas, y el ruido, con distancias altas. El umbral va **en el valle entre los dos**. La herramienta hace exactamente eso: el **perfil de distancias** muestra el histograma de los 50 vecinos más cercanos de cada consulta de la muestra y marca el valle como **umbral sugerido** (en la interfaz, el botón «Calcular umbral sugerido» lo carga en el campo). *Sugerencia:* el valle detectado; si no se ve un valle claro, con embeddings de OpenAI (`text-embedding-3-small`) y consultas reales suele caer entre **0,5 y 0,7** (la interfaz arranca en 0,6).

> **Ojo con la diferencia entre la herramienta y tu aplicación.** Acá las consultas son vectores que ya están en la tabla (chunk contra chunk), y dos chunks se parecen más entre sí que una pregunta a un chunk: las distancias salen **más bajas** que con consultas reales. El umbral sugerido sirve para entender la forma de tus datos y comparar; antes de llevarlo a producción, validalo con consultas reales (el ejercicio de la sesión 9).

**Columna en común** (`--relevant-same`, alternativa al umbral). Es relevante todo vector que comparte el valor de esa columna con la consulta. Ejemplo: `document_id` = «los otros chunks del mismo documento». Útil cuando tus datos ya traen esa agrupación.

**Valores de K** (`--ks`, default `1,3,5,10,15,20,30,50`). Para cada K, sobre los resultados que devuelve **el índice** (lo que vive tu aplicación):

- **precision@K** = relevantes entre los K / K → «de lo que traje, cuánto sirve»;
- **recall@K** = relevantes entre los K / total de relevantes → «de lo que servía, cuánto traje»;
- **F1 = 2 × (precision × recall) / (precision + recall)** → la media armónica: es alta solo si las dos son altas.

La ★ marca el K con mayor F1 (ante empate, el más chico). Además, la columna **F1 exacto** repite el cálculo con la búsqueda exacta: es el techo. Si el F1 del índice queda muy por debajo, el índice está perdiendo resultados relevantes (mirá la alcanzabilidad) y no es un problema de K. *Sugerencia:* incluí el K que usa hoy tu aplicación, para compararlo con el óptimo. `ef_search` se sube como mínimo al K más grande, porque HNSW no devuelve más resultados que candidatos explora.

Dos cosas a tener en cuenta: el K óptimo **depende del umbral** (con un umbral más alto hay más relevantes y el K óptimo sube), y las consultas que no tienen ningún relevante quedan fuera del promedio (la herramienta avisa cuántas son).

### Modo retriever: K × umbral (sesión 9)

El retriever de la sesión 9 no devuelve «los K más parecidos» a secas: devuelve **los K más parecidos que además están por debajo del umbral**. K es un **techo** y el umbral decide cuántos entran de verdad: a veces K, a veces 3, a veces 0. Cero resultados no es un error: el endpoint responde `low_confidence: true` y no se llama al generador (mejor un «no sé» honesto que una estimación inventada).

Este chequeo prueba **cada combinación de K y umbral** sobre la muestra, sin forzar el planificador (como lo vive tu aplicación), y muestra cada métrica como una **tabla con filas = umbral y columnas = K**. En la interfaz, además, un gráfico por métrica: el eje horizontal es K y cada línea es un umbral.

**Valores de K** (`--retriever-ks`, default `3,5,10,20,30`, el rango de la sesión en vivo). El curso propone un K moderado y estable (10) y dejar que el umbral haga el resto: subir K por reflejo multiplica el costo del prompt (cada chunk son 200-400 tokens) y mete ruido («lost in the middle»).

**Umbrales** (`--thresholds`, default `0.5,0.6,0.7,0.8`, los del curso). Cada uno se aplica como `distancia < umbral`. *Sugerencia:* los del curso están pensados para consultas reales; como acá las consultas son chunks de la tabla (más parecidos entre sí), sumá valores cerca del umbral sugerido por el perfil de distancias para ver el efecto.

**Columna para precisión y diversidad** (`--relevant-same`, opcional, por ejemplo `document_id` o la columna de sector). Si la indicás, aparecen las métricas que comparan lo devuelto con la consulta.

Qué muestra cada tabla y cómo leerla:

| # | Métrica | Qué es | Cómo leerla |
|---|---|---|---|
| ① | **Chunks devueltos** | Cuántos entran de verdad al contexto (media) | Si es igual a K en toda la fila, ese umbral no filtra nada. Si se aplana, está descartando chunks poco parecidos. Es lo que pagás en tokens |
| ② | **low_confidence** | % de consultas con cero resultados | Información válida para el curso. Si es muy alta, el umbral es demasiado estricto o el índice pierde los vecinos cercanos (mirá la alcanzabilidad) |
| ③ | **Precisión** | De lo devuelto, qué fracción comparte la columna con la consulta (el «% del sector correcto» del curso) | El curso la prioriza sobre el recall en estimaciones. Baja cuando el umbral es laxo o K es grande |
| ④ | **F1** | `2·P·R/(P+R)`, con recall = de todos los que comparten la columna, cuántos se devolvieron | La ★ marca el mayor (ante empate, menor K y umbral más estricto). Una consulta sin resultados suma F1 = 0 |
| ⑤ | **Diversidad** | Valores distintos de la columna entre lo devuelto (media) | ~1 con K=10 = **resultados clónicos**: los diez chunks salen del mismo presupuesto y la estimación se apoya en un solo caso |
| ⑥ | **Latencia** | Mediana en ms de la búsqueda «primero los K, después el umbral» | Debería quedar en pocos milisegundos con el índice |
| ⑦ | **¿Dónde va el umbral en el SQL?** | La forma `WHERE` del curso contra la subconsulta, con el K de `--k` | Ver abajo: la forma `WHERE` puede ser cientos de veces más lenta |

> El curso aclara que no hay parámetros «óptimos» universales: lo que sirve hoy en tu corpus puede no servir en seis meses. Usá la grilla para **entender la sensibilidad** a cada palanca: si cambiás el umbral de 0,6 a 0,5, qué pasa con los chunks devueltos (el costo) y con el % de `low_confidence`.

#### La trampa del umbral en el `WHERE`

Las dos formas devuelven los K más cercanos que pasan el umbral:

```sql
-- Forma WHERE (la del curso)
SELECT id, embedding <=> :q AS distance FROM chunks
WHERE embedding <=> :q < :umbral
ORDER BY embedding <=> :q LIMIT :k;

-- Subconsulta: primero los K, después el umbral
SELECT * FROM (
  SELECT id, embedding <=> :q AS distance FROM chunks
  ORDER BY embedding <=> :q LIMIT :k
) top
WHERE distance < :umbral;
```

Pero no tardan lo mismo. Desde pgvector 0.8 existen los **iterative scans** (en pgvector 1.0 vienen activados: `hnsw.iterative_scan = strict_order`): si el `WHERE` descarta candidatos y todavía no hay K, el índice **sigue recorriendo el grafo** hasta juntar K o visitar `hnsw.max_scan_tuples` (20.000 por defecto). Justo en las consultas con pocos o ningún resultado, las de `low_confidence`, la forma `WHERE` tarda cientos de milisegundos. La subconsulta nunca mira más allá de los K del `LIMIT`.

Opciones, de la más simple a la más fina:

1. Escribir la búsqueda como **subconsulta** (mismo resultado, latencia estable).
2. `SET hnsw.iterative_scan = off;` en la conexión del retriever (el `WHERE` se vuelve un filtro sobre los candidatos de `ef_search`).
3. Bajar `hnsw.max_scan_tuples` para acotar el peor caso.

Los iterative scans sí tienen sentido cuando filtrás por **metadata** (sector, año, tipo de chunk) y querés K resultados que cumplan el filtro: ahí seguir buscando es justo lo que querés. Para el umbral de distancia, en cambio, los candidatos llegan ordenados por distancia: pasado el umbral, seguir buscando no encuentra nada mejor.

### Cómo se aplica lo que recomienda

El barrido te sugiere un `ef_search`. Para usarlo en tu aplicación:

```sql
SET hnsw.ef_search = 80;                          -- para la sesión actual
ALTER ROLE mi_usuario SET hnsw.ef_search = 80;    -- para todas las sesiones de ese usuario
```

Y si la alcanzabilidad sale mal, subir `ef_search` **no alcanza**: el problema está en cómo se construyó el grafo (ver la sección 9).

## 5. Llevar a tu solución lo que probaste

La herramienta **solo mide**: no cambia nada en tu base. Cuando encontrás un valor mejor, lo aplicás vos en tu proyecto. Cada parámetro vive en un lugar distinto, según sea de la **consulta**, del **índice** o del **servidor**:

| Lo que probaste | Tipo | Dónde suele vivir en un proyecto | Cómo se aplica |
|---|---|---|---|
| **`ef_search`** | De la consulta (por sesión) | La configuración de la conexión de tu app, o el rol de la base | `SET hnsw.ef_search = 80;` por sesión; para toda la app, en la conexión (con asyncpg: `connect_args={"server_settings": {"hnsw.ef_search": "80"}}`; con psycopg: `options="-c hnsw.ef_search=80"`) o `ALTER ROLE mi_usuario SET hnsw.ef_search = 80;` |
| **Métrica** | De la consulta **y** del índice | El código que arma la búsqueda (`<=>`, `cosine_distance`) **y** la migración o el SQL del índice (`vector_cosine_ops`) | En los dos lugares a la vez: si no coinciden, el índice se ignora sin aviso |
| **`m` y `ef_construction`** | Del índice | La migración o el script que crea el índice: `WITH (m = 16, ef_construction = 128)` | Reconstruir el índice: `CREATE INDEX` nuevo (o `REINDEX`); en producción, `CREATE INDEX CONCURRENTLY` para no bloquear escrituras |
| **`halfvec`** | Del índice **y** de la consulta | Un índice sobre `(embedding::halfvec(N))` + la consulta ordenando por esa misma expresión | Crear el índice de expresión y cambiar la consulta: un índice de expresión solo lo usan las consultas con **la misma** expresión |
| **k** (el top-K óptimo) | De la consulta | El endpoint o servicio de búsqueda (el `LIMIT`) | En tu código: el `LIMIT k` o el default del parámetro del endpoint |
| **K y umbral del retriever** (modo retriever) | De la consulta | El servicio de búsqueda y su configuración | K como `LIMIT`, umbral como filtro, y la respuesta con `low_confidence: true` cuando no queda ningún resultado |
| **Umbral de distancia coseno** | De la consulta | El servicio de búsqueda | Como filtro **después** de los K: `SELECT * FROM (... ORDER BY embedding <=> :q LIMIT :k) top WHERE distance < 0.6`. Con `WHERE embedding <=> :q < 0.6` directo funciona igual pero puede ser cientos de veces más lento (ver «Modo retriever»). Idealmente en la configuración (una variable de entorno), no fijo en el código |
| **Índice parcial por grupo** (si un `--where` salió mal) | Del índice | La migración del índice | `CREATE INDEX ... WHERE tipo = 'real'`, y la consulta con **el mismo** `WHERE` |
| **`hnsw.iterative_scan`, `hnsw.max_scan_tuples`** | De la consulta (por sesión) | Igual que `ef_search`: la configuración de la conexión o el rol | `SET hnsw.iterative_scan = off;` o `SET hnsw.max_scan_tuples = 1000;` en la conexión del retriever, si mantenés el umbral en el `WHERE` |
| **`random_page_cost`** | Del servidor | `postgresql.conf`, los flags `-c` del `docker-compose.yml` o la consola del proveedor | `ALTER SYSTEM SET random_page_cost = 1.1;` + `SELECT pg_reload_conf();` (no hace falta reiniciar), o el flag `-c random_page_cost=1.1` en Docker |
| **Memoria** (`shared_buffers`, `maintenance_work_mem`, ...) | Del servidor | Ídem | `shared_buffers` necesita reiniciar Postgres; `maintenance_work_mem` se puede subir solo para la sesión que construye el índice |

**Regla práctica:** probalo primero en una sesión (`SET ...`), medí antes y después con la **misma semilla** de muestra, y recién entonces llevalo al código o a la configuración. Los cambios de índice requieren reconstruirlo; los de `ef_search` y `random_page_cost`, no.

**Ejemplo real:** en el estimador del curso, cada uno de estos parámetros tiene su archivo y su línea (`HNSW_EF_SEARCH` y `RAG_SEARCH_PRECISION` en el `.env`, la métrica en `ChunkStore.search`, `m` y `ef_construction` en los SQL del índice, `random_page_cost` en el `docker-compose.yml`). La tabla completa está en la sección «Dónde se aplica cada parámetro» de su [README](https://github.com/sebasenscloud/estimador-cag/blob/Sesion8_pgvector_retrieval/README.md).

## 6. Cómo leer los resultados

| Sección | Qué mirar | Si sale mal |
|---|---|---|
| **Recomendaciones** | Lo primero. Rojo = alerta, amarillo = atención, verde = bien | Cada alerta dice qué hacer |
| **Planificador** | «Usa el índice ...» | Si dice «No usa ningún índice vectorial», cada búsqueda recorre la tabla entera: revisá la métrica y `random_page_cost` |
| **Alcanzabilidad** | % de alcanzables (ideal: ~100%) | Vectores que **ninguna búsqueda devuelve**, aunque sean el mejor resultado. Subir `ef_search` no lo arregla: es el grafo |
| **Barrido de ef_search** | La fila con ★ | Si el recall del ★ es bajo (menos de 0,95), el problema no es `ef_search` |
| **Inventario** | Tamaños, `scans`, operator class | `scans = 0` en un índice vectorial que ya recibió búsquedas = no se está usando |
| **Perfil de distancias** | El histograma y el umbral sugerido (el valle) | Si no hay valle, tus datos no separan bien relevantes de ruido: elegí el umbral a mano y validalo con consultas reales |
| **Modo retriever** | Primero la alerta de latencia (⑦); después cómo bajan los chunks devueltos (①) y sube el `low_confidence` (②) al bajar el umbral | Diversidad ~1 = resultados clónicos. Un umbral que no filtra nada en ninguna fila = probá valores más bajos |
| **Top-K óptimo** | El K con ★ y su F1 | Si el F1 exacto es mucho mayor que el del índice, el índice pierde relevantes. Si los dos son bajos, el umbral no separa bien |

Los chequeos:

| Chequeo | Qué responde | Cómo lo mide |
|---|---|---|
| `inventory` | ¿Qué índices hay y cómo está configurada la base? | Lee el catálogo de Postgres: tamaños, uso (`scans`), operator class, tabla contra TOAST |
| `planner` | ¿Una búsqueda normal usa el índice vectorial? | `EXPLAIN` de una búsqueda sin forzar nada |
| `reachability` | ¿Hay vectores que ninguna búsqueda encuentra? | Busca cada vector con **su propio vector**: debería volver él mismo, a distancia 0 |
| `recall` | ¿Cuántos vecinos verdaderos devuelve el índice? | recall@k contra la búsqueda exacta, con un `ef_search` |
| `sweep` | ¿Qué `ef_search` conviene? | El chequeo `recall` repetido para cada valor de la lista |
| `retriever` | ¿Cómo se comporta el retriever del curso (top-K + umbral)? | La búsqueda real para cada combinación de K y umbral: chunks devueltos, `low_confidence`, precisión, F1, diversidad y latencia de las dos formas del SQL |
| `topk` | ¿Cuántos resultados conviene pedir? | Perfil de distancias (umbral sugerido) + precision@K, recall@K y F1 para cada K, con el índice y con la búsqueda exacta |

**Glosario rápido**
- **recall@k:** de los k resultados exactos, cuántos devuelve el índice. 1,0 es perfecto.
- **Latencia:** cuánto tarda la búsqueda en la base, en milisegundos (sin contar la red ni tu aplicación).
- **Operator class:** el «modo» del índice (`vector_cosine_ops`, etc.). Tiene que coincidir con el operador de tus consultas.
- **TOAST:** donde Postgres guarda los valores grandes (como los vectores), fuera de la tabla principal.
- **Distancia coseno:** `1 - similitud` entre dos vectores; 0 = idénticos, 1 = sin relación, 2 = opuestos.
- **precision@K:** de los K resultados, cuántos son relevantes.
- **F1:** `2 × P × R / (P + R)`, el equilibrio entre precisión y recall.
- **`random_page_cost`:** cuánto cree Postgres que cuesta una lectura «al azar», como las de un índice. El default (4) es para discos mecánicos; en SSD se usa ~1,1.

## 7. Desde la terminal

```bash
pgvector-health all --dsn postgresql://usuario:clave@host:5432/base --table chunks
pgvector-health sweep --table chunks --where "tipo = 'real'" --sample 300 --k 5
pgvector-health topk --table chunks                           # perfil de distancias: umbral sugerido
pgvector-health topk --table chunks --threshold 0.6 --ks 1,3,5,10,20
pgvector-health topk --table chunks --relevant-same document_id
pgvector-health retriever --table chunks --relevant-same document_id            # grilla del curso
pgvector-health retriever --table chunks --thresholds 0.2,0.3,0.5 --retriever-ks 3,10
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
| `--ks` | `1,3,5,10,15,20,30,50` | Valores de K para `topk` |
| `--threshold` | (ninguno) | `topk`: distancia coseno máxima para que un resultado sea relevante. Sin él, `topk` muestra el perfil de distancias y el umbral sugerido |
| `--relevant-same` | (ninguno) | `topk`: relevante = comparte el valor de esta columna (alternativa a `--threshold`). `retriever`: columna para precisión, F1 y diversidad |
| `--retriever-ks` | `3,5,10,20,30` | `retriever`: valores de K (el techo del `LIMIT`) |
| `--thresholds` | `0.5,0.6,0.7,0.8` | `retriever`: umbrales de distancia coseno a probar |
| `--json` | | Salida en JSON |

## 8. Cuánto tarda y qué carga genera

Cada vector de la muestra corre **una búsqueda exacta** (recorre toda la tabla) más una con el índice por cada `ef_search` del barrido. Con 30.000 vectores de 1536 dimensiones, una búsqueda exacta tarda ~150-200 ms: una muestra de 100 lleva unos 20 segundos. El modo retriever hace una sola búsqueda por consulta para la grilla, pero mide la latencia de la forma `WHERE` sobre 10 consultas por umbral: si esa forma es lenta (hasta ~1 s por consulta), suma unos segundos por umbral. En tablas grandes, empezá con una muestra chica y **no lo corras en el pico de uso de una base de producción**.

## 9. Qué detecta, en detalle

- **El planificador ignora el índice.** Los vectores grandes (por ejemplo, 1536 dimensiones ≈ 6 KB) se guardan en TOAST, fuera de la tabla principal. El planificador estima el sequential scan sobre la tabla chica, lo cree barato y, con `random_page_cost = 4`, no usa el índice. En SSD se usa ~1,1.
- **Operador desalineado.** Un índice `vector_cosine_ops` solo sirve consultas con `<=>`. Con `<->`, Postgres recorre la tabla entera sin ningún error.
- **Nodos inalcanzables.** HNSW poda conexiones al construir el grafo. Con datos de distribución muy desigual (por ejemplo, un bloque denso de casi duplicados junto a una minoría distinta), algunos nodos quedan sin conexiones que lleguen a ellos y ninguna búsqueda los devuelve. Opciones: quitar casi duplicados, reconstruir el índice con más `m` y `ef_construction` (ayuda poco si la distribución es muy desigual) o un índice parcial por grupo (`CREATE INDEX ... WHERE tipo = 'real'`) para la minoría que importa.
- **`ef_search` mal calibrado.** El recall se satura y la latencia sigue creciendo: el barrido marca el valor más chico pasado el codo.
- **Umbral en el `WHERE` con iterative scans.** Con pgvector 1.0, una búsqueda con el umbral en el `WHERE` que no junta K resultados recorre hasta 20.000 candidatos: 300-700 ms en vez de 2 ms, justo en las consultas de `low_confidence`. El modo retriever lo mide y propone la subconsulta.
- **Resultados clónicos.** Los K resultados salen del mismo documento: la diversidad del modo retriever lo muestra.
- **K mal elegido.** Un K fijo «por las dudas» (10, 20) trae ruido cuando cada consulta tiene pocos relevantes; uno muy chico los pierde. El F1 marca el equilibrio, y la comparación contra la búsqueda exacta separa «K mal elegido» de «índice que pierde resultados».

### El caso que la motivó

Sobre una tabla de 30.060 chunks (60 reales y 30.000 sintéticos casi duplicados), en el estimador de presupuestos del curso de AI Engineering de LIDR:

- el índice HNSW recién creado no se usaba (`scans = 0`): 238 MB de vectores en TOAST contra 11 MB de tabla; con `random_page_cost = 1.1` pasó a usarse (~141 ms → ~3,6 ms);
- **39 de los 60 chunks reales eran inalcanzables** (20 aun con `ef_search = 1000`), incluido el mejor resultado de una consulta;
- el recall@5 de los chunks reales iba de 0,43 a 0,68, mientras que una muestra al azar (casi toda sintética) daba 0,99: el problema solo aparecía midiendo el grupo correcto;
- con el umbral sugerido por el valle (0,19 entre chunks), el top-K óptimo era K=2-3 con F1 0,31 por el índice contra 0,87-0,90 con la búsqueda exacta: la diferencia era culpa de los nodos inalcanzables, no del K;
- en el modo retriever, con umbral < 0,3 y K=10, la forma `WHERE` del curso tardaba ~300-680 ms de mediana (hasta 1 s) contra ~2-5 ms de la subconsulta: los iterative scans de pgvector 1.0 recorrían 20.000 candidatos en cada consulta sin resultados suficientes.

## 10. Problemas frecuentes

| Síntoma | Causa y solución |
|---|---|
| «No pude conectar» | Revisá host, puerto, usuario y clave. En la nube, que tu IP esté permitida y, si lo exige el proveedor, agregá `?sslmode=require` al DSN |
| «La muestra quedó vacía» | La tabla, la columna o el filtro no devuelven filas con vector |
| «No se pudo medir el índice» | La métrica elegida no coincide con la operator class del índice, o el índice es sobre una expresión (por ejemplo, `embedding::halfvec`); probá con la métrica que detecta la interfaz |
| `relation ... does not exist` | Escribí la tabla como `esquema.tabla` si no está en `public` |
| No aparece ninguna columna vectorial | La extensión pgvector no está instalada en esa base, o tu usuario no ve la tabla |

## 11. Para desarrollar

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
