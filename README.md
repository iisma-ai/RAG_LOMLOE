# Asistente Jurídico RAG — Normativa Educativa Española

## Qué es este proyecto

Un asistente que responde preguntas sobre normativa educativa española citando siempre la norma y el artículo exacto de los que procede la información, y que reconoce explícitamente cuándo no tiene evidencia suficiente para responder en vez de inventar. Es la respuesta al reto de construir un RAG jurídico sobre el BOE con trazabilidad de fuentes y control de alucinaciones (ver `enunciado.md`).

El corpus indexado combina, a propósito, tres normas con distinto nivel de detalle sobre el mismo dominio (convivencia escolar y disciplina):

- **Ley Orgánica 3/2020 (LOMLOE)** — marco estatal de educación. Fija principios generales pero delega el desarrollo disciplinario concreto en las comunidades autónomas.
- **Ley 2/2010, de Autoridad del Profesor** (Comunidad de Madrid) — regula la autoridad pública del profesorado y del equipo directivo.
- **Decreto 32/2019, marco regulador de la convivencia** (Comunidad de Madrid) — el desarrollo reglamentario concreto: tipificación de faltas, medidas correctoras, plazos de expulsión, procedimiento disciplinario.

Esta combinación es deliberada: la LOMLOE por sí sola no responde a preguntas como "¿cuántos días pueden expulsar a un alumno por una falta muy grave?" — las respuestas exactas están en el desarrollo autonómico. El sistema tiene que ser capaz de recuperar y sintetizar ambos niveles (marco general + desarrollo específico) sin confundir artículos con el mismo número entre normas distintas.

## Arquitectura del código

```
main.py            → CLI: menú de ingesta / modo conversacional
src/
  parser.py         → Extracción de texto por página de cada PDF (pypdf)
  chunker.py         → Chunking legislativo estructurado (ver detalle abajo)
  vector_store.py    → ChromaDB + embeddings Azure OpenAI (text-embedding-3-small)
  retriever.py        → Recuperación híbrida semántica + BM25 con re-ranking
  generator.py        → Cadena LCEL (retriever + memoria + LLM) y System Prompt anti-alucinaciones
  memory.py            → Memoria conversacional resumida (en español, preserva referencias normativas)
  evaluator.py          → Evaluación reference-free vía LLM-juez (faithfulness + answer relevancy)
  ingest.py             → Pipeline de ingesta multi-documento (procesa todos los PDFs de data/)
```

### Chunking (`chunker.py`)

El chunker detecta automáticamente el tipo de norma y aplica una estrategia distinta a cada una:

- **Leyes modificadoras** (patrón LOMLOE: un "Artículo único" que reforma artículos de otra ley) se segmentan por apartado de modificación, extrayendo a qué artículo de la ley modificada se refiere cada uno.
- **Leyes de articulado propio** (Ley 2/2010, Decreto 32/2019: `Artículo 1`, `Artículo 2`...) se segmentan por artículo real, agrupado bajo su Título/Capítulo.

Cada chunk lleva metadatos enriquecidos: `origen` (nombre legible de la norma, extraído automáticamente del encabezado del documento — nunca hardcodeado), `fuente` (nombre del PDF, para desambiguar artículos homónimos entre normas), `tipo` (normativo / disposición / preámbulo — para la jerarquía de fuerza vinculante), `articulo`, `section`, páginas de origen.

### Recuperación (`retriever.py`)

Pipeline híbrido de varias etapas:

1. **Query rewriting**: si la pregunta no cita un artículo concreto, se reformula a jerga jurídica con un LLM para mejorar el recall léxico, sin descartar nunca la consulta original.
2. **Multi-query retrieval**: búsqueda semántica + BM25 con la consulta original *y* con la reformulada; fusión RRF ponderada de cada pool (los pesos semántico/BM25 cambian si la consulta ya referencia un artículo).
3. **Re-ranking** con un Cross-Encoder local sobre el pool unificado.
4. **Penalización de autoridad**: los fragmentos de tipo `preambulo` (sin fuerza vinculante) se penalizan frente a `normativo`/`disposicion`.
5. **Filtrado Top-3 (+4º candidato condicional)**: se devuelven siempre los 3 mejores, y un 4º si su score está dentro de un margen absoluto del 3º — necesario para que consultas que legítimamente tocan más de una norma (o el mismo número de artículo en varias) no se queden con un solo documento representado.
6. **Garantía de representación vinculante**: si la selección final quedara compuesta solo por preámbulo, se sustituye por el mejor fragmento normativo disponible.

### Generación (`generator.py`)

System Prompt que exige cita normativa exacta (`Según el Artículo X de [Origen]...`), distingue explícitamente contenido vinculante (normativo/disposición) de interpretativo (preámbulo), obliga a sintetizar entre normas distintas cuando hay marco general + desarrollo específico (`"La LOMLOE establece el marco general... pero según [norma de desarrollo] el plazo exacto es..."`), y gestiona la ausencia de información con respuestas específicas a cada pregunta — nunca una plantilla fija repetida (ver hallazgo en la sección de evaluación más abajo).

### Evaluación (`evaluator.py`)

Dos métricas *reference-free* calculadas por un LLM-juez determinista (`temperature=0`, `seed=42`):

- **Faithfulness**: ¿la respuesta se basa exclusivamente en los fragmentos de contexto recuperados?
- **Answer relevancy**: ¿la respuesta aborda directamente lo que preguntó el usuario?

## Estado actual del corpus

3 documentos indexados, 214 chunks en ChromaDB (`lomloe_collection`), embeddings normalizados L2, índice BM25 en memoria reconstruido desde Chroma en cada arranque.

---

## Evaluación end-to-end — 50 preguntas de prueba

Batería de 50 preguntas con lenguaje humano y coloquial (padres, alumnos, profesores, registro formal e informal, algunas deliberadamente vagas), repartidas en 8 categorías que cubren los 3 documentos del corpus, síntesis cruzada entre normas, consultas de artículo concreto, materia fuera de alcance y materia educativa sin cobertura en el corpus. Cada pregunta se ejecutó contra el pipeline real completo (retriever híbrido + Cross-Encoder + generador LLM) y se evaluó con `evaluator.py` sin modificaciones.

### Métricas medias (50/50 preguntas, sin errores)

| Métrica | Media |
|---|---|
| **Faithfulness** | 0.920 |
| **Answer relevancy** | 0.795 |

### Desglose por categoría

| Categoría | n | Faithfulness | Answer relevancy |
|---|---|---|---|
| Decreto 32/2019 (convivencia escolar) | 10 | 0.900 | 0.969 |
| Ley 2/2010 (autoridad del profesor) | 8 | 0.875 | 0.853 |
| LOMLOE (marco estatal) | 12 | 1.000 | 0.882 |
| Síntesis cruzada entre normas | 6 | 0.833 | 0.723 |
| Consulta de artículo concreto | 4 | 0.750 | 0.905 |
| Materia ajena (fuera de alcance) | 4 | 1.000 | 0.300 |
| Educativa sin cobertura en el corpus | 4 | 1.000 | 0.500 |
| Preguntas vagas / conversacionales | 2 | 1.000 | 0.750 |

