"""
Módulo de recuperación híbrida con re-ranking por Cross-Encoder local.

Pipeline completo (multi-query retrieval):
0. Reformulación de consulta (query rewriting): traduce lenguaje coloquial a
   jerga jurídica formal, salvo que la consulta ya cite un artículo concreto
   (donde BM25 ya tiene una señal perfecta y no se reformula)
1. Búsqueda semántica + BM25 con la consulta ORIGINAL (nunca se descarta,
   preserva las coincidencias léxicas exactas del usuario)
1b. Búsqueda semántica + BM25 con la consulta REFORMULADA (si se generó)
2. Fusión RRF ponderada de cada pool por separado, y unión + deduplicación de
   ambos pools de candidatos (lo mejor de las dos consultas, sin duplicados)
3. Re-ranking con Cross-Encoder local (siempre con la consulta ORIGINAL del
   usuario, no la reformulada) sobre el pool unificado
4. Penalización de autoridad: se descuenta el score de fragmentos de Preámbulo
   (sin fuerza vinculante) frente a fragmentos normativos/disposiciones
5. Filtrado inteligente: Top 3 + 4º condicional (si el margen absoluto de score
   frente al 3º es <= PROXIMITY_MARGIN)
6. Garantía de representación vinculante: si la selección final quedara
   compuesta solo por Preámbulo, se sustituye el candidato más débil por el
   mejor fragmento normativo/disposicion disponible en el pool
"""
import re
import logging
from typing import List, Tuple, Dict
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_openai import AzureChatOpenAI

from vector_store import VectorStoreManager
from config import (
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_DEPLOYMENT,
    AZURE_OPENAI_API_VERSION
)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Constantes del pipeline de recuperación
# --------------------------------------------------------------------------- #
DEFAULT_W_SEMANTIC = 0.4         # Peso base para búsqueda semántica en RRF
DEFAULT_W_BM25 = 0.6             # Peso base para BM25 en RRF
ARTICLE_QUERY_W_SEMANTIC = 0.2   # Peso semántico cuando la query referencia un artículo
ARTICLE_QUERY_W_BM25 = 0.8      # Peso BM25 cuando la query referencia un artículo

# Patrón para detectar consultas que referencian un artículo concreto
ARTICLE_QUERY_PATTERN = re.compile(
    r"[Aa]rt(?:ículo)?\s*\.?\s*\d+", re.IGNORECASE
)

# Cross-Encoder
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
POOL_SIZE = 7                   # Candidatos a extraer del retriever híbrido base (antes 5).
                                 # Con corpus multi-documento el pool necesita más margen para
                                 # que el fragmento correcto de una norma "secundaria" llegue
                                 # a competir en el re-ranking (ver auditoría de retrieval).
BASE_TOP_K = 3                  # Candidatos que se devuelven siempre tras el re-ranking (antes 2).
                                 # Con 3 normas en el corpus, 2 huecos no bastaban para
                                 # representar consultas que legítimamente tocan más de una
                                 # (ej. LOMLOE marco + Decreto desarrollo, o un mismo número de
                                 # artículo presente en varias normas).
PROXIMITY_MARGIN = 1.0          # Margen ABSOLUTO (no relativo) para incluir el candidato
                                 # BASE_TOP_K+1. Los logits del Cross-Encoder son ilimitados y
                                 # con frecuencia negativos: un umbral multiplicativo (score * 0.9)
                                 # se estrecha o se ensancha de forma inconsistente según el signo
                                 # del score (mismo problema ya identificado para
                                 # PREAMBULO_SCORE_PENALTY, más abajo). Restar un margen absoluto
                                 # da un criterio estable sea cual sea el rango de puntuaciones.
                                 # Calibrado empíricamente contra la distribución de scores de la
                                 # auditoría de retrieval (7 consultas, ver historial del proyecto).

# Jerarquía de autoridad de fuentes
BINDING_TYPES = {"normativo", "disposicion"}   # Fragmentos con fuerza vinculante
# Penalización ADITIVA (no multiplicativa) aplicada al score de Preámbulo tras el
# re-ranking. El Cross-Encoder devuelve logits sin acotar que suelen ser negativos
# entre candidatos poco relevantes; un factor multiplicativo invierte el orden en
# ese rango (p. ej. -0.36 * 0.85 = -0.31, que pasa a ser MEJOR que un -0.35 real).
# Restar una constante preserva el orden relativo del resto de candidatos siempre.
PREAMBULO_SCORE_PENALTY = 0.75

# Reformulación de consulta (query rewriting) para mejorar el recall de BM25
# ante lenguaje coloquial. Solo se aplica a consultas genéricas (no a las que
# ya referencian un artículo concreto, donde BM25 ya tiene una señal perfecta).
QUERY_REWRITE_PROMPT = """Eres un asistente que reformula preguntas coloquiales de usuarios (padres, alumnado, profesorado) en una cadena de búsqueda con terminología jurídico-educativa formal, para maximizar la recuperación léxica (BM25) sobre el texto de la LOMLOE.

INSTRUCCIONES:
- Identifica el concepto jurídico-educativo subyacente a la pregunta (evaluación, promoción, permanencia, convivencia, currículo, órganos de gobierno, derechos de familias/alumnado, etc.).
- Genera una cadena breve (5-12 palabras) con los términos formales y sinónimos jurídicos más probables de aparecer en el articulado (ej. "repetir curso" → "promoción de curso, permanencia, evaluación negativa, repetición").
- NO respondas la pregunta. NO añadas explicaciones ni comillas. Devuelve ÚNICAMENTE la cadena de búsqueda.

PREGUNTA DEL USUARIO:
{query}

CADENA DE BÚSQUEDA:"""


class HybridRetriever:
    """
    Sistema de recuperación de información especializado para legislación.
    Soporta búsqueda semántica pura y búsqueda híbrida con re-ranking
    por Cross-Encoder local (BAAI/bge-reranker-v2-m3).
    """

    def __init__(self, vector_store_manager: VectorStoreManager):
        self.vstore_manager = vector_store_manager
        self.vector_store = vector_store_manager.vector_store

        # Inicializar BM25
        self.bm25 = None
        self.corpus_docs: List[Document] = []
        self._init_bm25()

        # Inicializar Cross-Encoder para re-ranking
        logger.info(f"Cargando modelo Cross-Encoder: {CROSS_ENCODER_MODEL}...")
        self.cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
        logger.info("✓ Cross-Encoder cargado correctamente.")

        # LLM ligero para la reformulación de consultas (query rewriting)
        self.query_rewriter_llm = AzureChatOpenAI(
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            azure_deployment=AZURE_OPENAI_DEPLOYMENT,
            api_key=AZURE_OPENAI_API_KEY,
            api_version=AZURE_OPENAI_API_VERSION,
            temperature=0.0
        )

    # ------------------------------------------------------------------ #
    # Tokenización y BM25
    # ------------------------------------------------------------------ #

    def _tokenize(self, text: str) -> List[str]:
        """Tokenización básica en español para la búsqueda léxica."""
        text_cleaned = re.sub(r"[^\w\s\-]", " ", text.lower())
        tokens = [w for w in text_cleaned.split() if len(w) > 1]
        return tokens

    def _init_bm25(self):
        """Construye el corpus y el índice de BM25 a partir de lo guardado en Chroma DB."""
        logger.info("Construyendo índice BM25 en memoria a partir de Chroma DB...")
        try:
            data = self.vector_store.get(include=["documents", "metadatas"])
            ids = data.get("ids", [])
            documents_text = data.get("documents", [])
            metadatas = data.get("metadatas", [])

            self.corpus_docs = []
            for doc_id, text, meta in zip(ids, documents_text, metadatas):
                self.corpus_docs.append(Document(page_content=text, metadata=meta))

            if not self.corpus_docs:
                logger.warning("La base de datos de Chroma está vacía. BM25 no tiene documentos para indexar.")
                return

            tokenized_corpus = [self._tokenize(doc.page_content) for doc in self.corpus_docs]
            self.bm25 = BM25Okapi(tokenized_corpus)
            logger.info(f"Índice BM25 inicializado con éxito. Corpus de {len(self.corpus_docs)} fragmentos.")
        except Exception as e:
            logger.error(f"Error al inicializar el índice BM25: {e}")
            self.bm25 = None
            self.corpus_docs = []

    # ------------------------------------------------------------------ #
    # Búsquedas base
    # ------------------------------------------------------------------ #

    def _detect_article_query(self, query: str) -> bool:
        """Detecta si la consulta referencia un artículo concreto (ej. 'Artículo 19')."""
        return bool(ARTICLE_QUERY_PATTERN.search(query))

    def _rewrite_query(self, query: str) -> str:
        """
        Reformula una consulta coloquial en una cadena de búsqueda con
        terminología jurídico-educativa formal, para mejorar el recall léxico
        de BM25 (y, de paso, el embedding semántico) frente a lenguaje natural
        que no comparte vocabulario con el articulado.

        Si la llamada al LLM falla, se degrada de forma segura devolviendo la
        consulta original (nunca debe romper la recuperación).

        Args:
            query: Consulta original del usuario, en lenguaje coloquial.

        Returns:
            Cadena de búsqueda reformulada, o la consulta original si falla.
        """
        try:
            prompt = QUERY_REWRITE_PROMPT.format(query=query)
            response = self.query_rewriter_llm.invoke(prompt)
            rewritten = response.content.strip().strip('"').strip()
            if not rewritten:
                logger.warning("Reformulación vacía; se usa la consulta original.")
                return query
            logger.info(f"Reformulación de consulta: '{query[:60]}...' → '{rewritten}'")
            return rewritten
        except Exception as e:
            logger.warning(f"Fallo en la reformulación de consulta, se usa la original: {e}")
            return query

    def semantic_search(self, query: str, k: int = 4) -> List[Tuple[Document, float]]:
        """
        Búsqueda semántica pura en Chroma DB usando similitud por coseno.

        Returns:
            List[Tuple[Document, float]]: Documentos con su similitud coseno [0.0, 1.0].
        """
        results = self.vector_store.similarity_search_with_score(query, k=k)

        scored_docs = []
        for doc, distance in results:
            if distance > 1.0:
                logger.warning(
                    f"⚠️ Distancia coseno anómala ({distance:.4f} > 1.0) detectada para "
                    f"doc '{doc.metadata.get('article', '?')}'. "
                    f"Posible problema de normalización de embeddings."
                )
            cosine_similarity = max(0.0, 1.0 - distance)
            scored_docs.append((doc, cosine_similarity))

        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return scored_docs

    def bm25_search(self, query: str, k: int = 4) -> List[Tuple[Document, float]]:
        """
        Búsqueda léxica pura usando BM25.

        Returns:
            List[Tuple[Document, float]]: Documentos ordenados por score BM25.
        """
        if not self.bm25 or not self.corpus_docs:
            logger.warning("Búsqueda BM25 no disponible: índice vacío o no inicializado.")
            return []

        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        scored_docs = list(zip(self.corpus_docs, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        return scored_docs[:k]

    # ------------------------------------------------------------------ #
    # Identidad de fragmentos (para deduplicación entre pools de candidatos)
    # ------------------------------------------------------------------ #

    def _doc_key(self, doc: Document) -> str:
        """Clave única de un fragmento, basada en sus metadatos de ubicación."""
        meta = doc.metadata
        return (
            f"{meta.get('section')}|{meta.get('article')}|"
            f"{meta.get('apartado', '')}|{meta.get('start_page')}|"
            f"{meta.get('part', '')}"
        )

    # ------------------------------------------------------------------ #
    # Reciprocal Rank Fusion (RRF) ponderado
    # ------------------------------------------------------------------ #

    def _rrf_fusion(self, semantic_results: List[Document], bm25_results: List[Document],
                    k_rrf: int = 60,
                    w_semantic: float = DEFAULT_W_SEMANTIC,
                    w_bm25: float = DEFAULT_W_BM25) -> List[Tuple[Document, float]]:
        """
        Combina los rankings de búsqueda semántica y BM25 utilizando
        Reciprocal Rank Fusion (RRF) con pesos configurables.
        """
        rrf_scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        for rank, doc in enumerate(semantic_results):
            key = self._doc_key(doc)
            doc_map[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + w_semantic * (1.0 / (k_rrf + rank + 1))

        for rank, doc in enumerate(bm25_results):
            key = self._doc_key(doc)
            doc_map[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + w_bm25 * (1.0 / (k_rrf + rank + 1))

        sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return [(doc_map[key], score) for key, score in sorted_rrf]

    # ------------------------------------------------------------------ #
    # Fusión de pools de candidatos (consulta original + reformulada)
    # ------------------------------------------------------------------ #

    def _merge_candidate_pools(
        self,
        pool_original: List[Tuple[Document, float]],
        pool_rewritten: List[Tuple[Document, float]]
    ) -> List[Document]:
        """
        Une los candidatos obtenidos con la consulta original y con la consulta
        reformulada (multi-query retrieval), eliminando duplicados por clave de
        fragmento. Si un mismo fragmento aparece en ambos pools, se conserva una
        única copia (con el mayor score RRF de los dos, a efectos de orden
        referencial; el Cross-Encoder es quien decide el orden final).

        Args:
            pool_original: Candidatos (Document, score RRF) de la consulta original.
            pool_rewritten: Candidatos (Document, score RRF) de la consulta reformulada.

        Returns:
            Lista deduplicada de documentos, sin scores (el siguiente paso es el
            Cross-Encoder, que calcula su propia puntuación).
        """
        combined: Dict[str, Tuple[Document, float]] = {}
        for doc, score in pool_original + pool_rewritten:
            key = self._doc_key(doc)
            if key not in combined or score > combined[key][1]:
                combined[key] = (doc, score)

        ordered = sorted(combined.values(), key=lambda x: x[1], reverse=True)
        logger.info(
            f"Fusión multi-query: {len(pool_original)} candidatos (original) + "
            f"{len(pool_rewritten)} candidatos (reformulada) → {len(ordered)} únicos tras deduplicar."
        )
        return [doc for doc, _ in ordered]

    # ------------------------------------------------------------------ #
    # Cross-Encoder Re-ranking
    # ------------------------------------------------------------------ #

    def _rerank_with_cross_encoder(self, query: str,
                                    candidates: List[Document]) -> List[Tuple[Document, float]]:
        """
        Re-rankea los candidatos usando el Cross-Encoder local.

        Args:
            query: La consulta del usuario.
            candidates: Lista de documentos candidatos del RRF.

        Returns:
            Lista de (Document, cross_encoder_score) ordenada de mayor a menor.
        """
        if not candidates:
            return []

        # Preparar pares (query, document_content) para el Cross-Encoder
        pairs = [(query, doc.page_content) for doc in candidates]

        # Obtener scores del Cross-Encoder
        scores = self.cross_encoder.predict(pairs)

        # Emparejar documentos con scores y ordenar descendente
        scored = list(zip(candidates, [float(s) for s in scores]))
        scored.sort(key=lambda x: x[1], reverse=True)

        return scored

    def _apply_top_filter(self, scored_docs: List[Tuple[Document, float]]) -> List[Tuple[Document, float]]:
        """
        Aplica la lógica de filtrado:
        - Siempre devolver el Top BASE_TOP_K.
        - Incluir el candidato BASE_TOP_K+1 solo si su score está a PROXIMITY_MARGIN
          o menos (margen absoluto) del último candidato incluido.

        Args:
            scored_docs: Lista de (Document, score) ya ordenada descendente.

        Returns:
            Lista filtrada de BASE_TOP_K o BASE_TOP_K+1 documentos con sus scores.
        """
        if len(scored_docs) <= BASE_TOP_K:
            return scored_docs

        top_n = scored_docs[:BASE_TOP_K]
        score_last_included = top_n[-1][1]      # Score del último candidato del Top base
        next_score = scored_docs[BASE_TOP_K][1]  # Score del candidato BASE_TOP_K+1
        margin = score_last_included - next_score

        if margin <= PROXIMITY_MARGIN:
            logger.info(
                f"Cross-Encoder: candidato {BASE_TOP_K + 1}º incluido "
                f"(score={next_score:.4f}, margen={margin:.4f} <= {PROXIMITY_MARGIN})"
            )
            return scored_docs[:BASE_TOP_K + 1]
        else:
            logger.info(
                f"Cross-Encoder: candidato {BASE_TOP_K + 1}º descartado "
                f"(score={next_score:.4f}, margen={margin:.4f} > {PROXIMITY_MARGIN})"
            )
            return top_n

    # ------------------------------------------------------------------ #
    # Jerarquía de autoridad de fuentes (Preámbulo vs. articulado vinculante)
    # ------------------------------------------------------------------ #

    def _apply_authority_penalty(self, scored_docs: List[Tuple[Document, float]]) -> List[Tuple[Document, float]]:
        """
        Penaliza el score de Cross-Encoder de los fragmentos de tipo 'preambulo'
        para priorizar contenido con fuerza vinculante (normativo/disposicion).

        Usa una resta (no un factor multiplicativo): los logits del Cross-Encoder
        no están acotados y suelen ser negativos, donde multiplicar invertiría el
        orden relativo. Restar una constante conserva el orden correcto sea cual
        sea el signo del score original.

        No modifica los pesos de BM25/semántico ni la fusión RRF: actúa únicamente
        como reordenación posterior al re-ranking, sobre los scores ya calculados.

        Args:
            scored_docs: Lista de (Document, score) ya rankeada por Cross-Encoder.

        Returns:
            Lista reordenada tras aplicar la penalización.
        """
        penalized = [
            (doc, score - PREAMBULO_SCORE_PENALTY if doc.metadata.get("tipo") == "preambulo" else score)
            for doc, score in scored_docs
        ]
        penalized.sort(key=lambda x: x[1], reverse=True)
        return penalized

    def _ensure_binding_representation(
        self,
        filtered: List[Tuple[Document, float]],
        reranked_pool: List[Tuple[Document, float]]
    ) -> List[Tuple[Document, float]]:
        """
        Garantiza que la selección final incluya al menos un fragmento vinculante
        (normativo/disposicion) cuando exista alguno disponible en el pool
        re-rankeado, evitando que el LLM reciba contexto compuesto solo por
        Preámbulo (sin fuerza normativa).

        Args:
            filtered: Selección final tras _apply_top_filter (2-3 documentos).
            reranked_pool: Pool completo de candidatos tras el re-ranking (con penalización de autoridad ya aplicada).

        Returns:
            Selección final con al menos un fragmento vinculante, si es posible.
        """
        if any(doc.metadata.get("tipo") in BINDING_TYPES for doc, _ in filtered):
            return filtered

        binding_candidates = [
            (doc, score) for doc, score in reranked_pool
            if doc.metadata.get("tipo") in BINDING_TYPES
        ]
        if not binding_candidates:
            logger.warning(
                "Ningún fragmento vinculante (normativo/disposicion) disponible en el pool; "
                "se mantiene contexto exclusivamente de Preámbulo."
            )
            return filtered

        best_binding = binding_candidates[0]  # reranked_pool ya viene ordenado desc
        logger.info(
            f"Garantía de autoridad: se sustituye el candidato más débil "
            f"(tipo={filtered[-1][0].metadata.get('tipo', '?')}) por un fragmento vinculante "
            f"(art={best_binding[0].metadata.get('article', '?')}, tipo={best_binding[0].metadata.get('tipo')})."
        )
        result = filtered[:-1] + [best_binding]
        result.sort(key=lambda x: x[1], reverse=True)
        return result

    # ------------------------------------------------------------------ #
    # Pipeline de recuperación principal
    # ------------------------------------------------------------------ #

    def retrieve(self, query: str) -> List[Document]:
        """
        Pipeline de recuperación híbrida completo (multi-query retrieval):
        0. Si la consulta no cita un artículo, se genera una reformulación en
           jerga jurídica (query rewriting).
        1. Búsqueda semántica + BM25 con la consulta ORIGINAL.
        1b. Búsqueda semántica + BM25 con la consulta REFORMULADA (si existe).
        2. Fusión RRF ponderada de cada pool por separado, y unión + deduplicación
           de ambos pools de candidatos (multi-query: lo mejor de las dos consultas).
        3. Re-ranking con Cross-Encoder (siempre con la consulta ORIGINAL) sobre
           el pool unificado.
        4. Penalización de autoridad sobre fragmentos de Preámbulo.
        5. Filtrado: Top 3 (+4º condicional).
        6. Garantía de representación vinculante (normativo/disposicion).

        Args:
            query: Consulta del usuario.

        Returns:
            List[Document]: Los 2-3 documentos más relevantes.
        """
        logger.info(f"Iniciando recuperación híbrida para: '{query[:80]}...'")

        # 0. Determinar tipo de consulta y pesos RRF
        is_article_query = self._detect_article_query(query)
        if is_article_query:
            w_semantic = ARTICLE_QUERY_W_SEMANTIC
            w_bm25 = ARTICLE_QUERY_W_BM25
            logger.info(f"Consulta de artículo detectada → pesos: sem={w_semantic}, BM25={w_bm25}")
        else:
            w_semantic = DEFAULT_W_SEMANTIC
            w_bm25 = DEFAULT_W_BM25
            logger.info(f"Consulta genérica → pesos: sem={w_semantic}, BM25={w_bm25}")

        # 1. Búsqueda base con la consulta ORIGINAL (nunca se descarta)
        semantic_original = self.semantic_search(query, k=POOL_SIZE)
        bm25_original = self.bm25_search(query, k=POOL_SIZE)
        rrf_original = self._rrf_fusion(
            [doc for doc, _ in semantic_original],
            [doc for doc, _ in bm25_original],
            w_semantic=w_semantic, w_bm25=w_bm25
        )

        if is_article_query:
            # Señal de BM25 ya perfecta (nº de artículo explícito): no hace falta
            # reformular ni disparar una segunda ronda de búsqueda.
            rrf_top = [doc for doc, _ in rrf_original[:POOL_SIZE]]
        else:
            # 1b. Búsqueda base adicional con la consulta REFORMULADA (multi-query)
            rewritten_query = self._rewrite_query(query)
            semantic_rewritten = self.semantic_search(rewritten_query, k=POOL_SIZE)
            bm25_rewritten = self.bm25_search(rewritten_query, k=POOL_SIZE)
            rrf_rewritten = self._rrf_fusion(
                [doc for doc, _ in semantic_rewritten],
                [doc for doc, _ in bm25_rewritten],
                w_semantic=w_semantic, w_bm25=w_bm25
            )

            # 2. Unión + deduplicación de ambos pools (lo mejor de las dos consultas)
            rrf_top = self._merge_candidate_pools(
                rrf_original[:POOL_SIZE],
                rrf_rewritten[:POOL_SIZE]
            )

        # 3. Re-ranking con Cross-Encoder sobre el pool unificado, SIEMPRE con la
        #    consulta ORIGINAL (queremos responder exactamente a lo que preguntó el usuario)
        logger.info(f"Re-ranking {len(rrf_top)} candidatos (pool unificado) con Cross-Encoder...")
        reranked = self._rerank_with_cross_encoder(query, rrf_top)

        # 4b. Penalización de autoridad: el Preámbulo no tiene fuerza vinculante
        reranked = self._apply_authority_penalty(reranked)

        # Log de scores del Cross-Encoder (post-penalización) para diagnóstico
        for idx, (doc, score) in enumerate(reranked[:5]):
            logger.info(
                f"  CE #{idx+1}: score={score:.4f} | "
                f"tipo={doc.metadata.get('tipo', '?')} | "
                f"art={doc.metadata.get('article', '?')}"
            )

        # 5. Filtrado: Top 3 + 4º condicional
        filtered = self._apply_top_filter(reranked)

        # 6. Garantía de representación vinculante (evita contexto 100% Preámbulo)
        filtered = self._ensure_binding_representation(filtered, reranked)

        logger.info(f"Recuperación finalizada: {len(filtered)} documentos seleccionados.")
        return [doc for doc, _ in filtered]
