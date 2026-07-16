"""
Módulo de recuperación híbrida con re-ranking por Cross-Encoder local.

Pipeline completo:
1. Búsqueda semántica (Chroma DB, similitud coseno)
2. Búsqueda léxica (BM25)
3. Fusión RRF ponderada (con detección automática de consulta por artículo)
4. Re-ranking con Cross-Encoder local (BAAI/bge-reranker-v2-m3)
5. Filtrado inteligente: Top 2 + 3º condicional (si score dentro del 10% del 2º)
"""
import re
import logging
from typing import List, Tuple, Dict
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from vector_store import VectorStoreManager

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
POOL_SIZE = 5                  # Candidatos a extraer del retriever híbrido base
PROXIMITY_THRESHOLD = 0.90       # Umbral para incluir el 3er candidato (90% del 2º)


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

        def get_doc_key(doc: Document) -> str:
            meta = doc.metadata
            return (
                f"{meta.get('section')}|{meta.get('article')}|"
                f"{meta.get('apartado', '')}|{meta.get('start_page')}|"
                f"{meta.get('part', '')}"
            )

        for rank, doc in enumerate(semantic_results):
            key = get_doc_key(doc)
            doc_map[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + w_semantic * (1.0 / (k_rrf + rank + 1))

        for rank, doc in enumerate(bm25_results):
            key = get_doc_key(doc)
            doc_map[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + w_bm25 * (1.0 / (k_rrf + rank + 1))

        sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return [(doc_map[key], score) for key, score in sorted_rrf]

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
        Aplica la lógica de filtrado milimétrica:
        - Siempre devolver Top 2.
        - Incluir el 3º solo si su score >= score_2 * 0.90 (dentro del 10% del 2º).

        Args:
            scored_docs: Lista de (Document, score) ya ordenada descendente.

        Returns:
            Lista filtrada de 2 o 3 documentos con sus scores.
        """
        if len(scored_docs) <= 2:
            return scored_docs

        top_2 = scored_docs[:2]
        score_2 = top_2[1][1]  # Score del 2º candidato
        score_3 = scored_docs[2][1]  # Score del 3º candidato

        # Incluir 3º si su score está dentro del 10% del 2º
        threshold = score_2 * PROXIMITY_THRESHOLD

        if score_3 >= threshold:
            logger.info(
                f"Cross-Encoder: 3er candidato incluido "
                f"(score_3={score_3:.4f} >= umbral={threshold:.4f}, "
                f"score_2={score_2:.4f})"
            )
            return scored_docs[:3]
        else:
            logger.info(
                f"Cross-Encoder: 3er candidato descartado "
                f"(score_3={score_3:.4f} < umbral={threshold:.4f}, "
                f"score_2={score_2:.4f})"
            )
            return top_2

    # ------------------------------------------------------------------ #
    # Pipeline de recuperación principal
    # ------------------------------------------------------------------ #

    def retrieve(self, query: str) -> List[Document]:
        """
        Pipeline de recuperación híbrida completo:
        1. Búsqueda semántica + BM25 (pool de 10 candidatos).
        2. Fusión RRF ponderada (con detección de consulta por artículo).
        3. Re-ranking con Cross-Encoder sobre los top 10 del RRF.
        4. Filtrado: Top 2 (+3º condicional).

        Args:
            query: Consulta del usuario.

        Returns:
            List[Document]: Los 2-3 documentos más relevantes.
        """
        logger.info(f"Iniciando recuperación híbrida para: '{query[:80]}...'")

        # 1. Ejecutar búsquedas base
        semantic_scored = self.semantic_search(query, k=POOL_SIZE)
        bm25_scored = self.bm25_search(query, k=POOL_SIZE)

        semantic_docs = [doc for doc, _ in semantic_scored]
        bm25_docs = [doc for doc, _ in bm25_scored]

        # 2. Determinar pesos RRF según tipo de consulta
        is_article_query = self._detect_article_query(query)
        if is_article_query:
            w_semantic = ARTICLE_QUERY_W_SEMANTIC
            w_bm25 = ARTICLE_QUERY_W_BM25
            logger.info(f"Consulta de artículo detectada → pesos: sem={w_semantic}, BM25={w_bm25}")
        else:
            w_semantic = DEFAULT_W_SEMANTIC
            w_bm25 = DEFAULT_W_BM25
            logger.info(f"Consulta genérica → pesos: sem={w_semantic}, BM25={w_bm25}")

        # 3. Fusión RRF ponderada
        rrf_results = self._rrf_fusion(
            semantic_docs, bm25_docs,
            w_semantic=w_semantic, w_bm25=w_bm25
        )

        # 4. Re-ranking con Cross-Encoder sobre los top candidatos del RRF
        rrf_top = [doc for doc, _ in rrf_results[:POOL_SIZE]]

        logger.info(f"Re-ranking {len(rrf_top)} candidatos RRF con Cross-Encoder...")
        reranked = self._rerank_with_cross_encoder(query, rrf_top)

        # Log de scores del Cross-Encoder para diagnóstico
        for idx, (doc, score) in enumerate(reranked[:5]):
            logger.info(
                f"  CE #{idx+1}: score={score:.4f} | "
                f"tipo={doc.metadata.get('tipo', '?')} | "
                f"art={doc.metadata.get('article', '?')}"
            )

        # 5. Filtrado: Top 2 + 3º condicional
        filtered = self._apply_top_filter(reranked)

        logger.info(f"Recuperación finalizada: {len(filtered)} documentos seleccionados.")
        return [doc for doc, _ in filtered]
