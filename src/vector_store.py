import logging
import numpy as np
from typing import List
from pathlib import Path
from langchain_core.documents import Document
from langchain_openai import AzureOpenAIEmbeddings
from langchain_chroma import Chroma

from config import (
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_DEPLOYMENT,
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
    AZURE_OPENAI_API_VERSION,
    CHROMA_DB_DIR
)

logger = logging.getLogger(__name__)

# Dimensionalidad esperada para text-embedding-3-small
EXPECTED_EMBEDDING_DIM = 1536


class VectorStoreManager:
    """
    Gestor para la base de datos vectorial Chroma DB.
    Encapsula la creación de embeddings a través de Azure OpenAI y la indexación persistente.

    Mejoras respecto a la versión anterior:
    - Configuración explícita del espacio de distancia coseno con parámetros HNSW optimizados.
    - Validación de embeddings al inicializar (dimensionalidad y normalización L2).
    - Logging detallado de la configuración de la colección para auditoría.
    """

    COLLECTION_NAME_DEFAULT = "lomloe_collection"

    def __init__(self, collection_name: str = COLLECTION_NAME_DEFAULT):
        logger.info("Inicializando embeddings de Azure OpenAI...")

        # Validar variables críticas
        if not AZURE_OPENAI_API_KEY:
            raise ValueError("La clave de API AZURE_OPENAI_API_KEY no está configurada en las variables de entorno.")
        if not AZURE_OPENAI_ENDPOINT:
            raise ValueError("El endpoint AZURE_OPENAI_ENDPOINT no está configurado en las variables de entorno.")

        # Inicializar embeddings
        self.embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            azure_deployment=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
            api_key=AZURE_OPENAI_API_KEY,
            api_version=AZURE_OPENAI_API_VERSION
        )

        logger.info(f"Conectando con Chroma DB en el directorio: {CHROMA_DB_DIR}")
        # Asegurarse de que el directorio de Chroma existe
        Path(CHROMA_DB_DIR).parent.mkdir(parents=True, exist_ok=True)

        # Configuración explícita del espacio de distancia y parámetros HNSW
        collection_metadata = {
            "hnsw:space": "cosine",       # Espacio de distancia: coseno
            "hnsw:M": 32,                  # Número de conexiones por nodo (calidad del grafo)
            "hnsw:construction_ef": 128,   # Factor de exploración en construcción (mayor = más preciso)
        }

        logger.info(f"Configuración de colección Chroma: {collection_metadata}")

        # Conectar al Vector Store
        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(CHROMA_DB_DIR),
            collection_metadata=collection_metadata
        )

        logger.info(
            f"Colección '{collection_name}' inicializada con espacio de distancia 'cosine'. "
            f"Directorio: {CHROMA_DB_DIR}"
        )

        # Validar que los embeddings funcionan correctamente
        self._validate_embedding_dimensions()

    def _validate_embedding_dimensions(self) -> None:
        """
        Genera un embedding de prueba para verificar:
        1. La dimensionalidad (debe ser 1536 para text-embedding-3-small).
        2. La normalización L2 (la norma debe ser ≈ 1.0).
        """
        try:
            test_text = "Prueba de validación de embedding."
            test_embedding = self.embeddings.embed_query(test_text)
            dim = len(test_embedding)
            norm = float(np.linalg.norm(test_embedding))

            logger.info(
                f"Validación de embedding: dimensiones={dim}, norma_L2={norm:.6f}"
            )

            if dim != EXPECTED_EMBEDDING_DIM:
                logger.warning(
                    f"⚠️ Dimensionalidad inesperada: esperada={EXPECTED_EMBEDDING_DIM}, "
                    f"obtenida={dim}. Verifica el modelo de embedding desplegado en Azure."
                )

            if not (0.95 <= norm <= 1.05):
                logger.warning(
                    f"⚠️ Norma L2 fuera de rango esperado [0.95, 1.05]: {norm:.6f}. "
                    f"Los embeddings pueden no estar normalizados, lo que afectará "
                    f"las puntuaciones de similitud coseno."
                )
            else:
                logger.info("✓ Embeddings correctamente normalizados (norma L2 ≈ 1.0)")

        except Exception as e:
            logger.error(f"Error al validar dimensiones de embedding: {e}")
            raise

    def index_documents(self, documents: List[Document], clobber: bool = True) -> int:
        """
        Indexa una lista de documentos en Chroma DB.

        Args:
            documents: Lista de objetos Document a indexar.
            clobber: Si es True, vacía la colección antes de indexar para evitar duplicados.

        Returns:
            int: Número de documentos indexados con éxito.
        """
        if not documents:
            logger.warning("No se proporcionaron documentos para indexar.")
            return 0

        # Si clobber es True, limpiamos la colección existente
        if clobber:
            logger.info("Opción 'clobber' activa. Limpiando colección anterior...")
            try:
                # Obtener todos los IDs existentes
                data = self.vector_store.get()
                existing_ids = data.get("ids", [])
                if existing_ids:
                    logger.info(f"Borrando {len(existing_ids)} documentos antiguos del índice...")
                    # Chroma permite eliminar por lotes de IDs
                    # Para evitar errores por límites de tamaño en lotes muy grandes, eliminamos en bloques de 100
                    batch_size = 100
                    for i in range(0, len(existing_ids), batch_size):
                        batch = existing_ids[i:i + batch_size]
                        self.vector_store.delete(ids=batch)
                    logger.info("Colección limpiada correctamente.")
                else:
                    logger.info("La colección ya estaba vacía.")
            except Exception as e:
                logger.warning(f"No se pudo limpiar la colección anterior (es posible que no exista aún): {e}")

        logger.info(f"Generando embeddings e indexando {len(documents)} documentos...")

        # Indexar documentos por lotes para evitar sobrecargar la API de embeddings de Azure
        batch_size = 50
        total_indexed = 0

        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            try:
                self.vector_store.add_documents(batch)
                total_indexed += len(batch)
                logger.info(f"Indexados {total_indexed}/{len(documents)} documentos...")
            except Exception as e:
                logger.error(f"Error al indexar el lote {i // batch_size + 1}: {e}")
                raise e

        logger.info(f"Indexación completada con éxito. Total indexado: {total_indexed} documentos.")
        return total_indexed

    def get_collection_stats(self) -> dict:
        """Retorna estadísticas sobre la colección actual."""
        try:
            data = self.vector_store.get()
            ids = data.get("ids", [])
            metadatas = data.get("metadatas", [])

            # Agrupar por sección/fuente para ver qué tenemos guardado
            secciones = {}
            tipos = {}
            fuentes = {}
            for meta in metadatas:
                if meta:
                    sec = meta.get("section", "Desconocida")
                    secciones[sec] = secciones.get(sec, 0) + 1
                    tipo = meta.get("tipo", "desconocido")
                    tipos[tipo] = tipos.get(tipo, 0) + 1
                    fuente = meta.get("fuente", "desconocida")
                    fuentes[fuente] = fuentes.get(fuente, 0) + 1

            return {
                "total_documents": len(ids),
                "sections_distribution": secciones,
                "type_distribution": tipos,
                "source_distribution": fuentes
            }
        except Exception as e:
            logger.error(f"Error al obtener estadísticas de la colección: {e}")
            return {"total_documents": 0, "sections_distribution": {}, "type_distribution": {}, "source_distribution": {}}
