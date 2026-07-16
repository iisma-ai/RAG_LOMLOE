"""
Módulo de ingesta: parseo del PDF, chunking legislativo e indexación en Chroma DB.

Extraído de main.py para mantener la arquitectura limpia.
"""
import logging

from config import PDF_PATH
from parser import PDFParser
from chunker import LegislativeChunker
from vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


def run_ingestion_pipeline() -> bool:
    """
    Ejecuta el pipeline completo de ingesta, chunking e indexación en Chroma DB.

    Returns:
        True si la ingesta fue exitosa, False en caso de error.
    """
    print("\n" + "=" * 60)
    print("INICIANDO PIPELINE DE INGESTA, CHUNKING E INDEXACIÓN (LOMLOE)")
    print("=" * 60)

    # 1. Verificar ruta de archivo
    if not PDF_PATH.exists():
        print(f"[ERROR] No se encontró el PDF en la ruta: {PDF_PATH}")
        print("Por favor, asegúrate de colocar el PDF de la LOMLOE en la carpeta 'data'.")
        return False

    # 2. Parsear el PDF
    print("\n[1/3] Extrayendo texto del PDF...")
    parser = PDFParser(PDF_PATH)
    try:
        pages = parser.parse()
    except Exception as e:
        print(f"[ERROR] Ocurrió un error al parsear el PDF: {e}")
        return False

    # 3. Segmentar con el chunker legislativo
    print("\n[2/3] Segmentando texto en apartados y artículos...")
    chunker = LegislativeChunker()
    try:
        chunks = chunker.split_documents(pages)
    except Exception as e:
        print(f"[ERROR] Ocurrió un error al segmentar el documento: {e}")
        return False

    # 4. Inicializar e indexar en la BD vectorial Chroma
    print("\n[3/3] Inicializando Chroma DB e indexando con embeddings de Azure OpenAI...")
    try:
        db_manager = VectorStoreManager()
        indexed_count = db_manager.index_documents(chunks, clobber=True)

        # Obtener estadísticas de la base de datos
        stats = db_manager.get_collection_stats()
        print("\n" + "=" * 40)
        print("ESTADÍSTICAS DEL ALMACENAMIENTO EN CHROMA DB")
        print("=" * 40)
        print(f"Total documentos almacenados: {stats['total_documents']}")
        print("Distribución por secciones indexadas:")
        for sec, count in stats['sections_distribution'].items():
            print(f"  - {sec}: {count} documentos")
        print("Distribución por tipo de contenido:")
        for tipo, count in stats.get('type_distribution', {}).items():
            print(f"  - {tipo}: {count} documentos")
        print("=" * 40)
        return True

    except Exception as e:
        print(f"[ERROR] Ocurrió un error en el proceso de indexación: {e}")
        return False
