"""
Módulo de ingesta: parseo de todos los PDFs normativos de la carpeta de datos,
chunking legislativo con metadatos de fuente e indexación en Chroma DB.

Extraído de main.py para mantener la arquitectura limpia.
"""
import logging
from pathlib import Path
from typing import List

from langchain_core.documents import Document

from config import PDF_SOURCE_DIR
from parser import PDFParser
from chunker import LegislativeChunker
from vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


def _discover_pdfs(source_dir: Path) -> List[Path]:
    """
    Localiza todos los PDFs normativos a ingerir dentro de la carpeta de datos.

    Args:
        source_dir: Carpeta donde se buscan los archivos .pdf.

    Returns:
        Lista de rutas a PDFs, ordenada alfabéticamente para reproducibilidad.
    """
    return sorted(source_dir.glob("*.pdf"))


def run_ingestion_pipeline() -> bool:
    """
    Ejecuta el pipeline completo de ingesta multi-documento: parsea todos los
    PDFs normativos de la carpeta de datos, los segmenta (etiquetando cada
    chunk con su `fuente` para evitar colisiones entre artículos homónimos de
    normas distintas) y los indexa juntos en Chroma DB.

    Returns:
        True si la ingesta fue exitosa, False en caso de error.
    """
    print("\n" + "=" * 60)
    print("INICIANDO PIPELINE DE INGESTA, CHUNKING E INDEXACIÓN (MULTI-DOCUMENTO)")
    print("=" * 60)

    # 1. Descubrir todos los PDFs de la carpeta de datos
    pdf_paths = _discover_pdfs(PDF_SOURCE_DIR)
    if not pdf_paths:
        print(f"[ERROR] No se encontró ningún PDF en la carpeta: {PDF_SOURCE_DIR}")
        print("Por favor, coloca los PDFs normativos (LOMLOE, decretos autonómicos, etc.) en 'data'.")
        return False

    print(f"\n[1/3] PDFs detectados ({len(pdf_paths)}):")
    for pdf_path in pdf_paths:
        print(f"  - {pdf_path.name}")

    # 2. Parsear y segmentar cada PDF por separado, acumulando todos los chunks
    chunker = LegislativeChunker()
    all_chunks: List[Document] = []

    print("\n[2/3] Extrayendo texto y segmentando cada documento...")
    for pdf_path in pdf_paths:
        print(f"  → Procesando '{pdf_path.name}'...")
        try:
            pages = PDFParser(pdf_path).parse()
            doc_chunks = chunker.split_documents(pages)
        except Exception as e:
            print(f"[ERROR] Ocurrió un error al procesar '{pdf_path.name}': {e}")
            return False

        print(f"    ✓ {len(doc_chunks)} chunks generados (fuente='{pdf_path.name}').")
        all_chunks.extend(doc_chunks)

    # 3. Inicializar e indexar TODOS los chunks (de todos los documentos) en la BD vectorial Chroma
    print("\n[3/3] Inicializando Chroma DB e indexando con embeddings de Azure OpenAI...")
    try:
        db_manager = VectorStoreManager()
        indexed_count = db_manager.index_documents(all_chunks, clobber=True)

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
        print("Distribución por fuente (documento de origen):")
        for fuente, count in stats.get('source_distribution', {}).items():
            print(f"  - {fuente}: {count} documentos")
        print("=" * 40)
        return True

    except Exception as e:
        print(f"[ERROR] Ocurrió un error en el proceso de indexación: {e}")
        return False
