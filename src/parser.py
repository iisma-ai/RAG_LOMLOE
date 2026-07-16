from pathlib import Path
from typing import List
import logging
from pypdf import PdfReader
from langchain_core.documents import Document

# Configurar logging básico
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PDFParser:
    """Clase encargada de leer y extraer texto página por página de un archivo PDF."""
    
    def __init__(self, file_path: Path):
        self.file_path = Path(file_path)

    def parse(self) -> List[Document]:
        """
        Lee el PDF y retorna una lista de objetos Document (uno por página).
        """
        if not self.file_path.exists():
            logger.error(f"El archivo PDF no existe en la ruta: {self.file_path}")
            raise FileNotFoundError(f"El archivo PDF no existe en la ruta: {self.file_path}")

        logger.info(f"Iniciando el parseo del PDF: {self.file_path.name}")
        reader = PdfReader(self.file_path)
        documents = []

        for page_idx, page in enumerate(reader.pages):
            text = page.extract_text()
            if not text or not text.strip():
                # Páginas vacías o imágenes sin texto
                logger.warning(f"La página {page_idx + 1} está vacía o no se pudo extraer texto.")
                continue
            
            # Mantenemos el texto casi íntegro para que la segmentación por patrones Regex
            # funcione de manera precisa sobre la estructura original.
            metadata = {
                "source": self.file_path.name,
                "page": page_idx + 1,
                "total_pages": len(reader.pages)
            }
            
            doc = Document(page_content=text, metadata=metadata)
            documents.append(doc)
            
        logger.info(f"Parseo completado. Se extrajeron {len(documents)} páginas de texto.")
        return documents
