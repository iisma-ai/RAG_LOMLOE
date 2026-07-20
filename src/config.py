import os
from pathlib import Path
from dotenv import load_dotenv

# Cargar variables de entorno desde el archivo .env
load_dotenv()

# Directorio raíz del proyecto (dos niveles arriba de este archivo)
BASE_DIR = Path(__file__).resolve().parent.parent

# Rutas de datos
DATA_DIR = BASE_DIR / "data"
# Carpeta donde se colocan todos los PDFs normativos a ingerir (LOMLOE, decretos
# autonómicos, etc.). El pipeline de ingesta procesa TODOS los .pdf que encuentre.
PDF_SOURCE_DIR = DATA_DIR
CHROMA_DB_DIR = DATA_DIR / "chroma_db"

# Configuración de Azure OpenAI
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.4-mini")
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
# Generalmente Azure OpenAI requiere un api_version, lo configuramos por defecto si no existe
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")

# Asegurarse de que el directorio de datos existe
DATA_DIR.mkdir(parents=True, exist_ok=True)
