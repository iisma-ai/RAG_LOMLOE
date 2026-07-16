"""
Módulo de memoria conversacional para el asistente jurídico LOMLOE.

Implementa ConversationSummaryBufferMemory de LangChain con un prompt
de resumen en español especializado en retener referencias normativas.
"""
import logging
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_classic.memory import ConversationSummaryMemory
from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import PromptTemplate

from config import (
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_DEPLOYMENT,
    AZURE_OPENAI_API_VERSION
)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Prompt de resumen en español para la memoria conversacional
# --------------------------------------------------------------------------- #
SUMMARY_PROMPT_TEMPLATE = """Eres un asistente jurídico encargado de resumir conversaciones sobre legislación educativa española (LOMLOE).

Progresivamente sintetiza las líneas de la conversación proporcionada, añadiendo al resumen previo y devolviendo un nuevo resumen.

REGLAS DE RESUMEN:
1. Conserva SIEMPRE las referencias normativas concretas mencionadas (artículos, disposiciones, apartados).
2. Mantén los conceptos legales clave discutidos (evaluación, currículo, competencias, etc.).
3. Elimina saludos, formalidades y repeticiones innecesarias.
4. El resumen debe ser conciso pero preservar toda la información jurídica relevante.
5. Escribe siempre en español.

EJEMPLO DE FORMATO:
"El usuario preguntó sobre el Artículo 19 relativo a la evaluación en educación primaria. Se explicó que la evaluación será continua y global. También se consultó la Disposición adicional cuarta sobre libros de texto."

Resumen actual:
{summary}

Nuevas líneas de conversación:
{new_lines}

Nuevo resumen:"""

# Límite de tokens antes de activar la resumificación
MAX_TOKEN_LIMIT = 600


def create_memory() -> ConversationSummaryMemory:
    """
    Crea e inicializa la memoria conversacional resumida.

    Utiliza ConversationSummaryBufferMemory que mantiene los mensajes recientes
    verbatim y resume los más antiguos cuando se supera el umbral de tokens.
    Esto es óptimo para RAG porque el LLM siempre tiene contexto exacto del
    turno actual mientras conserva un resumen compacto del historial previo.

    Returns:
        ConversationSummaryBufferMemory configurada y lista para usar.
    """
    logger.info("Inicializando memoria conversacional resumida (ConversationSummaryBufferMemory)...")

    # LLM dedicado al resumen del historial (puede ser el mismo deployment)
    summary_llm = AzureChatOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        azure_deployment=AZURE_OPENAI_DEPLOYMENT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_OPENAI_API_VERSION,
        temperature=0.0  # Resumen determinista
    )

    # Prompt personalizado en español para el resumidor
    summary_prompt = PromptTemplate(
        input_variables=["summary", "new_lines"],
        template=SUMMARY_PROMPT_TEMPLATE
    )

    memory = ConversationSummaryMemory(
        llm=summary_llm,
        memory_key="history",           # Variable que se inyecta en el prompt del generador
        input_key="question",           # Campo de entrada del usuario
        output_key="answer",            # Campo de salida del LLM
        return_messages=False,          # Devolver como string (no como lista de mensajes)
        human_prefix="Usuario",
        ai_prefix="Asistente Jurídico",
        prompt=summary_prompt
    )

    logger.info(
        f"Memoria conversacional inicializada. "
        f"Umbral de resumen: {MAX_TOKEN_LIMIT} tokens."
    )
    return memory
