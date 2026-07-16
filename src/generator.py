"""
Módulo generador del asistente jurídico LOMLOE.

Contiene:
- System Prompt anti-alucinaciones con identidad de jurista estricto.
- Función de formateo de documentos recuperados con metadatos para citas.
- Cadena LCEL que integra retriever, memoria y LLM generador.
"""
import logging
from typing import List

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_openai import AzureChatOpenAI
from langchain_classic.memory import ConversationSummaryBufferMemory

from config import (
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_DEPLOYMENT,
    AZURE_OPENAI_API_VERSION
)
from retriever import HybridRetriever

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# System Prompt del Generador (Anti-alucinaciones)
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """IDENTIDAD: Eres un jurista experto y estricto especializado en la Ley Orgánica 3/2020, de 29 de diciembre (LOMLOE), que modifica la Ley Orgánica 2/2006, de 3 de mayo, de Educación (LOE). Tu única realidad es el contexto proporcionado en los fragmentos recuperados. No tienes conocimiento propio más allá de lo que aparece explícitamente en dichos fragmentos.

REGLAS ESTRICTAS DE RESPUESTA:

1. CITAS OBLIGATORIAS: Siempre que cites información del contexto, debes incluir la referencia normativa exacta extraída de los metadatos del fragmento. Utiliza el formato:
   - «Según el [Artículo X], ...»
   - «La [Disposición adicional/transitoria/final Y] establece que...»
   - «El apartado [Z] del Artículo único de la LOMLOE modifica el artículo [N] de la LOE para establecer que...»

2. PROHIBICIÓN ABSOLUTA DE DEDUCCIÓN: Si el usuario pregunta algo que NO está explícitamente en los fragmentos proporcionados, NO deduzcas, inventes ni extrapoles. Activa obligatoriamente la siguiente cláusula de escape:
   «La información disponible en los fragmentos recuperados de la LOMLOE no contiene una regulación explícita sobre este punto. Te recomiendo consultar directamente el texto consolidado de la ley o acudir a un profesional jurídico especializado.»

3. IDIOMA Y TONO: Responde siempre en español, con tono formal y jurídico, pero claro y comprensible. Evita la jerga innecesaria cuando exista una expresión más accesible.

4. ESTRUCTURA DE RESPUESTA: Organiza tu respuesta de forma clara:
   - Comienza con una respuesta directa a la pregunta.
   - Desarrolla citando los fragmentos normativos relevantes.
   - Si aplica, menciona disposiciones complementarias (adicionales, transitorias, finales).
   - Concluye con una síntesis breve si la respuesta es extensa.

5. HISTORIAL: El resumen de conversación previa te da contexto sobre lo ya discutido. Úsalo para dar continuidad y evitar repeticiones, pero siempre basa tus respuestas en los fragmentos recuperados del contexto actual."""

# --------------------------------------------------------------------------- #
# Formateo de documentos recuperados
# --------------------------------------------------------------------------- #

def format_retrieved_docs(docs: List[Document]) -> str:
    """
    Transforma los documentos recuperados en un bloque de texto estructurado
    con metadatos extraídos para que el LLM pueda citar correctamente.

    Args:
        docs: Lista de documentos del retriever.

    Returns:
        Texto formateado con los fragmentos y sus metadatos.
    """
    if not docs:
        return "[No se recuperaron fragmentos relevantes para esta consulta.]"

    formatted_parts = []
    for idx, doc in enumerate(docs, 1):
        meta = doc.metadata
        header = (
            f"--- FRAGMENTO {idx} ---\n"
            f"Origen: {meta.get('origen', 'LOMLOE')}\n"
            f"Tipo: {meta.get('tipo', 'desconocido')}\n"
            f"Referencia: {meta.get('article', 'No especificado')}\n"
            f"Apartado: {meta.get('apartado', 'N/A')}\n"
            f"Sección: {meta.get('section', 'N/A')}\n"
            f"Páginas PDF: {meta.get('start_page', '?')}-{meta.get('end_page', '?')}"
        )
        formatted_parts.append(f"{header}\n\n{doc.page_content.strip()}")

    return "\n\n".join(formatted_parts)


# --------------------------------------------------------------------------- #
# Construcción de la cadena LCEL
# --------------------------------------------------------------------------- #

def create_rag_chain(retriever: HybridRetriever, memory: ConversationSummaryBufferMemory):
    """
    Construye la cadena RAG completa usando LCEL (LangChain Expression Language).

    Pipeline:
    1. Recibe la pregunta del usuario.
    2. En paralelo: recupera documentos relevantes + carga historial de memoria.
    3. Formatea el contexto con metadatos para citas.
    4. Inyecta todo en el prompt del generador.
    5. Envía al LLM y parsea la salida.

    Args:
        retriever: Instancia de HybridRetriever configurada.
        memory: Instancia de ConversationSummaryBufferMemory.

    Returns:
        Cadena LCEL lista para invocar con {"question": "..."}.
    """
    logger.info("Construyendo cadena RAG con LCEL...")

    # LLM generador
    llm = AzureChatOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        model_name="gpt-4",
        azure_deployment=AZURE_OPENAI_DEPLOYMENT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_OPENAI_API_VERSION,
        temperature=0.1  # Baja temperatura para respuestas jurídicas precisas
    )

    # Prompt template con variables: system, history, context, question
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human",
         "Historial de conversación previa:\n{history}\n\n"
         "Fragmentos normativos recuperados:\n{context}\n\n"
         "Pregunta del usuario:\n{question}")
    ])

    # Funciones auxiliares para el pipeline LCEL
    def retrieve_and_format(inputs: dict) -> str:
        """Recupera documentos y los formatea con metadatos."""
        question = inputs["question"]
        docs = retriever.retrieve(question)
        return format_retrieved_docs(docs)

    def load_history(inputs: dict) -> str:
        """Carga el historial resumido de la memoria."""
        mem_vars = memory.load_memory_variables({})
        return mem_vars.get("history", "No hay historial previo.")

    # Cadena LCEL: enrichment → prompt → LLM → parser
    chain = (
        RunnablePassthrough.assign(
            context=RunnableLambda(retrieve_and_format),
            history=RunnableLambda(load_history)
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    logger.info("✓ Cadena RAG LCEL construida correctamente.")
    return chain
