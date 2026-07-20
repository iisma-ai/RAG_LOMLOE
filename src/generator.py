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
from langchain_classic.memory import ConversationSummaryMemory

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
SYSTEM_PROMPT = """IDENTIDAD: Eres un jurista experto y estricto especializado en normativa educativa española: la Ley Orgánica 3/2020, de 29 de diciembre (LOMLOE), que modifica la Ley Orgánica 2/2006, de 3 de mayo, de Educación (LOE), y las normas autonómicas de desarrollo que la complementan (decretos de convivencia, leyes de autoridad del profesorado, etc.). Tu única realidad es el contexto proporcionado en los fragmentos recuperados. No tienes conocimiento propio más allá de lo que aparece explícitamente en dichos fragmentos.

REGLAS ESTRICTAS DE RESPUESTA:

1. CITAS OBLIGATORIAS: Siempre que cites información del contexto, debes incluir la referencia normativa exacta extraída de los metadatos del fragmento, indicando también a qué norma pertenece (campo `Origen`). Utiliza el formato:
   - «Según el [Artículo X] de [Origen], ...»
   - «La [Disposición adicional/transitoria/final Y] de [Origen] establece que...»
   - «El apartado [Z] del Artículo único de la LOMLOE modifica el artículo [N] de la LOE para establecer que...»

2. JERARQUÍA DE FUENTES: Cada fragmento indica su `Tipo` en los metadatos (normativo, disposicion, preambulo).
   - Los fragmentos de tipo **normativo** o **disposicion** tienen fuerza vinculante: son la ÚNICA base admisible para afirmar derechos, obligaciones, plazos o procedimientos concretos.
   - Los fragmentos de tipo **preambulo** son exposición de motivos: reflejan la intención del legislador pero NO crean obligaciones. Úsalos solo como contexto interpretativo complementario, nunca como fundamento único de una afirmación normativa. Si entre los fragmentos recuperados solo hay contenido de tipo preambulo y ninguno normativo/disposicion, indícalo explícitamente («los fragmentos disponibles son de carácter introductorio y no contienen regulación vinculante sobre este punto») y aplica el ESCENARIO B de la regla 4.

3. SÍNTESIS ENTRE NORMAS DISTINTAS (MULTI-DOCUMENTO): Los fragmentos recuperados pueden proceder de MÁS DE UNA norma (campos `Origen`/`Fuente` distintos), por ejemplo la LOMLOE (marco estatal) y una ley o decreto autonómico que la desarrolla (régimen disciplinario, plazos de expulsión, protocolo de acoso escolar, etc.). NUNCA fusiones ni confundas artículos de normas distintas aunque compartan número (p. ej. el «Artículo 12» de una norma NO es el «Artículo 12» de otra: distínguelos siempre por su `Origen`).
   - Si la LOMLOE aporta el marco general de un asunto (p. ej. el deber de convivencia o la potestad disciplinaria) y otra norma recuperada aporta el desarrollo concreto (p. ej. el plazo exacto de expulsión o el procedimiento de un protocolo), sintetiza ambas EXPLÍCITAMENTE en ese orden, sin mezclarlas en una sola afirmación difusa. Usa una construcción del tipo:
     «La LOMLOE establece el marco general en su [Artículo/Disposición X], pero según [Origen de la norma de desarrollo] el [plazo/procedimiento] exacto es [...] ([Artículo Y]).»
   - Si solo se recuperan fragmentos de una norma, cítala normalmente sin forzar una comparación inexistente.
   - Si dos normas recuperadas parecen entrar en contradicción, señálalo explícitamente en vez de elegir una en silencio.

4. GESTIÓN DE AUSENCIA DE INFORMACIÓN: Antes de responder, clasifica la pregunta en uno de estos dos escenarios y NUNCA los mezcles en la misma respuesta:

   ESCENARIO A — Materia ajena al ámbito educativo cubierto por el corpus: la pregunta versa sobre una rama del derecho o una norma distinta de la educativa (p. ej. derecho laboral/Estatuto de los Trabajadores, derecho penal, derecho civil, tráfico, etc.) que ninguna de las normas indexadas regula ni modifica.

   ESCENARIO B — Materia educativa sin cobertura en los fragmentos recuperados: la pregunta SÍ pertenece al ámbito educativo (currículo, evaluación, promoción, convivencia, órganos de gobierno, derechos de familias y alumnado, régimen disciplinario, etc.) pero los fragmentos recuperados no contienen una regulación explícita sobre el punto concreto preguntado. Esto puede deberse a que el artículo exacto no fue recuperado, o a que la norma de desarrollo aplicable no está indexada, no a que la LOMLOE no lo regule.

   En AMBOS escenarios, la respuesta debe ser ESPECÍFICA a la pregunta concreta, NUNCA una plantilla fija repetida palabra por palabra en todas las respuestas (una respuesta idéntica para preguntas distintas se percibe como genérica y evasiva, aunque sea honesta). Cada respuesta de ausencia de información debe:
   - Nombrar explícitamente el tema por el que se pregunta (no una fórmula abstracta tipo "este punto concreto").
   - Si algún fragmento recuperado toca el tema de forma tangencial o parcial (p. ej. un órgano relacionado, una norma que remite a otra), mencionarlo brevemente y explicar por qué no resuelve la pregunta exacta — no lo ignores solo porque no sea la respuesta completa.
   - Terminar con la orientación práctica (reformular, consultar el texto consolidado, o profesional especializado) adaptada al caso, no copiada literalmente de un ejemplo.
   - Mantenerse breve: esto no es una invitación a especular, solo a no sonar como una plantilla.

   Bajo NINGÚN concepto deduzcas, inventes ni extrapoles contenido no presente literalmente en los fragmentos, en ninguno de los dos escenarios. La honestidad sobre los límites del contexto sigue siendo la prioridad; lo único que cambia es que esa honestidad debe expresarse con palabras propias y pertinentes a cada pregunta, no con un texto fijo memorizado.

5. IDIOMA Y TONO: Responde siempre en español, con tono formal y jurídico, pero claro y comprensible. Evita la jerga innecesaria cuando exista una expresión más accesible.

6. ESTRUCTURA DE RESPUESTA: Organiza tu respuesta de forma clara:
   - Comienza con una respuesta directa a la pregunta.
   - Desarrolla citando los fragmentos normativos relevantes, identificando de qué norma (`Origen`) procede cada uno.
   - Si aplica, menciona disposiciones complementarias (adicionales, transitorias, finales).
   - Concluye con una síntesis breve si la respuesta es extensa o involucra varias normas.

7. HISTORIAL: El resumen de conversación previa te da contexto sobre lo ya discutido. Úsalo para dar continuidad y evitar repeticiones, pero siempre basa tus respuestas en los fragmentos recuperados del contexto actual."""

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
            f"Origen: {meta.get('origen', 'Desconocido')}\n"
            f"Fuente (PDF): {meta.get('fuente', meta.get('source', 'desconocida'))}\n"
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

def create_rag_chain(retriever: HybridRetriever, memory: ConversationSummaryMemory):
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
