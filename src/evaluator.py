"""
Módulo de evaluación automatizada del asistente jurídico LOMLOE.

Implementa dos métricas reference-free directamente con el LLM de Azure OpenAI,
sin depender de RAGAS (incompatible con la versión actual de langchain-community):
    - Faithfulness: ¿La respuesta se basa exclusivamente en los fragmentos de contexto?
    - Answer Relevancy: ¿La respuesta es relevante y responde a la pregunta del usuario?
"""
import json
import logging
from typing import List, Dict

from langchain_openai import AzureChatOpenAI

from config import (
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_DEPLOYMENT,
    AZURE_OPENAI_API_VERSION
)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Configuración del LLM evaluador
# --------------------------------------------------------------------------- #
def get_evaluator_llm():
    """Retorna la instancia de AzureChatOpenAI para la evaluación.

    temperature=0.0 + seed fijo para maximizar el determinismo: con solo
    temperature=0.0 se observó variación entre llamadas con el mismo prompt
    (no-determinismo de bajo nivel del backend), lo que producía puntuaciones
    de fidelidad distintas para respuestas textualmente idénticas.
    """
    return AzureChatOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        azure_deployment=AZURE_OPENAI_DEPLOYMENT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_OPENAI_API_VERSION,
        temperature=0.0,  # Determinístico para evaluaciones
        seed=42,          # Semilla fija: refuerza la reproducibilidad junto a temperature=0.0
        top_p=1.0
    )


# --------------------------------------------------------------------------- #
# Prompts de evaluación
# --------------------------------------------------------------------------- #
FAITHFULNESS_PROMPT = """Eres un evaluador de fidelidad de respuestas de un sistema RAG jurídico.

REGLA DE PRIORIDAD (compruébala PRIMERO, antes de cualquier otro análisis):
Si la respuesta, en su totalidad o en su conclusión, se limita a indicar que la
información no está disponible en los fragmentos recuperados, que no hay una
regulación explícita sobre el punto, o remite a consultar la ley o a un
profesional — SIN afirmar ningún hecho legal concreto que no provenga
literalmente del contexto — entonces faithfulness = 1.0 de forma AUTOMÁTICA E
INNEGOCIABLE. El modelo no ha alucinado, ha sido honesto sobre los límites de
su contexto. NO analices frase por frase en ese caso: asigna 1.0 directamente
y termina. Esta regla se aplica igualmente si la respuesta añade contexto
general que sí está presente literalmente en los fragmentos junto con el
reconocimiento de que no cubre el punto exacto preguntado.

Solo si la respuesta AFIRMA información legal concreta (derechos, plazos,
obligaciones, procedimientos, cifras) continúa con el siguiente análisis
detallado:

CONTEXTO RECUPERADO:
{context}

RESPUESTA A EVALUAR:
{answer}

INSTRUCCIONES (aplican solo si NO se activó la regla de prioridad anterior):
1. Identifica cada afirmación factual concreta en la respuesta.
2. Para cada afirmación, verifica si está explícitamente respaldada por el contexto.
3. Calcula: faithfulness = (afirmaciones respaldadas) / (total de afirmaciones).

Responde ÚNICAMENTE con un JSON válido con esta estructura exacta:
{{"score": <float entre 0.0 y 1.0>, "reasoning": "<breve justificación en español, indicando explícitamente si se aplicó la regla de prioridad>"}}"""

RELEVANCY_PROMPT = """Eres un evaluador de relevancia de respuestas de un sistema RAG jurídico.

Tu tarea: Evaluar si la respuesta del asistente es relevante y responde directamente a la pregunta del usuario.

PREGUNTA DEL USUARIO:
{question}

RESPUESTA DEL ASISTENTE:
{answer}

INSTRUCCIONES:
1. Evalúa si la respuesta aborda directamente lo que el usuario preguntó.
2. Penaliza respuestas que divagan, son genéricas o no responden la pregunta.
3. Una respuesta que reconozca que no tiene información pero lo haga de forma clara y directa puede recibir una puntuación media-alta.

Responde ÚNICAMENTE con un JSON válido con esta estructura exacta:
{{"score": <float entre 0.0 y 1.0>, "reasoning": "<breve justificación en español>"}}"""


# --------------------------------------------------------------------------- #
# Función auxiliar para parsear respuesta JSON del LLM
# --------------------------------------------------------------------------- #
def _parse_llm_json(response_text: str) -> dict:
    """Intenta extraer un JSON de la respuesta del LLM."""
    text = response_text.strip()

    # Intentar parsear directamente
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Buscar JSON dentro de bloques de código markdown
    if "```" in text:
        for block in text.split("```"):
            block = block.strip()
            if block.startswith("json"):
                block = block[4:].strip()
            try:
                return json.loads(block)
            except json.JSONDecodeError:
                continue

    # Buscar el primer { ... } en el texto
    start = text.find("{")
    end = text.rfind("}") + 1
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass

    logger.warning(f"No se pudo parsear JSON de la respuesta del LLM: {text[:200]}")
    return {"score": 0.0, "reasoning": "Error al parsear la respuesta del evaluador."}


# --------------------------------------------------------------------------- #
# Función principal de evaluación
# --------------------------------------------------------------------------- #
def evaluate_turn(question: str, answer: str, contexts: List[str]) -> Dict[str, float]:
    """
    Evalúa un turno de conversación usando el LLM como evaluador.

    Args:
        question: Pregunta del usuario.
        answer: Respuesta del LLM.
        contexts: Lista de fragmentos de contexto recuperados.

    Returns:
        Dict con puntuaciones: {"faithfulness": float, "answer_relevancy": float}
    """
    try:
        llm = get_evaluator_llm()

        # Preparar el contexto
        if not contexts or not any(contexts):
            context_text = "No se recuperaron fragmentos relevantes."
        else:
            context_text = "\n\n---\n\n".join(contexts)

        # --- Evaluar Faithfulness ---
        logger.info("Evaluando Faithfulness...")
        faith_prompt = FAITHFULNESS_PROMPT.format(context=context_text, answer=answer)
        faith_response = llm.invoke(faith_prompt)
        faith_result = _parse_llm_json(faith_response.content)
        faithfulness_score = max(0.0, min(1.0, float(faith_result.get("score", 0.0))))

        # --- Evaluar Answer Relevancy ---
        logger.info("Evaluando Answer Relevancy...")
        rel_prompt = RELEVANCY_PROMPT.format(question=question, answer=answer)
        rel_response = llm.invoke(rel_prompt)
        rel_result = _parse_llm_json(rel_response.content)
        relevancy_score = max(0.0, min(1.0, float(rel_result.get("score", 0.0))))

        scores = {
            "faithfulness": faithfulness_score,
            "answer_relevancy": relevancy_score,
        }

        logger.info(
            f"✓ Evaluación completada. "
            f"Fidelidad: {scores['faithfulness']:.2f} | "
            f"Relevancia: {scores['answer_relevancy']:.2f}"
        )

        return scores

    except Exception as e:
        logger.error(f"❌ Error durante la evaluación: {e}", exc_info=True)
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "error": str(e)
        }


# --------------------------------------------------------------------------- #
# Función auxiliar: Formatear métricas para consola
# --------------------------------------------------------------------------- #
def format_metrics_display(scores: Dict[str, float]) -> str:
    """
    Formatea las puntuaciones para mostrar en consola.

    Args:
        scores: Diccionario con puntuaciones de métricas.

    Returns:
        Cadena formateada para mostrar.
    """
    if "error" in scores:
        return f"[MÉTRICAS] ⚠️ Error en evaluación: {scores['error']}"

    faithfulness = scores.get("faithfulness", 0.0)
    answer_relevancy = scores.get("answer_relevancy", 0.0)

    # Iconos según nivel de confianza
    faith_icon = "🟢" if faithfulness >= 0.8 else "🟡" if faithfulness >= 0.6 else "🔴"
    relevancy_icon = "🟢" if answer_relevancy >= 0.8 else "🟡" if answer_relevancy >= 0.6 else "🔴"

    return (
        f"[MÉTRICAS] 📊 {faith_icon} Fidelidad: {faithfulness:.2f} | "
        f"{relevancy_icon} Relevancia: {answer_relevancy:.2f}"
    )
