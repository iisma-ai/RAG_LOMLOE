"""
Módulo de evaluación automatizada usando RAGAS.

Contiene:
- Configuración de RAGAS con métricas reference-free (Faithfulness, Answer Relevancy).
- Función de evaluación que recibe pregunta, respuesta y contextos.
- Integración con cliente de Azure OpenAI para cálculos de métricas.
"""
import logging
from typing import List, Dict
from datasets import Dataset
from ragas.metrics import faithfulness, answer_relevancy
from ragas import evaluate
from langchain_openai import AzureChatOpenAI

from config import (
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_DEPLOYMENT,
    AZURE_OPENAI_API_VERSION
)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Configuración del LLM evaluador (mismo cliente de Azure OpenAI)
# --------------------------------------------------------------------------- #
def get_evaluator_llm():
    """Retorna la instancia de AzureChatOpenAI para RAGAS."""
    return AzureChatOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        model_name="gpt-4",
        azure_deployment=AZURE_OPENAI_DEPLOYMENT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_OPENAI_API_VERSION,
        temperature=0.0  # Determinístico para evaluaciones
    )


# --------------------------------------------------------------------------- #
# Función principal de evaluación
# --------------------------------------------------------------------------- #

def evaluate_turn(question: str, answer: str, contexts: List[str]) -> Dict[str, float]:
    """
    Evalúa un turno de conversación (pregunta-respuesta-contextos) 
    usando RAGAS con métricas reference-free.

    Args:
        question (str): Pregunta del usuario.
        answer (str): Respuesta del LLM.
        contexts (List[str]): Lista de fragmentos de contexto recuperados.

    Returns:
        Dict[str, float]: Diccionario con puntuaciones:
            {
                "faithfulness": float (0.0-1.0),
                "answer_relevancy": float (0.0-1.0)
            }
    """
    try:
        # Verificar que los contextos no estén vacíos
        if not contexts or not any(contexts):
            logger.warning("⚠️ Lista de contextos vacía o nula. Evaluación parcial.")
            contexts = ["No se recuperaron fragmentos relevantes."]

        # Crear dataset en formato HuggingFace esperado por RAGAS
        # RAGAS espera una estructura con "question", "answer" y "contexts" (lista)
        dataset_dict = {
            "question": [question],
            "answer": [answer],
            "contexts": [contexts],  # RAGAS espera una lista de listas
        }
        dataset = Dataset.from_dict(dataset_dict)

        logger.info("Evaluando respuesta con RAGAS (Faithfulness, Answer Relevancy)...")

        # Obtener el LLM evaluador
        llm = get_evaluator_llm()

        # Ejecutar evaluación con las dos métricas reference-free
        # (sin necesidad de ground_truth)
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy],
            llm=llm
        )

        # Extraer puntuaciones
        scores = {
            "faithfulness": float(result["faithfulness"].tolist()[0])
                if "faithfulness" in result else 0.0,
            "answer_relevancy": float(result["answer_relevancy"].tolist()[0])
                if "answer_relevancy" in result else 0.0,
        }

        logger.info(
            f"✓ Evaluación completada. "
            f"Fidelidad: {scores['faithfulness']:.2f} | "
            f"Relevancia: {scores['answer_relevancy']:.2f}"
        )

        return scores

    except Exception as e:
        logger.error(f"❌ Error durante la evaluación con RAGAS: {e}", exc_info=True)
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
    Formatea las puntuaciones de RAGAS para mostrar en consola.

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
