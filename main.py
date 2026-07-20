"""
Asistente RAG Jurídico — LOMLOE
================================
Punto de entrada principal. Contiene únicamente:
- Configuración de logging.
- Menú principal (Ingesta / Consulta conversacional).
- Bucle de conversación con inicialización de la cadena LCEL.

Toda la lógica de negocio está delegada en módulos especializados:
- ingest.py    → Pipeline de ingesta (parseo, chunking, indexación).
- retriever.py → Recuperación híbrida + Cross-Encoder re-ranking.
- generator.py → Cadena LCEL + System Prompt anti-alucinaciones.
- memory.py    → Memoria conversacional resumida.
"""
import sys
import os
import logging
from pathlib import Path

# Forzar codificación UTF-8 en Windows para evitar UnicodeEncodeError con
# caracteres especiales (emoji, box-drawing, etc.) en consolas cp1252
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Añadir src al path de ejecución para que pueda importar módulos locales
sys.path.append(str(Path(__file__).resolve().parent / "src"))

# --------------------------------------------------------------------------- #
# Configuración de logging
# --------------------------------------------------------------------------- #
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

# Definimos logs detallados solo para nuestros módulos
for module in ["parser", "chunker", "vector_store", "retriever", "generator", "memory", "ingest"]:
    logging.getLogger(module).setLevel(logging.INFO)


# --------------------------------------------------------------------------- #
# Bucle de consulta conversacional
# --------------------------------------------------------------------------- #

def run_conversation():
    """
    Inicializa la cadena LCEL completa (retriever + memoria + generador)
    y ejecuta un bucle de conversación interactivo por consola.
    """
    # Importaciones tardías para no cargar modelos pesados al arrancar el menú
    from vector_store import VectorStoreManager
    from retriever import HybridRetriever
    from memory import create_memory
    from generator import create_rag_chain
    from evaluator import evaluate_turn, format_metrics_display

    print("\n[INFO] Inicializando componentes del asistente...")
    print("  → Conectando a Chroma DB...")

    try:
        db_manager = VectorStoreManager()
        stats = db_manager.get_collection_stats()
        if stats["total_documents"] == 0:
            print("[ADVERTENCIA] La base de datos vectorial está vacía.")
            print("Por favor, ejecuta primero el pipeline de ingesta (Opción 1).")
            return
        print(f"  → Base de datos cargada: {stats['total_documents']} documentos indexados.")
    except Exception as e:
        print(f"[ERROR] No se pudo conectar a Chroma DB: {e}")
        return

    print("  → Cargando modelo Cross-Encoder para re-ranking...")
    try:
        retriever = HybridRetriever(db_manager)
    except Exception as e:
        print(f"[ERROR] No se pudo inicializar el retriever: {e}")
        return

    print("  → Configurando memoria conversacional...")
    memory = create_memory()

    print("  → Ensamblando cadena RAG (LCEL)...")
    chain = create_rag_chain(retriever, memory)

    # --- Bucle conversacional ---
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║" + " ASISTENTE JURÍDICO RAG — LOMLOE ".center(58) + "║")
    print("║" + " Modo Conversacional con Memoria ".center(58) + "║")
    print("╚" + "═" * 58 + "╝")
    print("Escribe tu pregunta sobre la LOMLOE.")
    print("Comandos: 'salir' para volver al menú | 'reset' para limpiar historial")
    print("=" * 60)

    while True:
        try:
            question = input("\n📌 Tu pregunta: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n¡Hasta pronto!")
            break

        if not question:
            continue

        if question.lower() in ["salir", "exit", "q"]:
            break

        if question.lower() == "reset":
            memory.clear()
            print("[INFO] Historial de conversación borrado.")
            continue

        print("\n⏳ Procesando consulta...\n")

        try:
            # Invocar la cadena LCEL
            answer = chain.invoke({"question": question})

            # Mostrar respuesta
            print("─" * 60)
            print("📜 RESPUESTA DEL ASISTENTE JURÍDICO:")
            print("─" * 60)
            print(answer)
            print("─" * 60)

            # --- EVALUACIÓN AUTOMÁTICA CON RAGAS ---
            print("\n⏳ Evaluando respuesta...\n")
            
            # Recuperar los fragmentos de contexto para la evaluación
            retrieved_docs = retriever.retrieve(question)
            contexts = [doc.page_content for doc in retrieved_docs]
            
            # Evaluar el turno de conversación
            scores = evaluate_turn(question, answer, contexts)
            
            # Mostrar métricas
            metrics_display = format_metrics_display(scores)
            print(metrics_display)
            print("─" * 60)

            # Guardar el turno en la memoria conversacional
            memory.save_context(
                {"question": question},
                {"answer": answer}
            )

        except Exception as e:
            print(f"[ERROR] Error al procesar la consulta: {e}")
            logging.getLogger(__name__).error(f"Error en cadena RAG: {e}", exc_info=True)


# --------------------------------------------------------------------------- #
# Menú principal
# --------------------------------------------------------------------------- #

def main():
    while True:
        print("\n" + "╔" + "═" * 48 + "╗")
        print("║" + " ASISTENTE RAG JURÍDICO — LOMLOE ".center(48) + "║")
        print("╚" + "═" * 48 + "╝")
        print("1. Ingerir y segmentar PDF de la LOMLOE (Indexar en Chroma)")
        print("2. Modo conversacional (Consultas con memoria y citas)")
        print("3. Salir")

        choice = input("\nElige una opción (1-3): ").strip()

        if choice == "1":
            from ingest import run_ingestion_pipeline
            run_ingestion_pipeline()
        elif choice == "2":
            run_conversation()
        elif choice == "3":
            print("\n¡Hasta pronto!")
            break
        else:
            print("[OPCIÓN INVÁLIDA] Por favor, selecciona una opción válida (1, 2 o 3).")


if __name__ == "__main__":
    main()
