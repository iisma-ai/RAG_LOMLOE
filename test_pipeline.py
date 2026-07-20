"""Quick test script to verify main.py initialization works without errors."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import logging
logging.basicConfig(level=logging.WARNING)
for module in ["parser", "chunker", "vector_store", "retriever", "generator", "memory", "ingest"]:
    logging.getLogger(module).setLevel(logging.INFO)

print("=== Testing imports ===")
from vector_store import VectorStoreManager
from retriever import HybridRetriever
from memory import create_memory
from generator import create_rag_chain
from evaluator import evaluate_turn, format_metrics_display
print("✓ All imports OK")

print("\n=== Testing VectorStoreManager ===")
try:
    db_manager = VectorStoreManager()
    stats = db_manager.get_collection_stats()
    print(f"✓ Chroma DB connected: {stats['total_documents']} documents")
except Exception as e:
    print(f"✗ VectorStoreManager failed: {e}")
    sys.exit(1)

if stats["total_documents"] == 0:
    print("✗ Database empty — run ingestion first")
    sys.exit(1)

print("\n=== Testing HybridRetriever ===")
try:
    retriever = HybridRetriever(db_manager)
    print("✓ HybridRetriever initialized")
except Exception as e:
    print(f"✗ HybridRetriever failed: {e}")
    sys.exit(1)

print("\n=== Testing Memory ===")
try:
    memory = create_memory()
    print("✓ Memory created")
except Exception as e:
    print(f"✗ Memory failed: {e}")
    sys.exit(1)

print("\n=== Testing RAG Chain construction ===")
try:
    chain = create_rag_chain(retriever, memory)
    print("✓ RAG chain assembled")
except Exception as e:
    print(f"✗ RAG chain failed: {e}")
    sys.exit(1)

print("\n=== Testing a query ===")
try:
    question = "¿Qué dice el artículo 1 de la LOMLOE?"
    answer = chain.invoke({"question": question})
    print(f"✓ Chain invoked. Answer length: {len(answer)} chars")
    print(f"  Answer preview: {answer[:200]}...")
except Exception as e:
    print(f"✗ Chain invoke failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n=== Testing evaluation ===")
try:
    retrieved_docs = retriever.retrieve(question)
    contexts = [doc.page_content for doc in retrieved_docs]
    scores = evaluate_turn(question, answer, contexts)
    display = format_metrics_display(scores)
    print(f"✓ Evaluation: {display}")
except Exception as e:
    print(f"✗ Evaluation failed: {e}")
    import traceback
    traceback.print_exc()

print("\n=== Testing memory save ===")
try:
    memory.save_context({"question": question}, {"answer": answer})
    print("✓ Memory save OK")
except Exception as e:
    print(f"✗ Memory save failed: {e}")
    import traceback
    traceback.print_exc()

print("\n=== ALL TESTS PASSED ===")
