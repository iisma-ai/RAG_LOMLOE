import sys, json, logging, os
sys.path.insert(0, 'src')

logging.basicConfig(level=logging.WARNING, format="%(name)s - %(message)s")

from vector_store import VectorStoreManager
from retriever import HybridRetriever
from generator import create_rag_chain
from memory import create_memory
from evaluator import evaluate_turn

OUT_FILE = "batch_eval_results.jsonl"

QUERIES = [
    ("decreto_convivencia", "Mi hijo se peleó con un compañero en el patio, ¿eso qué tipo de falta es según la normativa?"),
    ("decreto_convivencia", "¿Cuánto tiempo puede estar mi hija sin ir a clase si la expulsan por algo grave?"),
    ("decreto_convivencia", "¿Qué es la comisión de convivencia y quién forma parte de ella?"),
    ("decreto_convivencia", "Si un profesor me cita para hablar de una sanción a mi hijo, ¿tienen que avisarme por escrito?"),
    ("decreto_convivencia", "¿Puede un director cambiar de centro a un alumno como castigo?"),
    ("decreto_convivencia", "¿En cuánto tiempo prescribe una falta leve en el colegio?"),
    ("decreto_convivencia", "¿Qué pasa si mi hijo falsifica una nota de un examen?"),
    ("decreto_convivencia", "¿Los alumnos tienen que reparar los daños que hacen en el instituto?"),
    ("decreto_convivencia", "¿Se puede sancionar a un alumno por algo que hizo fuera del colegio?"),
    ("decreto_convivencia", "¿Qué garantías tiene un alumno cuando le abren un expediente disciplinario?"),
    ("ley_autoridad_profesor", "¿Es verdad que lo que dice un profesor en un informe se presume cierto?"),
    ("ley_autoridad_profesor", "¿Los profesores tienen algún tipo de protección legal si les agrede un alumno?"),
    ("ley_autoridad_profesor", "¿Qué autoridad tiene el director de un instituto en Madrid?"),
    ("ley_autoridad_profesor", "Como padre, ¿qué obligaciones tengo respecto a la convivencia del centro?"),
    ("ley_autoridad_profesor", "¿Los profesores pueden tomar decisiones rápidas en clase sin consultar a nadie?"),
    ("ley_autoridad_profesor", "¿Qué pasa si insulto a un profesor delante de mis compañeros?"),
    ("ley_autoridad_profesor", "¿Tienen los jefes de estudios la misma autoridad que el director?"),
    ("ley_autoridad_profesor", "¿Qué es la Ley de Autoridad del Profesor y a quién protege exactamente?"),
    ("lomloe", "Mi hijo ha suspendido 3 asignaturas, ¿le pueden hacer repetir curso?"),
    ("lomloe", "¿Qué cambios trajo la LOMLOE en la evaluación de primaria?"),
    ("lomloe", "¿Es obligatoria la religión en el colegio ahora?"),
    ("lomloe", "¿Cómo funciona la atención a los alumnos con necesidades educativas especiales?"),
    ("lomloe", "¿Qué es eso de las competencias clave que meten ahora en el currículo?"),
    ("lomloe", "¿Los centros tienen que fomentar el uso de tecnología digital?"),
    ("lomloe", "¿Qué órganos de gobierno tiene que tener un colegio según la ley?"),
    ("lomloe", "¿Qué dice la ley sobre la igualdad entre niños y niñas en la escuela?"),
    ("lomloe", "¿Se puede estudiar FP básica sin haber terminado la ESO?"),
    ("lomloe", "¿Qué funciones tiene la inspección educativa?"),
    ("lomloe", "¿Cómo se regula la educación en casa, tipo homeschooling?"),
    ("lomloe", "¿Qué es el consejo escolar y quién puede formar parte?"),
    ("sintesis_cruzada", "Si hay un caso de acoso escolar grave, ¿qué dice la ley que hay que hacer y quién decide la sanción?"),
    ("sintesis_cruzada", "¿Qué autoridad legal respalda a un profesor cuando aplica una medida disciplinaria en Madrid?"),
    ("sintesis_cruzada", "¿Cómo se combina el deber de convivencia de la LOMLOE con las sanciones concretas que puede poner un centro?"),
    ("sintesis_cruzada", "Un alumno ha grabado y difundido un vídeo humillando a otro compañero, ¿qué consecuencias tiene y qué normativa lo regula?"),
    ("sintesis_cruzada", "¿Qué relación hay entre el plan de convivencia del centro y la autoridad del profesorado?"),
    ("sintesis_cruzada", "¿Qué dice la normativa sobre reincidencia en faltas de convivencia?"),
    ("articulo_especifico", "¿Qué establece el artículo 124 de la LOMLOE?"),
    ("articulo_especifico", "Explícame el artículo 35 del decreto de convivencia"),
    ("articulo_especifico", "¿Qué dice el artículo 5 sobre autoridad pública?"),
    ("articulo_especifico", "Resume el artículo 1 de la ley de autoridad del profesor"),
    ("materia_ajena", "¿Cuánto tiempo tengo para reclamar una devolución de un producto que compré online?"),
    ("materia_ajena", "Mi vecino no para de hacer ruido por la noche, ¿qué puedo hacer legalmente?"),
    ("materia_ajena", "¿Cuáles son los plazos para presentar la declaración de la renta?"),
    ("materia_ajena", "Me han puesto una multa de tráfico que creo que es injusta, ¿cómo la recurro?"),
    ("sin_cobertura", "¿Cuál es el sueldo medio de un profesor de secundaria en España?"),
    ("sin_cobertura", "¿Qué ratio de alumnos por profesor está permitido en un aula?"),
    ("sin_cobertura", "¿Hay ayudas para comedor escolar para familias con pocos recursos?"),
    ("sin_cobertura", "¿Cuándo se van a construir nuevos institutos en mi zona?"),
    ("vago_conversacional", "Hola, no sé muy bien cómo funciona esto pero mi hijo está teniendo problemas en el instituto y no sé qué hacer, ¿me puedes ayudar?"),
    ("vago_conversacional", "Buenas, tengo una duda random: ¿un profesor puede castigar a toda la clase por lo que hizo uno solo?"),
]

assert len(QUERIES) == 50, f"esperaba 50, tengo {len(QUERIES)}"

# Resumable: cargar lo ya hecho
done_keys = set()
if os.path.exists(OUT_FILE):
    with open(OUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done_keys.add((rec["idx"]))
            except Exception:
                pass

print(f"Ya completadas: {len(done_keys)}/{len(QUERIES)}", file=sys.stderr)

print("Inicializando componentes (retriever, memoria, cadena RAG)...", file=sys.stderr)
db = VectorStoreManager()
retriever = HybridRetriever(db)
memory = create_memory()
chain = create_rag_chain(retriever, memory)

with open(OUT_FILE, "a", encoding="utf-8") as fout:
    for idx, (cat, q) in enumerate(QUERIES):
        if idx in done_keys:
            continue
        print(f"\n[{idx+1}/50] ({cat}) {q}", file=sys.stderr)
        try:
            answer = chain.invoke({"question": q})
            docs = retriever.retrieve(q)
            contexts = [d.page_content for d in docs]
            scores = evaluate_turn(q, answer, contexts)
            rec = {
                "idx": idx, "categoria": cat, "pregunta": q,
                "respuesta": answer, "n_contextos": len(contexts),
                "origenes": sorted({d.metadata.get("origen") for d in docs}),
                "articulos": [d.metadata.get("article") for d in docs],
                "faithfulness": scores.get("faithfulness"),
                "answer_relevancy": scores.get("answer_relevancy"),
                "error": scores.get("error"),
            }
        except Exception as e:
            rec = {"idx": idx, "categoria": cat, "pregunta": q, "error": str(e),
                   "faithfulness": None, "answer_relevancy": None}
            print(f"  !! ERROR: {e}", file=sys.stderr)
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        print(f"  -> faith={rec.get('faithfulness')} rel={rec.get('answer_relevancy')}", file=sys.stderr)

print("\nDONE_ALL", file=sys.stderr)
