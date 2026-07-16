# Proyecto Final: Asistente Jurídico RAG sobre el BOE

## Objetivo del reto

Construir un asistente que responda preguntas legales usando documentos del BOE, citando siempre la fuente exacta y evitando respuestas inventadas.

## Pasos sugeridos

1. Definir alcance: elegir un dominio concreto (laboral, fiscal, contratación pública, etc.).
2. Preparar corpus: seleccionar un conjunto acotado de BOEs y limpiar texto/metadata.
3. Diseñar chunking: decidir tamaño de fragmento, solapamiento y estrategia por tipo de documento.
4. Crear índice: elegir embeddings y base vectorial para recuperar contexto relevante.
5. Diseñar retrieval: comparar al menos dos enfoques (semántico vs híbrido).
6. Diseñar prompt de respuesta: exigir cita de norma, fecha y fragmento de apoyo.
7. Añadir control de alucinaciones: si no hay evidencia suficiente, el sistema debe indicarlo.
8. Evaluar calidad: medir relevancia, fidelidad y cobertura con un set de preguntas de prueba.
9. Iterar: ajustar chunking, retrieval y prompt según errores observados.
10. Presentar demo final: caso realista con preguntas complejas y justificación técnica de decisiones.

## Pistas clave

1. Empezar con pocos documentos ayuda a depurar el pipeline más rápido.
2. Guardar metadata útil (fecha BOE, sección, número, rango normativo) mejora el filtrado.
3. Muchas preguntas legales requieren contexto temporal: incluir vigencia o fecha en recuperación.
4. Obligar a citar fuente en la salida reduce respuestas incorrectas sin evidencia.
5. Probar preguntas fuera de alcance valida si el sistema sabe reconocer límites.

## Entregables recomendados

1. Documento de diseño con arquitectura y decisiones.
2. Demo funcional del asistente con ejemplos.
3. Informe de evaluación con métricas y errores detectados.
4. Propuesta de mejoras para una versión de producción.

## Criterios de evaluación sugeridos

1. Precisión de la respuesta frente a la evidencia recuperada.
2. Trazabilidad de fuentes en cada respuesta.
3. Robustez ante preguntas ambiguas o fuera de alcance.
4. Calidad de la justificación técnica de decisiones y trade-offs.
