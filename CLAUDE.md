# Reglas del Proyecto: IA, Data Science y Python

## 🛠️ Código y Estilo
*   **Imports:** Estrictamente al inicio del archivo (estilo PEP 8). Nunca dentro de funciones o clases.
*   **Tipado:** Usa type hints en todas las funciones y métodos (`def func(data: pd.DataFrame) -> dict:`).
*   **Configuración:** Extrae todas las variables de flujo, hiperparámetros y rutas a `config.py`. No uses variables mágicas (hardcoded) en los scripts.
*   **Buenas Prácticas Data:** Usa `pathlib` para rutas. Asegura la reproducibilidad fijando *seeds* (semillas) en modelos probabilísticos.

## 📚 Documentación
*   **Scripts:** Añade un docstring general en la primera línea de cada archivo explicando su objetivo.
*   **Funciones:** Docstring obligatorio describiendo qué hace, parámetros (`Args`) y retorno (`Returns`).

## 📂 Arquitectura
*   **Estructura:** Agrupa lógicamente en carpetas separadas (ej. `notebooks/`, `src/`, `data/`) para maximizar la legibilidad.
*   **Dependencias:** Si instalas algo nuevo, recuerda actualizar el `requirements.txt` o gestor equivalente.

## 🧠 Gestión de Conocimiento
*   **Directorio:** Mantén una carpeta `knowledge/` en la raíz.
*   **Registro de Decisiones:** Actualiza `knowledge/Decisions.md` con los hitos clave y decisiones de diseño tomadas por el humano o el agente.
*   **Documentación de Scripts:** Genera un archivo `.md` adicional por cada script complejo detallando qué se desarrolló y con qué objetivo.

## 💬 Comportamiento en Consola
*   **Feedback de Sprint:** Cero explicaciones largas. Al terminar una tarea, responde estrictamente con:
    1. Qué has hecho.
    2. Por qué has tomado esa decisión técnica.
    3. Resultados obtenidos del sprint.