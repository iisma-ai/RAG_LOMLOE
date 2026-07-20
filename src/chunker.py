import re
import logging
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
import tiktoken

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Constantes de configuración del chunking legislativo
# --------------------------------------------------------------------------- #
MAX_CHUNK_TOKENS = 1500          # Umbral máximo por chunk (tokens cl100k_base)
OVERLAP_TOKENS = 150             # Solapamiento entre sub-chunks (tokens)
TIKTOKEN_ENCODING = "cl100k_base"  # Tokenizer compatible con text-embedding-3-small


class LegislativeChunker:
    """
    Segmentador de documentos diseñado específicamente para leyes españolas consolidadas,
    como la LOMLOE. Realiza una fragmentación estructurada basada en la jerarquía legal
    (Preámbulo, Apartados de Modificación del Artículo Único, y Disposiciones propias).

    Mejoras respecto a la versión anterior:
    - Medición real en tokens (tiktoken cl100k_base) en lugar de caracteres.
    - Sub-chunking inteligente: primero por artículos internos, luego por párrafos.
    - Metadatos enriquecidos obligatorios: origen, articulo, tipo, section, apartado, etc.
    """

    def __init__(self, max_chunk_tokens: int = MAX_CHUNK_TOKENS):
        self.max_chunk_tokens = max_chunk_tokens
        self.encoder = tiktoken.get_encoding(TIKTOKEN_ENCODING)

        # Expresión regular para identificar apartados dentro del Artículo Único (ej. Uno., Dos bis., etc.)
        self.ordinal_pattern = re.compile(
            r"(?:\n|^)((?:Uno|Dos|Tres|Cuatro|Cinco|Seis|Siete|Ocho|Nueve|Diez|"
            r"Once|Doce|Trece|Catorce|Quince|Dieciséis|Diecisiete|Dieciocho|Diecinueve|"
            r"Veinte|Veintiuno|Veintidós|Veintitrés|Veinticuatro|Veinticinco|Veintiséis|"
            r"Veintisiete|Veintiocho|Veintinueve|Treinta|Cuarenta|Cincuenta|Sesenta|Setenta|Ochenta|Noventa|Cien)"
            r"(?:\s+(?:bis|ter|quater|quinquies|sexies|septies|octies|novies|decies))?)\.\s+",
            re.IGNORECASE
        )

        # Expresión regular para identificar disposiciones propias de una norma (ej.
        # "Disposición adicional primera." o, en mayúsculas y sin punto de cierre,
        # "DISPOSICIÓN ADICIONAL ÚNICA" seguida de un salto de línea, como en el
        # Decreto 32/2019 de convivencia).
        self.disposition_pattern = re.compile(
            r"(?:\n|^)((?:Disposición\s+(?:adicional|transitoria|derogatoria|final)\s+"
            r"(?:primera|segunda|tercera|cuarta|quinta|sexta|séptima|octava|novena|décima|"
            r"undécima|duodécima|decimotercera|decimocuarta|decimoquinta|decimosexta|decimoséptima|decimoctava|"
            r"decimonovena|vigésima|única))(?:\s+bis)?)\.?\s+",
            re.IGNORECASE
        )

        # Expresión regular para extraer qué artículo se está modificando dentro de un apartado
        self.article_ref_pattern = re.compile(
            r"[Aa]rtículo\s+(\d+(?:\s+bis|\s+ter|\s+quater)?)\b"
        )

        # Patrón para dividir por artículos internos dentro de un apartado largo
        self.inner_article_pattern = re.compile(
            r"(?=(?:^|\n)\s*[«\"']?(?:Artículo\s+\d+(?:\s+bis|\s+ter|\s+quater)?\.))",
            re.IGNORECASE
        )

        # --- Patrones para leyes de articulado propio (no modificadoras, p. ej. Ley 2/2010,
        #     Decreto 32/2019) ---
        # Cabecera de un artículo numerado directo. Tolera las variantes de separador
        # observadas en distintos PDFs normativos: "Artículo 9.  Normas..." (punto+espacio,
        # Ley 2/2010), "Artículo 1.- Objeto..." (punto+guion pegado al texto) y
        # "Artículo 16 .- Actuaciones..." (espacio espurio antes del punto, artefacto de
        # extracción de texto justificado), como en el Decreto 32/2019.
        # El "(?!\d)" tras el punto evita falsos positivos con referencias internas
        # tipo "...establecidas en el artículo 37.1 de este decreto" que, por el
        # ajuste de línea del PDF, empiezan una línea física y serían indistinguibles
        # de una cabecera real si no se excluye el punto decimal de un apartado.
        self.generic_article_pattern = re.compile(
            r"(?:\n|^)(Artículo\s+\d+(?:\s+bis|\s+ter)?)\s*\.(?!\d)\s*-?\s*",
            re.IGNORECASE
        )
        # Cabeceras de Título/Capítulo, para enriquecer la sección de cada artículo.
        # Admite tanto numeración romana ("TÍTULO I") como "TÍTULO PRELIMINAR".
        self.section_header_pattern = re.compile(
            r"(?:\n|^)(T[ÍI]TULO\s+(?:[IVXLCDM]+|PRELIMINAR).*|CAP[ÍI]TULO\s+[IVXLCDM]+.*)",
            re.IGNORECASE
        )
        # Frontera entre Preámbulo y articulado en una ley genérica: el primer Título
        # (incluido "TÍTULO PRELIMINAR") o, en su defecto, el propio "Artículo 1."
        # con cualquiera de los separadores anteriores.
        self.generic_preamble_end_pattern = re.compile(
            r"(?:\n|^)(?:T[ÍI]TULO\s+(?:[IVXLCDM]+|PRELIMINAR)|Artículo\s+1\s*\.(?!\d)\s*-?\s*)",
            re.IGNORECASE
        )

        # Extrae una etiqueta legible de la norma (ej. "Ley 2/2010", "Ley Orgánica 3/2020")
        # a partir del encabezado del documento, para poblar 'origen' sin hardcodear
        # el nombre de una ley concreta (necesario para soportar multi-documento).
        self.law_title_pattern = re.compile(
            r"((?:Ley\s+Org[áa]nica|Ley|Decreto(?:\s+Legislativo)?)\s+\d+/\d{4})",
            re.IGNORECASE
        )

    # ------------------------------------------------------------------ #
    # Utilidades de medición y limpieza
    # ------------------------------------------------------------------ #

    def _count_tokens(self, text: str) -> int:
        """Cuenta tokens usando el tokenizer cl100k_base."""
        return len(self.encoder.encode(text))

    def _get_page_for_index(self, full_text: str, index: int) -> int:
        """Determina a qué página del PDF original pertenece un índice de carácter en full_text."""
        substring = full_text[:index]
        matches = list(re.finditer(r"===PAGE_BREAK:(\d+)===", substring))
        if matches:
            return int(matches[-1].group(1))
        return 1

    def _detect_origen(self, full_text: str, source_name: str) -> str:
        """
        Extrae una etiqueta legible de la norma (p. ej. 'Ley 2/2010') a partir
        del encabezado del documento. Si no se detecta, usa el nombre del PDF
        (sin extensión) como origen de respaldo.

        Args:
            full_text: Texto completo del documento (con marcadores de página).
            source_name: Nombre del archivo PDF de origen.

        Returns:
            Etiqueta de origen a usar en los metadatos de todos los chunks del documento.
        """
        header = full_text[:1000]
        match = self.law_title_pattern.search(header)
        if match:
            return match.group(1).strip()
        return Path(source_name).stem

    def _clean_text(self, text: str) -> str:
        """Limpia los marcadores de página y normaliza los espacios y saltos de línea innecesarios."""
        # Remover marcadores de página
        cleaned = re.sub(r"\n?===PAGE_BREAK:\d+===\n?", " ", text)
        # Normalizar espacios en blanco múltiples
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    # ------------------------------------------------------------------ #
    # Sub-chunking inteligente (respeta fronteras de artículos)
    # ------------------------------------------------------------------ #

    def _split_by_tokens(self, text: str, base_metadata: dict,
                         context_prefix: Optional[str] = None) -> List[Document]:
        """
        Divide un texto que excede MAX_CHUNK_TOKENS de forma inteligente:
        1. Intenta dividir por artículos internos (Artículo X.).
        2. Si un artículo individual aún excede, divide por párrafos (\\n\\n).
        3. Último recurso: corte por oraciones.

        Cada sub-chunk hereda los metadatos del padre y añade 'part'.
        """
        # Si cabe en un solo chunk, retornar directamente
        if self._count_tokens(text) <= self.max_chunk_tokens:
            return [Document(page_content=text, metadata=base_metadata.copy())]

        # --- Estrategia 1: dividir por artículos internos ---
        inner_splits = self.inner_article_pattern.split(text)
        inner_splits = [s.strip() for s in inner_splits if s.strip()]

        if len(inner_splits) > 1:
            # Cada split interno puede ser un chunk si cabe
            chunks = []
            for split in inner_splits:
                chunks.extend(
                    self._split_paragraphs_if_needed(split, base_metadata, context_prefix)
                )
            # Numerar las partes
            for idx, chunk in enumerate(chunks):
                chunk.metadata["part"] = idx + 1
                chunk.metadata["total_parts"] = len(chunks)
            return chunks

        # --- Estrategia 2: dividir por párrafos ---
        return self._split_paragraphs_if_needed(text, base_metadata, context_prefix)

    def _split_paragraphs_if_needed(self, text: str, base_metadata: dict,
                                     context_prefix: Optional[str] = None) -> List[Document]:
        """Divide por párrafos (\\n\\n) y agrupa hasta alcanzar el umbral de tokens."""
        if self._count_tokens(text) <= self.max_chunk_tokens:
            content = f"{context_prefix}\n{text}" if context_prefix else text
            return [Document(page_content=content, metadata=base_metadata.copy())]

        paragraphs = re.split(r"\n\n+", text)
        if len(paragraphs) <= 1:
            # Último recurso: dividir por oraciones
            paragraphs = re.split(r"(?<=[.!?])\s+", text)

        chunks: List[Document] = []
        current_parts: List[str] = []
        current_tokens = 0
        part_number = 1

        for para in paragraphs:
            para_tokens = self._count_tokens(para)

            if current_tokens + para_tokens > self.max_chunk_tokens and current_parts:
                # Emitir chunk actual
                chunk_text = "\n\n".join(current_parts)
                if context_prefix:
                    chunk_text = f"{context_prefix}\n{chunk_text}"
                meta = base_metadata.copy()
                meta["part"] = part_number
                chunks.append(Document(page_content=chunk_text, metadata=meta))
                part_number += 1

                # Solapamiento: mantener el último párrafo si es corto
                overlap_parts = []
                overlap_tokens_count = 0
                for p in reversed(current_parts):
                    p_toks = self._count_tokens(p)
                    if overlap_tokens_count + p_toks <= OVERLAP_TOKENS:
                        overlap_parts.insert(0, p)
                        overlap_tokens_count += p_toks
                    else:
                        break
                current_parts = overlap_parts
                current_tokens = overlap_tokens_count

            current_parts.append(para)
            current_tokens += para_tokens

        # Emitir último chunk si hay contenido
        if current_parts:
            chunk_text = "\n\n".join(current_parts)
            if context_prefix:
                chunk_text = f"{context_prefix}\n{chunk_text}"
            meta = base_metadata.copy()
            meta["part"] = part_number
            chunks.append(Document(page_content=chunk_text, metadata=meta))

        # Registrar total de partes
        for chunk in chunks:
            chunk.metadata["total_parts"] = len(chunks)

        return chunks

    # ------------------------------------------------------------------ #
    # Pipeline principal de segmentación
    # ------------------------------------------------------------------ #

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Segmenta una lista de documentos de página en chunks estructurados
        con metadatos jurídicos enriquecidos.
        """
        logger.info("Iniciando segmentación estructurada de documentos...")

        # 1. Unificar texto marcando los saltos de página
        full_text_parts = []
        for doc in documents:
            page_num = doc.metadata.get("page", 1)
            full_text_parts.append(f"\n===PAGE_BREAK:{page_num}===\n{doc.page_content}")

        full_text = "".join(full_text_parts)
        source_name = documents[0].metadata.get("source") if documents else "documento_desconocido"
        origen = self._detect_origen(full_text, source_name)

        # 2. Detectar el TIPO de norma para elegir la estrategia de segmentación:
        #    - Ley modificadora (patrón LOMLOE): "Artículo único. Modificación..."
        #      que reforma artículos de OTRA ley (la LOE) mediante apartados numéricos.
        #    - Ley/decreto de articulado propio (patrón genérico): artículos numerados
        #      directos ("Artículo 1.", "Artículo 2.", ...), como un decreto autonómico
        #      de convivencia o una ley de autoridad del profesorado.
        art_unico_match = re.search(r"Artículo\s+único\.\s+Modificación", full_text, re.IGNORECASE)
        es_modificadora = art_unico_match is not None

        logger.info(
            f"Documento '{source_name}' detectado como "
            f"{'modificadora (patrón LOMLOE)' if es_modificadora else 'articulado propio (patrón genérico)'}. "
            f"Origen asignado: '{origen}'."
        )

        if es_modificadora:
            chunks = self._split_modificadora(full_text, art_unico_match.start(), source_name, origen)
        else:
            chunks = self._process_generic_law(full_text, source_name, origen)

        # 3. Etiquetar TODOS los chunks del documento con su fuente (nombre del PDF).
        #    Requisito vital para multi-documento: sin esto, el generador no puede
        #    distinguir el "Artículo 12" de una norma del "Artículo 12" de otra.
        for chunk in chunks:
            chunk.metadata["fuente"] = source_name

        logger.info(f"Segmentación finalizada. Se generaron {len(chunks)} chunks estructurados.")
        self._log_chunk_stats(chunks)
        return chunks

    def _split_modificadora(self, full_text: str, art_unico_idx: int,
                             source_name: str, origen: str) -> List[Document]:
        """Segmenta una ley modificadora (patrón LOMLOE) en Preámbulo, Artículo
        Único (apartados de modificación) y Disposiciones propias."""
        disp_start_match = re.search(r"Disposición\s+adicional\s+primera\.", full_text, re.IGNORECASE)

        chunks: List[Document] = []
        disp_start_idx = disp_start_match.start() if disp_start_match else len(full_text)

        logger.info(f"Límites detectados - Artículo Único: {art_unico_idx}, Disposiciones Propias: {disp_start_idx}")

        # --- BLOQUE 1: PREÁMBULO ---
        preamble_text = full_text[:art_unico_idx]
        if preamble_text.strip():
            logger.info("Procesando bloque: Preámbulo")
            chunks.extend(self._process_preamble(preamble_text, full_text, source_name, origen))

        # --- BLOQUE 2: MODIFICACIONES (ARTÍCULO ÚNICO) ---
        if art_unico_idx < disp_start_idx:
            logger.info("Procesando bloque: Artículo Único (Modificaciones LOE)")
            modifications_text = full_text[art_unico_idx:disp_start_idx]
            chunks.extend(self._process_modifications(
                modifications_text, full_text, art_unico_idx, source_name, origen
            ))

        # --- BLOQUE 3: DISPOSICIONES PROPIAS ---
        if disp_start_idx < len(full_text):
            logger.info("Procesando bloque: Disposiciones Propias")
            dispositions_text = full_text[disp_start_idx:]
            chunks.extend(self._process_dispositions(
                dispositions_text, full_text, disp_start_idx, source_name, origen
            ))

        return chunks

    # ------------------------------------------------------------------ #
    # Procesadores de cada bloque legislativo
    # ------------------------------------------------------------------ #

    def _process_preamble(self, preamble_text: str, full_text: str,
                           source_name: str, origen: str) -> List[Document]:
        """Procesa el bloque de Preámbulo dividiéndolo por párrafos con respeto al umbral de tokens."""
        clean_text = self._clean_text(preamble_text)
        if not clean_text:
            return []

        base_metadata = {
            "source": source_name,
            "origen": origen,
            "tipo": "preambulo",
            "section": "Preámbulo",
            "article": "Preámbulo",
            "articulo": "Preámbulo",
            "start_page": self._get_page_for_index(full_text, 0),
            "end_page": self._get_page_for_index(full_text, len(preamble_text)),
        }

        return self._split_by_tokens(clean_text, base_metadata)

    def _process_modifications(self, modifications_text: str, full_text: str,
                                 base_offset: int, source_name: str, origen: str) -> List[Document]:
        """Procesa los apartados de modificación del Artículo Único."""
        chunks: List[Document] = []

        # Buscar todos los inicios de apartados (Uno, Dos, etc.)
        matches = list(self.ordinal_pattern.finditer(modifications_text))

        if not matches:
            # Si por algún motivo no hay matches, tratamos todo el bloque como un único chunk grande
            start_page = self._get_page_for_index(full_text, base_offset)
            end_page = self._get_page_for_index(full_text, base_offset + len(modifications_text))
            meta = {
                "source": source_name,
                "origen": origen,
                "tipo": "normativo",
                "section": "Modificaciones LOE",
                "article": "Artículo único",
                "articulo": "Artículo único",
                "start_page": start_page,
                "end_page": end_page,
            }
            clean = self._clean_text(modifications_text)
            if clean:
                chunks.extend(self._split_by_tokens(clean, meta))
            return chunks

        # Procesar el encabezado del Artículo único antes de la primera modificación
        first_match_start = matches[0].start()
        header_text = modifications_text[:first_match_start]
        if header_text.strip():
            start_page = self._get_page_for_index(full_text, base_offset)
            end_page = self._get_page_for_index(full_text, base_offset + first_match_start)
            meta = {
                "source": source_name,
                "origen": origen,
                "tipo": "normativo",
                "section": "Modificaciones LOE",
                "article": "Artículo único (Introducción)",
                "articulo": "Artículo único",
                "start_page": start_page,
                "end_page": end_page,
            }
            clean = self._clean_text(header_text)
            if clean:
                chunks.append(Document(page_content=clean, metadata=meta))

        # Procesar cada apartado de modificación
        for i, match in enumerate(matches):
            apartado_name = match.group(1).strip()
            start_idx = match.start()
            end_idx = matches[i + 1].start() if i + 1 < len(matches) else len(modifications_text)

            apartado_text = modifications_text[start_idx:end_idx]

            # Calcular páginas absolutas en full_text
            abs_start = base_offset + start_idx
            abs_end = base_offset + end_idx
            start_page = self._get_page_for_index(full_text, abs_start)
            end_page = self._get_page_for_index(full_text, abs_end)

            # Intentar detectar a qué artículo de la LOE se refiere
            article_match = self.article_ref_pattern.search(apartado_text)
            article_ref = f"Artículo {article_match.group(1)}" if article_match else "Artículo no especificado"

            clean_content = self._clean_text(apartado_text)
            if not clean_content:
                continue

            base_meta = {
                "source": source_name,
                "origen": origen,
                "tipo": "normativo",
                "section": "Modificaciones LOE",
                "apartado": apartado_name,
                "article": article_ref,
                "articulo": article_ref,
                "start_page": start_page,
                "end_page": end_page,
            }

            # Si cabe en un chunk, emitir directamente; si no, sub-dividir con contexto
            if self._count_tokens(clean_content) <= self.max_chunk_tokens:
                chunks.append(Document(page_content=clean_content, metadata=base_meta))
            else:
                context_prefix = f"[Contexto: Apartado {apartado_name} – {article_ref}]"
                sub_chunks = self._split_by_tokens(clean_content, base_meta, context_prefix)
                chunks.extend(sub_chunks)

        return chunks

    def _process_dispositions(self, dispositions_text: str, full_text: str,
                                base_offset: int, source_name: str, origen: str) -> List[Document]:
        """Procesa las disposiciones propias de la norma modificadora."""
        chunks: List[Document] = []

        # Buscar el inicio de cada disposición
        matches = list(self.disposition_pattern.finditer(dispositions_text))

        if not matches:
            # Si no hay matches por alguna razón, guardamos todo el bloque final
            start_page = self._get_page_for_index(full_text, base_offset)
            end_page = self._get_page_for_index(full_text, base_offset + len(dispositions_text))
            meta = {
                "source": source_name,
                "origen": origen,
                "tipo": "disposicion",
                "section": "Disposiciones",
                "article": "Disposiciones generales",
                "articulo": "Disposiciones generales",
                "start_page": start_page,
                "end_page": end_page,
            }
            clean = self._clean_text(dispositions_text)
            if clean:
                chunks.extend(self._split_by_tokens(clean, meta))
            return chunks

        for i, match in enumerate(matches):
            disp_name = match.group(1).strip()
            start_idx = match.start()
            end_idx = matches[i + 1].start() if i + 1 < len(matches) else len(dispositions_text)

            disp_text = dispositions_text[start_idx:end_idx]

            # Calcular páginas absolutas en full_text
            abs_start = base_offset + start_idx
            abs_end = base_offset + end_idx
            start_page = self._get_page_for_index(full_text, abs_start)
            end_page = self._get_page_for_index(full_text, abs_end)

            clean_content = self._clean_text(disp_text)
            if not clean_content:
                continue

            base_meta = {
                "source": source_name,
                "origen": origen,
                "tipo": "disposicion",
                "section": "Disposiciones",
                "article": disp_name,
                "articulo": disp_name,
                "start_page": start_page,
                "end_page": end_page,
            }

            # Si cabe en un chunk, emitir directamente; si no, sub-dividir con contexto
            if self._count_tokens(clean_content) <= self.max_chunk_tokens:
                chunks.append(Document(page_content=clean_content, metadata=base_meta))
            else:
                context_prefix = f"[Contexto: {disp_name}]"
                sub_chunks = self._split_by_tokens(clean_content, base_meta, context_prefix)
                chunks.extend(sub_chunks)

        return chunks

    # ------------------------------------------------------------------ #
    # Procesador de leyes/decretos de articulado propio (patrón genérico)
    # ------------------------------------------------------------------ #

    def _section_header_at(self, section_matches: List[re.Match], idx: int) -> str:
        """Devuelve el Título/Capítulo vigente en la posición `idx`, a partir de
        las cabeceras de sección detectadas previamente en el bloque de articulado."""
        current = "Articulado"
        for match in section_matches:
            if match.start() > idx:
                break
            current = re.sub(r"\s+", " ", match.group(1)).strip()
        return current

    def _process_generic_law(self, full_text: str, source_name: str, origen: str) -> List[Document]:
        """
        Procesa leyes/decretos de articulado propio (no modificadores de otra
        norma), como un decreto autonómico de convivencia o una ley de
        autoridad del profesorado: "Artículo 1.", "Artículo 2.", ... agrupados
        bajo Títulos/Capítulos, seguidos de Disposiciones.

        A diferencia de las leyes modificadoras (LOMLOE), aquí cada artículo
        es contenido normativo propio y directo, no un apartado que reforma
        el artículo de otra ley.
        """
        chunks: List[Document] = []

        # 1. Frontera Preámbulo → articulado (primer Título o, en su defecto, "Artículo 1.")
        preamble_match = self.generic_preamble_end_pattern.search(full_text)
        body_start_idx = preamble_match.start() if preamble_match else 0

        preamble_text = full_text[:body_start_idx]
        clean_preamble = self._clean_text(preamble_text)
        if clean_preamble:
            meta = {
                "source": source_name,
                "origen": origen,
                "tipo": "preambulo",
                "section": "Preámbulo",
                "article": "Preámbulo",
                "articulo": "Preámbulo",
                "start_page": self._get_page_for_index(full_text, 0),
                "end_page": self._get_page_for_index(full_text, body_start_idx),
            }
            chunks.extend(self._split_by_tokens(clean_preamble, meta))

        body_text = full_text[body_start_idx:]
        section_matches = list(self.section_header_pattern.finditer(body_text))

        # 2. Fronteras combinadas: cada artículo y cada disposición delimitan un chunk
        article_matches = [("articulo", m) for m in self.generic_article_pattern.finditer(body_text)]
        disposition_matches = [("disposicion", m) for m in self.disposition_pattern.finditer(body_text)]
        boundaries = sorted(article_matches + disposition_matches, key=lambda item: item[1].start())

        if not boundaries:
            logger.warning(
                f"No se detectaron artículos ni disposiciones en '{source_name}'; "
                "se indexa el cuerpo completo como bloque normativo único."
            )
            clean_body = self._clean_text(body_text)
            if clean_body:
                meta = {
                    "source": source_name,
                    "origen": origen,
                    "tipo": "normativo",
                    "section": "Articulado",
                    "article": "Articulado completo",
                    "articulo": "Articulado completo",
                    "start_page": self._get_page_for_index(full_text, body_start_idx),
                    "end_page": self._get_page_for_index(full_text, len(full_text)),
                }
                chunks.extend(self._split_by_tokens(clean_body, meta))
            return chunks

        for i, (kind, match) in enumerate(boundaries):
            start_idx = match.start()
            end_idx = boundaries[i + 1][1].start() if i + 1 < len(boundaries) else len(body_text)
            segment_text = body_text[start_idx:end_idx]

            abs_start = body_start_idx + start_idx
            abs_end = body_start_idx + end_idx
            start_page = self._get_page_for_index(full_text, abs_start)
            end_page = self._get_page_for_index(full_text, abs_end)

            clean_content = self._clean_text(segment_text)
            if not clean_content:
                continue

            label = match.group(1).strip()
            if kind == "articulo":
                base_meta = {
                    "source": source_name,
                    "origen": origen,
                    "tipo": "normativo",
                    "section": self._section_header_at(section_matches, start_idx),
                    "article": label,
                    "articulo": label,
                    "start_page": start_page,
                    "end_page": end_page,
                }
            else:
                # Normaliza mayúsculas (algunas normas, p. ej. el Decreto 32/2019,
                # escriben la cabecera de la disposición íntegramente en mayúsculas)
                # para que las citas del generador sean consistentes entre documentos.
                label = label[0].upper() + label[1:].lower()
                base_meta = {
                    "source": source_name,
                    "origen": origen,
                    "tipo": "disposicion",
                    "section": "Disposiciones",
                    "article": label,
                    "articulo": label,
                    "start_page": start_page,
                    "end_page": end_page,
                }

            if self._count_tokens(clean_content) <= self.max_chunk_tokens:
                chunks.append(Document(page_content=clean_content, metadata=base_meta))
            else:
                context_prefix = f"[Contexto: {label}]"
                chunks.extend(self._split_by_tokens(clean_content, base_meta, context_prefix))

        return chunks

    # ------------------------------------------------------------------ #
    # Logging / diagnóstico
    # ------------------------------------------------------------------ #

    def _log_chunk_stats(self, chunks: List[Document]) -> None:
        """Imprime estadísticas de los chunks generados para diagnóstico."""
        if not chunks:
            return

        token_counts = [self._count_tokens(c.page_content) for c in chunks]
        tipos = {}
        for c in chunks:
            t = c.metadata.get("tipo", "desconocido")
            tipos[t] = tipos.get(t, 0) + 1

        logger.info(
            f"Estadísticas de chunking: "
            f"{len(chunks)} chunks | "
            f"tokens min={min(token_counts)}, max={max(token_counts)}, "
            f"media={sum(token_counts) // len(token_counts)} | "
            f"distribución por tipo: {tipos}"
        )
