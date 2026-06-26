
import re
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import fitz          # PyMuPDF
import pdfplumber
import pandas as pd

logger = logging.getLogger(__name__)

# ── Data containers ────────────────────────────────────────────────────────────

@dataclass
class ParsedSection:
    heading: str
    text: str
    page: int


@dataclass
class ParsedTable:
    caption: str
    dataframe: pd.DataFrame
    page: int
    raw_text: str = ""


@dataclass
class ParsedPaper:
    title: str
    abstract: str
    sections: list[ParsedSection]
    tables: list[ParsedTable]
    full_text: str
    page_count: int
    metadata: dict = field(default_factory=dict)

    def get_section(self, keyword: str) -> Optional[ParsedSection]:
        kw = keyword.lower()
        for s in self.sections:
            if kw in s.heading.lower():
                return s
        return None

    def tables_as_text(self) -> str:
        parts = []
        for t in self.tables:
            parts.append(f"[TABLE: {t.caption}]\n{t.dataframe.to_string(index=False)}")
        return "\n\n".join(parts)


# ── Heading detection heuristics ──────────────────────────────────────────────

SECTION_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:[IVX]+\.|[0-9]+\.?)\s+"           # Roman / Arabic numbered
    r"|(?:Abstract|Introduction|Method|"
    r"Result|Discussion|Conclusion|"
    r"Experiment|Device|Characteriz|"
    r"Performance|Fabrication|Measurement|"
    r"Summary|Appendix)"                    # common un-numbered headings
    r")",
    re.IGNORECASE,
)


class PDFParser:
    """
    Two-pass parser:
      Pass 1 (PyMuPDF)  — fast text + heading detection + metadata
      Pass 2 (pdfplumber) — precise table extraction with cell parsing
    """

    def parse(self, pdf_path: Path) -> ParsedPaper:
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        logger.info("Parsing %s", path.name)
        text_data = self._extract_text_and_sections(path)
        tables     = self._extract_tables(path)

        return ParsedPaper(
            title     = text_data["title"],
            abstract  = text_data["abstract"],
            sections  = text_data["sections"],
            tables    = tables,
            full_text = text_data["full_text"],
            page_count= text_data["page_count"],
            metadata  = text_data["metadata"],
        )

    # ── Pass 1: text ────────────────────────────────────────────────────────────

    def _extract_text_and_sections(self, path: Path) -> dict:
        doc = fitz.open(str(path))
        metadata   = doc.metadata or {}
        full_pages = []
        sections   = []
        current_heading = "Introduction"
        current_lines   = []
        current_page    = 1

        for page_num, page in enumerate(doc, start=1):
            blocks = page.get_text("blocks", sort=True)   # sorted top→bottom
            for block in blocks:
                # block: (x0, y0, x1, y1, text, block_no, block_type)
                if block[6] != 0:   # skip image blocks
                    continue
                text = block[4].strip()
                if not text:
                    continue
                full_pages.append(text)

                # Heading detection: short line matching pattern
                first_line = text.split("\n")[0].strip()
                if len(first_line) < 80 and SECTION_HEADING_RE.match(first_line):
                    # Save previous section
                    if current_lines:
                        sections.append(ParsedSection(
                            heading=current_heading,
                            text="\n".join(current_lines).strip(),
                            page=current_page,
                        ))
                    current_heading = first_line
                    current_lines   = [text[len(first_line):].strip()]
                    current_page    = page_num
                else:
                    current_lines.append(text)

        # flush last section
        if current_lines:
            sections.append(ParsedSection(
                heading=current_heading,
                text="\n".join(current_lines).strip(),
                page=current_page,
            ))

        full_text = "\n\n".join(full_pages)
        abstract  = self._extract_abstract(sections, full_text)
        title     = metadata.get("title", "") or self._guess_title(full_text)

        doc.close()
        return {
            "title":      title,
            "abstract":   abstract,
            "sections":   sections,
            "full_text":  full_text,
            "page_count": len(doc) if not doc.is_closed else page_num,
            "metadata":   metadata,
        }

    def _extract_abstract(self, sections: list[ParsedSection], full_text: str) -> str:
        for s in sections:
            if "abstract" in s.heading.lower():
                return s.text[:2000]
        # fallback: first 600 chars after "Abstract"
        m = re.search(r"Abstract[:\s\n]+(.{100,800}?)(?:\n\n|\Z)", full_text, re.DOTALL | re.IGNORECASE)
        return m.group(1).strip() if m else full_text[:500]

    def _guess_title(self, text: str) -> str:
        # Heuristic: first non-trivial line is usually the title
        for line in text.splitlines():
            line = line.strip()
            if 10 < len(line) < 200:
                return line
        return "Unknown Title"

    # ── Pass 2: tables ──────────────────────────────────────────────────────────

    def _extract_tables(self, path: Path) -> list[ParsedTable]:
        tables = []
        try:
            with pdfplumber.open(str(path)) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    raw_tables = page.extract_tables()
                    for raw in raw_tables:
                        if not raw or len(raw) < 2:
                            continue
                        df = self._raw_to_dataframe(raw)
                        if df is None:
                            continue
                        caption = self._find_table_caption(page.extract_text() or "", page_num)
                        raw_text = "\n".join(
                            " | ".join(str(c) for c in row if c)
                            for row in raw
                        )
                        tables.append(ParsedTable(
                            caption=caption,
                            dataframe=df,
                            page=page_num,
                            raw_text=raw_text,
                        ))
        except Exception as e:
            logger.warning("pdfplumber table extraction failed: %s", e)

        logger.info("Extracted %d tables from %s", len(tables), path.name)
        return tables

    def _raw_to_dataframe(self, raw: list) -> Optional[pd.DataFrame]:
        try:
            # First row as header
            header = [str(c).strip() if c else f"col_{i}" for i, c in enumerate(raw[0])]
            rows   = [[str(c).strip() if c else "" for c in row] for row in raw[1:]]
            df = pd.DataFrame(rows, columns=header)
            # Drop fully empty rows/columns
            df = df.replace("", pd.NA).dropna(how="all").dropna(axis=1, how="all")
            return df if not df.empty else None
        except Exception:
            return None

    def _find_table_caption(self, page_text: str, page_num: int) -> str:
        m = re.search(
            r"(?:Table|TABLE)\s+[IVXLC\d]+[.:]?\s*(.{5,120})",
            page_text, re.IGNORECASE
        )
        return m.group(0).strip() if m else f"Table on page {page_num}"
