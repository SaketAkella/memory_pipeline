"""
keyword_discovery.py
Given a memory technology name, uses Ollama to discover domain-specific
keywords then saves them to data/exports/<technology>_keywords.json
for reuse in extraction.
"""
import json
import logging
import re
import requests
from pathlib import Path
from typing import Optional

from config import LLM_MODEL, OLLAMA_BASE_URL

logger = logging.getLogger(__name__)

KEYWORDS_DIR = Path("./data/exports")

KEYWORD_SYSTEM = """You are an expert in semiconductor memory research.
When given a memory technology name, return ONLY a JSON object with common
academic keywords and search terms used in papers about that technology.

Return this exact structure, no markdown, no explanation:
{
  "technology": "full technology name",
  "abbreviations": ["list", "of", "abbreviations"],
  "device_keywords": ["physical device terms"],
  "parameter_keywords": ["electrical/performance parameters"],
  "material_keywords": ["materials used"],
  "combined_queries": ["2-3 word search phrases good for DBLP"],
  "extraction_hints": ["domain-specific terms that signal a parameter is nearby in text"]
}

combined_queries: 8-12 specific but not too narrow DBLP search phrases.
extraction_hints: terms like 'remnant polarization', 'coercive voltage', 
  'fatigue', 'imprint' that are unique to this technology and signal 
  a parameter value is nearby in the paper text."""


def get_technology_keywords(technology: str) -> dict:
    """Query Ollama for keywords. Returns dict, also saves to JSON."""
    prompt = (
        f"Memory technology: {technology}\n\n"
        f"List all common academic keywords, abbreviations, device terms, "
        f"material names, performance parameters, and extraction hints used "
        f"in research papers about {technology}."
    )

    logger.info("Querying Ollama for keywords: %s", technology)
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model":  LLM_MODEL,
                "stream": False,
                "messages": [
                    {"role": "system", "content": KEYWORD_SYSTEM},
                    {"role": "user",   "content": prompt},
                ],
                "options": {"temperature": 0.2, "num_predict": 1024},
            },
            timeout=120,
        )
        resp.raise_for_status()
        raw     = resp.json()["message"]["content"]
        cleaned = re.sub(r"```(?:json)?", "", raw).strip()
        match   = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            _save_keywords(technology, data)
            logger.info(
                "Got %d queries, %d hints for %s",
                len(data.get("combined_queries", [])),
                len(data.get("extraction_hints", [])),
                technology,
            )
            return data

    except Exception as e:
        logger.error("Keyword discovery failed: %s", e)

    fallback = _fallback_keywords(technology)
    _save_keywords(technology, fallback)
    return fallback


def load_keywords(technology: str) -> Optional[dict]:
    """Load previously saved keywords from JSON. Returns None if not found."""
    path = KEYWORDS_DIR / f"{technology.lower()}_keywords.json"
    if path.exists():
        data = json.loads(path.read_text())
        logger.info("Loaded saved keywords from %s", path)
        return data
    return None


def _save_keywords(technology: str, data: dict):
    KEYWORDS_DIR.mkdir(parents=True, exist_ok=True)
    path = KEYWORDS_DIR / f"{technology.lower()}_keywords.json"
    path.write_text(json.dumps(data, indent=2))
    logger.info("Keywords saved → %s", path)


def _fallback_keywords(technology: str) -> dict:
    tech = technology.strip()
    return {
        "technology":        tech,
        "abbreviations":     [tech],
        "device_keywords":   [tech, f"{tech} memory", f"{tech} device"],
        "parameter_keywords":["retention", "endurance", "switching"],
        "material_keywords": [],
        "combined_queries":  [
            f"{tech} memory",
            f"{tech} device characterization",
            f"{tech} retention endurance",
            f"{tech} fabrication",
        ],
        "extraction_hints":  ["retention", "endurance", "switching voltage"],
    }


def print_keywords(kw: dict):
    from rich.console import Console
    from rich.table import Table
    from rich import box

    console = Console()
    console.print(f"\n[bold cyan]Technology:[/bold cyan] {kw.get('technology', '')}")
    console.print(f"[bold]Abbreviations:[/bold]    {', '.join(kw.get('abbreviations', []))}")
    console.print(f"[bold]Device terms:[/bold]     {', '.join(kw.get('device_keywords', []))}")
    console.print(f"[bold]Parameters:[/bold]       {', '.join(kw.get('parameter_keywords', []))}")
    console.print(f"[bold]Materials:[/bold]        {', '.join(kw.get('material_keywords', []))}")
    console.print(f"[bold]Extraction hints:[/bold] {', '.join(kw.get('extraction_hints', []))}")

    t = Table("DBLP Search Queries", box=box.SIMPLE_HEAD)
    for q in kw.get("combined_queries", []):
        t.add_row(q)
    console.print(t)