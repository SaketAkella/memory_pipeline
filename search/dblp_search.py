"""
dblp_search.py
Searches DBLP for academic papers.
DBLP tips:
  - Use $ prefix for exact phrase: "$ferroelectric memory"
  - Use | for OR:  "ferroelectric|FRAM|FeRAM"
  - Short acronyms alone (FeRAM) often return 0 — always pair with a noun
  - Year filtering is done client-side (DBLP API doesn't support it directly)
"""
import logging
import time
from typing import Optional

import requests

logger = logging.getLogger(__name__)

DBLP_API   = "https://dblp.org/search/publ/api"
DBLP_DELAY = 1.0


def search_dblp(
    query:       str,
    max_results: int = 30,
    year_from:   Optional[int] = None,
) -> list[dict]:
    """Search DBLP for a single query. Returns list of paper dicts."""

    # DBLP needs at least 2 chars per token — pad single-word acronyms
    params = {
        "q":      query,
        "format": "json",
        "h":      min(max_results, 1000),
        "f":      0,
    }

    try:
        resp = requests.get(DBLP_API, params=params, timeout=15)
        resp.raise_for_status()
        data  = resp.json()
        total = int(data.get("result", {}).get("hits", {}).get("@total", 0))
        hits  = data.get("result", {}).get("hits", {}).get("hit", []) or []
        logger.info("DBLP '%s' → %d total, returning %d", query, total, len(hits))
    except Exception as e:
        logger.error("DBLP search failed for '%s': %s", query, e)
        return []

    papers = []
    for hit in hits:
        info = hit.get("info", {})

        # Authors — DBLP returns str, dict, or list
        authors_raw = info.get("authors", {}).get("author", [])
        if isinstance(authors_raw, str):
            authors = authors_raw
        elif isinstance(authors_raw, dict):
            authors = authors_raw.get("text", "")
        else:
            authors = ", ".join(
                a.get("text", "") if isinstance(a, dict) else str(a)
                for a in authors_raw
            )

        year = info.get("year")
        if year_from and year and int(year) < year_from:
            continue

        doi      = info.get("doi", "")
        ee       = info.get("ee", "")
        if isinstance(ee, list):
            ee = ee[0] if ee else ""

        papers.append({
            "title":    info.get("title", "").rstrip("."),
            "authors":  authors,
            "year":     year,
            "doi":      doi,
            "dblp_url": info.get("url", ""),
            "venue":    info.get("venue", ""),
            "pdf_url":  ee or (f"https://doi.org/{doi}" if doi else ""),
        })

    return papers


def search_dblp_multi(
    queries:       list[str],
    max_per_query: int = 30,
    year_from:     Optional[int] = None,
) -> list[dict]:
    """
    Run multiple DBLP queries and deduplicate by DOI then title.
    """
    seen_dois   = set()
    seen_titles = set()
    all_papers  = []

    for i, query in enumerate(queries):
        logger.info("Query %d/%d: %s", i + 1, len(queries), query)
        results = search_dblp(query, max_results=max_per_query, year_from=year_from)

        for p in results:
            doi   = (p.get("doi")   or "").strip().lower()
            title = (p.get("title") or "").strip().lower()

            if doi and doi in seen_dois:
                continue
            if title and title in seen_titles:
                continue
            if doi:
                seen_dois.add(doi)
            if title:
                seen_titles.add(title)
            all_papers.append(p)

        if i < len(queries) - 1:
            time.sleep(DBLP_DELAY)

    logger.info("Total unique papers: %d", len(all_papers))
    return all_papers


def expand_queries(technology: str, keywords: dict) -> list[str]:
    """
    Build a robust set of DBLP queries from a technology name + keyword dict.
    Applies DBLP-specific tricks to maximise recall:
      - pairs acronym with common nouns
      - uses full names + common synonyms
      - keeps queries to 2-3 words (sweet spot for DBLP)
    """
    tech     = technology.strip()
    abbrevs  = keywords.get("abbreviations", [tech])
    dev_kws  = keywords.get("device_keywords", [])
    mat_kws  = keywords.get("material_keywords", [])
    ollama_q = keywords.get("combined_queries", [])

    queries = set()

    # From Ollama's combined_queries (already good)
    for q in ollama_q:
        queries.add(q.strip())

    # Pair each abbreviation with anchor nouns
    anchor_nouns = ["memory", "device", "capacitor", "cell", "transistor"]
    for abbr in abbrevs[:4]:
        for noun in anchor_nouns[:3]:
            queries.add(f"{abbr} {noun}")

    # Full technology name variations
    queries.add(tech)
    queries.add(f"{tech} memory")
    queries.add(f"{tech} device")

    # Material + memory type combos (very targeted, high precision)
    for mat in mat_kws[:4]:
        queries.add(f"{mat} memory")
        queries.add(f"{mat} {tech}")

    # Remove any query that's a single character or empty
    queries = {q for q in queries if len(q.strip()) > 3}

    result = sorted(queries)
    logger.info("Expanded to %d DBLP queries for '%s'", len(result), tech)
    return result


def test_queries(technology: str, keywords: dict):
    """
    Quick diagnostic: test each query and show how many results it returns.
    Use this to see which queries work before running the full search.
    """
    from rich.console import Console
    from rich.table import Table
    from rich import box

    console = Console()
    queries = expand_queries(technology, keywords)

    console.print(f"\n[bold]Testing {len(queries)} DBLP queries for '{technology}'[/bold]\n")
    t = Table("Query", "Results", box=box.SIMPLE_HEAD)

    for q in queries:
        results = search_dblp(q, max_results=5)
        color   = "green" if results else "red"
        t.add_row(q, f"[{color}]{len(results)}[/{color}]")
        time.sleep(DBLP_DELAY)

    console.print(t)


def save_paper_list(papers: list[dict], path: str) -> str:
    import csv
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not papers:
        logger.warning("No papers to save.")
        return path

    fieldnames = ["title", "authors", "year", "doi", "venue", "pdf_url", "dblp_url"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(papers)

    logger.info("Saved %d papers → %s", len(papers), path)
    return path