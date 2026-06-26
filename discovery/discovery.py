"""
utils/discovery.py
Discover papers via Semantic Scholar and CrossRef APIs.
Use this to build a list of DOIs/URLs before running the pipeline.
"""
import logging
import time
from typing import Optional

import requests

logger = logging.getLogger(__name__)

SS_API   = "https://api.semanticscholar.org/graph/v1"
CR_API   = "https://api.crossref.org/works"
ARXIV_API= "https://export.arxiv.org/api/query"

FIELDS   = "title,authors,year,externalIds,openAccessPdf,publicationVenue,abstract"


class PaperDiscovery:
    """
    Wrapper around Semantic Scholar + CrossRef for paper discovery.
    Returns lightweight dicts that can be fed directly into the pipeline.
    """

    def __init__(self, ss_api_key: Optional[str] = None, delay: float = 0.5):
        self._session = requests.Session()
        if ss_api_key:
            self._session.headers["x-api-key"] = ss_api_key
        self._delay = delay

    # ── Semantic Scholar ───────────────────────────────────────────────────────

    def search_semantic_scholar(
        self,
        query: str,
        limit: int = 20,
        year_range: Optional[tuple[int, int]] = None,
    ) -> list[dict]:
        """
        Search SS by keyword. Returns list of paper dicts with doi, title, url, arxiv_id.
        """
        params = {
            "query":  query,
            "limit":  limit,
            "fields": FIELDS,
        }
        if year_range:
            params["year"] = f"{year_range[0]}-{year_range[1]}"

        try:
            resp = self._session.get(f"{SS_API}/paper/search", params=params, timeout=15)
            resp.raise_for_status()
            papers = []
            for item in resp.json().get("data", []):
                papers.append(self._parse_ss_item(item))
            logger.info("SS search '%s' → %d results", query, len(papers))
            return papers
        except Exception as e:
            logger.error("Semantic Scholar search failed: %s", e)
            return []

    def get_by_doi_ss(self, doi: str) -> Optional[dict]:
        """Fetch metadata for a single paper by DOI from SS."""
        try:
            resp = self._session.get(
                f"{SS_API}/paper/{doi}",
                params={"fields": FIELDS},
                timeout=10,
            )
            resp.raise_for_status()
            return self._parse_ss_item(resp.json())
        except Exception as e:
            logger.error("SS DOI lookup failed for %s: %s", doi, e)
            return None

    def _parse_ss_item(self, item: dict) -> dict:
        ext = item.get("externalIds") or {}
        oa  = item.get("openAccessPdf") or {}
        return {
            "title":    item.get("title", ""),
            "year":     item.get("year"),
            "authors":  ", ".join(a["name"] for a in item.get("authors", [])),
            "doi":      ext.get("DOI"),
            "arxiv_id": ext.get("ArXiv"),
            "url":      oa.get("url"),          # OA PDF URL if available
            "abstract": item.get("abstract", ""),
            "journal":  (item.get("publicationVenue") or {}).get("name", ""),
        }

    # ── CrossRef ───────────────────────────────────────────────────────────────

    def search_crossref(
        self,
        query: str,
        limit: int = 20,
        filter_journal: Optional[str] = None,
    ) -> list[dict]:
        params: dict = {"query": query, "rows": limit}
        if filter_journal:
            params["query.container-title"] = filter_journal
        try:
            resp = requests.get(CR_API, params=params, timeout=15)
            resp.raise_for_status()
            items = resp.json().get("message", {}).get("items", [])
            papers = [self._parse_cr_item(i) for i in items]
            logger.info("CrossRef search '%s' → %d results", query, len(papers))
            time.sleep(self._delay)
            return papers
        except Exception as e:
            logger.error("CrossRef search failed: %s", e)
            return []

    def _parse_cr_item(self, item: dict) -> dict:
        authors = [
            f"{a.get('given','')} {a.get('family','')}".strip()
            for a in item.get("author", [])
        ]
        date = item.get("published-print") or item.get("published-online") or {}
        parts = date.get("date-parts", [[None]])[0]
        year  = parts[0] if parts else None
        return {
            "title":    " ".join(item.get("title", [])),
            "year":     year,
            "authors":  ", ".join(authors),
            "doi":      item.get("DOI"),
            "arxiv_id": None,
            "url":      item.get("URL"),
            "abstract": "",
            "journal":  " ".join(item.get("container-title", [])),
        }

    # ── arXiv ──────────────────────────────────────────────────────────────────

    def search_arxiv(self, query: str, limit: int = 20) -> list[dict]:
        """Search arXiv — useful for preprints and CS/EE papers."""
        import xml.etree.ElementTree as ET
        params = {
            "search_query": f"all:{query}",
            "max_results":  limit,
            "sortBy":       "relevance",
        }
        try:
            resp = requests.get(ARXIV_API, params=params, timeout=15)
            resp.raise_for_status()
            ns   = "http://www.w3.org/2005/Atom"
            root = ET.fromstring(resp.text)
            papers = []
            for entry in root.findall(f"{{{ns}}}entry"):
                raw_id   = entry.findtext(f"{{{ns}}}id", "")
                arxiv_id = raw_id.split("/abs/")[-1]
                papers.append({
                    "title":    entry.findtext(f"{{{ns}}}title", "").strip(),
                    "year":     entry.findtext(f"{{{ns}}}published", "")[:4] or None,
                    "authors":  ", ".join(
                        a.findtext(f"{{{ns}}}name", "")
                        for a in entry.findall(f"{{{ns}}}author")
                    ),
                    "doi":      None,
                    "arxiv_id": arxiv_id,
                    "url":      f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                    "abstract": entry.findtext(f"{{{ns}}}summary", "").strip(),
                    "journal":  "arXiv",
                })
            logger.info("arXiv search '%s' → %d results", query, len(papers))
            return papers
        except Exception as e:
            logger.error("arXiv search failed: %s", e)
            return []

    # ── Helpers ────────────────────────────────────────────────────────────────

    def to_csv(self, papers: list[dict], path: str = "discovered_papers.csv"):
        """Save discovered papers to CSV for batch processing."""
        import csv
        if not papers:
            return
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=papers[0].keys())
            w.writeheader()
            w.writerows(papers)
        logger.info("Saved %d papers → %s", len(papers), path)
