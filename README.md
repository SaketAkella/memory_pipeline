# Memory Cell Parameter Extractor
Penn State NVM Research — Automated paper download, parsing, and parameter extraction.

## Project Structure
```
memory_param_extractor/
├── config.py               # All settings, loaded from .env
├── pipeline.py             # CLI entry point (typer)
├── requirements.txt
├── .env.example
├── downloader/
│   └── downloader.py       # PDF download via PSU network / VPN
├── parser/
│   └── pdf_parser.py       # PDF → structured text + tables
├── extractor/
│   └── llm_extractor.py    # LLM-based parameter extraction
├── rag/
│   └── rag_pipeline.py     # ChromaDB + sentence-transformers RAG
├── storage/
│   └── models.py           # SQLAlchemy ORM (SQLite)
└── utils/
    └── discovery.py        # Semantic Scholar / CrossRef / arXiv search
```

## Setup

```bash
# 1. Create and activate a virtualenv
python -m venv .venv && source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
playwright install chromium    # for JS-heavy journal pages (optional)

# 3. Configure
cp .env.example .env
# Edit .env: add your ANTHROPIC_API_KEY, set PSU proxy if off-campus
```

## Network / VPN Notes
- **On campus**: leave PSU_PROXY_* blank. Journal access resolves automatically.
- **Off campus**: connect to GlobalProtect VPN first. Then set:
  ```
  PSU_PROXY_HTTP=http://proxy.psu.edu:3128
  PSU_PROXY_HTTPS=http://proxy.psu.edu:3128
  ```
  Confirm the proxy address with Penn State IT if this doesn't work.

## Usage

### Process a single paper
```bash
# From DOI (best — uses Unpaywall → PSU journal access)
python pipeline.py process --doi 10.1109/TED.2023.3290512

# From journal URL directly
python pipeline.py process --url "https://ieeexplore.ieee.org/document/XXXXXXX"

# From arXiv (free, no VPN needed)
python pipeline.py process --arxiv 2301.12345

# From a local PDF you already have
python pipeline.py process --pdf /path/to/paper.pdf
```

### Batch process from CSV
```bash
# CSV columns: doi, url, arxiv_id  (any subset per row)
python pipeline.py batch papers.csv
```

### Query across all papers (RAG)
```bash
python pipeline.py query "What HRS/LRS ratios have been reported for HfO2 RRAM?"
python pipeline.py query "Compare retention of PCM vs RRAM at 85°C" --sources
python pipeline.py query "What set voltages are typical for Al2O3 devices?" --top-k 12
```

### View extracted parameters
```bash
python pipeline.py show 3          # show all params for paper_id=3
```

### Export to CSV / JSON
```bash
python pipeline.py export --out all_params.csv
python pipeline.py export --param retention --out retention_only.csv
python pipeline.py export --format json --out params.json
```

### Discover papers first
```python
from utils.discovery import PaperDiscovery

disc = PaperDiscovery()
papers = disc.search_semantic_scholar("RRAM HfO2 retention endurance", limit=30)
disc.to_csv(papers, "papers_to_process.csv")
# then: python pipeline.py batch papers_to_process.csv
```

## Adding New Parameters
Edit `TARGET_PARAMETERS` in `config.py`. The LLM extractor will automatically
try to find these in new papers. Re-running extraction on already-downloaded PDFs:
```python
from pipeline import run_full_pipeline
run_full_pipeline(pdf_path=Path("data/pdfs/existing.pdf"))
```

## Architecture Notes

### Download layer
Priority order for each paper:
1. **arXiv** — free, no auth needed
2. **Unpaywall** — free OA copy if available
3. **PSU institutional access** — resolves via on-campus IP or GlobalProtect VPN

### Extraction: LLM vs RAG

| Use case | Approach |
|---|---|
| Extract params from a *single new paper* | `LLMExtractor` — feeds parsed text directly |
| Query *across many papers* (e.g. "best retention for PCM?") | `RAGPipeline` — semantic search + LLM synthesis |
| Find papers with specific param ranges | `RAGPipeline.retrieve()` + filter in Python |

Both are used automatically in the pipeline. LLM extraction stores structured
records in SQLite; RAG indexing stores text chunks in ChromaDB for semantic search.
