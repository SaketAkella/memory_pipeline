"""
pipeline.py — Memory Cell Parameter Extractor
Flow:
  1. search   <technology>  → keywords via Ollama + DBLP paper list CSV
  2. download --paper-list  → download PDFs + extract → per-paper CSV
  3. table    --technology  → pivot all extracted data into wide parameter table
  4. process  --doi/--pdf   → single paper (optional)

Usage:
  python pipeline.py search   FeRAM
  python pipeline.py search   FeRAM --year-from 2018 --max-per-query 20
  python pipeline.py download --paper-list data/exports/FeRAM_paper_list.csv
  python pipeline.py table    --technology FeRAM
  python pipeline.py process  --doi 10.1109/TED.2023.XXXXX --technology FeRAM
  python pipeline.py show     1
"""
import csv
import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.logging import RichHandler
from rich import box

from storage.models import init_db, get_session, Paper, Device, Parameter
from downloader.downloader import PSUDownloader
from pdf_parser.pdf_parser import PDFParser
from extractor.llm_extractor import LLMExtractor, build_param_list
from discovery.keyword_discovery import get_technology_keywords, load_keywords, print_keywords
from search.dblp_search import search_dblp_multi, expand_queries, test_queries, save_paper_list

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True)],
)
logger  = logging.getLogger(__name__)
console = Console()
app     = typer.Typer(help="Memory Parameter Extractor — Penn State NVM Lab")

# ── Singletons ─────────────────────────────────────────────────────────────────
_downloader = None
_parser     = None
_extractor  = None

def get_downloader():
    global _downloader
    if _downloader is None:
        _downloader = PSUDownloader()
    return _downloader

def get_parser():
    global _parser
    if _parser is None:
        _parser = PDFParser()
    return _parser

def get_extractor(keywords: dict) -> LLMExtractor:
    global _extractor
    if _extractor is None:
        _extractor = LLMExtractor(keywords=keywords)
    else:
        _extractor.set_keywords(keywords)
    return _extractor


# ── Core: one paper ────────────────────────────────────────────────────────────

def run_single_paper(
    doi:      Optional[str]  = None,
    url:      Optional[str]  = None,
    arxiv_id: Optional[str]  = None,
    pdf_path: Optional[Path] = None,
    keywords: Optional[dict] = None,
) -> Optional[int]:
    """Download → parse → extract → store. Returns paper_id or None."""

    if keywords is None:
        raise ValueError("keywords dict is required — run 'search' first.")

    session = get_session()

    # 1. Download
    if pdf_path is None:
        console.rule("[bold cyan]Step 1 — Download")
        pdf_path = get_downloader().smart_download(doi=doi, url=url, arxiv_id=arxiv_id)
        if pdf_path is None:
            console.print("[red]Download failed — skipping.[/red]")
            return None
    console.print(f"[green]PDF:[/green] {pdf_path}")

    # 2. Parse
    console.rule("[bold cyan]Step 2 — Parse")
    try:
        parsed = get_parser().parse(pdf_path)
    except Exception as e:
        console.print(f"[red]Parse failed: {e}[/red]")
        return None
    console.print(
        f"[green]Title:[/green] {parsed.title[:80]}\n"
        f"  {len(parsed.sections)} sections | {len(parsed.tables)} tables"
    )

    # 3. Store paper
    paper = Paper(
        doi=doi, title=parsed.title, abstract=parsed.abstract,
        pdf_path=str(pdf_path), source_url=url or "",
        downloaded=True, parsed=True,
    )
    session.add(paper)
    session.flush()

    # 4. Extract with technology-specific schema
    tech = keywords.get("technology", "memory")
    console.rule(f"[bold cyan]Step 3 — Extract ({tech})")

    result = get_extractor(keywords).extract(parsed)
    console.print(f"[green]{len(result.devices)} device(s) found[/green]")

    for dev_data in result.devices:
        device = Device(
            paper_id    = paper.id,
            device_type = dev_data.device_type,
            material    = dev_data.material,
            structure   = dev_data.structure,
        )
        session.add(device)
        session.flush()

        for p in dev_data.parameters:
            session.add(Parameter(
                device_id  = device.id,
                name       = p.param_name,
                raw_name   = p.raw_name,
                value      = p.value,
                value_str  = p.value_str,
                unit       = p.unit,
                condition  = p.condition,
                confidence = p.confidence,
                source     = p.source,
            ))

        console.print(
            f"  [bold]{dev_data.device_type}[/bold] | "
            f"{dev_data.material} | "
            f"{len(dev_data.parameters)} params"
        )

    paper.extracted = True
    session.commit()

    # 5. Save per-paper flat CSV
    _save_flat_csv(session, paper.id, tech)
    session.close()
    return paper.id


# ── Flat CSV (long format, one row per param) ──────────────────────────────────

def _save_flat_csv(session, paper_id: int, technology: str = ""):
    import re as _re

    csv_dir    = Path("./data/exports")
    csv_dir.mkdir(parents=True, exist_ok=True)
    paper      = session.get(Paper, paper_id)
    safe_title = _re.sub(r"[^\w-]", "_", (paper.title or "paper")[:50])
    out_path   = csv_dir / f"paper_{paper_id}_{safe_title}.csv"

    fieldnames = [
        "paper_id", "doi", "title", "technology",
        "device_type", "material", "structure",
        "param_name", "raw_name", "value", "value_str",
        "unit", "condition", "confidence", "source",
    ]
    rows = []
    for device in paper.devices:
        for p in device.parameters:
            rows.append({
                "paper_id":    paper.id,
                "doi":         paper.doi or "",
                "title":       paper.title or "",
                "technology":  technology,
                "device_type": device.device_type or "",
                "material":    device.material or "",
                "structure":   device.structure or "",
                "param_name":  p.name or "",
                "raw_name":    p.raw_name or "",
                "value":       p.value if p.value is not None else "",
                "value_str":   p.value_str or "",
                "unit":        p.unit or "",
                "condition":   p.condition or "",
                "confidence":  p.confidence or "",
                "source":      p.source or "",
            })

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    console.print(f"[green]Flat CSV → {out_path}[/green] ({len(rows)} rows)")


# ── Wide table (condensed) ─────────────────────────────────────────────────────

def build_technology_table(
    technology:        str,
    min_fill_pct:      float = 0.30,   # drop columns with < 30% fill rate
    combine_unit:      bool  = True,   # "2.5 V" instead of separate columns
) -> Path:
    """
    Build a condensed wide parameter table:
      - One row per device per paper
      - One column per parameter (value + unit merged into one cell e.g. "2.5 V")
      - Columns with < min_fill_pct data are dropped (reduces sparseness)
      - Condition appended in parentheses only when present e.g. "10yr (85C)"
    """
    keywords = load_keywords(technology)
    if not keywords:
        raise ValueError(
            f"No keywords for '{technology}'. "
            f"Run: python pipeline.py search {technology}"
        )

    param_cols = build_param_list(keywords)
    session    = get_session()

    devices = (
        session.query(Device, Paper)
        .join(Paper, Device.paper_id == Paper.id)
        .filter(Paper.extracted == True)
        .all()
    )

    if not devices:
        console.print("[yellow]No extracted papers found. Run 'download' first.[/yellow]")
        session.close()
        return None

    # ── Build raw rows ─────────────────────────────────────────────────────────
    rows = []
    for device, paper in devices:
        row = {
            "paper_id":    paper.id,
            "doi":         paper.doi   or "",
            "title":       paper.title or "",
            "year":        paper.year  or "",
            "device_type": device.device_type or "",
            "material":    device.material    or "",
            "structure":   device.structure   or "",
        }

        # Pre-fill all param cols empty
        for col in param_cols:
            row[col] = ""

        # Fill with merged "value unit (condition)" strings
        for p in device.parameters:
            col = p.name.strip().lower().replace(" ", "_").replace("/", "_per_")
            if col not in param_cols:
                continue

            val  = p.value_str or (str(p.value) if p.value is not None else "")
            unit = (p.unit      or "").strip()
            cond = (p.condition or "").strip()

            if not val:
                continue

            # Merge into one readable cell
            cell = f"{val} {unit}".strip()
            if cond:
                cell += f" ({cond})"
            row[col] = cell

        rows.append(row)

    session.close()

    if not rows:
        console.print("[yellow]No rows to write.[/yellow]")
        return None

    # ── Drop sparse columns ────────────────────────────────────────────────────
    n_rows      = len(rows)
    keep_params = []
    dropped     = []

    for col in param_cols:
        filled    = sum(1 for r in rows if r.get(col, ""))
        fill_rate = filled / n_rows
        if fill_rate >= min_fill_pct:
            keep_params.append(col)
        else:
            dropped.append((col, filled, n_rows))

    if dropped:
        console.print(
            f"[dim]Dropped {len(dropped)} sparse columns "
            f"(< {min_fill_pct*100:.0f}% fill): "
            f"{', '.join(c for c, *_ in dropped[:8])}"
            f"{'...' if len(dropped) > 8 else ''}[/dim]"
        )

    # ── Trim rows to kept columns only ────────────────────────────────────────
    meta_cols = ["paper_id", "doi", "title", "year",
                 "device_type", "material", "structure"]
    all_cols  = meta_cols + keep_params

    trimmed_rows = [{c: r.get(c, "") for c in all_cols} for r in rows]

    # ── Write CSV ──────────────────────────────────────────────────────────────
    out_path = Path(f"./data/exports/{technology}_parameter_table.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(trimmed_rows)

    # ── Summary ────────────────────────────────────────────────────────────────
    filled_cells = sum(
        1 for r in trimmed_rows for c in keep_params if r.get(c, "")
    )
    total_cells  = len(trimmed_rows) * len(keep_params)
    fill_pct     = (filled_cells / total_cells * 100) if total_cells else 0

    console.print(
        f"\n[bold green]✓ Parameter table → {out_path}[/bold green]\n"
        f"  {len(trimmed_rows)} devices × {len(keep_params)} parameters  |  "
        f"fill rate: {fill_pct:.1f}%"
    )
    console.print(f"  Columns: {', '.join(keep_params[:10])}"
                  f"{'...' if len(keep_params) > 10 else ''}")

    return out_path


# ── CLI: search ────────────────────────────────────────────────────────────────

@app.command()
def test_search(
    technology: str = typer.Argument(..., help="e.g. FeRAM, DRAM, RRAM"),
):
    """
    Diagnostic: test each DBLP query and show how many results it returns.
    Run this first if 'search' returns zero papers.
    """
    keywords = load_keywords(technology)
    if not keywords:
        keywords = get_technology_keywords(technology)
    test_queries(technology, keywords)


@app.command()
def search(
    technology:    str  = typer.Argument(..., help="e.g. FeRAM, DRAM, RRAM, PCM, MRAM"),
    max_per_query: int  = typer.Option(20,   "--max-per-query"),
    year_from:     int  = typer.Option(2010, "--year-from"),
    download_now:  bool = typer.Option(False,"--download"),
):
    """
    Discover keywords for a technology, search DBLP, save paper list CSV.
    Keywords are saved to JSON and reused in extraction.
    """
    init_db()
    console.rule(f"[bold cyan]Keyword Discovery: {technology}")

    keywords = load_keywords(technology)
    if keywords:
        console.print("[dim]Using cached keywords — delete the JSON to refresh.[/dim]")
    else:
        keywords = get_technology_keywords(technology)

    print_keywords(keywords)

    # Use expand_queries for better DBLP coverage instead of raw Ollama queries
    queries = expand_queries(technology, keywords)
    console.print(f"\n[bold]Running {len(queries)} DBLP queries...[/bold]")

    papers = search_dblp_multi(queries, max_per_query=max_per_query, year_from=year_from)
    if not papers:
        console.print("[red]No papers found.[/red]")
        raise typer.Exit(1)

    # Preview
    t = Table("Title", "Year", "Venue", "DOI", box=box.SIMPLE_HEAD)
    for p in papers[:20]:
        t.add_row(p["title"][:65], str(p["year"] or ""), p["venue"][:25], (p["doi"] or "")[:35])
    console.print(t)
    if len(papers) > 20:
        console.print(f"[dim]... and {len(papers)-20} more[/dim]")

    list_path = save_paper_list(papers, f"data/exports/{technology}_paper_list.csv")
    console.print(f"\n[bold green]✓ {len(papers)} papers → {list_path}[/bold green]")
    console.print(f"[bold green]✓ Keywords → data/exports/{technology.lower()}_keywords.json[/bold green]")
    console.print(f"\n[dim]Review CSV, then run:[/dim]")
    console.print(f"[bold]  python pipeline.py download --paper-list {list_path}[/bold]")

    if download_now:
        _run_batched(papers, keywords, technology, batch_size=30, skip_existing=True)


# ── Checkpoint helpers ─────────────────────────────────────────────────────────

CHECKPOINT_DIR = Path("./data/checkpoints")

def _checkpoint_path(technology: str) -> Path:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    return CHECKPOINT_DIR / f"{technology.lower()}_checkpoint.json"

def _load_checkpoint(technology: str) -> dict:
    path = _checkpoint_path(technology)
    if path.exists():
        return json.loads(path.read_text())
    return {"done_dois": [], "done_titles": [], "next_index": 0,
            "success": 0, "failed": 0, "skipped": 0}

def _save_checkpoint(technology: str, state: dict):
    _checkpoint_path(technology).write_text(json.dumps(state, indent=2))

def _clear_checkpoint(technology: str):
    p = _checkpoint_path(technology)
    if p.exists():
        p.unlink()


# ── CLI: download ──────────────────────────────────────────────────────────────

@app.command()
def download(
    paper_list:    Path = typer.Option(...,  "--paper-list"),
    technology:    str  = typer.Option("",   "--technology"),
    batch_size:    int  = typer.Option(30,   "--batch-size",  help="Papers per batch before pausing"),
    skip_existing: bool = typer.Option(True, "--skip-existing"),
):
    """
    Download + extract papers in batches of --batch-size (default 30).
    Progress is checkpointed after every paper — safe to Ctrl+C at any time.
    Resume from where you left off with:
      python pipeline.py resume --paper-list <file>
    """
    init_db()
    if not paper_list.exists():
        console.print(f"[red]Not found: {paper_list}[/red]")
        raise typer.Exit(1)

    with open(paper_list, encoding="utf-8") as f:
        papers = list(csv.DictReader(f))

    if not technology:
        technology = paper_list.stem.replace("_paper_list", "")

    keywords = load_keywords(technology)
    if not keywords:
        console.print(
            f"[red]No keyword file for '{technology}'.\n"
            f"Run: python pipeline.py search {technology}[/red]"
        )
        raise typer.Exit(1)

    console.print(f"[green]Technology: {keywords.get('technology')}[/green]")
    console.print(f"[green]Schema: {', '.join(build_param_list(keywords)[:6])}...[/green]")
    console.print(f"[bold]{len(papers)} papers total | batch size: {batch_size}[/bold]\n")

    _run_batched(papers, keywords, technology, batch_size, skip_existing)


@app.command()
def resume(
    paper_list:    Path = typer.Option(...,  "--paper-list"),
    technology:    str  = typer.Option("",   "--technology"),
    batch_size:    int  = typer.Option(30,   "--batch-size"),
    skip_existing: bool = typer.Option(True, "--skip-existing"),
):
    """
    Resume a previously interrupted download from the last checkpoint.
    Uses the same paper list and technology as the original download.
    """
    init_db()
    if not paper_list.exists():
        console.print(f"[red]Not found: {paper_list}[/red]")
        raise typer.Exit(1)

    if not technology:
        technology = paper_list.stem.replace("_paper_list", "")

    checkpoint = _load_checkpoint(technology)
    next_idx   = checkpoint.get("next_index", 0)

    if next_idx == 0:
        console.print(f"[yellow]No checkpoint found for '{technology}' — starting from beginning.[/yellow]")
    else:
        console.print(
            f"[bold green]Resuming '{technology}' from paper {next_idx + 1}[/bold green]\n"
            f"  Previous session: "
            f"{checkpoint['success']} processed, "
            f"{checkpoint['skipped']} skipped, "
            f"{checkpoint['failed']} failed"
        )

    with open(paper_list, encoding="utf-8") as f:
        papers = list(csv.DictReader(f))

    keywords = load_keywords(technology)
    if not keywords:
        console.print(f"[red]No keyword file for '{technology}'.[/red]")
        raise typer.Exit(1)

    _run_batched(papers, keywords, technology, batch_size, skip_existing)


def _run_batched(papers, keywords, technology, batch_size, skip_existing):
    """
    Core batched processing loop with checkpoint save after every paper.
    Pauses between batches and asks whether to continue.
    """
    checkpoint  = _load_checkpoint(technology)
    start_idx   = checkpoint.get("next_index", 0)
    done_dois   = set(checkpoint.get("done_dois",   []))
    done_titles = set(checkpoint.get("done_titles", []))
    success     = checkpoint.get("success", 0)
    failed      = checkpoint.get("failed",  0)
    skipped     = checkpoint.get("skipped", 0)

    total       = len(papers)
    remaining   = papers[start_idx:]

    if not remaining:
        console.print("[bold green]All papers already processed![/bold green]")
        build_technology_table(technology)
        _clear_checkpoint(technology)
        return

    console.print(
        f"[bold]{len(remaining)} papers remaining "
        f"(starting at #{start_idx + 1}/{total})[/bold]"
    )

    batch_count = 0

    for offset, p in enumerate(remaining):
        global_idx = start_idx + offset
        doi        = (p.get("doi",     "") or "").strip()
        url        = (p.get("pdf_url", "") or "").strip()
        title      = (p.get("title",   "") or "")
        short      = title[:65]

        console.rule(f"[{global_idx + 1}/{total}] {short}")

        # Skip if already processed in a previous session
        if doi and doi.lower() in done_dois:
            console.print(f"[dim]Already done (checkpoint), skipping.[/dim]")
            skipped += 1
            checkpoint.update({"next_index": global_idx + 1,
                                "success": success, "failed": failed, "skipped": skipped})
            _save_checkpoint(technology, checkpoint)
            continue

        # Skip if already in DB
        if skip_existing and doi:
            session = get_session()
            existing = session.query(Paper).filter_by(doi=doi).first()
            session.close()
            if existing:
                console.print(f"[dim]Already in DB (paper_id={existing.id}), skipping.[/dim]")
                skipped += 1
                done_dois.add(doi.lower())
                checkpoint.update({"next_index": global_idx + 1, "done_dois": list(done_dois),
                                    "success": success, "failed": failed, "skipped": skipped})
                _save_checkpoint(technology, checkpoint)
                continue

        # Process
        pid = run_single_paper(doi=doi or None, url=url or None, keywords=keywords)

        if pid:
            success += 1
            if doi:
                done_dois.add(doi.lower())
            done_titles.add(title.lower()[:80])
        else:
            failed += 1

        batch_count += 1

        # Save checkpoint after every paper
        checkpoint.update({
            "next_index":  global_idx + 1,
            "done_dois":   list(done_dois),
            "done_titles": list(done_titles),
            "success":     success,
            "failed":      failed,
            "skipped":     skipped,
        })
        _save_checkpoint(technology, checkpoint)

        # ── Batch boundary: pause and ask to continue ──────────────────────────
        if batch_count > 0 and batch_count % batch_size == 0:
            remaining_count = total - (global_idx + 1)
            console.rule("[bold yellow]Batch complete[/bold yellow]")
            console.print(
                f"  [bold]Batch summary:[/bold] "
                f"{success} processed | {skipped} skipped | {failed} failed\n"
                f"  [bold]{remaining_count} papers remaining[/bold]\n"
                f"  Checkpoint saved → {_checkpoint_path(technology)}\n"
            )

            if remaining_count == 0:
                break

            console.print("[bold]Continue to next batch? [Y/n][/bold] ", end="")
            try:
                answer = input().strip().lower()
            except (EOFError, KeyboardInterrupt):
                answer = "n"

            if answer in ("n", "no", "q", "quit"):
                console.print(
                    f"\n[bold yellow]Paused.[/bold yellow] Resume any time with:\n"
                    f"[bold]  python pipeline.py resume --paper-list <your_list.csv>[/bold]"
                )
                return

            console.print(f"[green]Continuing...[/green]\n")

    # All done
    console.rule("[bold green]All batches complete[/bold green]")
    console.print(
        f"  [bold green]{success} processed[/bold green]  "
        f"[dim]{skipped} skipped  {failed} failed[/dim]"
    )
    console.rule("[bold cyan]Building Parameter Table")
    build_technology_table(technology)
    _clear_checkpoint(technology)
    console.print("[dim]Checkpoint cleared.[/dim]")


# ── CLI: table ─────────────────────────────────────────────────────────────────

@app.command()
def table(
    technology: str = typer.Argument(..., help="e.g. FeRAM — must match a search you already ran"),
):
    """
    Build the wide parameter table for a technology.
    One row per device, one column per extracted parameter.
    Saved to data/exports/<technology>_parameter_table.csv
    """
    init_db()
    build_technology_table(technology)


# ── CLI: process (single paper) ────────────────────────────────────────────────

@app.command()
def process(
    doi:        str = typer.Option("", "--doi"),
    url:        str = typer.Option("", "--url"),
    arxiv:      str = typer.Option("", "--arxiv"),
    pdf:        str = typer.Option("", "--pdf"),
    technology: str = typer.Option("", "--technology", help="Required — loads keyword schema"),
):
    """Process a single paper. --technology is required to load the parameter schema."""
    init_db()
    if not any([doi, url, arxiv, pdf]):
        console.print("[red]Provide --doi, --url, --arxiv, or --pdf[/red]")
        raise typer.Exit(1)
    if not technology:
        console.print("[red]Provide --technology so the right parameter schema is used.[/red]")
        raise typer.Exit(1)

    keywords = load_keywords(technology)
    if not keywords:
        console.print(f"[red]No keywords for '{technology}'. Run: python pipeline.py search {technology}[/red]")
        raise typer.Exit(1)

    pid = run_single_paper(
        doi=doi or None, url=url or None,
        arxiv_id=arxiv or None,
        pdf_path=Path(pdf) if pdf else None,
        keywords=keywords,
    )
    if pid:
        console.print(f"\n[bold green]Done — paper_id={pid}[/bold green]")
        build_technology_table(technology)


# ── CLI: show ──────────────────────────────────────────────────────────────────

@app.command()
def show(paper_id: int = typer.Argument(...)):
    """Print extracted parameters for one paper."""
    init_db()
    session = get_session()
    paper   = session.get(Paper, paper_id)
    if not paper:
        console.print(f"[red]No paper id={paper_id}[/red]")
        raise typer.Exit(1)

    console.print(f"\n[bold]{paper.title}[/bold]\nDOI: {paper.doi or 'N/A'}\n")
    for device in paper.devices:
        console.rule(f"{device.device_type} — {device.material} — {device.structure}")
        t = Table("Parameter", "Value", "Unit", "Condition", "Conf", "Source")
        for p in device.parameters:
            t.add_row(
                p.name, p.value_str or str(p.value or ""),
                p.unit or "", p.condition or "",
                f"{p.confidence:.2f}", p.source or "",
            )
        console.print(t)
    session.close()


if __name__ == "__main__":
    app()