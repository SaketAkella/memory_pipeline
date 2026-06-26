"""
downloader/downloader.py
Downloads PDFs via:
  1. arXiv          — always free, direct
  2. Unpaywall      — free OA copy if available
  3. Playwright     — for JS-heavy journals (IEEE, ACM, Wiley, Nature etc.)
  4. requests       — fallback for static pages and direct PDF URLs

Requires Penn State network access (on-campus IP or GlobalProtect VPN)
for paywalled journals.
"""
import re
import time
import hashlib
import logging
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from config import PSU_PROXIES, PDF_STORE_PATH

logger = logging.getLogger(__name__)

# ── Journals that need Playwright (JS-rendered, PDF link not in static HTML) ──
JS_DOMAINS = {
    "ieeexplore.ieee.org",
    "dl.acm.org",
    "www.nature.com",
    "onlinelibrary.wiley.com",
    "www.sciencedirect.com",
    "www.tandfonline.com",
    "aip.scitation.org",
    "pubs.aip.org",
}

# ── Static-page selectors (BeautifulSoup works for these) ─────────────────────
STATIC_SELECTORS = {
    "link.springer.com":    "a.c-pdf-download__link",
    "pubs.acs.org":         "a.button_primary.pdfLink",
    "iopscience.iop.org":   "a#DownloadPDF",
    "www.mdpi.com":         "a.ow-citation-download",
}

# ── Playwright PDF selectors per domain ───────────────────────────────────────
PLAYWRIGHT_SELECTORS = {
    # IEEE: prefer the "Download PDF" button which gives stampPDF, not stamp.jsp viewer
    "ieeexplore.ieee.org":    (
        "a.stats-document-lh-action-downloadPdf_2, "
        "a[data-stat='PDF Link'], "
        "a.pdf-btn-link"
    ),
    "dl.acm.org":             "a[title='PDF'], a.btn--pdf",
    "www.nature.com":         "a[data-track-action='download pdf'], a.c-pdf-download__link",
    "onlinelibrary.wiley.com":"a.pdf-download, a[data-track='Download PDF']",
    "www.sciencedirect.com":  "a.pdf-download, a[class*='download-pdf']",
    "www.tandfonline.com":    "a.pdf-download",
    "aip.scitation.org":      "a[data-item-name='download-PDF']",
    "pubs.aip.org":           "a[data-track='click'][href*='.pdf'], a[aria-label*='PDF']",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
}


class PSUDownloader:

    def __init__(self, delay: float = 1.5):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        if PSU_PROXIES:
            self.session.proxies.update(PSU_PROXIES)
            logger.info("PSU proxy: %s", PSU_PROXIES)
        else:
            logger.info("No proxy — on-campus or VPN assumed.")
        self.delay = delay
        self._playwright_ok = self._check_playwright()

    def _check_playwright(self) -> bool:
        try:
            from playwright.sync_api import sync_playwright
            return True
        except ImportError:
            logger.warning(
                "Playwright not installed — JS-rendered journals (IEEE, ACM etc.) "
                "will fail. Run: pip install playwright && playwright install chromium"
            )
            return False

    # ── Public API ─────────────────────────────────────────────────────────────

    def smart_download(
        self,
        doi:      Optional[str] = None,
        url:      Optional[str] = None,
        arxiv_id: Optional[str] = None,
        email:    str = "researcher@psu.edu",
    ) -> Optional[Path]:
        """
        Priority order:
          1. arXiv (free, no auth)
          2. Unpaywall (free OA)
          3. Journal page via PSU network
        """
        if arxiv_id:
            result = self.download_arxiv(arxiv_id)
            if result:
                return result

        if doi:
            result = self.try_unpaywall(doi, email)
            if result:
                return result
            time.sleep(self.delay)
            result = self._download_by_doi(doi)
            if result:
                return result

        if url:
            return self._route_url(url)

        logger.error("Nothing to download — provide doi, url, or arxiv_id.")
        return None

    def download_arxiv(self, arxiv_id: str) -> Optional[Path]:
        arxiv_id = re.sub(r"^arxiv:", "", arxiv_id, flags=re.IGNORECASE).strip()
        return self._fetch_pdf(f"https://arxiv.org/pdf/{arxiv_id}.pdf")

    def try_unpaywall(self, doi: str, email: str = "researcher@psu.edu") -> Optional[Path]:
        try:
            data = requests.get(
                f"https://api.unpaywall.org/v2/{doi}?email={email}", timeout=10
            ).json()
            best = data.get("best_oa_location")
            if best:
                if best.get("url_for_pdf"):
                    logger.info("Unpaywall PDF: %s", best["url_for_pdf"])
                    return self._fetch_pdf(best["url_for_pdf"])
                elif best.get("url"):
                    return self._route_url(best["url"])
        except Exception as e:
            logger.warning("Unpaywall failed: %s", e)
        return None

    # ── Internal routing ───────────────────────────────────────────────────────

    def _download_by_doi(self, doi: str) -> Optional[Path]:
        logger.info("Resolving DOI: %s", doi)
        try:
            resp = self.session.get(
                f"https://doi.org/{doi.strip()}",
                allow_redirects=True, timeout=20,
            )
            resp.raise_for_status()
            logger.info("Resolved to: %s", resp.url)
            return self._route_url(resp.url)
        except Exception as e:
            logger.error("DOI resolution failed: %s", e)
            return None

    def _route_url(self, url: str) -> Optional[Path]:
        """Route to Playwright or requests based on domain."""
        # IEEE stamp.jsp is an HTML viewer — resolve to the actual PDF inside it
        if "ieeexplore.ieee.org/stamp/stamp.jsp" in url:
            return self._resolve_ieee_stamp(url)

        if url.endswith(".pdf") or "arxiv.org/pdf" in url:
            return self._fetch_pdf(url)

        domain = urlparse(url).netloc
        if domain in JS_DOMAINS:
            if self._playwright_ok:
                return self._playwright_download(url)
            else:
                logger.warning(
                    "Domain %s needs Playwright but it's not installed. "
                    "Run: pip install playwright && playwright install chromium",
                    domain,
                )
                return None
        return self._static_download(url)

    def _resolve_ieee_stamp(self, stamp_url: str) -> Optional[Path]:
        """
        IEEE stamp.jsp loads a JS viewer that embeds the real PDF in an iframe.
        Extract the arnumber and build the direct PDF URL.
        Pattern: stamp.jsp?tp=&arnumber=XXXXXXX
                 → /stampPDF/getPDF.jsp?tp=&arnumber=XXXXXXX&ref=aHR0...
        """
        # Extract arnumber
        m = re.search(r"arnumber=(\d+)", stamp_url)
        if not m:
            logger.warning("Could not extract arnumber from %s", stamp_url)
            return None

        arnumber = m.group(1)

        # Try the direct stampPDF endpoint first
        direct_pdf = f"https://ieeexplore.ieee.org/stampPDF/getPDF.jsp?tp=&arnumber={arnumber}"
        logger.info("Trying IEEE direct PDF: %s", direct_pdf)
        result = self._fetch_pdf(direct_pdf)
        if result:
            return result

        # Fallback: use Playwright to load stamp.jsp and grab the iframe src
        if not self._playwright_ok:
            logger.warning("Playwright not available for IEEE iframe extraction.")
            return None

        logger.info("Trying IEEE iframe extraction via Playwright")
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True)
                ctx     = browser.new_context(user_agent=HEADERS["User-Agent"])
                page    = ctx.new_page()
                page.goto(stamp_url, wait_until="domcontentloaded", timeout=30000)
                time.sleep(3)

                # The real PDF is in an <iframe> or <embed> src
                pdf_url = None
                for tag in ["iframe", "embed", "object"]:
                    el = page.query_selector(tag)
                    if el:
                        src = el.get_attribute("src") or el.get_attribute("data") or ""
                        if src and (".pdf" in src or "getPDF" in src):
                            pdf_url = urljoin(stamp_url, src)
                            break

                # Also check for a direct PDF link in the page
                if not pdf_url:
                    for a in page.query_selector_all("a[href]"):
                        href = a.get_attribute("href") or ""
                        if ".pdf" in href.lower():
                            pdf_url = urljoin(stamp_url, href)
                            break

                browser.close()

            if pdf_url:
                logger.info("IEEE iframe PDF: %s", pdf_url)
                return self._fetch_pdf(pdf_url)

        except Exception as e:
            logger.error("IEEE iframe extraction failed: %s", e)

        logger.warning("All IEEE PDF strategies failed for arnumber=%s", arnumber)
        return None

    # ── Playwright (JS journals) ───────────────────────────────────────────────

    def _playwright_download(self, landing_url: str) -> Optional[Path]:
        """
        Use a headless browser to load the page and find the PDF.
        For IEEE: intercept network requests triggered by clicking the
        download button to capture the real PDF URL (not stamp.jsp viewer).
        """
        from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout

        domain   = urlparse(landing_url).netloc
        selector = PLAYWRIGHT_SELECTORS.get(domain, "a[href*='.pdf']")

        logger.info("Playwright → %s", landing_url)

        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True)
                ctx     = browser.new_context(
                    user_agent=HEADERS["User-Agent"],
                    proxy={"server": list(PSU_PROXIES.values())[0]} if PSU_PROXIES else None,
                )
                page = ctx.new_page()
                page.route(
                    "**/*.{png,jpg,jpeg,gif,svg,woff,woff2,ttf}",
                    lambda r: r.abort(),
                )
                page.goto(landing_url, wait_until="domcontentloaded", timeout=30000)
                time.sleep(3)

                pdf_url = None

                # ── IEEE-specific: intercept the network request on button click ──
                if "ieeexplore.ieee.org" in domain:
                    pdf_url = self._ieee_intercept(page, landing_url)

                # ── Generic selector approach for other journals ──
                if not pdf_url:
                    try:
                        el = page.wait_for_selector(selector, timeout=8000)
                        if el:
                            href = el.get_attribute("href") or ""
                            if href and "stamp.jsp" not in href:
                                pdf_url = urljoin(landing_url, href)
                    except PWTimeout:
                        pass

                # ── Generic fallback: scan all hrefs, skip stamp.jsp ──
                if not pdf_url:
                    for a in page.query_selector_all("a[href]"):
                        href = a.get_attribute("href") or ""
                        if "stamp.jsp" in href:
                            continue
                        if (href.lower().endswith(".pdf")
                                or "/pdf/" in href
                                or "getPDF" in href
                                or "stampPDF" in href):
                            pdf_url = urljoin(landing_url, href)
                            break

                browser.close()

                if pdf_url:
                    logger.info("Playwright found PDF: %s", pdf_url)
                    time.sleep(self.delay)
                    return self._fetch_pdf(pdf_url)
                else:
                    logger.warning("Playwright could not find PDF on %s", landing_url)
                    return None

        except Exception as e:
            logger.error("Playwright failed for %s: %s", landing_url, e)
            return None

    def _ieee_intercept(self, page, landing_url: str) -> Optional[str]:
        """
        IEEE's download button triggers a JS redirect to stampPDF/getPDF.jsp
        which serves the actual PDF. We intercept that network request.

        Strategy 1: Build the getPDF URL directly from the arnumber in the page URL.
        Strategy 2: Click the download button and intercept the navigation/request.
        """
        from playwright.sync_api import TimeoutError as PWTimeout

        # Strategy 1: extract arnumber from URL and build direct PDF URL
        m = re.search(r"/document/(\d+)", landing_url)
        if m:
            arnumber = m.group(1)
            # IEEE's actual PDF endpoint
            pdf_url = (
                f"https://ieeexplore.ieee.org/stampPDF/getPDF.jsp"
                f"?tp=&arnumber={arnumber}&ref="
            )
            logger.info("IEEE direct PDF URL: %s", pdf_url)

            # Verify it's a real PDF by doing a HEAD request
            try:
                head = self.session.head(pdf_url, timeout=10, allow_redirects=True)
                ct   = head.headers.get("Content-Type", "")
                if "pdf" in ct.lower():
                    return pdf_url
                # Some IEEE papers redirect to the actual PDF with a different URL
                if head.url and head.url != pdf_url:
                    final = head.url
                    head2 = self.session.head(final, timeout=10)
                    if "pdf" in head2.headers.get("Content-Type", "").lower():
                        return final
            except Exception as e:
                logger.warning("IEEE HEAD check failed: %s", e)
            # Return it anyway and let _fetch_pdf validate
            return pdf_url

        # Strategy 2: click the download button, watch for PDF navigation
        try:
            captured = []

            def handle_request(request):
                url = request.url
                if "stampPDF" in url or "getPDF" in url or url.endswith(".pdf"):
                    captured.append(url)

            page.on("request", handle_request)

            btn = page.query_selector(
                "a.stats-document-lh-action-downloadPdf_2, "
                "a[data-stat='PDF Link'], "
                "button.stats-document-lh-action-downloadPdf_2"
            )
            if btn:
                btn.click()
                time.sleep(3)

            page.remove_listener("request", handle_request)

            if captured:
                logger.info("IEEE intercepted: %s", captured[0])
                return captured[0]

        except Exception as e:
            logger.warning("IEEE click intercept failed: %s", e)

        return None

    # ── requests (static pages) ────────────────────────────────────────────────

    def _static_download(self, url: str) -> Optional[Path]:
        try:
            resp = self.session.get(url, timeout=20)
            resp.raise_for_status()
        except Exception as e:
            logger.error("Static fetch failed %s: %s", url, e)
            return None

        if resp.headers.get("Content-Type", "").startswith("application/pdf"):
            return self._save_pdf(resp.content, url)

        domain   = urlparse(url).netloc
        selector = STATIC_SELECTORS.get(domain)
        soup     = BeautifulSoup(resp.text, "lxml")

        if selector:
            tag = soup.select_one(selector)
            if tag and tag.get("href"):
                time.sleep(self.delay)
                return self._fetch_pdf(urljoin(url, tag["href"]))

        # Generic: any link ending in .pdf
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if href.lower().endswith(".pdf") or "/pdf/" in href.lower():
                time.sleep(self.delay)
                return self._fetch_pdf(urljoin(url, href))

        logger.warning("Could not find PDF link on %s", url)
        return None

    # ── PDF fetch & save ───────────────────────────────────────────────────────

    def _fetch_pdf(self, url: str) -> Optional[Path]:
        logger.info("Fetching PDF: %s", url)
        try:
            resp = self.session.get(url, timeout=60, stream=True)
            resp.raise_for_status()
            ct = resp.headers.get("Content-Type", "")
            if "pdf" not in ct and not url.lower().endswith(".pdf"):
                logger.warning("Unexpected content-type '%s' — may not be a PDF.", ct)
            content = b"".join(resp.iter_content(chunk_size=8192))
            return self._save_pdf(content, url)
        except Exception as e:
            logger.error("PDF fetch failed %s: %s", url, e)
            return None

    def _save_pdf(self, content: bytes, source_url: str) -> Optional[Path]:
        if len(content) < 2048:
            logger.warning("Content too small (%d bytes) — likely a login page, not a PDF.", len(content))
            return None
        name = hashlib.md5(source_url.encode()).hexdigest() + ".pdf"
        path = PDF_STORE_PATH / name
        path.write_bytes(content)
        logger.info("Saved → %s", path)
        return path