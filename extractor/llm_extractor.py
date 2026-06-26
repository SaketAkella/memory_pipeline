"""
extractor/llm_extractor.py
Extracts parameters using a schema derived from technology keywords.
The TARGET_PARAMETERS list is replaced by dynamic params from keyword JSON.
"""
import json
import logging
import re
import requests
from typing import Optional

from pydantic import BaseModel, Field

from config import (
    LLM_PROVIDER, LLM_MODEL, ANTHROPIC_API_KEY,
    OPENAI_API_KEY, OLLAMA_BASE_URL,
    CONFIDENCE_THRESHOLD,
)
from pdf_parser.pdf_parser import ParsedPaper

logger = logging.getLogger(__name__)


# ── Output schema ──────────────────────────────────────────────────────────────

class ExtractedParam(BaseModel):
    param_name:  str            # matches a column in the output table
    raw_name:    str            # exactly as written in the paper
    value:       Optional[float] = None
    value_str:   str            # original string e.g. "~10^6"
    unit:        str
    condition:   str = ""       # e.g. "at 85C"
    confidence:  float = Field(ge=0.0, le=1.0)
    source:      str            # abstract | table | body


class ExtractedDevice(BaseModel):
    device_type: str
    material:    str
    structure:   str = ""
    parameters:  list[ExtractedParam]


class ExtractionResult(BaseModel):
    devices:      list[ExtractedDevice]
    raw_response: str = ""


# ── Prompt ─────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert in semiconductor memory device research.
Extract device parameters from academic paper text.
Return ONLY valid JSON — no markdown, no explanation, no preamble."""

USER_TEMPLATE = """You are extracting parameters from a {technology} memory paper.

Extract ONLY the following parameters (param_name must match exactly):
{param_list}

Also capture:
- device_type: the specific memory type (e.g. {technology}, or subtype)
- material: active/dielectric material (e.g. {materials})
- structure: device structure (e.g. {structures})

Return this exact JSON structure:
{{
  "devices": [
    {{
      "device_type": "string",
      "material": "string",
      "structure": "string",
      "parameters": [
        {{
          "param_name": "must match one from the list above exactly",
          "raw_name": "exactly as written in paper",
          "value": number or null,
          "value_str": "original string e.g. 2.5 or ~10^6",
          "unit": "e.g. V, uC/cm2, ns, cycles",
          "condition": "measurement condition or empty string",
          "confidence": 0.0-1.0,
          "source": "abstract|table|body"
        }}
      ]
    }}
  ]
}}

Rules:
- Only extract params from the list — do not invent new ones.
- If a value is a range (e.g. 1-2 V), set value to midpoint, full range in value_str.
- If a param is not mentioned in the paper, omit it entirely.
- Multiple devices in one paper → one entry per device.
- If nothing found: {{"devices": []}}

--- ABSTRACT ---
{abstract}

--- TABLES ---
{tables}

--- BODY TEXT ---
{body}

Return JSON only."""


def build_param_list(keywords: dict) -> list[str]:
    """
    Build the extraction parameter list from keyword JSON.
    Uses parameter_keywords + extraction_hints as the schema.
    Falls back to a minimal generic list if keywords are missing.
    """
    params = []

    # Primary: parameter_keywords from Ollama discovery
    for p in keywords.get("parameter_keywords", []):
        cleaned = p.strip().lower().replace(" ", "_").replace("/", "_per_")
        if cleaned and cleaned not in params:
            params.append(cleaned)

    # Secondary: extraction_hints (domain-specific signal terms)
    for h in keywords.get("extraction_hints", []):
        cleaned = h.strip().lower().replace(" ", "_").replace("/", "_per_")
        if cleaned and cleaned not in params:
            params.append(cleaned)

    if not params:
        # Minimal fallback
        params = [
            "retention", "endurance", "operating_voltage",
            "switching_speed", "power_consumption", "cell_area",
        ]

    logger.info("Built param list: %d params for %s", len(params), keywords.get("technology", "?"))
    return params


# ── Extractor ──────────────────────────────────────────────────────────────────

class LLMExtractor:

    def __init__(self, keywords: dict):
        """
        keywords: dict from keyword_discovery.get_technology_keywords()
        The parameter schema is built dynamically from keywords.
        """
        self._keywords   = keywords
        self._param_list = build_param_list(keywords)
        self._technology = keywords.get("technology", "memory device")
        self._materials  = ", ".join(keywords.get("material_keywords", [])[:6]) or "unknown"
        self._structures = ", ".join(keywords.get("device_keywords",   [])[:4]) or "unknown"

        self._init_client()
        logger.info(
            "LLMExtractor ready: provider=%s model=%s technology=%s params=%d",
            LLM_PROVIDER, LLM_MODEL, self._technology, len(self._param_list),
        )

    def _init_client(self):
        if LLM_PROVIDER == "ollama":
            self._check_ollama()
        elif LLM_PROVIDER == "anthropic":
            import anthropic
            if not ANTHROPIC_API_KEY:
                raise ValueError("ANTHROPIC_API_KEY not set in .env")
            self._client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        elif LLM_PROVIDER == "openai":
            from openai import OpenAI
            if not OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY not set in .env")
            self._client = OpenAI(api_key=OPENAI_API_KEY)
        else:
            raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")

    def get_param_list(self) -> list[str]:
        """Return the parameter columns for this technology — used to build the table."""
        return self._param_list

    def set_keywords(self, keywords: dict):
        self._keywords   = keywords
        self._param_list = build_param_list(keywords)
        self._technology = keywords.get("technology", "memory device")
        self._materials  = ", ".join(keywords.get("material_keywords", [])[:6]) or "unknown"
        self._structures = ", ".join(keywords.get("device_keywords",   [])[:4]) or "unknown"
        logger.info("Keywords updated → %d params", len(self._param_list))

    def extract(self, paper: ParsedPaper) -> ExtractionResult:
        prompt = self._build_prompt(paper)
        logger.info("Extracting: %s", paper.title[:60])
        raw = self._call_llm(prompt)
        return self._parse_response(raw)

    # ── Prompt ─────────────────────────────────────────────────────────────────

    def _build_prompt(self, paper: ParsedPaper) -> str:
        # Pick the most parameter-dense sections
        relevant = []
        for kw in ["result", "performance", "characteriz", "measurement",
                   "experiment", "device", "electrical", "ferroelectric",
                   "switching", "memory"]:
            s = paper.get_section(kw)
            if s:
                relevant.append(s.text[:1500])
        body = "\n\n".join(relevant) if relevant else paper.full_text[:4000]

        param_list_str = "\n".join(f"- {p}" for p in self._param_list)

        return USER_TEMPLATE.format(
            technology  = self._technology,
            param_list  = param_list_str,
            materials   = self._materials,
            structures  = self._structures,
            abstract    = paper.abstract[:2000],
            tables      = paper.tables_as_text()[:4000],
            body        = body[:4000],
        )

    # ── LLM dispatch ───────────────────────────────────────────────────────────

    def _call_llm(self, user_prompt: str) -> Optional[str]:
        try:
            if LLM_PROVIDER == "ollama":
                return self._call_ollama(user_prompt)
            elif LLM_PROVIDER == "anthropic":
                msg = self._client.messages.create(
                    model=LLM_MODEL, max_tokens=4096,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                return msg.content[0].text
            else:
                resp = self._client.chat.completions.create(
                    model=LLM_MODEL, max_tokens=4096, temperature=0,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user",   "content": user_prompt},
                    ],
                )
                return resp.choices[0].message.content
        except Exception as e:
            logger.error("LLM call failed (%s/%s): %s", LLM_PROVIDER, LLM_MODEL, e)
            return None

    def _call_ollama(self, user_prompt: str) -> Optional[str]:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model":  LLM_MODEL,
                "stream": False,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt},
                ],
                "options": {"temperature": 0, "num_predict": 4096},
            },
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    def _check_ollama(self):
        try:
            resp   = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
            models = [m["name"] for m in resp.json().get("models", [])]
            if not any(LLM_MODEL.split(":")[0] in m for m in models):
                logger.warning("Model '%s' not found. Run: ollama pull %s", LLM_MODEL, LLM_MODEL)
            else:
                logger.info("Ollama model '%s' ready.", LLM_MODEL)
        except requests.exceptions.ConnectionError:
            raise RuntimeError(f"Cannot connect to Ollama at {OLLAMA_BASE_URL}\nRun: ollama serve")

    # ── Parse ───────────────────────────────────────────────────────────────────

    def _parse_response(self, raw: Optional[str]) -> ExtractionResult:
        if not raw:
            logger.error("LLM returned empty response.")
            return ExtractionResult(devices=[], raw_response="")

        cleaned    = re.sub(r"```(?:json)?", "", raw).strip()
        json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if json_match:
            cleaned = json_match.group(0)

        try:
            data    = json.loads(cleaned)
            devices = []
            for dev in data.get("devices", []):
                params = [
                    ExtractedParam(**p)
                    for p in dev.get("parameters", [])
                    if p.get("confidence", 0) >= CONFIDENCE_THRESHOLD
                ]
                dev["parameters"] = params
                devices.append(ExtractedDevice(**dev))
            logger.info("Parsed %d device(s)", len(devices))
            return ExtractionResult(devices=devices, raw_response=raw)
        except Exception as e:
            logger.error("Parse failed: %s\nRaw: %s", e, raw[:400])
            return ExtractionResult(devices=[], raw_response=raw)