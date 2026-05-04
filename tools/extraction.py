# tools/extraction.py
from __future__ import annotations
import json
import re
from langchain_groq import ChatGroq
from settings import LLM_MODEL, GROQ_API_KEY

EXTRACTION_SYSTEM = """\
You are a clinical data extraction engine. Extract ALL discrete medical findings
from the report text below into atomic units.

For each finding output these fields:
- finding_type  : one of ["lab_value", "diagnosis", "symptom", "procedure", "vital", "imaging"]
- name          : standardized clinical name (e.g. "Hemoglobin", "CRP", "Tibial fracture")
- value         : the reported value or description
- unit          : unit of measurement if applicable, else null
- reference_range : reference range if stated in the report, else null
- context       : the exact phrase or sentence this came from (max 120 chars)
- report_date   : date of this report in ISO format YYYY-MM-DD, extracted from the
                  report header or footer; use today's date if not found

RULES:
- Extract EVERY clinically meaningful finding — do not summarize or group
- One lab value = one finding. One diagnosis = one finding. One vital = one finding.
- Normal findings are still extracted — they establish baselines for trend detection
- Do NOT invent values that are not present in the text
- Standardize names: "Hb" → "Hemoglobin", "BP" → "Blood Pressure", "Temp" → "Temperature"
- For diagnoses with no numeric value, set value to the description (e.g. "comminuted displaced")
- If a finding appears multiple times, extract it once with the most specific value

Respond with ONLY a valid JSON array. No preamble, no markdown, no explanation.

[
  {{
    "finding_type": "lab_value",
    "name": "Hemoglobin",
    "value": "10.9",
    "unit": "g/dL",
    "reference_range": "13.5-17.5 g/dL",
    "context": "Hb 10.9 g/dL, persistent post-surgical anemia",
    "report_date": "2024-11-15"
  }},
  {{
    "finding_type": "diagnosis",
    "name": "Tibial fracture",
    "value": "comminuted displaced proximal tibia",
    "unit": null,
    "reference_range": null,
    "context": "comminuted displaced fracture of the proximal tibia, surgically fixed",
    "report_date": "2024-11-15"
  }}
]
"""


def extract_findings_from_ocr(ocr_text: str) -> list[dict]:
    """
    Parse raw OCR text into a list of atomic finding dicts.

    Each dict contains:
        finding_type, name, value, unit, reference_range, context, report_date

    Returns an empty list on any failure — callers should handle this gracefully.
    """
    if not ocr_text or not ocr_text.strip():
        print("[extraction] Empty OCR text, skipping")
        return []

    llm = ChatGroq(
        model=LLM_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.1,
    )

    # Cap input to stay within token budget while preserving most content
    text = ocr_text[:6000]

    try:
        response = llm.invoke([
            ("system", EXTRACTION_SYSTEM),
            ("human",  text),
        ])

        raw     = response.content
        cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()

        # Handle cases where the LLM wraps the array in an object
        if cleaned.startswith("{"):
            inner = re.search(r'\[.*\]', cleaned, re.DOTALL)
            if inner:
                cleaned = inner.group(0)

        findings = json.loads(cleaned)

        if not isinstance(findings, list):
            print(f"[extraction] LLM returned non-list ({type(findings).__name__}), skipping")
            return []

        # Filter out malformed entries missing required fields
        valid = []
        for f in findings:
            if not isinstance(f, dict):
                continue
            if not f.get("name") or not f.get("value"):
                continue
            # Ensure finding_type is valid
            valid_types = {"lab_value", "diagnosis", "symptom", "procedure", "vital", "imaging"}
            if f.get("finding_type") not in valid_types:
                f["finding_type"] = "lab_value"
            valid.append(f)

        print(f"[extraction] Extracted {len(valid)} valid findings from OCR text")
        return valid

    except json.JSONDecodeError as e:
        print(f"[extraction] JSON parse error: {e}")
        return []
    except Exception as e:
        print(f"[extraction] Failed: {e}")
        return []