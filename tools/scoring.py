# tools/scoring.py
from __future__ import annotations
import json
import re
from langchain_groq import ChatGroq
from settings import LLM_MODEL, GROQ_API_KEY

SCORING_SYSTEM = """\
You are a clinical severity assessor. Score the following medical finding on two dimensions.

FINDING:
  Type:    {finding_type}
  Name:    {name}
  Value:   {value}
  Context: {context}

SEVERITY (0.0 – 1.0):
  How dangerous or abnormal is this finding RIGHT NOW?
  0.0 = completely normal / no clinical concern
  0.5 = mildly abnormal, warrants monitoring
  1.0 = life-threatening, requires immediate intervention

  Examples:
  - Hemoglobin 10.9 g/dL (low) → 0.55
  - CRP 91 mg/L (markedly elevated) → 0.75
  - Potassium 4.0 mmol/L (normal) → 0.05
  - Comminuted tibial fracture → 0.85

CHRONICITY (0.0 – 1.0):
  Is this a persistent/chronic condition or a one-time/acute event?
  0.0 = acute, one-time, self-resolving
  0.5 = subacute, may persist for weeks/months
  1.0 = chronic, permanent, or lifelong condition

  Examples:
  - Post-surgical fracture repair → 0.3
  - Persistent anemia across reports → 0.75
  - HIV non-reactive (screening) → 0.0
  - Type 2 diabetes → 1.0

Respond with ONLY valid JSON. No explanation.
{{"severity": 0.0, "chronicity": 0.0}}
"""


def score_finding(
    finding_type: str,
    name: str,
    value: str,
    context: str = "",
) -> tuple[float, float, float]:
    """
    Returns (severity_score, chronicity_score, clinical_relevance).
    Falls back to (0.5, 0.5, 0.5) on any failure.
    """
    llm = ChatGroq(
        model=LLM_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.1,
    )

    prompt = SCORING_SYSTEM.format(
        finding_type=finding_type,
        name=name,
        value=value,
        context=context[:300],  # cap to avoid token waste
    )

    try:
        response = llm.invoke([("system", prompt)])
        cleaned  = re.sub(r"```(?:json)?", "", response.content).strip().rstrip("`")
        scores   = json.loads(cleaned)

        severity   = float(max(0.0, min(1.0, scores.get("severity",   0.5))))
        chronicity = float(max(0.0, min(1.0, scores.get("chronicity", 0.5))))
        relevance  = _compute_relevance(severity, chronicity)
        return severity, chronicity, relevance

    except Exception:
        return 0.5, 0.5, 0.5


def _compute_relevance(severity: float, chronicity: float) -> float:
    """
    Composite clinical relevance.
    Severity weighted higher — a severe acute finding matters more
    than a mild chronic one for immediate clinical decisions.
    Tunable: adjust weights for your research ablations.
    """
    return round((severity * 0.6) + (chronicity * 0.4), 4)


def score_findings_batch(
    findings: list[dict],
) -> list[tuple[float, float, float]]:
    """
    Score a list of finding dicts in sequence.
    Each dict needs: finding_type, name, value, context (optional).
    """
    results = []
    for f in findings:
        s, c, r = score_finding(
            finding_type=f.get("finding_type", "lab_value"),
            name=f.get("name", ""),
            value=f.get("value", ""),
            context=f.get("context", ""),
        )
        results.append((s, c, r))
    return results