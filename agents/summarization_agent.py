# summarizer_agent.py
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from pydantic import BaseModel
from typing import Dict
from settings import GROQ_API_KEY, LLM_MODEL
from tools.summarization_tools import (
    get_all_findings,
    get_running_summary,
    store_summaries,
)

import json
import re


# ── Helpers ───────────────────────────────────────────────────────────────────

def clean_json_response(content: str) -> str:
    if '```json' in content:
        content = content.split('```json')[1].split('```')[0].strip()
    elif '```' in content:
        parts = content.split('```')
        for part in parts:
            if '{' in part and '}' in part:
                content = part.strip()
                break

    json_match = re.search(r'\{.*\}', content, re.DOTALL)
    if json_match:
        content = json_match.group(0)

    return content


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class StoreSummaryInput(BaseModel):
    patient_id: str
    summary: str
    key_changes: str
    critical_findings: str
    current_values: Dict[str, str]


# ── Tool definitions ──────────────────────────────────────────────────────────

@tool
def get_patient_context_tool(patient_id: str) -> str:
    """
    Fetches two things for a patient and returns them as a single JSON object:
      1. recent_findings: up to 5 most recent report findings (oldest first),
         each with upload_date and report_id injected.
      2. running_summary: the existing running summary text from disk
         (empty string if none exists yet).

    Args:
        patient_id: The patient identifier string.

    Returns:
        JSON string with keys "recent_findings" and "running_summary".
    """
    findings = get_all_findings(patient_id)
    summary  = get_running_summary(patient_id)

    return json.dumps({
        "recent_findings": findings,
        "running_summary": summary,
    }, ensure_ascii=False)


@tool("store_summaries_tool", args_schema=StoreSummaryInput)
def store_summaries_tool(
    patient_id: str,
    summary: str,
    key_changes: str,
    critical_findings: str,
    current_values: Dict[str, str],
) -> str:
    """
    Stores the complete longitudinal summary for a patient, overwriting the previous one.
    Call this once after completing your analysis — pass ALL four clinical fields.

    Args:
        patient_id:        The patient identifier string.
        summary:           Full narrative clinical summary (3-6 paragraphs of prose).
        key_changes:       Notable changes and trends across reports (bullet-style text).
        critical_findings: High-priority or abnormal findings with their report dates and IDs.
        current_values:    Dict of lab values and vitals from the most recent report only,
                           e.g. {"Hemoglobin": "10.9 g/dL", "CRP": "91.04 mg/L"}.

    Returns:
        Confirmation string.
    """
    try:
        full_text = (
            f"SUMMARY\n{'─' * 60}\n{summary.strip()}\n\n"
            f"KEY CHANGES\n{'─' * 60}\n{key_changes.strip()}\n\n"
            f"CRITICAL FINDINGS\n{'─' * 60}\n{critical_findings.strip()}\n\n"
            f"CURRENT VALUES\n{'─' * 60}\n"
            + "\n".join(f"  {k}: {v}" for k, v in current_values.items())
        )
        store_summaries(full_text, patient_id)
        return "Summary stored successfully"
    except Exception as e:
        return f"Error storing summary: {str(e)}"


# ── Agent factory ─────────────────────────────────────────────────────────────

def create_summarizer_agent():
    llm = ChatGroq(
        model=LLM_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.3
    )

    agent = create_agent(
        model=llm,
        tools=[get_patient_context_tool, store_summaries_tool]
    )

    return agent


# ── Public entry-point tool ───────────────────────────────────────────────────

@tool
def run_summarization(patient_id: str) -> dict:
    """
    Runs the summarization agent.
    Fetches the 5 most recent report findings plus the existing running summary,
    generates a detailed longitudinal summary, and overwrites the running summary file.
    """
    agent = create_summarizer_agent()

    prompt = f"""
You are a senior clinical summarization agent maintaining a longitudinal medical record for a patient.

STEP 1 — FETCH CONTEXT
Call get_patient_context_tool with:
  patient_id = "{patient_id}"

The tool returns:
  - recent_findings: list of up to 5 reports, each with:
      upload_date, report_id, findings (list of strings), values (dict)
      Ordered oldest to newest — the LAST item is the most recent report.
  - running_summary: previous summary text from disk. May be empty on the first run.

STEP 2 — ANALYSE
Work through the data carefully before writing anything:
  - Read each report in chronological order (oldest to newest).
  - Note each report's upload_date and report_id — you will cite these in your output.
  - Compare findings and values across reports: identify trends, improvements,
    deteriorations, newly appearing conditions, and resolved conditions.
  - Cross-reference the running_summary for historically important conditions that may
    not appear in the 5 fetched reports but remain clinically relevant.
  - Identify critical findings: markedly abnormal lab values, fractures, surgical
    interventions, active infections, cardiac or pulmonary abnormalities.

STEP 3 — STORE YOUR ANALYSIS
Call store_summaries_tool with these five named arguments:

  patient_id        = "{patient_id}"

  summary           = A narrative clinical summary written in clear prose (3 to 6 paragraphs):
                        • Paragraph 1: one-sentence patient overview covering condition
                          and the timeline of reports being summarised.
                        • Middle paragraphs: describe each report chronologically,
                          citing its upload_date and report_id. Summarise the most
                          clinically significant findings and values from each report.
                          Highlight critical, worsening, or newly emerging conditions.
                        • If running_summary is non-empty, weave in historical context
                          for conditions not visible in the 5 fetched reports.
                        • Final paragraph: overall assessment of current status and
                          expected trajectory.

  key_changes       = A plain-text bullet list covering:
                        • Laboratory trends (improving / worsening / stable).
                        • New diagnoses, procedures, or resolved conditions.
                        • Significant vital sign shifts.
                        • Write each bullet on its own line starting with "- ".

  critical_findings = A plain-text bullet list of genuinely abnormal or high-priority items.
                        • Each bullet must cite the upload_date and report_id.
                        • Write "None identified" if everything is within normal limits.
                        • Write each bullet on its own line starting with "- ".

  current_values    = A dict of ALL lab values and vital signs from the most recent
                      report only. Keys are parameter names, values are strings with units.
                      Example: {{"Hemoglobin": "10.9 g/dL", "CRP": "91.04 mg/L"}}

STRICT RULES:
- Do NOT hallucinate any findings not present in the fetched data.
- Always cite report_id and upload_date when referencing a specific report.
- Do NOT output any JSON, markdown, or free text — your entire output must be the
  single store_summaries_tool call with the five arguments above.
- Do NOT call any tool named "json". There is no such tool.
"""

    response = agent.invoke({
        "messages": [
            {"role": "user", "content": prompt}
        ]
    })

    messages = response.get("messages", [])

    if not messages:
        return {"error": "No response from agent"}

    # The agent's final message after the tool call is a confirmation string.
    # Re-read the stored file to return structured data to the caller.
    from tools.summarization_tools import get_running_summary
    stored_text = get_running_summary(patient_id)

    # Best-effort: pull sections back out of the stored text for the return dict.
    def _extract_section(text: str, header: str, next_header: str) -> str:
        pattern = rf"{re.escape(header)}\n[─\-]{{10,}}\n(.*?)(?={re.escape(next_header)}\n|$)"
        m = re.search(pattern, text, re.DOTALL)
        return m.group(1).strip() if m else ""

    summary          = _extract_section(stored_text, "SUMMARY",           "KEY CHANGES")
    key_changes      = _extract_section(stored_text, "KEY CHANGES",       "CRITICAL FINDINGS")
    critical_findings= _extract_section(stored_text, "CRITICAL FINDINGS", "CURRENT VALUES")

    return {
        "summary":           summary or stored_text,
        "key_changes":       key_changes,
        "critical_findings": critical_findings,
        "current_values":    {},   # already persisted to file; caller can re-read if needed
    }