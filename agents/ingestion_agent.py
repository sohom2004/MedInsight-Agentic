from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from pydantic import BaseModel
from settings import GROQ_API_KEY, LLM_MODEL
from typing import List, Dict, Any

# OCR tools
from tools.ingestion_tools import ocr_tool
from tools.ingestion_tools import save_findings


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class SaveFindingsInput(BaseModel):
    findings: List[str]
    values: Dict[str, Any]
    patient_id: str


# ── Tool definitions ──────────────────────────────────────────────────────────

@tool
def ocr_tool_(img_paths: str) -> str:
    """
    Checks file type and converts PDF to images if needed.
    Run OCR on image paths.
    Input can be a list or stringified list.
    Returns JSON string with 'content' and 'confidence'.
    """
    return ocr_tool(img_paths)


@tool("save_findings_tool", args_schema=SaveFindingsInput)
def save_findings_tool(findings: List[str], values: Dict[str, Any], patient_id: str) -> str:
    """
    Save extracted findings to the vector DB.

    Args:
        findings:   List of clinical finding strings extracted from the report.
        values:     Dict of key-value medical measurements (e.g. {"Hemoglobin": "10.9 g/dL"}).
        patient_id: The patient identifier string.

    Returns:
        JSON string of saved metadata: {report_id, patient_id, upload_date}.
    """
    return save_findings({
        "findings": findings,
        "values": values,
        "patient_id": patient_id,
    })


# ── Agent factory ─────────────────────────────────────────────────────────────

def create_ingestion_agent():
    llm = ChatGroq(
        model=LLM_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.3
    )

    agent = create_agent(
        model=llm,
        tools=[
            ocr_tool_,
            save_findings_tool,
        ]
    )

    return agent


# ── Public entry-point tool ───────────────────────────────────────────────────

@tool
def run_ingestion(file_path: str, patient_id: str) -> dict:
    """
    Ingest a medical report FILE (PDF or image) for a patient.

    Use this agent ONLY when a physical file path is provided (PDF, image, audio).
    Do NOT use this for text queries, questions about history, or chat — use chat_agent instead.

    Required inputs:
    - patient_id: the patient identifier string
    - file_path: absolute or relative path to the file being processed

    Returns extracted findings, values, and metadata saved to the vector DB.
    """
    agent = create_ingestion_agent()

    prompt = f"""
You are a medical ingestion agent. Follow these steps STRICTLY:

STEP 1: Run ocr_tool_ with the file path below to extract raw text.

STEP 2: Analyse the OCR text and extract:
- findings: a list of key clinical observation strings
- values:   a dict of important medical measurements, e.g. {{"Hemoglobin": "10.9 g/dL"}}

STEP 3: Call save_findings_tool with the three named arguments:
  - findings:   <list of strings>
  - values:     <dict of key-value pairs>
  - patient_id: "{patient_id}"

IMPORTANT RULES:
- DO NOT hallucinate findings — only use what is present in the OCR text
- DO NOT skip any tool call
- The OCR output MUST be the sole source for extraction

FINAL OUTPUT FORMAT (JSON ONLY, no markdown):
{{
  "findings": [...],
  "values": {{...}},
  "metadata": {{...}}
}}

File path:
{file_path}
"""

    response = agent.invoke({
        "messages": [
            {"role": "user", "content": prompt}
        ]
    })

    messages = response.get("messages", [])

    if not messages:
        return {"error": "No response from agent"}

    output = messages[-1].content

    try:
        import ast
        return ast.literal_eval(output)
    except Exception:
        return {
            "findings": [],
            "values": {},
            "metadata": {},
            "raw_output": output,
        }