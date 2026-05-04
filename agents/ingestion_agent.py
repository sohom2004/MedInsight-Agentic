from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from settings import GROQ_API_KEY, LLM_MODEL

# OCR tools
from tools.ingestion_tools import ocr_tool
from tools.ingestion_tools import save_findings

@tool
def ocr_tool_(img_paths: str) -> str:
    """
    Checks file type and converts PDF to images if needed.
    Run OCR on image paths.
    Input can be a list or stringified list.
    Returns JSON string with 'content' and 'confidence'.
    """
    return ocr_tool(img_paths)


@tool
def save_findings_tool(input_data: str) -> str:
    """
    Save extracted findings to vector DB.

    Input: JSON/dict string with:
    - findings (list)
    - values (dict)
    - patient_id (string)

    Returns metadata JSON.
    """
    return save_findings(input_data)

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
            save_findings_tool
        ]
    )

    return agent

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

STEP 1: Run ocr_tool to extract text

STEP 2: Analyse OCR text and extract:
- findings: key clinical observations
- values: important medical values (key-value pairs)

STEP 3: Call save_findings_tool with:
{{
  "findings": <list>,
  "values": <dict>,
  "patient_id": "{patient_id}"
}}

IMPORTANT RULES:
- DO NOT hallucinate findings
- DO NOT skip tool usage
- OCR output must be used for extraction
- Output must be valid JSON

FINAL OUTPUT FORMAT:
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

    # Robust parsing (reuse your approach)
    try:
        import ast
        return ast.literal_eval(output)
    except Exception:
        return {
            "findings": [],
            "values": {},
            "metadata": {},
            "raw_output": output
        }
        