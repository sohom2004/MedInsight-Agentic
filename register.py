from agents.ingestion_agent import run_ingestion as ingestion
from agents.summarization_agent import run_summarization as summarization
from agents.search_agent import search_doctors as search
from agents.chat_agent import run_chat as chat

AGENT_REGISTRY: dict = {
    "report_ingestion_agent":     ingestion,
    "report_summarization_agent": summarization,
    "specialist_search_agent":    search,
    "chat_agent":                 chat,
}

AGENT_DESCRIPTIONS: dict[str, str] = {
    "report_ingestion_agent": (
        "Ingests a physical medical file (PDF or image) for a patient. "
        "Use ONLY when a file_path is explicitly provided by the user. "
        "Do NOT use for text queries, questions about history, or doctor search. "
        "Required inputs: patient_id (str), file_path (str). "
        "Returns extracted findings, values, and metadata saved to the vector DB."
    ),
    "report_summarization_agent": (
        "Summarizes an already-ingested medical report into structured findings. "
        "Use ONLY immediately after report_ingestion_agent when a new file has just been ingested. "
        "Do NOT use this for text queries or doctor search. "
        "Required inputs: patient_id (str). "
        "Returns a structured summary with key diagnoses, values, and observations."
    ),
    "specialist_search_agent": (
        "Searches for specialist doctors based on the patient's diagnosed conditions. "
        "Use ONLY when the user explicitly asks to find, search, or recommend doctors or specialists. "
        "Do NOT use for report ingestion, summarization, or general questions. "
        "Required inputs: patient_id (str). "
        "Returns a list of recommended specialists with their details."
    ),
    "chat_agent": (
        "Answers natural language questions about a patient's medical history, reports, findings, "
        "test results, diagnoses, or general medical questions. "
        "Use for ANY query that is not a file ingestion or a doctor search. "
        "This includes: questions about past reports, specific lab values, conditions, "
        "explanations of medical terms, or any conversational query. "
        "Required inputs: patient_id (str), query (str). "
        "Returns a conversational response grounded in the patient's stored medical data."
    ),
}


def get_agent_descriptions() -> str:
    lines = []
    for name, description in AGENT_DESCRIPTIONS.items():
        lines.append(f"- {name}:\n  {description}\n")
    return "\n".join(lines)