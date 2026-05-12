# summarization_tools.py
import json
from datetime import datetime
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from settings import (
    CHROMA_DIR,
    EMBEDDING_MODEL,
    FINDINGS_COLLECTION,
)

MAX_COMPARISON_FINDINGS = 5

# Root directory where per-patient running summaries are stored.
# Each patient gets their own file: summaries/<patient_id>_summary.txt
SUMMARIES_DIR = Path("summaries")
SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)


# ── File path helper ──────────────────────────────────────────────────────────

def _summary_path(patient_id: str) -> Path:
    """
    Returns the path to the running summary file for a given patient.
    File is created on first write; returns the path even if it doesn't exist yet.
    """
    return SUMMARIES_DIR / f"{patient_id}_summary.txt"


# ── Running summary I/O ───────────────────────────────────────────────────────

def get_running_summary(patient_id: str) -> str:
    """
    Reads the current running summary for a patient from disk.

    Args:
        patient_id: Patient identifier.

    Returns:
        The summary string, or an empty string if no summary exists yet.
    """
    path = _summary_path(patient_id)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def store_summaries(summary: str, patient_id: str) -> str:
    """
    Overwrites the running summary file for a patient with the new summary.
    A timestamp header is prepended so the file is human-readable.

    Args:
        summary:    The new summary text.
        patient_id: Patient identifier.

    Returns:
        Confirmation string.
    """
    path = _summary_path(patient_id)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    content = (
        f"Last updated: {timestamp}\n"
        f"{'=' * 60}\n"
        f"{summary.strip()}\n"
    )

    path.write_text(content, encoding="utf-8")
    print(f"Running summary overwritten for patient {patient_id} at {path}")
    return "Summary stored successfully"


# ── Findings retrieval ────────────────────────────────────────────────────────

def get_all_findings(user_id: str) -> list:
    """
    Retrieves the most recent MAX_COMPARISON_FINDINGS (5) findings for a patient,
    sorted oldest-to-newest so the summarizer receives them in chronological order
    (latest last → reports[-1] = latest, reports[:-1] = history).

    Each returned dict is augmented with its upload_date from metadata so the
    summarizer agent can reference exact dates in the narrative.

    Args:
        user_id: Patient ID.

    Returns:
        List of up to 5 dicts, oldest first. Each dict has the shape:
        {
            "upload_date": "YYYY-MM-DD",
            "report_id":   "RPT-N",
            "findings":    [...],
            "values":      {...}
        }
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = Chroma(
        collection_name=FINDINGS_COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    results = vector_store.get(
        where={"patient_id": user_id},
        include=["documents", "metadatas"]
    )

    raw_docs      = results.get("documents", [])
    raw_metadatas = results.get("metadatas", [])
    raw_ids       = results.get("ids", [])

    paired = list(zip(raw_ids, raw_docs, raw_metadatas))

    # Sort oldest → newest; tiebreak by insertion order
    paired.sort(key=lambda x: (x[2].get("upload_date", ""), raw_ids.index(x[0])))

    # Keep only the most recent MAX_COMPARISON_FINDINGS entries
    recent = paired[-MAX_COMPARISON_FINDINGS:]

    docs = []
    for _, doc_content, meta in recent:
        try:
            parsed = json.loads(doc_content)
            # Inject metadata fields so the agent can cite dates and report IDs
            parsed["upload_date"] = meta.get("upload_date", "unknown date")
            parsed["report_id"]   = meta.get("report_id", "unknown")
            docs.append(parsed)
        except Exception:
            continue

    print(
        f"Retrieved {len(docs)} recent finding(s) (of {len(paired)} total) "
        f"for patient {user_id}"
    )
    return docs


def get_recent_findings(user_id: str) -> dict:
    """
    Retrieves the single most recent finding for a patient.

    Args:
        user_id: Patient ID.

    Returns:
        Most recent finding dict (with upload_date/report_id injected),
        or empty dict if none found.
    """
    findings = get_all_findings(user_id)
    return findings[-1] if findings else {}