#ingestion_tools.py
import os
import ast
from pdf2image import convert_from_path
import easyocr
import re
import ast
import json
from datetime import datetime
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from settings import (
    CHROMA_DIR,
    EMBEDDING_MODEL,
    FINDINGS_COLLECTION,
    TEMP_DIR,
    OCR_LANGUAGES,
    OCR_GPU
)

def get_file_type(doc_path: str) -> str:
    """
    Detects if a given file path is a PDF or an image
    
    Args:
        doc_path: Path to the file
        
    Returns:
        "pdf" or "image"
    """
    if not os.path.exists(doc_path):
        raise FileNotFoundError(f"File Not Found: {doc_path}")
    
    if doc_path.lower().endswith(".pdf"):
        return "pdf"
    elif doc_path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")):
        return "image"
    else:
        raise ValueError("Unsupported File Type. Must be pdf or image.")


def convert_to_jpg(pdf_path: str) -> list:
    """
    Converts PDF files to images for performing OCR
    
    Args:
        pdf_path: Path to PDF file
        
    Returns:
        List of image file paths
    """
    pages = convert_from_path(pdf_path)
    pg_arr = []
    
    for i, page in enumerate(pages):
        path = TEMP_DIR / f"temp_page_{i}.png"
        page.save(str(path), "PNG")
        pg_arr.append(str(path))
    
    print(f"Extracted {len(pg_arr)} pages from PDF")
    return pg_arr


def get_ocr(imgs) -> dict:
    """
    Performs OCR on images using EasyOCR
    
    Args:
        imgs: List of image paths or single image path
        
    Returns:
        Dictionary with 'content' and 'confidence'
    """
    if isinstance(imgs, str):
        try:
            imgs = ast.literal_eval(imgs)
        except Exception:
            imgs = [imgs]
    
    if not isinstance(imgs, list):
        imgs = [imgs]
    
    reader = easyocr.Reader(OCR_LANGUAGES, gpu=OCR_GPU)
    all_text = []
    all_score = []
    
    for img_path in imgs:
        result = reader.readtext(img_path, detail=1)
        for (_, text, score) in result:
            all_text.append(text)
            all_score.append(score)
    
    page_content = "\n".join(all_text)
    avg_confidence = sum(all_score) / len(all_score) if all_score else 0.0
    
    return {
        "content": page_content,
        "confidence": avg_confidence
    }


def cleanup_temp_files():
    """
    Cleans up temporary image files
    """
    for file in TEMP_DIR.glob("temp_page_*.png"):
        try:
            file.unlink()
        except Exception as e:
            print(f"Error deleting {file}: {e}")
            
def ocr_tool(doc_path: str) -> dict:
    try:
        filetype = get_file_type(doc_path)
        if filetype == "pdf":
            img_paths = convert_to_jpg(doc_path)
        else:
            img_paths = [doc_path]
        ocr_result = get_ocr(img_paths)
        return ocr_result
    finally:
        cleanup_temp_files()


MAX_FINDINGS_PER_PATIENT = 10

def get_next_report_id() -> str:
    """
    Generates the next sequential report ID based on existing findings collection entries.

    Returns:
        Report ID string (e.g., "RPT-1")
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = Chroma(
        collection_name=FINDINGS_COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    results = vector_store.get(include=["metadatas"])

    if not results["metadatas"]:
        return "RPT-1"

    report_ids = [m["report_id"] for m in results["metadatas"] if "report_id" in m]

    if not report_ids:
        return "RPT-1"

    max_id = max(int(r.split("-")[1]) for r in report_ids)
    return f"RPT-{max_id + 1}"


def _evict_oldest_findings(vector_store: Chroma, patient_id: str) -> None:
    """
    Enforces the MAX_FINDINGS_PER_PATIENT cap for a given patient.
    Fetches all of the patient's findings, sorts them oldest-first by upload_date
    (falling back to ChromaDB insertion order for same-date entries), and deletes
    any beyond the cap.

    Args:
        vector_store: Already-initialised Chroma instance for FINDINGS_COLLECTION
        patient_id:   Patient whose findings to trim
    """
    results = vector_store.get(
        where={"patient_id": patient_id},
        include=["metadatas"]
    )

    ids       = results.get("ids", [])
    metadatas = results.get("metadatas", [])

    if len(ids) <= MAX_FINDINGS_PER_PATIENT:
        return  # nothing to evict

    # Pair each ChromaDB id with its upload_date and original index so that
    # ties (same date) are broken by insertion order (index = older → smaller).
    indexed = sorted(
        enumerate(zip(ids, metadatas)),
        key=lambda x: (x[1][1].get("upload_date", ""), x[0])  # (date, insertion_idx)
    )

    # How many to remove
    n_excess = len(ids) - MAX_FINDINGS_PER_PATIENT
    to_delete = [chroma_id for _, (chroma_id, _) in indexed[:n_excess]]

    vector_store.delete(ids=to_delete)
    print(f"Evicted {len(to_delete)} oldest finding(s) for patient {patient_id} "
          f"(cap={MAX_FINDINGS_PER_PATIENT})")


def _parse_input(action_input) -> dict:
    """
    Robustly parses the agent's input string into a dict using multiple strategies.
    Handles: valid JSON, Python literals, unquoted keys, and partial regex extraction.
    """
    if isinstance(action_input, dict):
        return action_input

    raw = str(action_input).strip()
    print(f"[save_findings] raw input: {raw!r}")

    # Strategy 1: standard JSON
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Strategy 2: Python literal — handles single-quoted strings and Python booleans
    try:
        return ast.literal_eval(raw)
    except Exception:
        pass

    # Strategy 3: quote bare (unquoted) keys then retry JSON
    # Converts  {findings: [...]}  ->  {"findings": [...]}
    try:
        fixed = re.sub(r'(?<!["\'\w])([a-zA-Z_]\w*)\s*:', r'"\1":', raw)
        return json.loads(fixed)
    except Exception:
        pass

    # Strategy 4: regex field extraction as last resort
    try:
        findings, values, patient_id = [], {}, None

        fm = re.search(r'"?findings"?\s*:\s*(\[.*?\])', raw, re.DOTALL)
        if fm:
            findings = json.loads(fm.group(1))

        vm = re.search(r'"?values"?\s*:\s*(\{.*?\})', raw, re.DOTALL)
        if vm:
            values = json.loads(vm.group(1))

        pm = re.search(r'"?patient_id"?\s*:\s*["\']([^"\']+)["\']', raw)
        if pm:
            patient_id = pm.group(1)

        return {"findings": findings, "values": values, "patient_id": patient_id}
    except Exception:
        pass

    raise ValueError(f"save_findings could not parse input: {raw!r}")


def save_findings(action_input) -> str:
    """
    Generates metadata (report_id, patient_id, upload_date), saves extracted
    findings and values into the findings ChromaDB collection, then enforces
    the MAX_FINDINGS_PER_PATIENT cap by evicting the oldest entry if needed.

    Args:
        action_input: Dict or string (JSON / Python literal / unquoted-key dict) with:
            - 'findings':   list of finding strings
            - 'values':     dict of key-value medical data
            - 'patient_id': patient identifier

    Returns:
        JSON string of saved metadata: {report_id, patient_id, upload_date}
    """
    parsed = _parse_input(action_input)

    if not isinstance(parsed, dict):
        raise ValueError("save_findings input must resolve to a dict")

    findings   = parsed.get("findings", [])
    values     = parsed.get("values", {})
    patient_id = parsed.get("patient_id")

    if not patient_id:
        raise ValueError("patient_id is required in save_findings input")

    # Metadata is generated here — never read from the document
    report_id   = get_next_report_id()
    upload_date = datetime.now().date().isoformat()

    metadata = {
        "report_id":   report_id,
        "patient_id":  patient_id,
        "upload_date": upload_date,
    }

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = Chroma(
        collection_name=FINDINGS_COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    document = Document(
        page_content=json.dumps(
            {"findings": findings, "values": values},
            ensure_ascii=False
        ),
        metadata=metadata
    )

    vector_store.add_documents(documents=[document])
    print(f"Saved findings for report {report_id} (patient: {patient_id}, date: {upload_date})")

    # Enforce the 10-finding cap — evict oldest if we're over the limit
    _evict_oldest_findings(vector_store, patient_id)

    return json.dumps(metadata)