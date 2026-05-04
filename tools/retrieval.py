# tools/retrieval.py
from __future__ import annotations
import math
from datetime import datetime, timezone
from models.findings import Finding
from storage.chroma_client import get_store
from settings import DECAY_RATE, DECAY_CHRONIC_FACTOR


def retrieve_findings(
    patient_id: str,
    query: str,
    n_results: int = 20,
) -> list[Finding]:
    """
    Main retrieval function for the summarization agent (Layer 2).

    Pipeline:
      1. Broad semantic search in ChromaDB (fetches 3x requested to allow re-ranking)
      2. Compute decay score for each candidate based on time since last retrieval
      3. Re-rank by: clinical_relevance_score × decay_score
      4. Return top n_results after re-ranking
      5. Update retrieval_count, last_retrieved, decay_score in ChromaDB

    Args:
        patient_id : scopes the search to a single patient
        query      : semantic search query text
        n_results  : number of findings to return after re-ranking

    Returns:
        List of Finding objects sorted by final score descending
    """
    store = get_store()

    # Count available findings to avoid ChromaDB n_results > count error
    all_findings = store.get_all_patient_findings(patient_id, active_only=True)
    total_available = len(all_findings)

    if total_available == 0:
        print(f"[retrieval] No active findings found for patient {patient_id}")
        return []

    fetch_n = min(n_results * 3, total_available)

    candidates = store.query_findings(
        query_text=query,
        patient_id=patient_id,
        n_results=fetch_n,
    )

    if not candidates:
        return []

    # Score and re-rank
    scored = []
    for finding in candidates:
        decay       = _compute_decay(finding)
        finding.decay_score = decay
        final_score = finding.clinical_relevance_score * decay
        scored.append((finding, final_score))

    scored.sort(key=lambda x: x[1], reverse=True)
    top = [f for f, _ in scored[:n_results]]

    # Persist retrieval metadata back to ChromaDB
    _update_retrieval_metadata(top)

    print(f"[retrieval] Returned {len(top)} findings for patient {patient_id} "
          f"(from {len(candidates)} candidates, {total_available} total active)")
    return top


def format_findings_as_context(findings: list[Finding]) -> str:
    """
    Format a list of findings into a readable string for the summarization prompt.
    Groups by report_date chronologically, annotates each finding with scores.

    Returns a plain-text block ready to be inserted into an LLM prompt.
    """
    if not findings:
        return "No atomic findings retrieved for this patient."

    # Group by report date
    by_date: dict[str, list[Finding]] = {}
    for f in findings:
        key = f.report_date or "unknown-date"
        by_date.setdefault(key, []).append(f)

    lines = []
    for date in sorted(by_date.keys()):
        lines.append(f"\n[{date}]")
        for f in by_date[date]:
            line = f"  {f.finding_type.upper()}: {f.name} = {f.value}"
            if f.unit:
                line += f" {f.unit}"
            if f.reference_range:
                line += f"  (ref: {f.reference_range})"
            line += (
                f"  [severity={f.severity_score:.2f},"
                f" chronicity={f.chronicity_score:.2f},"
                f" decay={f.decay_score:.2f},"
                f" retrieved={f.retrieval_count}x]"
            )
            if f.context:
                lines.append(f"    context: {f.context}")
            lines.append(line)

    return "\n".join(lines)


# ── Internal ───────────────────────────────────────────────────────────────────

def _compute_decay(finding: Finding) -> float:
    """
    Exponential decay based on days elapsed since last retrieval.
    Falls back to report_date, then ingestion_date if never retrieved.

    Chronic findings (high chronicity_score) decay slower — they remain
    clinically relevant for longer even if not recently retrieved.

    Formula:
        effective_rate = DECAY_RATE × (1 - DECAY_CHRONIC_FACTOR × chronicity)
        decay = e^(-effective_rate × days_elapsed)

    With defaults (DECAY_RATE=0.05, DECAY_CHRONIC_FACTOR=0.4):
        - Acute finding (chronicity=0.0): halves every ~14 days
        - Chronic finding (chronicity=1.0): halves every ~23 days
    """
    # Choose reference date — prefer last_retrieved for accurate decay tracking
    reference = finding.last_retrieved or finding.report_date or finding.ingestion_date

    try:
        ref_dt = datetime.fromisoformat(reference.replace("Z", "+00:00"))
        # Ensure timezone-aware comparison
        if ref_dt.tzinfo is None:
            ref_dt = ref_dt.replace(tzinfo=timezone.utc)
        now       = datetime.now(timezone.utc)
        days_gone = max(0, (now - ref_dt).days)
    except Exception:
        days_gone = 0

    effective_rate = DECAY_RATE * (1.0 - DECAY_CHRONIC_FACTOR * finding.chronicity_score)
    decay = math.exp(-effective_rate * days_gone)
    return round(max(0.0, min(1.0, decay)), 4)


def _update_retrieval_metadata(findings: list[Finding]) -> None:
    """
    Batch-update retrieval_count, last_retrieved, and decay_score
    in ChromaDB for all returned findings.

    Uses batch_update_metadata to minimize round trips.
    """
    if not findings:
        return

    store = get_store()
    now   = datetime.now(timezone.utc).isoformat()

    updates = [
        (
            f.finding_id,
            {
                "retrieval_count": f.retrieval_count + 1,
                "last_retrieved":  now,
                "decay_score":     f.decay_score,
            },
        )
        for f in findings
    ]
    store.batch_update_metadata(updates)
    print(f"[retrieval] Updated metadata for {len(updates)} findings")