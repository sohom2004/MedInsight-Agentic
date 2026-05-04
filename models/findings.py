# models/findings.py
from __future__ import annotations
from pydantic import BaseModel, Field
import uuid
from datetime import datetime, timezone
from typing import Optional, Literal


FindingType = Literal["lab_value", "diagnosis", "symptom", "procedure", "vital", "imaging"]


class Finding(BaseModel):
    finding_id:    str = Field(default_factory=lambda: str(uuid.uuid4()))
    patient_id:    str
    report_id:     str = ""                          # links back to the Report (Layer 1)
    report_date:   str = ""                          # date on the report itself
    ingestion_date: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    finding_type:    FindingType
    name:            str
    value:           str
    unit:            Optional[str] = None
    reference_range: Optional[str] = None
    context:         Optional[str] = None

    severity_score:           float = 0.0
    chronicity_score:         float = 0.0
    clinical_relevance_score: float = 0.0

    retrieval_count: int   = 0
    last_retrieved:  Optional[str] = None
    decay_score:     float = 1.0      # starts at full relevance
    is_active:       bool  = True

    def to_chroma_metadata(self) -> dict:
        return {
            "finding_id":               self.finding_id,
            "patient_id":               self.patient_id,
            "report_id":                self.report_id,
            "report_date":              self.report_date,
            "ingestion_date":           self.ingestion_date,
            "finding_type":             self.finding_type,
            "name":                     self.name,
            "value":                    self.value,
            "unit":                     self.unit or "",
            "reference_range":          self.reference_range or "",
            "context":                  self.context or "",
            "severity_score":           self.severity_score,
            "chronicity_score":         self.chronicity_score,
            "clinical_relevance_score": self.clinical_relevance_score,
            "retrieval_count":          self.retrieval_count,
            "last_retrieved":           self.last_retrieved or "",
            "decay_score":              self.decay_score,
            "is_active":                str(self.is_active),
        }

    def to_chroma_document(self) -> str:
        """Text that gets embedded for semantic search."""
        parts = [f"{self.finding_type}: {self.name} = {self.value}"]
        if self.unit:
            parts[0] += f" {self.unit}"
        if self.reference_range:
            parts.append(f"reference: {self.reference_range}")
        if self.context:
            parts.append(f"context: {self.context}")
        return " | ".join(parts)

    @classmethod
    def from_chroma_metadata(cls, metadata: dict) -> "Finding":
        return cls(
            finding_id=metadata["finding_id"],
            patient_id=metadata["patient_id"],
            report_id=metadata.get("report_id", ""),
            report_date=metadata.get("report_date", ""),
            ingestion_date=metadata.get("ingestion_date", ""),
            finding_type=metadata["finding_type"],
            name=metadata["name"],
            value=metadata["value"],
            unit=metadata.get("unit") or None,
            reference_range=metadata.get("reference_range") or None,
            context=metadata.get("context") or None,
            severity_score=float(metadata.get("severity_score", 0.0)),
            chronicity_score=float(metadata.get("chronicity_score", 0.0)),
            clinical_relevance_score=float(metadata.get("clinical_relevance_score", 0.0)),
            retrieval_count=int(metadata.get("retrieval_count", 0)),
            last_retrieved=metadata.get("last_retrieved") or None,
            decay_score=float(metadata.get("decay_score", 1.0)),
            is_active=metadata.get("is_active", "True") == "True",
        )