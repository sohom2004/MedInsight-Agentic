from __future__ import annotations
from typing import Any, List, Literal, Optional
from pydantic import BaseModel, Field

class PlanStep(BaseModel):
    step: str
    agent: str
    inputs: dict[str, Any]
    goal: str
    required: bool = True

class HistoryEntry(BaseModel):
    step_index: int
    step: str
    agent: str
    inputs: dict[str, Any]
    result: Any

class AgentState(BaseModel):
    query: str
    plan: List[PlanStep] = Field(default_factory=list)
    current_step_index: int = 0
    step_result: Optional[Any] = None
    execution_history: List[HistoryEntry] = Field(default_factory=list)
    retry_count: int = 0
    reflector_decision: Optional[Literal["continue", "re-execute", "replan"]] = None
    replan_reason: Optional[str] = None
    final_answer: Optional[str] = None
    patient_id: Optional[str] = None
    report_history: Optional[List[dict[str, Any]]] = None
    extracted_biomarkers: Optional[dict[str, Any]] = None
    trend_analysis: Optional[dict[str, Any]] = None
    specialist_candidates: Optional[List[str]] = None

    class Config:
        arbitrary_types_allowed = True