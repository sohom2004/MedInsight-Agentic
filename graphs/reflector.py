import json
import re
from typing import Any
from langchain_groq import ChatGroq
from graphs.state import AgentState
from settings import (
    LLM_MODEL,
    MAX_RETRIES,
    ReflectorDecision,
    GROQ_API_KEY,
)

REFLECTOR_SYSTEM = """\
You are a quality-control agent for a medical report analysis pipeline.

Your job is to evaluate whether the executor's output satisfies the step goal,
and decide what should happen next.

STEP DESCRIPTION: {step}
STEP GOAL:        {goal}
EXECUTOR OUTPUT:  {result}
RETRY COUNT:      {retry_count} of {max_retries}

DECISION GUIDE:
- "continue"   : Output is complete and satisfies the goal. Move to the next step.
- "re-execute" : Output is incomplete or incorrect, but the agent and approach are right.
                 Use this when data is missing, fields are empty/null, or quality is poor.
                 Do NOT use this if retry_count >= {max_retries}.
- "replan"     : The plan itself is wrong. The agent is the wrong choice, the inputs are
                 fundamentally incorrect, or new information from this output changes what
                 subsequent steps should be. Use sparingly.

Respond with ONLY a valid JSON object. No preamble, no markdown.

{{
  "decision": "continue" | "re-execute" | "replan",
  "reason": "<one sentence explaining your decision>",
  "sufficient": true | false
}}
"""


def reflector_node(state: AgentState) -> dict[str, Any]:
    """
    LangGraph node function for the Reflector.
    Returns a partial state update with the routing decision.
    """
    step_index  = state.current_step_index
    step        = state.plan[step_index]     # PlanStep (Pydantic model)
    retry_count = state.retry_count

    # Prevent infinite loops before calling the LLM.
    if retry_count >= MAX_RETRIES:
        return {
            "reflector_decision": ReflectorDecision.CONTINUE,
            "replan_reason": None,
            "current_step_index": step_index + 1,
            "retry_count": 0,
        }

    llm = ChatGroq(
        model=LLM_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.3,
    )

    system_prompt = REFLECTOR_SYSTEM.format(
        step=step.step,          
        goal=step.goal,          
        result=_format_result(state.step_result),
        retry_count=retry_count,
        max_retries=MAX_RETRIES,
    )

    response   = llm.invoke([("system", system_prompt)])
    evaluation = _parse_evaluation(response.content)
    decision   = _resolve_decision(evaluation["decision"], retry_count)

    return _build_state_update(decision, evaluation, step_index, retry_count)


def _format_result(result: Any) -> str:
    if result is None:
        return "null"
    if isinstance(result, (dict, list)):
        return json.dumps(result, indent=2, default=str)
    return str(result)


def _parse_evaluation(raw: str) -> dict:
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
    try:
        evaluation = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Reflector returned invalid JSON.\nRaw response:\n{raw}\nError: {e}"
        )
    if "decision" not in evaluation:
        raise ValueError(f"Reflector response missing 'decision' key: {evaluation}")
    return evaluation


def _resolve_decision(raw_decision: str, retry_count: int) -> str:
    valid = {d.value for d in ReflectorDecision}
    if raw_decision not in valid:
        return ReflectorDecision.CONTINUE
    if raw_decision == ReflectorDecision.RE_EXECUTE and retry_count >= MAX_RETRIES:
        return ReflectorDecision.CONTINUE
    return raw_decision


def _build_state_update(
    decision: str,
    evaluation: dict,
    step_index: int,
    retry_count: int,
) -> dict[str, Any]:
    if decision == ReflectorDecision.CONTINUE:
        return {
            "reflector_decision": ReflectorDecision.CONTINUE,
            "current_step_index": step_index + 1,
            "retry_count": 0,
            "replan_reason": None,
        }
    if decision == ReflectorDecision.RE_EXECUTE:
        return {
            "reflector_decision": ReflectorDecision.RE_EXECUTE,
            "current_step_index": step_index,
            "retry_count": retry_count + 1,
            "replan_reason": None,
        }
    return {
        "reflector_decision": ReflectorDecision.REPLAN,
        "current_step_index": step_index,
        "retry_count": 0,
        "replan_reason": evaluation.get("reason", "Reflector requested replan."),
    }