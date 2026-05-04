import json
import re
from typing import Any
from langchain_groq import ChatGroq
from settings import LLM_MODEL, GROQ_API_KEY
from graphs.state import AgentState
from register import get_agent_descriptions

PLANNER_SYSTEM = """\
You are a planning agent for a medical report analysis system.

Given a user query, generate an ordered list of steps that fully answers it.
Each step must invoke exactly one agent from the registry below.

AVAILABLE AGENTS:
{agent_descriptions}

RULES:
- Only use agent names that appear exactly in the list above.
- Each step's "inputs" must match the agent's documented input schema.
- ALWAYS include "patient_id": "{patient_id}" in every step's inputs.
- Set "required": false only for steps that are genuinely optional given prior results.
- Write "goal" as a concrete, evaluable criterion (not vague like "get results").
- Keep the plan minimal — do not add steps that are not necessary.

IMPORTANT:
- Use the "chat_agent" whenever the user queries about the medical report, history, explanations of the reports or general medical questions. Always use the "chat_agent" individually for such purposes, you don't need to use any other agent other than that.
- Use the "search_agent" when the user enters a command like "find me doctors" or "find specialists" or similar. The "search_agent" should be used individually for such purposes, you don't need to use any other agent other than that.
- Always use the "summarization_agent" in succession after the "ingestion_agent" to process the newly ingested report, extract key findings, and update the patient's history.

{replan_context}

Respond with ONLY a valid JSON array. No preamble, no markdown, no explanation.

[
  {{
    "step": "<what this step achieves>",
    "agent": "<exact agent name>",
    "inputs": {{"patient_id": "{patient_id}", "key": "value"}},
    "goal": "<what a good output looks like>",
    "required": true
  }}
]
"""


def planner_node(state: AgentState) -> dict[str, Any]:
    """
    LangGraph node function for the Planner.
    Returns a partial state update (only keys that changed).
    """
    llm = ChatGroq(
        model=LLM_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.3,
    )
    agent_descriptions = get_agent_descriptions()

    replan_context = ""
    if state.replan_reason:
        replan_context = (
            f"IMPORTANT — REPLANNING CONTEXT:\n"
            f"The previous plan failed for this reason: {state.replan_reason}\n"
            f"Adjust your plan to avoid the same failure. You may use different agents, "
            f"different inputs, or a different ordering of steps.\n"
            f"Completed steps so far (do NOT repeat these):\n"
            + _summarise_history(list(state.execution_history))
        )

    system_prompt = PLANNER_SYSTEM.format(
        agent_descriptions=agent_descriptions,
        replan_context=replan_context,
        patient_id=state.patient_id or "pt-001",
    )

    messages = [
        ("system", system_prompt),
        ("human", state.query),
    ]

    response = llm.invoke(messages)
    plan = _parse_plan(response.content)

    return {
        "plan": plan,
        "current_step_index": 0,
        "replan_reason": None,
        "reflector_decision": None,
        "retry_count": 0,
    }


def _parse_plan(raw: str) -> list[dict]:
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
    try:
        plan = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Planner returned invalid JSON.\nRaw response:\n{raw}\nError: {e}"
        )
    if not isinstance(plan, list) or len(plan) == 0:
        raise ValueError(f"Planner returned an empty or non-list plan: {plan}")
    return plan


def _summarise_history(history: list) -> str:
    if not history:
        return "  (none)\n"
    lines = []
    for entry in history:
        idx   = entry.step_index if hasattr(entry, "step_index") else entry.get("step_index", "?")
        step  = entry.step       if hasattr(entry, "step")       else entry.get("step", "?")
        agent = entry.agent      if hasattr(entry, "agent")      else entry.get("agent", "?")
        lines.append(f"  - Step {idx}: {step} (agent: {agent})")
    return "\n".join(lines) + "\n"