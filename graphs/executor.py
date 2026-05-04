from typing import Any
from graphs.state import AgentState, HistoryEntry
from register import AGENT_REGISTRY


def executor_node(state: AgentState) -> dict[str, Any]:
    """
    LangGraph node function for the Executor.
    Returns a partial state update.
    """
    step_index = state.current_step_index
    step       = state.plan[step_index]

    agent_name = step.agent
    agent_fn   = _get_agent(agent_name)

    inputs = _build_inputs(step, state)
    result = agent_fn.invoke(inputs)

    history_entry = HistoryEntry(
        step_index=step_index,
        step=step.step,
        agent=agent_name,
        inputs=step.inputs,
        result=result,
    )
    new_history = list(state.execution_history) + [history_entry]

    return {
        "step_result": result,
        "execution_history": new_history,
    }


def _get_agent(agent_name: str):
    if agent_name not in AGENT_REGISTRY:
        available = ", ".join(AGENT_REGISTRY.keys())
        raise KeyError(
            f"Executor: agent '{agent_name}' not found in AGENT_REGISTRY.\n"
            f"Available agents: {available}\n"
            f"Check that the Planner is using exact agent names from the registry."
        )
    return AGENT_REGISTRY[agent_name]


def _build_inputs(step, state: AgentState) -> dict:
    """
    Build the input dict for the agent.

    Priority (later keys win):
      1. Planner-defined step inputs
      2. Context always injected from state:
         - patient_id  : required by most agents
         - query       : useful for chat/search agents
         - execution_history : lets agents reference prior results
    """
    inputs = dict(step.inputs)

    # Always inject — agents that don't need these simply ignore them
    inputs.setdefault("patient_id", state.patient_id)
    inputs.setdefault("query",      state.query)
    inputs["execution_history"] = list(state.execution_history)

    return inputs