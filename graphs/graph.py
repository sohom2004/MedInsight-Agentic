# graphs/graph.py
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from graphs.state import AgentState
from graphs.planner import planner_node
from graphs.executor import executor_node
from graphs.reflector import reflector_node
from settings import ReflectorDecision


def route_after_reflector(state: AgentState) -> str:
    decision = state.reflector_decision
    step_index = state.current_step_index
    plan_len = len(state.plan)

    if decision == ReflectorDecision.REPLAN:
        return "planner"

    if decision == ReflectorDecision.RE_EXECUTE:
        return "executor"

    # CONTINUE — check if plan is exhausted
    if step_index >= plan_len:
        return END

    return "executor"  # more steps remain


def build_graph(checkpointer=None):
    builder = StateGraph(AgentState)

    builder.add_node("planner", planner_node)
    builder.add_node("executor", executor_node)
    builder.add_node("reflector", reflector_node)

    builder.set_entry_point("planner")
    builder.add_edge("planner", "executor")
    builder.add_edge("executor", "reflector")
    builder.add_conditional_edges(
        "reflector",
        route_after_reflector,
        {
            "planner": "planner",
            "executor": "executor",
            END: END,
        },
    )

    memory = checkpointer or MemorySaver()
    return builder.compile(checkpointer=memory)