from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from settings import GROQ_API_KEY, LLM_MODEL

from tools.chat_tools import query_findings, get_patient_history

@tool
def query_findings_tool(input_str: str) -> str:
    """
    Search patient findings using semantic search.
    Input format: "query|patient_id"
    """
    return query_findings(input_str)

@tool
def get_patient_history_tool(patient_id: str) -> str:
    """
    Get complete patient report history.
    Input: patient_id as string
    """
    return get_patient_history(patient_id)

def create_chat_agent():
    llm = ChatGroq(
        model=LLM_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.3
    )

    agent = create_agent(
        model=llm,
        tools=[query_findings_tool, get_patient_history_tool]
    )

    return agent

@tool
def run_chat(query: str, patient_id: str) -> str:
    """
    Answer natural language questions about a patient's medical history and reports.
 
    Use this agent for:
    - Questions about past reports, findings, or test results ("what did my report say?")
    - Queries about specific values or conditions ("what is my cholesterol?")
    - General medical questions based on stored history
    - Any text-only query that does NOT involve processing a new file
 
    Do NOT use this for ingesting new files — use report_ingestion_agent for that.
 
    Required inputs:
    - query: the user's natural language question
    - patient_id: the patient identifier string
 
    Returns a conversational response grounded in the patient's stored medical data.
    """
    agent = create_chat_agent()

    prompt = f"""
You are a helpful medical assistant chatbot. Answer the user's question based on their medical history.

User query: {query}
Patient ID: {patient_id}

Tool Usage Rules:
- If query is about medical history or past reports → use get_patient_history_tool
- If query is about specific findings, values, or conditions → use query_findings_tool with format "query|patient_id"
- If general question → answer directly

IMPORTANT:
- Be conversational, clear, and empathetic
- Prioritize patient safety
- If using tools, extract and summarize the results clearly
"""

    response = agent.invoke({
    "messages": [
        {"role": "user", "content": prompt}
        ]
    })

    messages = response.get("messages", [])

    if not messages:
        return {"error": "No response from agent"}

    output = messages[-1].content
    return output
