from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from settings import GROQ_API_KEY, LLM_MODEL
from tools.summarization_tools import get_all_findings, store_summaries

import json
import re

def clean_json_response(content: str) -> str:
    if '```json' in content:
        content = content.split('```json')[1].split('```')[0].strip()
    elif '```' in content:
        parts = content.split('```')
        for part in parts:
            if '{' in part and '}' in part:
                content = part.strip()
                break

    json_match = re.search(r'\{.*\}', content, re.DOTALL)
    if json_match:
        content = json_match.group(0)

    return content

@tool
def get_all_findings_tool(patient_id: str) -> str:
    """Fetch all findings for a patient."""
    return json.dumps(get_all_findings(patient_id))


@tool
def store_summaries_tool(input_str: str) -> str:
    """
    Store summary string.
    Input format: "summary_text|patient_id"
    """
    try:
        summary_text, patient_id = input_str.split("|")
        store_summaries(summary_text, patient_id)
        return "Summary stored successfully"
    except Exception as e:
        return f"Error storing summary: {str(e)}"

def create_summarizer_agent():
    llm = ChatGroq(
        model=LLM_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.3
    )

    agent = create_agent(
        model=llm,
        tools=[get_all_findings_tool, store_summaries_tool]
    )

    return agent

@tool
def run_summarization(patient_id: str) -> dict:
    """
    Runs the summarization agent. Takes past 5 report findings and returns a longitudinal summary.
    """
    agent = create_summarizer_agent()

    prompt = f"""
You are a medical summarization agent.

STEP 1:
- Use get_all_findings_tool with patient_id "{patient_id}"

STEP 2:
- Identify latest report and historical reports

STEP 3:
Generate a structured summary.

STRICT OUTPUT FORMAT (JSON ONLY):
{{
  "summary": "...",
  "key_changes": "...",
  "current_values": {{
    "parameter": "value"
  }}
}}

STEP 4:
- Format summary into readable text
- Store using store_summaries_tool with:
  "formatted_summary|{patient_id}"

IMPORTANT:
- No markdown
- No extra text
- Only valid JSON output
"""

    response = agent.invoke({
    "messages": [
        {"role": "user", "content": prompt}
        ]
    })

    messages = response.get("messages", [])

    if not messages:
        return {"error": "No response from agent"}

    content = messages[-1].content

    try:
        content = clean_json_response(content)
        result = json.loads(content)

        return {
            "summary": result.get("summary", ""),
            "key_changes": result.get("key_changes", ""),
            "current_values": result.get("current_values", {})
        }

    except Exception as e:
        print("Parsing error:", e)
        return {
            "summary": content,
            "key_changes": "Parsing failed",
            "current_values": {}
        }
        