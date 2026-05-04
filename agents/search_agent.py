from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from settings import GROQ_API_KEY, LLM_MODEL, IPGEOLOCATION_API_KEY
from tools.search_tools import get_user_location, get_user_summaries, scrape_google_maps, perform_ranking
import json
import traceback

@tool
def get_user_location_tool() -> str:
    """Fetch user's location (city, state, country)."""
    location = get_user_location(IPGEOLOCATION_API_KEY)
    return json.dumps(location)

@tool
def get_user_summary_tool(patient_id: str) -> str:
    """Fetch user's latest medical summary."""
    summary = get_user_summaries(patient_id)
    return summary if summary else "No summary found"

@tool
def google_maps_doctor_scraper(input_str: str) -> str:
    """
    Input: 'doc_type, location'
    Returns ranked doctor results
    """
    try:
        parts = [part.strip() for part in input_str.split(',')]
        if len(parts) != 2:
            return json.dumps({"error": "Invalid input format"})

        doc_type, location = parts

        results = scrape_google_maps(doc_type, location)
        ranked = perform_ranking(results)

        return json.dumps({
            "searched_for": doc_type,
            "location": location,
            "total_results": len(results),
            "top_results": ranked[:5]
        }, ensure_ascii=False)

    except Exception as e:
        traceback.print_exc()
        return json.dumps({"error": str(e)})

def create_search_agent():
    llm = ChatGroq(
        model=LLM_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.3
    )

    agent = create_agent(
        model=llm,
        tools=[
            get_user_location_tool,
            get_user_summary_tool,
            google_maps_doctor_scraper
        ]
    )

    return agent

@tool
def search_doctors(patient_id: str, top_n: int = 5):
    """
    Runs the Search Agent for Specialist search and ranking
    """
    
    agent = create_search_agent()

    prompt = f"""
You are an intelligent medical search assistant.

STEP 1:
- Use get_user_summary_tool with patient_id "{patient_id}"

STEP 2:
- Identify the MOST SPECIFIC doctor specialization
  (not general like "cardiologist", but specific like "electrophysiologist")

STEP 3:
- Use get_user_location_tool to get user's current city

STEP 4:
- Call google_maps_doctor_scraper with:
  "<doctor_type>, <city>"

STEP 5:
- Return ONLY top {top_n} results in JSON format

IMPORTANT:
- You MUST write your final answer as a plain text message, NOT as a tool call.
- Do not attempt to call any tool for your final answer.
- Format each doctor on separate lines like:
  1. Name | Address | Phone | Rating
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
