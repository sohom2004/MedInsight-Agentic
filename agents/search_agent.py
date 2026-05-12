# search_agent.py
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from pydantic import BaseModel
from settings import GROQ_API_KEY, LLM_MODEL, IPGEOLOCATION_API_KEY
from tools.search_tools import (
    get_user_location,
    get_user_summaries,
    find_and_rank_doctors,
)
import json
import traceback


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class FindDoctorsInput(BaseModel):
    doc_type: str
    location: str


# ── Tool definitions ──────────────────────────────────────────────────────────

@tool
def get_user_location_tool() -> str:
    """
    Fetch the user's current location via IP geolocation.

    Returns:
        JSON string with keys: ip, city, state_prov, country, latitude, longitude.
    """
    location = get_user_location(IPGEOLOCATION_API_KEY)
    return json.dumps(location)


@tool
def get_user_summary_tool(patient_id: str) -> str:
    """
    Fetch the patient's latest running medical summary from disk.
    Use this to identify the patient's condition and determine the
    most appropriate specialist type.

    Args:
        patient_id: The patient identifier string.

    Returns:
        Summary text, or "No summary found" if none exists yet.
    """
    summary = get_user_summaries(patient_id)
    return summary if summary else "No summary found"


@tool("find_and_rank_doctors_tool", args_schema=FindDoctorsInput)
def find_and_rank_doctors_tool(doc_type: str, location: str) -> str:
    """
    Searches Google Maps for medical specialists, fetches their reviews,
    runs DistilBERT sentiment analysis on each review, and returns a
    fully ranked list — all in a single call.

    The LLM never processes raw review text. Only the final scored
    results are returned.

    Composite score formula:
        score = (sentiment_score * 0.5)
              + (normalised_rating * 0.3)
              + (normalised_review_count * 0.2)

    Args:
        doc_type: Specific specialist type matching the patient's condition,
                  e.g. "orthopedic surgeon", "hepatologist", "electrophysiologist".
        location: City or area to search, e.g. "kolkata", "mumbai".

    Returns:
        JSON string with a ranked list of up to 5 places. Each entry contains:
            name, address, phone, rating, reviews, type,
            sentiment_score, positive_count, negative_count,
            total_reviews_analysed, score.
    """
    try:
        ranked = find_and_rank_doctors(doc_type, location)
        return json.dumps({"ranked_results": ranked}, ensure_ascii=False)
    except Exception as e:
        traceback.print_exc()
        return json.dumps({"error": str(e)})


# ── Agent factory ─────────────────────────────────────────────────────────────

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
            find_and_rank_doctors_tool,
        ]
    )

    return agent


# ── Public entry-point tool ───────────────────────────────────────────────────

@tool
def search_doctors(patient_id: str, top_n: int = 5) -> str:
    """
    Runs the Search Agent to find and rank nearby specialist doctors
    based on the patient's medical summary and current location.
    """
    agent = create_search_agent()

    prompt = f"""
You are an intelligent medical search assistant. Follow every step in order.
Do NOT call any tool named "json" or any unlisted tool.

STEP 1 — FETCH MEDICAL CONTEXT
Call get_user_summary_tool with:
  patient_id = "{patient_id}"

Read the summary and identify the MOST SPECIFIC specialist type for the patient.
Examples:
  - Orthopedic fracture + surgical fixation  → "orthopedic surgeon"
  - Heart rhythm disorder                    → "electrophysiologist"
  - Liver inflammation                       → "hepatologist"
  - General cardiac condition                → "cardiologist"

STEP 2 — FETCH LOCATION
Call get_user_location_tool (no arguments).
Extract the city name from the result.

STEP 3 — SEARCH, ANALYSE AND RANK
Call find_and_rank_doctors_tool with:
  doc_type = <specialist type from STEP 1>
  location = <city from STEP 2>

This single call handles searching, review fetching, sentiment analysis,
and ranking internally. It returns a ready-to-present ranked list.

STEP 4 — PRESENT RESULTS
Write your final answer as plain text — NOT as a tool call.
List the top {top_n} doctors from ranked_results. Format each as:

  <rank>. <Name>
       Address  : <address>
       Phone    : <phone>
       Rating   : <rating> (<reviews> reviews)
       Sentiment: <sentiment_score> (<positive_count> positive / <negative_count> negative reviews analysed)
       Score    : <score>

STRICT RULES:
- Do NOT call any tool named "json" or any unlisted tool.
- Only use data returned by the tools — do not hallucinate any values.
- Your final answer must be plain text, not a tool call.
"""

    response = agent.invoke({
        "messages": [
            {"role": "user", "content": prompt}
        ]
    })

    messages = response.get("messages", [])

    if not messages:
        return {"error": "No response from agent"}

    return messages[-1].content