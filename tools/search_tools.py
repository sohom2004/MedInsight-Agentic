# search_tools.py
import requests
import json
import serpapi
from typing import Optional
from transformers import pipeline

from tools.summarization_tools import get_running_summary
from settings import SERPAPI_KEY


# ── Sentiment model singleton ─────────────────────────────────────────────────

_sentiment_pipeline = None

def _get_sentiment_pipeline():
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        _sentiment_pipeline = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english"
        )
    return _sentiment_pipeline


# ── Location ──────────────────────────────────────────────────────────────────

def get_user_location(api_key: str) -> Optional[dict]:
    try:
        ip_response = requests.get("https://api.ipify.org?format=json")
        ip_response.raise_for_status()
        ip = ip_response.json().get("ip")

        geo_url = f"https://api.ipgeolocation.io/ipgeo?apiKey={api_key}&ip={ip}"
        geo_response = requests.get(geo_url)
        geo_response.raise_for_status()
        data = geo_response.json()

        return {
            "ip":         ip,
            "city":       data.get("city"),
            "state_prov": data.get("state_prov"),
            "country":    data.get("country_name"),
            "latitude":   data.get("latitude"),
            "longitude":  data.get("longitude"),
        }
    except Exception as e:
        print(f"Error fetching location: {e}")
        return None


# ── Summary retrieval ─────────────────────────────────────────────────────────

def get_user_summaries(patient_id: str) -> Optional[str]:
    patient_id = clean_user_id(patient_id)
    if not patient_id:
        print("Invalid or empty patient_id provided")
        return None

    print(f"Reading running summary for patient: '{patient_id}'")
    summary = get_running_summary(patient_id)

    if not summary:
        print(f"No summary file found for patient {patient_id}")
        return None

    print(f"Summary found ({len(summary)} chars)")
    return summary


def clean_user_id(user_id: str) -> str:
    if not user_id:
        return ""
    try:
        if isinstance(user_id, dict):
            return str(user_id.get("user_id", "")).strip()
        stripped = user_id.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            parsed = json.loads(stripped)
            return str(parsed.get("user_id", "")).strip()
    except Exception:
        pass
    return str(user_id).strip()


# ── Combined pipeline: search → reviews → sentiment → rank ───────────────────

def find_and_rank_doctors(doc_type: str, location: str, max_places: int = 10, max_reviews: int = 20) -> list:
    """
    Single-function pipeline that:
      1. Searches Google Maps via SerpAPI for the given specialist and location.
      2. Fetches reviews for each place using the hex data_id.
      3. Runs DistilBERT sentiment analysis on the reviews.
      4. Computes a composite ranking score and returns the sorted results.

    The LLM never sees review text — it only receives the final scored list.

    Composite score formula:
        score = (sentiment_score * 0.5)
              + (normalised_rating * 0.3)
              + (normalised_review_count * 0.2)

    Args:
        doc_type:    Specialist type (e.g. "orthopedic surgeon").
        location:    City or area (e.g. "kolkata").
        max_places:  Maximum number of places to process (default 5).
        max_reviews: Maximum reviews to fetch per place (default 10).

    Returns:
        List of ranked place dicts (top 5), each containing:
            name, address, phone, rating, reviews, type,
            sentiment_score, positive_count, negative_count,
            total_reviews_analysed, score.
        Returns an empty list on failure.
    """
    client = serpapi.Client(api_key=SERPAPI_KEY)

    # ── STEP 1: Search ────────────────────────────────────────────────────────
    query = f"{doc_type} in {location}"
    print(f"SerpAPI Maps search: '{query}'")

    try:
        search_results = client.search({"engine": "google_maps", "q": query, "type": "search"})
        local_results  = search_results.get("local_results", [])
    except Exception as e:
        print(f"Search failed: {e}")
        return []

    places = []
    for place in local_results[:max_places]:
        data_id  = place.get("data_id")
        place_id = place.get("place_id")

        if not data_id:
            print(f"  Skipping '{place.get('title', 'unknown')}' — no data_id")
            continue

        places.append({
            "name":     place.get("title",   "N/A"),
            "address":  place.get("address", "N/A"),
            "phone":    place.get("phone",   "N/A"),
            "rating":   float(place.get("rating",  0)),
            "reviews":  int(  place.get("reviews", 0)),
            "type":     place.get("type",    doc_type),
            "data_id":  data_id,
            "place_id": place_id,
        })

    print(f"Found {len(places)} places with valid data_id")

    if not places:
        return []

    # ── STEP 2 & 3: Fetch reviews + run sentiment per place ───────────────────
    classifier = _get_sentiment_pipeline()

    for place in places:
        data_id = place.pop("data_id")   # remove from output — internal use only
        place.pop("place_id", None)      # not needed in final output

        print(f"Fetching reviews for: {place['name']}")
        snippets = []

        try:
            review_results = client.search({
                "engine":  "google_maps_reviews",
                "data_id": data_id,
                "hl":      "en",
            })
            raw_reviews = review_results.get("reviews", [])

            for review in raw_reviews[:max_reviews]:
                snippet = (
                    review.get("snippet")
                    or review.get("extracted_snippet", {}).get("original", "")
                )
                if snippet and snippet.strip():
                    snippets.append(snippet.strip()[:400])

        except Exception as e:
            print(f"  Review fetch failed for {place['name']}: {e}")

        print(f"  Retrieved {len(snippets)} snippets — running sentiment")

        # Sentiment analysis
        if not snippets:
            place.update({
                "sentiment_score":        0.5,
                "positive_count":         0,
                "negative_count":         0,
                "total_reviews_analysed": 0,
            })
            continue

        outputs        = classifier(snippets)
        positive_count = 0
        negative_count = 0
        raw_sum        = 0.0

        for output in outputs:
            if output["label"] == "POSITIVE":
                positive_count += 1
                raw_sum        += output["score"]
            else:
                negative_count += 1
                raw_sum        -= output["score"]

        n               = len(outputs)
        sentiment_score = round((raw_sum + n) / (2 * n), 4)

        print(f"  Sentiment: {positive_count}+ / {negative_count}- → score={sentiment_score}")

        place.update({
            "sentiment_score":        sentiment_score,
            "positive_count":         positive_count,
            "negative_count":         negative_count,
            "total_reviews_analysed": n,
        })

    # ── STEP 4: Composite ranking ─────────────────────────────────────────────
    def normalize(values: list) -> list:
        min_v, max_v = min(values), max(values)
        if max_v == min_v:
            return [0.5] * len(values)
        return [(v - min_v) / (max_v - min_v) for v in values]

    sentiments    = [p["sentiment_score"] for p in places]
    ratings       = [p["rating"]          for p in places]
    review_counts = [p["reviews"]         for p in places]

    norm_ratings  = normalize(ratings)
    norm_reviews  = normalize(review_counts)

    for place, sent, nr, nrev in zip(places, sentiments, norm_ratings, norm_reviews):
        place["score"] = round((sent * 0.5) + (nr * 0.3) + (nrev * 0.2), 4)

    ranked = sorted(places, key=lambda x: x["score"], reverse=True)[:5]

    print(f"Ranking complete — top result: {ranked[0]['name']} (score={ranked[0]['score']})")
    return ranked