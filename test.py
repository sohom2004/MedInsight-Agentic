import serpapi
"""
client = serpapi.Client(api_key="737ba1cad6b5da0459faf45fa03bb800297f04f1098d613a9f075bb409b3bf18")
results = client.search({
  "engine": "google_maps",
  "q": "cardiologists in kolkata",
  "type": "search"
})
local_results = results["local_results"]

with open("results.txt", "w") as f:
    f.write(str(local_results))
"""

from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

reviews = [
    "Excellent cardiologist. Very caring.",
    "Waiting time was terrible."
]

results = classifier(reviews)

print(results)