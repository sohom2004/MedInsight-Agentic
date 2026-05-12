# 🧠 MedInsight Agentic

A multi-agent medical intelligence framework that converts clinical reports into structured patient memory, generates reasoned summaries, and supports specialist search.

MedInsight is built to solve a common healthcare AI problem: medical assistants often lose patient context, hallucinate, and fail to produce traceable clinical reasoning. This project addresses that gap with an agentic, stateful pipeline that combines file ingestion, summarization, search, and conversational reasoning.

---

## Problem Statement

Healthcare data is often locked inside scanned reports, images, or unstructured notes. Existing AI assistants may answer questions from a single prompt, but they struggle to:

- maintain patient-specific history across sessions
- ground answers in actual report content
- explain reasoning in a clinical workflow
- recommend appropriate specialists from patient context

MedInsight Agentic is designed to bridge this gap by turning each patient interaction into a persistent, structured knowledge flow.

---

## Architecture & Design

MedInsight uses a layered agent architecture with a planning graph and specialized tools:

- `main.py` — terminal UI and command router
- `graphs/` — plan / execute / reflect workflow built with `langgraph`
- `agents/` — dedicated agents for ingestion, summarization, search, and chat
- `tools/` — support modules for OCR, embedding storage, doctor discovery, and summary persistence
- `settings.py` — configuration, API keys, model defaults, and storage paths

### Core components

- `graphs.graph.build_graph()` defines a graph where the system:
  1. plans the next step
  2. executes the selected agent
  3. reflects on the result and decides whether to continue, re-execute, or replan

- `agents/ingestion_agent.py` handles medical file ingestion (PDF or image), uses OCR to extract text, and saves structured findings to a vector database.

- `agents/summarization_agent.py` generates a running patient summary from stored findings, preserving longitudinal context and enabling follow-up questions.

- `agents/search_agent.py` finds and ranks specialist doctors using patient summary context, geolocation, review sentiment, and scoring logic.

- `agents/chat_agent.py` answers conversational queries about patient history, test results, diagnoses, and other medical questions.

### Persistence and grounding

- Findings are stored in `Chroma` via `langchain-chroma` and embedded with `sentence-transformers/all-MiniLM-L6-v2`.
- Summaries are persisted as human-readable files under `summaries/`.
- Patient state is maintained across interactions so the system can reason over a patient’s report history instead of just the current prompt.

---

## What makes it novel

- Agentic workflow with planning, execution, and reflection rather than a single monolithic prompt.
- Integrated document ingestion pipeline for PDFs and images using OCR.
- Patient-centric memory store for longitudinal medical reasoning.
- Specialist search that combines patient condition extraction, location lookup, and ranked recommendations.
- Clear separation between ingestion, summarization, search, and chat responsibilities.

---

## Features

- ✅ Ingest medical reports from PDF or image files
- ✅ Convert report text into structured findings and values
- ✅ Store patient findings in an embedding-backed vector database
- ✅ Generate longitudinal clinical summaries for each patient
- ✅ Search for specialist doctors based on patient condition and location
- ✅ Interactive CLI with patient switching and query history

---

## Getting Started

### Requirements

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### Environment variables

Create a `.env` file in the project root with the following keys:

```env
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
IPGEOLOCATION_API_KEY=your_ipgeolocation_api_key
SERPAPI_KEY=your_serpapi_api_key
```

`settings.py` also configures the default models and storage paths used by the project.

### Run the app

Start the terminal interface:

```bash
python main.py
```

### Example commands

- Ingest a report file:
  ```bash
  --file blood-test.pdf
  ```
- Ask a medical question:
  ```bash
  --text "What does the latest report say about blood sugar?"
  ```
- Search for a specialist:
  ```bash
  --search
  ```
- Switch patient context:
  ```bash
  --patient pt-002 --file scan.jpg
  ```
- Show help:
  ```bash
  /help
  ```

---

## Repository Structure

- `main.py` — entry point and CLI workflow
- `register.py` — agent registry and descriptions
- `settings.py` — configuration and environment handling
- `agents/` — agent implementations for ingestion, summarization, search, chat
- `graphs/` — graph orchestration, planner, executor, reflector, and state models
- `tools/` — helper modules for OCR, embeddings, summaries, and doctor search
- `summaries/` — persisted patient summaries
- `storage/` — runtime storage for vector embeddings and temporary data

---

## Notes

- The code is designed for experimentation with medical AI workflows, not for production clinical use.
- The `graphs/reflector.py` node helps ensure the system re-checks and improves its own output rather than trusting a single pass.
- Doctor search is grounded in patient summaries and is meant to provide ranked, explainable recommendations.

---

## Optional Debugging

If you need to verify the graph import, run:

```bash
python -c "from graphs.graph import build_graph"
```

---

## License

Add your preferred license here.

