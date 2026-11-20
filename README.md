# Meridian Retail support-draft review tool

A minimal CLI that drafts a support reply **for human review only**. It never
sends a message, approves a refund, or changes a record. No web UI, database,
RAG, login, or agent framework.

Inputs: `policy.md`, `cases.json` (cases `C1`, `C2`, `C3`).

## Setup
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen:1.8b    # once; Ollama must be running
python setup_env.py      # optional: writes project-only .env (model/host)
```
Uses a **local Ollama model** (no API key, no cloud). Config: `APP_OLLAMA_MODEL`
(default `qwen:1.8b`) and `APP_OLLAMA_HOST` (default `http://localhost:11434`).
See `.env.example`.

## Run
```
python app.py --case C1                    # live call to local Ollama
python app.py --case C2 --simulate-timeout # no API call; UNAVAILABLE + manual fallback
python app.py --case C3 --offline-demo     # no API call; labelled synthetic result
```
Output has three sections: SUPPLIED FACTS, SUPPLIED POLICY, DRAFT RESULT FOR HUMAN REVIEW.

The model must return JSON with `draft_reply`, `evidence_refs` (policy IDs),
`missing_information` (field names), and `review_status`
(`READY_FOR_HUMAN_REVIEW`, `NEEDS_INFORMATION`, `BLOCKED`). Provider errors,
timeouts (60 s, no retries), Ollama not running, or invalid output show the safe
`UNAVAILABLE` state with no draft and no traceback.

**Validation checks structure and types only. Correct structure does not prove
correct content** - a human must read the draft against the facts and policy.

## Tests
```
pytest
```
Tests are offline and use a fake model function.
