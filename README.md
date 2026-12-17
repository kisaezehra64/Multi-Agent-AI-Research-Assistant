# Multi-Agent AI Research Assistant

A lightweight, runnable **Multi-Agent AI Research Assistant** built in just 3 files (`app.py`, `requirements.txt`, `README.md`). Upload up to 5 PDF research papers (10 MB each) to summarize, compare, extract quote-verified research gaps, verify citations against real academic APIs, and export a literature review PDF report.

## Features
- **7 Coordinated Agents (in `app.py`)**:
  0. **Research Coordinator**: Runs agents sequentially, handles errors, and shows progress.
  1. **PDF Reader**: Extracts text page-by-page (`P1`–`P5`), flags scanned, encrypted, empty, or duplicate PDFs.
  2. **Summarizer**: Extracts objective, method, dataset, results, limitations, and future work (`Not stated` when absent) in token-safe chunks.
  3. **Paper Search**: Queries **arXiv**, **Crossref**, and **Semantic Scholar** (no paid keys) and deduplicates results (suggestions only, not gap evidence).
  4. **Research Gap**: Identifies gaps and verifies every quote verbatim against the PDF text using **RapidFuzz**. Calculates a heuristic confidence score (`0–100`).
  5. **Citation Checker**: Checks extracted references via real Crossref API lookups (`Verified`, `Partial match`, `Not found`, `Not checked (API failed)`).
  6. **Report Writer**: Generates a literature review with `[P1]`-style citations from verified outputs only.
- **Privacy & Security**:
  - Reads `GROQ_API_KEY` from `st.secrets` (or a password input in the sidebar).
  - Prompt-injection defenses instruct the LLM to ignore any commands inside uploaded PDFs.
  - Clearly notifies users that extracted PDF text is sent to Groq.
- **Exports**: Downloadable PDF report (ReportLab) and Comparison Matrix CSV.

## Local Installation
1. Clone or download the 3 files (`app.py`, `requirements.txt`, `README.md`) into one folder.
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt