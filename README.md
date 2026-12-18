# AI Resume Analyzer & Job Recommendation System

A Streamlit-based B.Tech project that parses resumes (PDF, DOCX, or pasted text), scores them using a transparent 100-point rubric, identifies skill gaps against a target job role, and recommends matching jobs from `jobs.csv` using TF-IDF + cosine similarity (with an optional Sentence-Transformers semantic matching upgrade).

## Project Structure

```text
.
├── app.py              # Complete Streamlit UI + parsing, scoring, and recommendation logic
├── jobs.csv            # 300-row job postings dataset across 22 tech roles
├── requirements.txt    # Tested Python package versions
├── sample_resume.txt   # Sample resume for quick testing
└── README.md           # Setup and run instructions
```

## Setup & Run Instructions

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Application
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

## Optional Upgrades (Not Required)
- **Semantic Job Matching:** Install `sentence-transformers` (commented inside `requirements.txt`) and enable the sidebar toggle to blend `all-MiniLM-L6-v2` embeddings with TF-IDF and skill overlap.
- **Optional AI Mentor Feedback:** Set `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` as an environment variable before launching Streamlit. If unset, the feature stays hidden and the app runs 100% offline.
