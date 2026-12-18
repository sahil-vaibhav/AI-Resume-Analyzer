"""
AI Resume Analyzer and Job Recommendation System
=================================================
A complete, beginner-readable Streamlit application that:
1. Extracts text from PDF, DOCX, or pasted resume text.
2. Parses skills (180+ skills with aliases), contact info, education,
   estimated years of experience, and resume sections using rule-based NLP.
3. Recommends top matching jobs from jobs.csv using TF-IDF + cosine similarity
   and skill overlap (with an optional Sentence-Transformers semantic upgrade).
4. Scores the resume out of 100 using a transparent 6-part rubric and
   generates actionable improvement suggestions (plus optional LLM feedback
   only if an API key is configured in environment variables).
"""

from __future__ import annotations

import io
import json
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pdfplumber
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Optional semantic embeddings import (handled gracefully if not installed)
try:
    from sentence_transformers import SentenceTransformer

    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SentenceTransformer = None  # type: ignore[assignment]
    SENTENCE_TRANSFORMERS_AVAILABLE = False

# Optional shadcn UI components import (falls back cleanly to plain Streamlit)
try:
    import streamlit_shadcn_ui as ui

    SHADCN_AVAILABLE = True
except ImportError:
    ui = None  # type: ignore[assignment]
    SHADCN_AVAILABLE = False


# ============================================================================
# 1. CONFIGURATION & CONSTANTS
# ============================================================================

APP_DIR = Path(__file__).resolve().parent
DEFAULT_JOBS_PATH = APP_DIR / "jobs.csv"
SAMPLE_RESUME_PATH = APP_DIR / "sample_resume.txt"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
MIN_TEXT_WORDS_WARNING = 30

RESUME_SECTIONS: dict[str, list[str]] = {
    "Summary": [
        "summary",
        "professional summary",
        "career objective",
        "objective",
        "profile",
        "about me",
    ],
    "Skills": [
        "skills",
        "technical skills",
        "core competencies",
        "technologies",
        "tech stack",
        "key skills",
    ],
    "Education": [
        "education",
        "academic background",
        "qualifications",
        "academic details",
    ],
    "Experience": [
        "experience",
        "work experience",
        "professional experience",
        "employment",
        "internship",
        "internships",
    ],
    "Projects": [
        "projects",
        "personal projects",
        "academic projects",
        "key projects",
    ],
    "Certifications": [
        "certifications",
        "certificates",
        "licenses",
        "courses",
        "achievements",
    ],
}

ACTION_VERBS: list[str] = [
    "achieved", "analyzed", "architected", "automated", "built",
    "collaborated", "created", "decreased", "delivered", "deployed",
    "designed", "developed", "engineered", "enhanced", "evaluated",
    "executed", "implemented", "improved", "increased", "integrated",
    "launched", "led", "managed", "mentored", "migrated",
    "monitored", "optimized", "orchestrated", "presented", "reduced",
    "researched", "resolved", "scaled", "streamlined", "tested", "trained",
]

EDUCATION_LEVELS: list[tuple[str, list[str]]] = [
    ("PhD / Doctorate", ["ph.d", "phd", "doctorate", "doctoral"]),
    ("Master's Degree", ["m.tech", "mtech", "m.e", "mca", "m.sc", "msc", "mba", "master's", "masters", "master of"]),
    ("Bachelor's Degree", ["b.tech", "btech", "b.e", "bca", "b.sc", "bsc", "bachelor's", "bachelors", "bachelor of"]),
    ("Diploma", ["diploma", "polytechnic"]),
    ("High School", ["12th", "hsc", "high school", "secondary school"]),
]


# ============================================================================
# 2. SKILLS DICTIONARY (180+ CANONICAL SKILLS WITH ALIASES)
# ============================================================================

# Format: "Canonical Skill Name": ["alias1", "alias2", ...]
# Matching is case-insensitive except for CASE_SENSITIVE_ALIASES below.
SKILLS_DICTIONARY: dict[str, list[str]] = {
    # Programming Languages
    "Python": ["python", "py", "python3"],
    "Java": ["java", "core java", "j2ee"],
    "JavaScript": ["javascript", "js", "ecmascript", "es6"],
    "TypeScript": ["typescript", "ts"],
    "C++": ["c++", "cpp"],
    "C": ["C", "c programming"],
    "C#": ["c#", "csharp", "c sharp"],
    "Go": ["Go", "golang"],
    "Rust": ["rust", "rustlang"],
    "R": ["R", "r programming", "r language"],
    "Kotlin": ["kotlin"],
    "Swift": ["swift"],
    "PHP": ["php"],
    "Ruby": ["ruby"],
    "SQL": ["sql", "structured query language", "t-sql", "pl/sql"],
    "Bash": ["bash", "shell scripting", "shell script", "zsh"],
    "PowerShell": ["powershell"],

    # Web & Frontend
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "React": ["react", "reactjs", "react.js"],
    "Next.js": ["next.js", "nextjs"],
    "Vue.js": ["vue.js", "vuejs", "vue"],
    "Angular": ["angular", "angularjs"],
    "Redux": ["redux"],
    "Tailwind CSS": ["tailwind css", "tailwindcss", "tailwind"],
    "Bootstrap": ["bootstrap"],
    "Sass": ["sass", "scss"],
    "Webpack": ["webpack"],
    "Responsive Design": ["responsive design", "responsive web design"],

    # Backend & APIs
    "Node.js": ["node.js", "nodejs", "node js"],
    "Express.js": ["express.js", "expressjs", "express"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi", "fast api"],
    "Spring Boot": ["spring boot", "springboot"],
    "ASP.NET": ["asp.net", ".net", "dotnet"],
    "Ruby on Rails": ["ruby on rails", "rails"],
    "REST API": ["rest api", "restful api", "restful apis", "rest apis", "rest"],
    "GraphQL": ["graphql"],
    "API Integration": ["api integration", "third-party apis", "api integrations"],
    "Microservices": ["microservices", "microservice architecture"],
    "Celery": ["celery"],

    # Mobile Development
    "Android": ["android", "android sdk", "android development"],
    "Jetpack Compose": ["jetpack compose", "compose"],
    "MVVM": ["mvvm"],
    "Coroutines": ["coroutines", "kotlin coroutines"],
    "Material Design": ["material design"],
    "Flutter": ["flutter"],
    "React Native": ["react native"],
    "Firebase": ["firebase"],
    "Room": ["room", "room db", "room database"],

    # Data Science, ML & AI
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning", "dl", "neural networks"],
    "NLP": ["nlp", "natural language processing"],
    "LLM": ["llm", "llms", "large language models", "large language model"],
    "RAG": ["rag", "retrieval augmented generation", "retrieval-augmented generation"],
    "Prompt Engineering": ["prompt engineering"],
    "Transformers": ["transformers", "transformer models"],
    "Hugging Face": ["hugging face", "huggingface"],
    "LangChain": ["langchain"],
    "Scikit-Learn": ["scikit-learn", "sklearn", "scikit learn"],
    "TensorFlow": ["tensorflow", "tf"],
    "PyTorch": ["pytorch", "torch"],
    "Keras": ["keras"],
    "XGBoost": ["xgboost"],
    "LightGBM": ["lightgbm"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Statistics": ["statistics", "statistical analysis", "probability and statistics"],
    "Feature Engineering": ["feature engineering"],
    "A/B Testing": ["a/b testing", "ab testing", "split testing"],
    "spaCy": ["spacy"],
    "NLTK": ["nltk"],
    "OpenCV": ["opencv", "computer vision"],
    "ONNX": ["onnx"],
    "MLflow": ["mlflow"],
    "Streamlit": ["streamlit"],

    # Data Engineering & Analytics
    "Data Visualization": ["data visualization", "data viz"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "Looker": ["looker"],
    "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Google Analytics": ["google analytics", "ga4"],
    "Matplotlib": ["matplotlib"],
    "Seaborn": ["seaborn"],
    "ETL": ["etl", "elt", "extract transform load"],
    "Data Warehousing": ["data warehousing", "data warehouse"],
    "Data Modeling": ["data modeling", "data modelling"],
    "Data Cleaning": ["data cleaning", "data wrangling", "data preprocessing"],
    "Spark": ["spark", "apache spark", "pyspark"],
    "Hadoop": ["hadoop"],
    "Airflow": ["airflow", "apache airflow"],
    "Kafka": ["kafka", "apache kafka"],
    "Snowflake": ["snowflake"],
    "BigQuery": ["bigquery", "google bigquery"],
    "Databricks": ["databricks"],
    "dbt": ["dbt"],
    "Analytics": ["analytics", "data analytics"],

    # Databases
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "MongoDB": ["mongodb", "mongo"],
    "Oracle": ["oracle", "oracle db", "oracle database"],
    "SQLite": ["sqlite"],
    "Redis": ["redis"],
    "Elasticsearch": ["elasticsearch", "elastic search"],
    "Vector Databases": ["vector databases", "vector database", "vectordb", "pinecone", "faiss", "chromadb"],
    "Database Administration": ["database administration", "dba"],
    "Performance Tuning": ["performance tuning", "query optimization"],
    "Backup and Recovery": ["backup and recovery", "disaster recovery"],
    "Replication": ["replication", "database replication"],
    "High Availability": ["high availability"],

    # Cloud & DevOps
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Docker": ["docker", "containerization"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Terraform": ["terraform", "infrastructure as code", "iac"],
    "Ansible": ["ansible"],
    "Jenkins": ["jenkins"],
    "GitHub Actions": ["github actions"],
    "CI/CD": ["ci/cd", "ci cd", "cicd", "continuous integration"],
    "Linux": ["linux", "ubuntu", "centos", "rhel"],
    "Prometheus": ["prometheus"],
    "Grafana": ["grafana"],
    "Monitoring": ["monitoring", "observability", "logging"],
    "Serverless": ["serverless", "aws lambda"],
    "Networking": ["networking", "tcp/ip", "dns", "vpn", "load balancing"],
    "Git": ["git", "github", "gitlab", "bitbucket"],

    # Cybersecurity
    "Network Security": ["network security"],
    "Cloud Security": ["cloud security"],
    "SIEM": ["siem", "splunk", "qradar"],
    "Vulnerability Assessment": ["vulnerability assessment", "vulnerability scanning", "nessus"],
    "Incident Response": ["incident response"],
    "Penetration Testing": ["penetration testing", "pentesting", "ethical hacking"],
    "Firewall": ["firewall", "firewalls"],
    "OWASP": ["owasp", "owasp top 10"],
    "IAM": ["iam", "identity and access management"],
    "Wireshark": ["wireshark"],
    "ISO 27001": ["iso 27001", "iso27001"],
    "SOC": ["soc", "security operations center"],
    "Risk Assessment": ["risk assessment"],
    "Security": ["security", "information security", "infosec", "application security"],
    "Compliance": ["compliance", "gdpr", "soc 2"],

    # QA & Testing
    "Manual Testing": ["manual testing", "functional testing"],
    "Automation Testing": ["automation testing", "test automation"],
    "Selenium": ["selenium"],
    "Playwright": ["playwright"],
    "Cypress": ["cypress"],
    "API Testing": ["api testing"],
    "Postman": ["postman"],
    "Pytest": ["pytest"],
    "Jest": ["jest"],
    "Unit Testing": ["unit testing", "unit tests"],
    "Performance Testing": ["performance testing", "jmeter", "load testing"],
    "Jira": ["jira"],

    # CS Fundamentals & Architecture
    "Data Structures": ["data structures", "dsa"],
    "Algorithms": ["algorithms", "algorithm design"],
    "OOP": ["oop", "object oriented programming", "object-oriented programming"],
    "System Design": ["system design", "distributed systems"],

    # Design & Product & Business
    "Figma": ["figma"],
    "Adobe XD": ["adobe xd"],
    "UI Design": ["ui design", "user interface design", "ui/ux", "ui"],
    "UX Research": ["ux research", "user experience research", "ux"],
    "Wireframing": ["wireframing", "wireframes"],
    "Prototyping": ["prototyping", "interactive prototypes"],
    "Design Systems": ["design systems", "design system"],
    "User Testing": ["user testing", "usability testing"],
    "User Research": ["user research"],
    "Accessibility": ["accessibility", "wcag", "a11y"],
    "Information Architecture": ["information architecture"],
    "Interaction Design": ["interaction design"],
    "Product Management": ["product management", "product lifecycle"],
    "Roadmapping": ["roadmapping", "product roadmap", "roadmap"],
    "Agile": ["agile", "scrum", "kanban"],
    "Stakeholder Management": ["stakeholder management"],
    "Requirements Gathering": ["requirements gathering", "requirement gathering", "brd"],
    "Business Analysis": ["business analysis"],
    "Process Mapping": ["process mapping"],
    "Documentation": ["documentation", "technical documentation", "srs"],
    "Go-To-Market": ["go-to-market", "gtm"],
    "KPI Tracking": ["kpi tracking", "kpis", "kpi"],
    "Communication": ["communication", "communication skills", "presentation skills"],
}

# Short aliases where case matters to avoid false matches in ordinary English words.
CASE_SENSITIVE_ALIASES: set[str] = {"R", "C", "Go"}


def _compile_skill_patterns() -> list[tuple[str, re.Pattern[str]]]:
    """Pre-compile regex patterns for every skill and alias."""
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for canonical, aliases in SKILLS_DICTIONARY.items():
        # Include the canonical name itself plus all listed aliases
        all_terms = list(dict.fromkeys([canonical] + aliases))
        for term in all_terms:
            escaped = re.escape(term)
            flags = 0 if term in CASE_SENSITIVE_ALIASES else re.IGNORECASE
            # Custom boundary ensures C++, C#, .NET, Node.js match cleanly,
            # while 'java' will not match inside 'javascript'.
            pattern = re.compile(
                rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])",
                flags,
            )
            compiled.append((canonical, pattern))
    return compiled


SKILL_PATTERNS = _compile_skill_patterns()


# ============================================================================
# 3. FILE READING & TEXT CLEANING
# ============================================================================


def clean_resume_text(raw_text: str) -> str:
    """Normalize whitespace and strip non-printable control characters."""
    if not raw_text:
        return ""
    # Replace Windows line endings and tabs, keep newlines for section detection
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    # Remove weird non-printable / replacement characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]", " ", text)
    # Collapse repeated spaces on each line and strip trailing spaces
    lines = [re.sub(r" {2,}", " ", line).strip() for line in text.split("\n")]
    # Collapse more than 2 consecutive blank lines
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return cleaned


def extract_text_from_upload(uploaded_file: Any) -> tuple[str, str | None]:
    """
    Read text from a Streamlit UploadedFile (PDF, DOCX, or TXT).

    Returns:
        (extracted_text, error_message)
        error_message is None when extraction succeeds.
    """
    if uploaded_file is None:
        return "", "No file provided."

    filename = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()

    if not raw_bytes or len(raw_bytes) == 0:
        return "", (
            "The uploaded file is empty (0 bytes). Please upload a valid resume "
            "or paste your resume text."
        )

    if filename.endswith(".pdf"):
        try:
            pages_text: list[str] = []
            with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
                if len(pdf.pages) == 0:
                    return "", "This PDF has 0 pages. Please check your file."
                for page in pdf.pages:
                    page_txt = page.extract_text() or ""
                    if page_txt.strip():
                        pages_text.append(page_txt)
            combined = clean_resume_text("\n\n".join(pages_text))
            if not combined:
                return "", (
                    "No selectable text could be extracted from this PDF. It appears "
                    "to be a scanned or image-based PDF. Please upload a text-based PDF, "
                    "a DOCX file, or paste your resume text directly."
                )
            return combined, None
        except Exception as exc:
            return "", f"Could not read the PDF file ({exc}). Please try another file or paste text."

    if filename.endswith(".docx"):
        try:
            doc = Document(io.BytesIO(raw_bytes))
            parts: list[str] = []
            for para in doc.paragraphs:
                if para.text.strip():
                    parts.append(para.text)
            # Also extract text inside tables (common in modern resume templates)
            for table in doc.tables:
                for row in table.rows:
                    row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_cells:
                        parts.append(" | ".join(row_cells))
            combined = clean_resume_text("\n".join(parts))
            if not combined:
                return "", (
                    "The DOCX file contains no readable text. Please check the file "
                    "or paste your resume text."
                )
            return combined, None
        except Exception as exc:
            return "", f"Could not read the DOCX file ({exc}). Please ensure it is a valid .docx document."

    if filename.endswith(".txt"):
        try:
            decoded = raw_bytes.decode("utf-8", errors="replace")
            combined = clean_resume_text(decoded)
            if not combined:
                return "", "The text file is empty. Please add your resume content."
            return combined, None
        except Exception as exc:
            return "", f"Could not read the text file ({exc})."

    return "", (
        f"Unsupported file type: '{uploaded_file.name}'. "
        "Please upload a PDF (.pdf), Word (.docx), or Text (.txt) file."
    )


# ============================================================================
# 4. RESUME PARSING (RULE-BASED)
# ============================================================================


def extract_skills(text: str) -> list[str]:
    """Match resume text against the 180+ canonical skills dictionary."""
    if not text:
        return []
    found: set[str] = set()
    for canonical, pattern in SKILL_PATTERNS:
        if canonical not in found and pattern.search(text):
            found.add(canonical)
    return sorted(found)


def extract_contact_info(text: str) -> dict[str, str | None]:
    """Extract email address and phone number using regex."""
    email_match = re.search(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        text,
    )
    # Supports formats like +91 98765 43210, (555) 123-4567, 9876543210
    phone_match = re.search(
        r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4,5}",
        text,
    )
    phone_val: str | None = None
    if phone_match:
        digits_only = re.sub(r"\D", "", phone_match.group(0))
        # Ensure it's a plausible phone number (10 to 13 digits, not a year range)
        if 10 <= len(digits_only) <= 13:
            phone_val = phone_match.group(0).strip()

    return {
        "email": email_match.group(0) if email_match else None,
        "phone": phone_val,
    }


def extract_education(text: str) -> dict[str, Any]:
    """Identify highest education level and matched education keywords."""
    lower = text.lower()
    matched_keywords: list[str] = []
    highest_level = "Not Specified"

    for level_name, keywords in EDUCATION_LEVELS:
        level_hits = [
            kw for kw in keywords
            if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", lower)
        ]
        if level_hits:
            matched_keywords.extend(level_hits)
            if highest_level == "Not Specified":
                highest_level = level_name

    return {
        "level": highest_level,
        "keywords": sorted(set(matched_keywords)),
    }


def extract_sections(text: str) -> dict[str, bool]:
    """Check which standard resume sections are present."""
    lines = [line.strip().lower() for line in text.split("\n") if line.strip()]
    present: dict[str, bool] = {}

    for section_name, headings in RESUME_SECTIONS.items():
        found = False
        for line in lines:
            # Clean punctuation around headings (e.g., "TECHNICAL SKILLS:")
            cleaned_line = re.sub(r"[:\-_|#*]+", " ", line).strip()
            for heading in headings:
                if cleaned_line == heading or (
                    len(cleaned_line.split()) <= 5 and heading in cleaned_line.split()
                ) or cleaned_line.startswith(heading + " "):
                    found = True
                    break
            if found:
                break
        present[section_name] = found
    return present


def extract_years_of_experience(text: str) -> float:
    """
    Estimate years of experience using regex.

    Checks explicit 'X years of experience' patterns first; avoids falsely
    counting B.Tech degree dates (e.g., 2022 - 2026) as work experience.
    """
    lower = text.lower()
    explicit_years: list[float] = []

    # Match patterns like "3+ years", "2.5 yrs of experience"
    for match in re.finditer(
        r"\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp|work)?\b",
        lower,
    ):
        val = float(match.group(1))
        if 0.0 < val <= 40.0:
            explicit_years.append(val)

    # Match months of internship/experience (e.g. "6 months internship")
    for match in re.finditer(
        r"\b(\d+)\s*\+?\s*months?\s*(?:of\s+)?(?:experience|exp|internship)\b",
        lower,
    ):
        val = round(float(match.group(1)) / 12.0, 1)
        if 0.0 < val <= 5.0:
            explicit_years.append(val)

    if explicit_years:
        return round(max(explicit_years), 1)
    return 0.0


def count_quantified_metrics(text: str) -> list[str]:
    """Find quantified achievements such as percentages, counts, currency, or multipliers."""
    pattern = re.compile(
        r"\b\d+(?:\.\d+)?\s*%"
        r"|\b\d[\d,]*\+"
        r"|[$₹€]\s*\d+(?:\.\d+)?[kKmMbB]?"
        r"|\b\d+(?:\.\d+)?x\b"
        r"|\b\d+\s*(?:hours?|hrs?|mins?|minutes?|days?|users?|clients?|projects?|models?|pipelines?|requests?(?:/min|/sec)?)\b",
        re.IGNORECASE,
    )
    matches = [m.group(0).strip() for m in pattern.finditer(text)]
    return matches


def find_action_verbs(text: str) -> list[str]:
    """Return unique strong action verbs found in the resume text."""
    lower = text.lower()
    found = [
        verb for verb in ACTION_VERBS
        if re.search(rf"\b{re.escape(verb)}\b", lower)
    ]
    return sorted(found)


def parse_resume(text: str) -> dict[str, Any]:
    """Run all rule-based parsers on cleaned resume text."""
    cleaned = clean_resume_text(text)
    words = cleaned.split()
    skills = extract_skills(cleaned)
    contact = extract_contact_info(cleaned)
    education = extract_education(cleaned)
    sections = extract_sections(cleaned)
    years_exp = extract_years_of_experience(cleaned)
    metrics = count_quantified_metrics(cleaned)
    verbs = find_action_verbs(cleaned)

    return {
        "cleaned_text": cleaned,
        "word_count": len(words),
        "skills": skills,
        "email": contact["email"],
        "phone": contact["phone"],
        "education": education,
        "sections": sections,
        "years_experience": years_exp,
        "quantified_metrics": metrics,
        "action_verbs": verbs,
    }


# ============================================================================
# 5. DATASET LOADING & TARGET ROLE UTILITIES
# ============================================================================


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Adapt slightly different CSV column names to the standard schema."""
    col_map: dict[str, str] = {}
    lower_cols = {c.lower().strip(): c for c in df.columns}

    aliases = {
        "job_id": ["job_id", "id", "jobid"],
        "title": ["title", "job_title", "role", "position", "recommended_career"],
        "company": ["company", "company_name", "organization", "employer"],
        "location": ["location", "city", "place"],
        "experience_level": ["experience_level", "level", "exp_level", "seniority"],
        "required_skills": ["required_skills", "skills", "skill_set", "key_skills"],
        "description": ["description", "job_description", "summary", "desc"],
    }

    for standard_col, candidates in aliases.items():
        if standard_col in df.columns:
            continue
        for cand in candidates:
            if cand in lower_cols:
                col_map[lower_cols[cand]] = standard_col
                break

    if col_map:
        df = df.rename(columns=col_map)

    # Ensure required columns exist with sensible defaults if a custom CSV omits any
    defaults = {
        "job_id": [f"JOB{i+1:03d}" for i in range(len(df))],
        "title": "Software Engineer",
        "company": "Tech Company",
        "location": "Remote",
        "experience_level": "Junior",
        "required_skills": "",
        "description": "",
    }
    for col, default_val in defaults.items():
        if col not in df.columns:
            df[col] = default_val
        else:
            df[col] = df[col].fillna("")

    return df


def _extract_base_role(title: str) -> str:
    """Strip common seniority prefixes so similar titles group into one target role."""
    prefixes = ("Senior ", "Junior ", "Associate ", "Lead ", "Staff ", "Trainee ", "Graduate ")
    base = title.strip()
    for p in prefixes:
        if base.startswith(p):
            base = base[len(p):].strip()
    return base


@st.cache_data
def load_jobs_dataset(csv_path: str = str(DEFAULT_JOBS_PATH)) -> pd.DataFrame:
    """Load and preprocess jobs.csv with caching."""
    df = pd.read_csv(csv_path, encoding="utf-8")
    df = _normalize_column_names(df)

    # Precompute parsed skill lists and combined text for fast matching
    df["skills_list"] = df["required_skills"].apply(
        lambda s: [item.strip() for item in re.split(r"[,;|]", str(s)) if item.strip()]
    )
    df["base_role"] = df["title"].astype(str).apply(_extract_base_role)
    df["combined_text"] = (
        df["title"].astype(str)
        + " "
        + df["required_skills"].astype(str)
        + " "
        + df["description"].astype(str)
    )
    return df


def get_role_skill_frequencies(df: pd.DataFrame, target_role: str) -> list[tuple[str, int, float]]:
    """
    Count how often each skill appears in jobs matching the target role.

    Returns:
        List of (skill_name, job_count, percentage_of_role_jobs) sorted descending.
    """
    role_df = df[df["base_role"] == target_role]
    if role_df.empty:
        role_df = df[df["title"].str.contains(re.escape(target_role), case=False, na=False)]
    if role_df.empty:
        return []

    total_postings = len(role_df)
    counter: Counter[str] = Counter()
    for skills in role_df["skills_list"]:
        counter.update(set(skills))

    ranked = [
        (skill, count, round((count / total_postings) * 100, 1))
        for skill, count in counter.most_common()
    ]
    return ranked


# ============================================================================
# 6. RESUME SCORING (0-100)
# ============================================================================


def score_resume(
    parsed: dict[str, Any],
    role_skill_freqs: list[tuple[str, int, float]],
) -> dict[str, Any]:
    """
    Score a parsed resume out of 100 using a transparent 6-criterion rubric:
      - Skills coverage vs target role: 40 pts
      - Section completeness (6 sections): 20 pts
      - Contact info present (email + phone): 10 pts
      - Quantified achievements (numbers, %, metrics): 15 pts
      - Length / readability (300-800 words): 10 pts
      - Action verbs usage: 5 pts
    """
    resume_skills_lower = {s.lower() for s in parsed["skills"]}

    # 1. Skills coverage vs top 10 skills demanded for target role (40 pts)
    top_role_skills = [skill for skill, _, _ in role_skill_freqs[:10]]
    if top_role_skills:
        matched_top = [s for s in top_role_skills if s.lower() in resume_skills_lower]
        skills_pts = round((len(matched_top) / len(top_role_skills)) * 40, 1)
    else:
        matched_top = []
        skills_pts = 0.0

    # 2. Section completeness (20 pts across 6 sections)
    sections_dict: dict[str, bool] = parsed["sections"]
    present_count = sum(1 for v in sections_dict.values() if v)
    section_pts = round((present_count / len(RESUME_SECTIONS)) * 20, 1)

    # 3. Contact info present (10 pts: 5 email + 5 phone)
    contact_pts = (5.0 if parsed["email"] else 0.0) + (5.0 if parsed["phone"] else 0.0)

    # 4. Quantified achievements (15 pts)
    metric_count = len(parsed["quantified_metrics"])
    if metric_count >= 5:
        metrics_pts = 15.0
    elif metric_count == 4:
        metrics_pts = 13.0
    elif metric_count == 3:
        metrics_pts = 11.0
    elif metric_count == 2:
        metrics_pts = 8.0
    elif metric_count == 1:
        metrics_pts = 4.0
    else:
        metrics_pts = 0.0

    # 5. Length / readability sweet spot: 300-800 words (10 pts)
    wc = parsed["word_count"]
    if 300 <= wc <= 800:
        length_pts = 10.0
    elif 200 <= wc < 300 or 800 < wc <= 1000:
        length_pts = 7.0
    elif 100 <= wc < 200 or 1000 < wc <= 1300:
        length_pts = 4.0
    elif wc > 0:
        length_pts = 1.0
    else:
        length_pts = 0.0

    # 6. Action verbs usage (5 pts for 8+ unique action verbs)
    verb_count = len(parsed["action_verbs"])
    verbs_pts = min(5.0, round((verb_count / 8) * 5, 1))

    total_score = round(
        skills_pts + section_pts + contact_pts + metrics_pts + length_pts + verbs_pts,
        1,
    )

    breakdown = [
        {
            "Criterion": "Skills Coverage (Target Role)",
            "Earned": skills_pts,
            "Max": 40,
            "Details": f"{len(matched_top)}/{len(top_role_skills)} top role skills matched",
        },
        {
            "Criterion": "Section Completeness",
            "Earned": section_pts,
            "Max": 20,
            "Details": f"{present_count}/{len(RESUME_SECTIONS)} standard sections found",
        },
        {
            "Criterion": "Contact Info",
            "Earned": contact_pts,
            "Max": 10,
            "Details": (
                f"Email: {'Yes' if parsed['email'] else 'No'}, "
                f"Phone: {'Yes' if parsed['phone'] else 'No'}"
            ),
        },
        {
            "Criterion": "Quantified Achievements",
            "Earned": metrics_pts,
            "Max": 15,
            "Details": f"{metric_count} metric(s) found (target: 5+)",
        },
        {
            "Criterion": "Length / Readability",
            "Earned": length_pts,
            "Max": 10,
            "Details": f"{wc} words (sweet spot: 300-800 words)",
        },
        {
            "Criterion": "Action Verbs",
            "Earned": verbs_pts,
            "Max": 5,
            "Details": f"{verb_count} unique action verb(s) found (target: 8+)",
        },
    ]

    return {
        "total_score": total_score,
        "breakdown": breakdown,
    }


# ============================================================================
# 7. JOB RECOMMENDATION (TF-IDF + OPTIONAL SENTENCE-TRANSFORMERS)
# ============================================================================


@st.cache_resource
def build_tfidf_index(job_texts: tuple[str, ...]) -> tuple[TfidfVectorizer, Any]:
    """Fit TF-IDF vectorizer on all job descriptions once and cache it."""
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    job_matrix = vectorizer.fit_transform(job_texts)
    return vectorizer, job_matrix


@st.cache_resource
def load_semantic_model() -> Any | None:
    """
    Attempt to load SentenceTransformer('all-MiniLM-L6-v2').
    Returns None silently if unavailable or offline.
    """
    if not SENTENCE_TRANSFORMERS_AVAILABLE or SentenceTransformer is None:
        return None
    try:
        return SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception:
        return None


@st.cache_resource
def compute_job_embeddings(job_texts: tuple[str, ...]) -> np.ndarray | None:
    """Compute and cache normalized embeddings for all jobs if model is available."""
    model = load_semantic_model()
    if model is None:
        return None
    try:
        return model.encode(list(job_texts), normalize_embeddings=True, show_progress_bar=False)
    except Exception:
        return None


def recommend_jobs(
    df: pd.DataFrame,
    parsed_resume: dict[str, Any],
    use_semantic: bool = False,
) -> tuple[pd.DataFrame, bool]:
    """
    Score all jobs in df against the parsed resume.

    Returns:
        (scored_dataframe, semantic_actually_used)
    """
    job_texts = tuple(df["combined_text"].tolist())
    vectorizer, job_matrix = build_tfidf_index(job_texts)

    resume_combined = (
        parsed_resume["cleaned_text"] + " " + " ".join(parsed_resume["skills"])
    ).strip()
    resume_vec = vectorizer.transform([resume_combined])
    tfidf_scores = cosine_similarity(resume_vec, job_matrix).flatten()

    # Skill overlap score per job
    resume_skills_lower = {s.lower() for s in parsed_resume["skills"]}
    matched_lists: list[list[str]] = []
    missing_lists: list[list[str]] = []
    skill_overlap_scores: list[float] = []

    for req_skills in df["skills_list"]:
        matched = [s for s in req_skills if s.lower() in resume_skills_lower]
        missing = [s for s in req_skills if s.lower() not in resume_skills_lower]
        ratio = len(matched) / len(req_skills) if req_skills else 0.0
        matched_lists.append(matched)
        missing_lists.append(missing)
        skill_overlap_scores.append(ratio)

    skill_arr = np.array(skill_overlap_scores, dtype=float)

    # Optional semantic similarity upgrade
    semantic_used = False
    semantic_arr = np.zeros(len(df), dtype=float)
    if use_semantic:
        model = load_semantic_model()
        job_embs = compute_job_embeddings(job_texts)
        if model is not None and job_embs is not None:
            try:
                res_emb = model.encode([resume_combined], normalize_embeddings=True, show_progress_bar=False)
                raw_sim = np.dot(job_embs, res_emb[0])
                semantic_arr = np.clip(raw_sim, 0.0, 1.0)
                semantic_used = True
            except Exception:
                semantic_used = False

    if semantic_used:
        # 50% skill overlap + 30% semantic + 20% TF-IDF
        blended = (0.50 * skill_arr) + (0.30 * semantic_arr) + (0.20 * tfidf_scores)
    else:
        # Fallback / primary blend: 60% skill overlap + 40% TF-IDF
        blended = (0.60 * skill_arr) + (0.40 * tfidf_scores)

    result_df = df.copy()
    result_df["tfidf_score"] = np.round(tfidf_scores * 100, 1)
    result_df["skill_overlap_pct"] = np.round(skill_arr * 100, 1)
    result_df["semantic_pct"] = np.round(semantic_arr * 100, 1)
    result_df["match_pct"] = np.round(np.clip(blended * 100, 0.0, 100.0), 1)
    result_df["matched_skills"] = matched_lists
    result_df["missing_skills"] = missing_lists

    return result_df.sort_values(by="match_pct", ascending=False), semantic_used


# ============================================================================
# 8. IMPROVEMENT SUGGESTIONS (+ OPTIONAL LLM FEEDBACK)
# ============================================================================


def generate_improvement_suggestions(
    parsed: dict[str, Any],
    score_data: dict[str, Any],
    missing_role_skills: list[tuple[str, int, float]],
    target_role: str,
) -> list[str]:
    """Generate concrete, rule-based improvement tips tied to the score breakdown."""
    tips: list[str] = []

    # Contact info
    if not parsed["email"]:
        tips.append("Add a professional email address at the top of your resume (+5 pts).")
    if not parsed["phone"]:
        tips.append("Include an active phone number in the header so recruiters can contact you (+5 pts).")

    # Sections
    missing_sections = [sec for sec, present in parsed["sections"].items() if not present]
    if missing_sections:
        tips.append(
            f"Add missing standard section heading(s): {', '.join(missing_sections)} "
            f"to improve ATS readability and section completeness."
        )

    # Skills vs target role
    if missing_role_skills:
        top_missing = [skill for skill, _, _ in missing_role_skills[:5]]
        tips.append(
            f"For '{target_role}' roles, consider learning and showcasing these high-demand "
            f"missing skills: {', '.join(top_missing)}."
        )

    # Quantified achievements
    if len(parsed["quantified_metrics"]) < 5:
        tips.append(
            "Quantify your impact in projects and internships using numbers, percentages, "
            "or scale (e.g., 'Improved model accuracy by 14%', 'Processed 10,000+ records')."
        )

    # Word count
    wc = parsed["word_count"]
    if wc < 300:
        tips.append(
            f"Your resume is currently {wc} words. Expand your project descriptions and "
            "responsibilities into the 300-800 word sweet spot."
        )
    elif wc > 800:
        tips.append(
            f"Your resume is {wc} words long. Trim redundant details to stay within the "
            "concise 300-800 word sweet spot (1-2 pages)."
        )

    # Action verbs
    if len(parsed["action_verbs"]) < 8:
        tips.append(
            "Start bullet points with strong action verbs such as 'Engineered', 'Optimized', "
            "'Automated', 'Deployed', 'Analyzed', or 'Reduced'."
        )

    if not tips:
        tips.append(
            "Strong resume! Tailor your summary and top project bullets specifically to each "
            "job description before applying."
        )

    return tips


def get_available_llm_provider() -> str | None:
    """Return 'gemini' or 'anthropic' if an API key exists in environment variables."""
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    return None


def fetch_optional_llm_feedback(resume_text: str, target_role: str) -> str | None:
    """
    Call Gemini or Anthropic REST API only if an API key is set in the environment.
    Returns None gracefully if any error occurs.
    """
    prompt = (
        f"You are a technical career mentor reviewing a resume for a '{target_role}' role. "
        "Provide 4 concise, actionable bullet points on how to strengthen this resume:\n\n"
        f"{resume_text[:4000]}"
    )

    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.0-flash:generateContent?key={gemini_key}"
        )
        payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["candidates"][0]["content"]["parts"][0]["text"]
        except Exception:
            return None

    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if anthropic_key:
        url = "https://api.anthropic.com/v1/messages"
        payload = json.dumps(
            {
                "model": "claude-3-5-haiku-latest",
                "max_tokens": 400,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": anthropic_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["content"][0]["text"]
        except Exception:
            return None

    return None


def build_text_report(
    parsed: dict[str, Any],
    score_data: dict[str, Any],
    target_role: str,
    top_jobs: pd.DataFrame,
    tips: list[str],
) -> str:
    """Create a downloadable plain-text summary report."""
    lines = [
        "AI RESUME ANALYZER & JOB RECOMMENDATION REPORT",
        "=" * 50,
        f"Target Role: {target_role}",
        f"Overall Resume Score: {score_data['total_score']} / 100",
        f"Word Count: {parsed['word_count']}",
        f"Email: {parsed['email'] or 'Not Found'}",
        f"Phone: {parsed['phone'] or 'Not Found'}",
        f"Education Level: {parsed['education']['level']}",
        f"Estimated Experience: {parsed['years_experience']} years",
        "",
        f"EXTRACTED SKILLS ({len(parsed['skills'])}):",
        ", ".join(parsed["skills"]) if parsed["skills"] else "None detected",
        "",
        "SCORE BREAKDOWN:",
    ]
    for row in score_data["breakdown"]:
        lines.append(f"- {row['Criterion']}: {row['Earned']} / {row['Max']} ({row['Details']})")

    lines.extend(["", "TOP RECOMMENDED JOBS:"])
    for _, job in top_jobs.iterrows():
        lines.append(
            f"- {job['title']} at {job['company']} ({job['location']}, "
            f"{job['experience_level']}) - Match: {job['match_pct']}%"
        )

    lines.extend(["", "IMPROVEMENT SUGGESTIONS:"])
    for idx, tip in enumerate(tips, 1):
        lines.append(f"{idx}. {tip}")

    return "\n".join(lines)


# ============================================================================
# 9. STREAMLIT UI
# ============================================================================


def _inject_custom_css() -> None:
    """Add dark/light friendly styling for typography, spacing, rounded cards, and fallback badges."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }
        h1, h2, h3 {
            letter-spacing: -0.015em;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 12px !important;
            border-color: rgba(128, 128, 128, 0.24) !important;
            transition: border-color 0.2s ease;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: rgba(99, 102, 241, 0.5) !important;
        }
        .stTextArea textarea, div[data-testid="stFileUploaderDropzone"] {
            border-radius: 10px !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: 8px 16px;
        }
        .badge-green {
            display: inline-block;
            background-color: rgba(16, 185, 129, 0.16);
            color: #10b981;
            border: 1px solid rgba(16, 185, 129, 0.35);
            padding: 2px 10px;
            margin: 2px 4px 2px 0;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 500;
        }
        .badge-red {
            display: inline-block;
            background-color: rgba(239, 68, 68, 0.15);
            color: #ef4444;
            border: 1px solid rgba(239, 68, 68, 0.35);
            padding: 2px 10px;
            margin: 2px 4px 2px 0;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_badges(items: list[str], css_class: str) -> str:
    """Build HTML spans for a list of skill badges (plain Streamlit fallback)."""
    if not items:
        return "<span style='color:#6b7280;font-size:0.85rem;'>None</span>"
    return "".join(f"<span class='{css_class}'>{item}</span>" for item in items)


def render_skill_badges(items: list[str], matched: bool, key: str) -> None:
    """Render skills using ui.badges when available, or styled HTML badges as fallback."""
    if not items:
        st.caption("None")
        return

    if SHADCN_AVAILABLE and ui is not None:
        variant = "default" if matched else "destructive"
        ui.badges([(skill, variant) for skill in items], key=key, width="stretch")
    else:
        css_class = "badge-green" if matched else "badge-red"
        st.markdown(_render_badges(items, css_class), unsafe_allow_html=True)


def render_action_button(
    label: str,
    *,
    key: str,
    variant: str = "default",
    on_click: Any = None,
) -> bool:
    """Render ui.button when available, falling back cleanly to native st.button."""
    if SHADCN_AVAILABLE and ui is not None:
        return ui.button(
            label,
            key=key,
            variant=variant,
            on_click=on_click,
            width="stretch",
        )
    return st.button(label, key=key, on_click=on_click, width="stretch")


def _load_sample_resume() -> None:
    """Load sample_resume.txt into session_state and clear any uploaded-file marker."""
    if SAMPLE_RESUME_PATH.exists():
        st.session_state["resume_text"] = SAMPLE_RESUME_PATH.read_text(encoding="utf-8")
        st.session_state["last_loaded_file"] = None
        st.session_state["upload_error"] = None
        st.session_state["upload_success"] = None
        st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1
    else:
        st.session_state["upload_error"] = "sample_resume.txt not found in the project folder."
        st.session_state["upload_success"] = None


def _clear_resume() -> None:
    """Empty the resume text area, reset uploader state, and clear analysis."""
    st.session_state["resume_text"] = ""
    st.session_state["last_loaded_file"] = None
    st.session_state["upload_error"] = None
    st.session_state["upload_success"] = None
    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1


def _on_resume_text_edit() -> None:
    """Clear stale upload status banners when the user edits text manually."""
    st.session_state["upload_error"] = None
    st.session_state["upload_success"] = None


def main() -> None:
    """Main Streamlit application entry point."""
    st.set_page_config(
        page_title="AI Resume Analyzer & Job Recommender",
        page_icon="📄",
        layout="wide",
    )
    _inject_custom_css()

    st.title("📄 AI Resume Analyzer & Job Recommendation System")
    st.caption(
        "Upload your resume (PDF/DOCX) or paste text to get an ATS-style score, "
        "skill gap analysis, and top matching job recommendations."
    )

    # Check dataset existence gracefully
    if not DEFAULT_JOBS_PATH.exists():
        st.error(
            f"Dataset not found at `{DEFAULT_JOBS_PATH.name}`. "
            "Please place `jobs.csv` in the same folder as `app.py`."
        )
        st.stop()

    jobs_df = load_jobs_dataset(str(DEFAULT_JOBS_PATH))
    available_roles = sorted(jobs_df["base_role"].unique().tolist())
    available_levels = ["Fresher", "Junior", "Mid", "Senior"]
    available_locations = sorted(jobs_df["location"].unique().tolist())

    # Single source of truth for resume text and upload tracking
    if "resume_text" not in st.session_state:
        st.session_state["resume_text"] = ""
    if "last_loaded_file" not in st.session_state:
        st.session_state["last_loaded_file"] = None
    if "upload_error" not in st.session_state:
        st.session_state["upload_error"] = None
    if "upload_success" not in st.session_state:
        st.session_state["upload_success"] = None
    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0

    # ------------------------------------------------------------------
    # Sidebar: Target Role, Filters, and Matching Options
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Analysis Settings")

        default_role_idx = (
            available_roles.index("Data Scientist")
            if "Data Scientist" in available_roles
            else 0
        )
        target_role = st.selectbox(
            "Target Job Role",
            options=available_roles,
            index=default_role_idx,
            help="Used to score your skills coverage and calculate your skill gap.",
        )

        st.subheader("Job Match Filters")
        top_n = st.slider("Number of Top Jobs", min_value=3, max_value=15, value=10)
        selected_levels = st.multiselect(
            "Experience Level",
            options=available_levels,
            default=available_levels,
        )
        selected_locations = st.multiselect(
            "Location (leave empty for all)",
            options=available_locations,
            default=[],
        )
        min_match = st.slider("Minimum Match %", min_value=0, max_value=90, value=0, step=5)

        st.subheader("Matching Engine")
        use_semantic = st.toggle(
            "Use Semantic Embeddings (all-MiniLM-L6-v2)",
            value=False,
            help=(
                "Blends 50% skill overlap + 30% semantic similarity + 20% TF-IDF. "
                "Falls back automatically to TF-IDF + skill overlap if unavailable."
            ),
        )

        st.divider()
        st.caption(f"Loaded **{len(jobs_df)}** job postings across **{len(available_roles)}** roles.")

    # ------------------------------------------------------------------
    # Resume Input Section (Upload, Paste, Sample, Clear)
    # ------------------------------------------------------------------
    input_col1, input_col2, input_col3 = st.columns([2.2, 1, 0.7])

    with input_col1:
        uploaded_file = st.file_uploader(
            "Upload Resume (PDF, DOCX, or TXT)",
            type=["pdf", "docx", "txt"],
            key=f"resume_uploader_{st.session_state['uploader_key']}",
            help="Text-based PDFs and Word (.docx) files work best.",
        )

    with input_col2:
        st.write("")
        st.write("")
        render_action_button(
            "✨ Use Sample Resume",
            key="btn_sample_resume",
            variant="default",
            on_click=_load_sample_resume,
        )

    with input_col3:
        st.write("")
        st.write("")
        render_action_button(
            "🗑️ Clear",
            key="btn_clear_resume",
            variant="outline",
            on_click=_clear_resume,
        )

    # Sync newly uploaded file into session_state["resume_text"] once per upload
    if uploaded_file is None:
        st.session_state["last_loaded_file"] = None
    else:
        file_sig = (
            uploaded_file.name,
            uploaded_file.size,
            getattr(uploaded_file, "file_id", None),
        )
        if file_sig != st.session_state["last_loaded_file"]:
            extracted, err_msg = extract_text_from_upload(uploaded_file)
            st.session_state["last_loaded_file"] = file_sig
            if err_msg:
                # Keep existing resume_text unchanged on extraction failure
                st.session_state["upload_error"] = err_msg
                st.session_state["upload_success"] = None
            else:
                st.session_state["resume_text"] = extracted
                st.session_state["upload_error"] = None
                st.session_state["upload_success"] = (
                    f"Loaded `{uploaded_file.name}` into the resume editor."
                )

    if st.session_state["upload_error"]:
        st.error(st.session_state["upload_error"])
    elif st.session_state["upload_success"]:
        st.success(st.session_state["upload_success"])

    st.text_area(
        "Or Paste / Edit Resume Text Here",
        key="resume_text",
        on_change=_on_resume_text_edit,
        height=180,
        placeholder="Paste your resume content here, or upload a PDF/DOCX above...",
    )

    # Analysis always runs on whatever text is currently in the text area
    active_text = clean_resume_text(st.session_state["resume_text"])

    if not active_text:
        st.info(
            "👆 Upload a resume file, paste your resume text, or click **Use Sample Resume** "
            "to run the analysis."
        )
        st.stop()

    # Parse resume
    parsed = parse_resume(active_text)

    if parsed["word_count"] < MIN_TEXT_WORDS_WARNING:
        st.warning(
            f"Your resume is very short ({parsed['word_count']} words). "
            "Recommendations and scores may be limited — consider adding more details about "
            "your skills, projects, and experience."
        )

    # Run scoring, role gap analysis, and job recommendation
    role_skill_freqs = get_role_skill_frequencies(jobs_df, target_role)
    score_data = score_resume(parsed, role_skill_freqs)
    recommended_df, semantic_active = recommend_jobs(jobs_df, parsed, use_semantic=use_semantic)

    # Apply sidebar filters
    filtered_df = recommended_df.copy()
    if selected_levels:
        filtered_df = filtered_df[filtered_df["experience_level"].isin(selected_levels)]
    if selected_locations:
        filtered_df = filtered_df[filtered_df["location"].isin(selected_locations)]
    filtered_df = filtered_df[filtered_df["match_pct"] >= min_match]
    top_jobs_df = filtered_df.head(top_n)

    # Skill gap calculations for Target Role
    user_skills_lower = {s.lower() for s in parsed["skills"]}
    have_role_skills = [
        (skill, count, pct)
        for skill, count, pct in role_skill_freqs
        if skill.lower() in user_skills_lower
    ]
    missing_role_skills = [
        (skill, count, pct)
        for skill, count, pct in role_skill_freqs
        if skill.lower() not in user_skills_lower
    ]

    tips = generate_improvement_suggestions(parsed, score_data, missing_role_skills, target_role)

    # ------------------------------------------------------------------
    # Top KPI Summary Strip
    # ------------------------------------------------------------------
    m1, m2, m3, m4 = st.columns(4)
    top_match_val = f"{top_jobs_df['match_pct'].iloc[0]}%" if not top_jobs_df.empty else "0%"
    top_match_desc = top_jobs_df["title"].iloc[0] if not top_jobs_df.empty else "No jobs match filters"

    if SHADCN_AVAILABLE and ui is not None:
        with m1:
            ui.metric_card(
                label="Resume Score",
                value=f"{score_data['total_score']} / 100",
                description=f"Target: {target_role}",
                variant="dashboard",
                key="kpi_score",
            )
        with m2:
            ui.metric_card(
                label="Skills Detected",
                value=str(len(parsed["skills"])),
                description=f"{len(have_role_skills)} match target role",
                variant="dashboard",
                key="kpi_skills",
            )
        with m3:
            ui.metric_card(
                label="Top Match",
                value=top_match_val,
                description=top_match_desc,
                variant="dashboard",
                key="kpi_top_match",
            )
        with m4:
            ui.metric_card(
                label="Word Count",
                value=str(parsed["word_count"]),
                description="Sweet spot: 300-800 words",
                variant="dashboard",
                key="kpi_words",
            )
    else:
        m1.metric("Resume Score", f"{score_data['total_score']} / 100")
        m2.metric("Skills Detected", len(parsed["skills"]))
        m3.metric("Top Match", top_match_val)
        m4.metric("Word Count", parsed["word_count"])

    st.progress(min(1.0, max(0.0, score_data["total_score"] / 100.0)))

    # ------------------------------------------------------------------
    # Four Main Tabs
    # ------------------------------------------------------------------
    tab_overview, tab_jobs, tab_gap, tab_score = st.tabs(
        ["📋 Overview", "💼 Job Matches", "🎯 Skill Gap", "📊 Score & Tips"]
    )

    # --- TAB 1: OVERVIEW ---
    with tab_overview:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Candidate Profile Summary")
            st.write(f"**Email:** {parsed['email'] or 'Not detected'}")
            st.write(f"**Phone:** {parsed['phone'] or 'Not detected'}")
            st.write(f"**Highest Education:** {parsed['education']['level']}")
            exp_label = (
                f"{parsed['years_experience']} years (estimated)"
                if parsed["years_experience"] > 0
                else "Fresher / Entry-level (0 explicit years found)"
            )
            st.write(f"**Experience Estimate:** {exp_label}")
            st.write(f"**Quantified Metrics Found:** {len(parsed['quantified_metrics'])}")
            st.write(f"**Action Verbs Found:** {len(parsed['action_verbs'])}")

        with c2:
            st.subheader("Detected Resume Sections")
            sec_cols = st.columns(2)
            for idx, (sec_name, is_present) in enumerate(parsed["sections"].items()):
                icon = "✅" if is_present else "❌"
                sec_cols[idx % 2].write(f"{icon} **{sec_name}**")

        st.subheader(f"Extracted Skills ({len(parsed['skills'])})")
        render_skill_badges(parsed["skills"], matched=True, key="overview_skills")

        with st.expander("Preview Cleaned Resume Text"):
            st.text(parsed["cleaned_text"])

    # --- TAB 2: JOB MATCHES ---
    with tab_jobs:
        mode_label = (
            "Hybrid (50% Skill Overlap + 30% Semantic Embeddings + 20% TF-IDF)"
            if semantic_active
            else "TF-IDF + Skill Overlap (60% Skill Overlap + 40% TF-IDF)"
        )
        st.info(f"**Active Recommendation Engine:** {mode_label}")

        if top_jobs_df.empty:
            st.warning(
                "No jobs matched your current sidebar filters. Try lowering the Minimum Match % "
                "or clearing location/experience filters."
            )
        else:
            st.write(f"Showing top **{len(top_jobs_df)}** of **{len(filtered_df)}** matching jobs:")

            # Download buttons for job matches CSV and full text report
            dl1, dl2 = st.columns(2)
            export_jobs = top_jobs_df[
                ["job_id", "title", "company", "location", "experience_level", "match_pct", "required_skills"]
            ]
            dl1.download_button(
                label="⬇️ Download Matched Jobs (CSV)",
                data=export_jobs.to_csv(index=False).encode("utf-8"),
                file_name="recommended_jobs.csv",
                mime="text/csv",
                width="stretch",
            )
            dl2.download_button(
                label="⬇️ Download Full Analysis Report (TXT)",
                data=build_text_report(parsed, score_data, target_role, top_jobs_df, tips),
                file_name="resume_analysis_report.txt",
                mime="text/plain",
                width="stretch",
            )

            for _, row in top_jobs_df.iterrows():
                with st.container(border=True):
                    if SHADCN_AVAILABLE and ui is not None:
                        ui.card(
                            title=f"{row['title']} — {row['company']}",
                            description=(
                                f"📍 {row['location']}  |  🏷️ {row['experience_level']}  |  🆔 {row['job_id']}"
                            ),
                            content=f"Match Score: {row['match_pct']}%",
                            footer=(
                                f"Skill Overlap: {row['skill_overlap_pct']}%  •  "
                                f"TF-IDF Similarity: {row['tfidf_score']}%"
                                + (f"  •  Semantic: {row['semantic_pct']}%" if semantic_active else "")
                            ),
                            key=f"job_card_{row['job_id']}",
                        )
                    else:
                        header_col, score_col = st.columns([4, 1])
                        with header_col:
                            st.markdown(f"### {row['title']} — {row['company']}")
                            st.caption(
                                f"📍 {row['location']}  |  🏷️ {row['experience_level']}  |  🆔 {row['job_id']}"
                            )
                        with score_col:
                            st.metric("Match", f"{row['match_pct']}%")

                    st.progress(min(1.0, max(0.0, float(row["match_pct"]) / 100.0)))

                    sk1, sk2 = st.columns(2)
                    with sk1:
                        st.markdown("**Matched Skills:**")
                        render_skill_badges(
                            row["matched_skills"],
                            matched=True,
                            key=f"job_matched_{row['job_id']}",
                        )
                    with sk2:
                        st.markdown("**Missing Skills:**")
                        render_skill_badges(
                            row["missing_skills"],
                            matched=False,
                            key=f"job_missing_{row['job_id']}",
                        )

                    with st.expander("View Job Description"):
                        st.write(row["description"])

    # --- TAB 3: SKILL GAP ---
    with tab_gap:
        st.subheader(f"Skill Gap Analysis for: {target_role}")
        g1, g2 = st.columns(2)

        with g1:
            st.markdown(f"#### ✅ Skills You Have ({len(have_role_skills)})")
            if have_role_skills:
                render_skill_badges(
                    [s for s, _, _ in have_role_skills],
                    matched=True,
                    key="gap_have_skills",
                )
            else:
                st.write("None of the target role skills were detected yet.")

        with g2:
            st.markdown(f"#### ❌ Missing Role Skills ({len(missing_role_skills)})")
            if missing_role_skills:
                render_skill_badges(
                    [s for s, _, _ in missing_role_skills],
                    matched=False,
                    key="gap_missing_skills",
                )
            else:
                st.success("Great job! You cover all tracked skills for this role.")

        if missing_role_skills:
            st.subheader("Top Missing Skills Ranked by Dataset Demand")
            gap_df = pd.DataFrame(
                missing_role_skills[:12],
                columns=["Skill", "Job Postings Requiring It", "Demand (%)"],
            )
            fig_gap = px.bar(
                gap_df.sort_values("Demand (%)", ascending=True),
                x="Demand (%)",
                y="Skill",
                orientation="h",
                text="Demand (%)",
                title=f"Most In-Demand Missing Skills for {target_role}",
                color="Demand (%)",
                color_continuous_scale="Reds",
            )
            fig_gap.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_gap.update_layout(height=420, showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig_gap, width="stretch")
            st.dataframe(gap_df, width="stretch", hide_index=True)

    # --- TAB 4: SCORE & TIPS ---
    with tab_score:
        st.subheader(f"Resume Score Breakdown: {score_data['total_score']} / 100")

        breakdown_df = pd.DataFrame(score_data["breakdown"])
        s_col1, s_col2 = st.columns([1.1, 1.2])

        with s_col1:
            st.dataframe(breakdown_df, width="stretch", hide_index=True)

        with s_col2:
            fig_score = go.Figure()
            fig_score.add_trace(
                go.Bar(
                    name="Earned Points",
                    x=breakdown_df["Criterion"],
                    y=breakdown_df["Earned"],
                    marker_color="#2563eb",
                    text=breakdown_df["Earned"],
                    textposition="auto",
                )
            )
            fig_score.add_trace(
                go.Bar(
                    name="Max Points",
                    x=breakdown_df["Criterion"],
                    y=breakdown_df["Max"],
                    marker_color="#d1d5db",
                    text=breakdown_df["Max"],
                    textposition="auto",
                )
            )
            fig_score.update_layout(
                barmode="group",
                title="Earned vs Maximum Points by Criterion",
                xaxis_tickangle=-20,
                height=380,
                margin=dict(t=50, b=80),
            )
            st.plotly_chart(fig_score, width="stretch")

        st.subheader("💡 Actionable Improvement Suggestions")
        for idx, tip in enumerate(tips, 1):
            st.markdown(f"**{idx}.** {tip}")

        # Optional LLM feedback: ONLY shown when GEMINI_API_KEY or ANTHROPIC_API_KEY is set
        llm_provider = get_available_llm_provider()
        if llm_provider:
            st.divider()
            st.subheader(f"✨ Optional AI Mentor Feedback ({llm_provider.title()})")
            if render_action_button("Generate AI Review", key="btn_ai_review", variant="secondary"):
                with st.spinner("Generating feedback..."):
                    llm_reply = fetch_optional_llm_feedback(parsed["cleaned_text"], target_role)
                if llm_reply:
                    st.markdown(llm_reply)
                else:
                    st.info("AI feedback could not be retrieved right now.")


if __name__ == "__main__":
    main()
