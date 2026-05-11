# ATS Resume Scoring System

A fully local, deterministic ATS (Applicant Tracking System) scoring pipeline. No cloud APIs required. Runs entirely on your machine using open-source Python libraries + local embedding models.

## What It Does

- **Reads** candidate resumes from LinkedIn Recruiter JSON exports and/or PDF files
- **Normalizes** all data into a common schema (skills, experience, education, screeners)
- **Scores** candidates against a job description with configurable weights
- **Ranks** candidates and generates CSV + HTML reports
- **Handles knockouts** (hard/soft filters like minimum experience, CTC limits, screener questions)
- **Supports anonymous mode** for bias-free screening

## Prerequisites

- **Python 3.10–3.14** (3.12 recommended for best compatibility)
- **macOS, Linux, or Windows** (macOS tested)
- **~2GB disk space** for the first run (downloads SBERT embedding model once)

## Quick Start (5 Minutes)

### 1. Clone or Copy the Folder

Give your friend the entire `ats/` folder. They should have these files:

```
ats/
  ats_score.py              # Main scoring pipeline
  normalize_json.py         # JSON/PDF normalizer
  requirements.json         # Example job description
  ats_weights.json          # Default scoring weights
  skill_taxonomy.json       # Skill synonyms
  weight_slider.html        # HTML UI for adjusting weights
```

### 2. Create a Virtual Environment

```bash
cd ats/
python3 -m venv .venv
source .venv/bin/activate        # macOS/Linux
# OR: .venv\Scripts\activate    # Windows
```

### 3. Install Dependencies

```bash
pip install \
  pdfplumber \
  docling \
  sentence-transformers \
  rapidfuzz \
  PyPDF2 \
  pymupdf
```

> **Note:** `docling` is optional but strongly recommended. If it fails to install, the pipeline falls back to pdfplumber/PyMuPDF for PDF extraction.

### 4. Prepare Your Data

#### Resumes Folder

Create a folder (e.g., `resumes/`) containing:

- **LinkedIn JSON exports** (preferred): Files ending in `.json` exported from LinkedIn Recruiter
- **PDF resumes** (fallback): Files ending in `.pdf` for candidates without JSON exports

The system will **automatically match** PDFs to JSONs by filename (`Candidate_Name.pdf` ↔ `Candidate_Name.json`).

#### Job Description

Create a `requirements.json` file for the job you are hiring for. Use this template:

```json
{
  "required_skills": [
    "Node.js",
    "MongoDB",
    "Redis",
    "AWS",
    "GCP",
    "REST API",
    "Distributed Systems",
    "Microservices",
    "Backend",
    "JavaScript",
    "TypeScript"
  ],
  "preferred_skills": [
    "AI",
    "Machine Learning",
    "Docker",
    "Kubernetes",
    "Kafka"
  ],
  "required_years": 6,
  "seniority": "Senior",
  "domain_keywords": [
    "backend",
    "api",
    "distributed",
    "microservices",
    "node",
    "mongodb",
    "cloud",
    "scale"
  ],
  "knockouts": [
    {
      "field": "screener_onsite",
      "question_contains": "onsite",
      "must_equal": "Yes",
      "type": "hard"
    },
    {
      "field": "total_years",
      "min_value": 4,
      "type": "soft"
    },
    {
      "field": "ctc_max",
      "max_value": 75,
      "type": "soft"
    }
  ],
  "screeners": [
    {
      "question_contains": "onsite",
      "type": "knockout",
      "weight": 1.0
    },
    {
      "question_contains": "Node.js",
      "type": "critical",
      "weight": 0.3
    }
  ]
}
```

#### Adjust Weights (Optional)

Open `weight_slider.html` in a browser and drag the sliders to adjust scoring priorities. Export the JSON and save it as `my_weights.json`.

Default weights (`ats_weights.json`):

```json
{
  "skill_match": 35,
  "experience_relevance": 35,
  "screener_pass_rate": 10,
  "seniority_alignment": 10,
  "project_impact": 5,
  "culture_fit": 5
}
```

**Must sum to 100.**

### 5. Run the Pipeline

Basic run:

```bash
source .venv/bin/activate
python3 ats_score.py \
  --requirements requirements.json \
  --resumes ../resumes/ \
  --output ats_results.csv \
  --report report.html
```

Full run with all features:

```bash
python3 ats_score.py \
  --requirements requirements.json \
  --resumes ../resumes/ \
  --weights ats_weights.json \
  --top-percentile 10 \
  --output ats_results.csv \
  --report report.html \
  --deep-read
```

### 6. Read the Results

| Output File | What It Contains |
|-------------|------------------|
| `ats_results.csv` | Ranked candidates with all sub-scores |
| `report.html` | Styled HTML report with color-coded rankings |
| `report_interview_questions.md` | Auto-generated interview questions per candidate |

**Top candidates** are printed to the terminal:

```
[INFO] Top 10.0% cutoff: 3 candidates
  #1 Shubham Kalra — 0.81
  #2 Mayank Verma — 0.78
  #3 Bhavya Chawla — 0.73
```

## CLI Reference

| Flag | Description | Required |
|------|-------------|----------|
| `--requirements` | Path to job description JSON | **Yes** |
| `--resumes` | Path to folder with `.json` and/or `.pdf` resumes | **Yes** |
| `--weights` | Path to custom weights JSON | No |
| `--top-percentile` | Top N% to flag for interviews (default: 10) | No |
| `--output` | CSV output path (default: `ats_results.csv`) | No |
| `--report` | HTML report path (default: `report.html`) | No |
| `--deep-read` | Enable Docling PDF extraction (slower, better accuracy) | No |
| `--anonymous` | Redact names/emails for bias-free screening | No |
| `--binaryso` | Path to binary.so form dump (optional) | No |

## How Scoring Works

1. **Skill Match (35%)**: Fuzzy matches candidate skills against required skills using `rapidfuzz` + a synonym taxonomy
2. **Experience Relevance (35%)**: Years of experience in domains matching the job keywords
3. **Screener Pass Rate (10%)**: Percentage of knockout screener questions passed
4. **Seniority Alignment (10%)**: Semantic similarity between candidate headline and job seniority via SBERT
5. **Project Impact (5%)**: Presence of strong keywords in project descriptions
6. **Culture Fit (5%)**: Semantic similarity between candidate and company culture signals

**Total Score = Σ(normalized_subscore × weight)**

## Tips for Best Results

- **Use LinkedIn JSON exports when possible** — they contain structured skills, experience dates, and screener answers. PDF extraction is a fallback.
- **Enable `--deep-read`** if you only have PDFs — it uses Docling for higher-quality extraction (takes ~3-5s per PDF).
- **Customize `skill_taxonomy.json`** to add synonyms for your domain (e.g., "K8s" → "Kubernetes").
- **Run `--anonymous`** for the first pass to reduce unconscious bias, then deanonymize the top 20%.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Run `source .venv/bin/activate` first |
| `FontBBox` warnings | Harmless — comes from malformed PDF fonts, extraction still works |
| Docling fails to install | Skip it — pipeline falls back to pdfplumber/PyMuPDF automatically |
| SBERT model download slow | First run only — `~/.cache/torch/sentence_transformers/` caches it |
| Wrong name extracted from PDF | System auto-filters social media handles, but check `_extraction_quality` column in CSV |

## Data Privacy

- **100% local** — no resumes are sent to any cloud API
- The only external call is downloading the SBERT model (`all-mpnet-base-v2`) from HuggingFace on first run
- Use `--anonymous` to strip PII from reports before sharing

## Want to Modify the Scoring Logic?

Edit `ats_score.py` directly:

- **`skill_match_score()`** (line ~70) — adjust fuzzy-match threshold (default: 80%)
- **`experience_score()`** (line ~95) — change how years are capped
- **`compute_final_score()`** — add new scoring dimensions or change weight handling

All scoring is deterministic and editable in plain Python.
