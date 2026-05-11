#!/usr/bin/env python3
"""
ATS Scoring Pipeline v2 — deterministic, local, no cloud APIs.
New features: knockouts, weighted screeners, skill taxonomy, batch SBERT,
concurrent scoring, anonymous mode, PDF deep-read, HTML report.
Usage:
    source .venv/bin/activate
    python3 ats_score.py \
        --requirements requirements.json \
        --resumes ../resumes/ \
        --weights ats_weights.json \
        --top-percentile 10 \
        --output ats_results.csv \
        --deep-read \
        --anonymous \
        --report report.html
"""

import argparse
import csv
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Docling for PDF extraction (optional but recommended)
try:
    from docling.document_converter import DocumentConverter
    DOCLING_AVAILABLE = True
except Exception:
    DOCLING_AVAILABLE = False

import pdfplumber
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer, util

from normalize_json import load_all_resumes, compute_experience_years

# Use a stronger domain-specific model (tech/backend focused)
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
MODEL = SentenceTransformer(MODEL_NAME)


def load_requirements(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_weights(path):
    with open(path, "r", encoding="utf-8") as f:
        w = json.load(f)
    total = sum(w.values())
    if abs(total - 100) > 0.1:
        w = {k: (v / total) * 100 for k, v in w.items()}
    return w


def load_taxonomy(path="skill_taxonomy.json"):
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f).get("skill_synonyms", {})


TAXONOMY = load_taxonomy()


def normalize_skill(skill):
    s = skill.lower().strip().replace(" ", "")
    # Check taxonomy: if this skill is a synonym of a canonical skill, return canonical
    for canonical, synonyms in TAXONOMY.items():
        normalized_syns = [syn.lower().strip().replace(" ", "") for syn in synonyms]
        if s in normalized_syns or s == canonical.lower().strip().replace(" ", ""):
            return canonical
    return s


def skill_match_score(candidate_skills, required_skills, preferred_skills=None):
    if not required_skills:
        return 1.0, 0.0

    normalized_required = [normalize_skill(s) for s in required_skills]
    normalized_preferred = [normalize_skill(s) for s in (preferred_skills or [])]
    normalized_candidate = [normalize_skill(s) for s in candidate_skills]

    matched_required = 0
    for req in normalized_required:
        best = max((fuzz.ratio(req, cand) for cand in normalized_candidate), default=0)
        if best >= 80:
            matched_required += 1

    matched_preferred = 0
    for pref in normalized_preferred:
        best = max((fuzz.ratio(pref, cand) for cand in normalized_candidate), default=0)
        if best >= 80:
            matched_preferred += 1

    req_score = matched_required / len(normalized_required)
    pref_bonus = (matched_preferred / len(normalized_preferred)) * 0.15 if normalized_preferred else 0.0
    return req_score, pref_bonus


def experience_score(years, required_years):
    if not required_years or required_years <= 0:
        return 1.0
    return min(years / required_years, 1.0)


def domain_experience_score(work_experience, domain_keywords):
    if not domain_keywords:
        return 1.0
    total_domain_months = 0
    domain_keywords = [k.lower() for k in domain_keywords]
    for we in work_experience:
        text = f"{we.get('company', '')} {we.get('title', '')}".lower()
        if any(k in text for k in domain_keywords):
            from normalize_json import _total_months
            total_domain_months += _total_months(we.get("startDate"), we.get("endDate"))
    domain_years = total_domain_months / 12
    return min(domain_years / 5.0, 1.0)


def weighted_screener_score(screener_questions, screener_config):
    """
    Score screeners using the config from requirements.json.
    knockout: must pass or score = 0
    critical: high weight
    weighted: normal weight
    info: no weight but tracked
    """
    if not screener_config or not screener_questions:
        return 1.0, []  # score, flags

    score = 0.0
    total_weight = 0.0
    flags = []

    for cfg in screener_config:
        q_contains = cfg.get("question_contains", "").lower()
        q_type = cfg.get("type", "weighted")
        weight = cfg.get("weight", 0.0)

        # Find matching screener question
        matched = None
        for sq in screener_questions:
            q_text = (sq.get("question") or "").lower()
            if q_contains in q_text:
                matched = sq
                break

        if not matched:
            continue

        answer = matched.get("answer")
        result = matched.get("result")
        is_pass = result == "SUCCEEDED"

        # Knockout check
        if q_type == "knockout":
            if not is_pass:
                flags.append(f"KNOCKOUT: {q_contains} failed")
                score = 0.0  # Will be caught by knockout logic
                return score, flags
            else:
                total_weight += weight
                score += weight * 1.0

        elif q_type == "critical":
            total_weight += weight
            score += weight * (1.0 if is_pass else 0.0)

        elif q_type == "weighted":
            total_weight += weight
            # For numeric answers, compare to favorable floor
            floor = matched.get("favorableFloor")
            if isinstance(floor, (int, float)) and isinstance(answer, (int, float, str)):
                try:
                    val = float(answer)
                    partial = min(val / max(floor, 1), 1.0)
                    score += weight * partial
                except Exception:
                    score += weight * (1.0 if is_pass else 0.0)
            else:
                score += weight * (1.0 if is_pass else 0.0)

        elif q_type == "info":
            # Track but don't score
            flags.append(f"INFO: {q_contains} = {answer}")

    if total_weight == 0:
        return 1.0, flags
    return min(score / total_weight, 1.0), flags


def seniority_score(candidate_title, required_seniority):
    if not required_seniority or not candidate_title:
        return 0.5
    req = required_seniority.lower()
    title = candidate_title.lower()
    levels = {
        "junior": 1, "associate": 1, "entry": 1,
        "mid": 2, "intermediate": 2,
        "senior": 3, "sr": 3, "lead": 3,
        "staff": 4, "principal": 4, "architect": 4,
        "director": 5, "vp": 5, "head": 5, "cto": 5, "ceo": 5,
    }
    req_level = max((v for k, v in levels.items() if k in req), default=2)
    cand_level = max((v for k, v in levels.items() if k in title), default=2)
    diff = abs(cand_level - req_level)
    if diff == 0:
        return 1.0
    elif diff == 1:
        return 0.5
    else:
        return 0.0


def semantic_similarity(texts1, texts2):
    """Batch compute cosine similarity between two lists of texts."""
    if not texts1 or not texts2:
        return [0.0] * max(len(texts1), len(texts2))
    emb1 = MODEL.encode(texts1, convert_to_tensor=True, batch_size=32)
    emb2 = MODEL.encode(texts2, convert_to_tensor=True, batch_size=32)
    sims = util.cos_sim(emb1, emb2)
    return [float(sims[i][i]) for i in range(min(len(texts1), len(texts2)))]


def extract_pdf_text(pdf_path):
    """Extract text from PDF for deep-read analysis."""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        return text[:4000]  # Limit for speed
    except Exception:
        return ""


def extract_pdf_with_docling(pdf_path):
    """Use Docling to extract structured Markdown from a PDF."""
    if not DOCLING_AVAILABLE:
        return None
    try:
        converter = DocumentConverter()
        result = converter.convert(pdf_path)
        return result.document.export_to_markdown()
    except Exception as e:
        print(f"[WARN] Docling failed for {pdf_path}: {e}")
        return None


def _parse_docling_date_range(text):
    """Heuristic: find start/end dates in experience text."""
    # Patterns: Nov 2023 - Present, Mar 2022 to Nov 2023, 2020 — 2022
    # Handles: dash, em-dash, en-dash, and "to" as separators
    # Case-insensitive for Present/Current/Now
    dash = r"[-–—]|\s+to\s+"
    patterns = [
        # Month Year [sep] Month Year / Present
        rf"([A-Za-z]{{3,}}\s+\d{{4}})\s*(?:{dash})\s*(Present|Current|Now|[A-Za-z]{{3,}}\s+\d{{4}})",
        # Year [sep] Year / Present
        rf"(\d{{4}})\s*(?:{dash})\s*(Present|Current|Now|\d{{4}})",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return m.group(1), m.group(2)
    return None, None


def _fmt_date_str(date_str):
    """Convert 'Nov 2023' or '2023' to YYYY-MM or YYYY."""
    if not date_str:
        return None
    months = {
        "jan": "01", "feb": "02", "mar": "03", "apr": "04", "may": "05", "jun": "06",
        "jul": "07", "aug": "08", "sep": "09", "oct": "10", "nov": "11", "dec": "12",
    }
    date_str = date_str.strip().lower()
    parts = date_str.split()
    if len(parts) == 2:
        m = months.get(parts[0][:3])
        y = parts[1]
        if m and y.isdigit():
            return f"{y}-{m}"
    if date_str.isdigit() and len(date_str) == 4:
        return date_str
    return None


def parse_docling_markdown(md_text, source_file):
    """
    Parse Docling Markdown output into the normalized candidate schema.
    Returns a dict matching the structure from normalize_json.py.
    """
    if not md_text:
        return None

    candidate = {
        "firstName": None,
        "lastName": None,
        "email": None,
        "phone": None,
        "headline": None,
        "publicProfileUrl": None,
        "location": None,
        "networkDistance": None,
        "numConnections": None,
    }
    work_exp = []
    education = []
    all_skills = []
    featured_skills = []

    # Split into sections by ## headers (handle leading ## at start of string)
    sections = re.split(r"(?:^|\n)##\s+", md_text)
    section_map = {}
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        title = lines[0].strip().strip("#").strip()
        content = "\n".join(lines[1:]).strip()
        if title:
            section_map[title] = content

    # Email regex
    email_match = re.search(r"[\w.-]+@[\w.-]+\.[a-zA-Z]{2,}", md_text)
    if email_match:
        candidate["email"] = email_match.group(0)

    # Phone regex
    phone_match = re.search(r"[\+]?[\d\s\-\(\)]{10,20}", md_text)
    if phone_match:
        candidate["phone"] = phone_match.group(0).strip()

    # Name detection
    non_name_words = {
        "summary", "experience", "education", "skills", "technical skills",
        "certifications", "publications", "contact", "projects", "key projects",
        "achievements", "professional summary", "career objective", "objective",
        "profile", "personal details", "references", "interests", "languages",
        "hobbies", "software", "engineer", "developer", "manager", "lead",
        "architect", "senior", "junior", "principal", "staff", "founding",
        "founder", "professional experience", "work experience", "employment",
        "linkedin", "github", "medium", "twitter", "portfolio", "website",
        "stackoverflow", "dribbble", "behance", "facebook", "instagram",
        "gitlab", "bitbucket", "hackerrank", "leetcode", "kaggle",
        "youtube", "blog", "blogs", "articles", "writings",
    }
    job_title_substrings = ["engineer", "developer", "manager", "architect", "lead", "consultant", "analyst", "director", "vp", "head", "cto", "ceo"]

    name_candidates = []
    for title in section_map:
        if not title or len(title.split()) > 5:
            continue
        if not re.match(r"^[A-Za-z\s\.]+$", title):
            continue
        title_lower = title.lower()
        # Reject if any word is a non-name word
        if any(w in non_name_words for w in title_lower.split()):
            continue
        # Reject if it contains a job title substring
        if any(sub in title_lower for sub in job_title_substrings):
            continue
        name_candidates.append(title)

    # Prefer the first valid name candidate (real name is almost always early)
    best_name = name_candidates[0] if name_candidates else None

    # Fallback: first line of markdown
    if not best_name:
        first_line = md_text.strip().splitlines()[0] if md_text.strip() else ""
        first_line = first_line.strip("#").strip()
        if first_line and len(first_line.split()) <= 4 and re.match(r"^[A-Za-z\s\.]+$", first_line):
            fl_lower = first_line.lower()
            if not any(w in non_name_words for w in fl_lower.split()) and not any(sub in fl_lower for sub in job_title_substrings):
                best_name = first_line

    if best_name:
        parts = best_name.split()
        if len(parts) >= 2:
            candidate["firstName"] = parts[0].title()
            candidate["lastName"] = " ".join(p.title() for p in parts[1:])
        else:
            candidate["firstName"] = best_name.title()

    # Headline: Summary section first paragraph
    summary = section_map.get("Summary") or section_map.get("summary") or section_map.get("PROFESSIONAL SUMMARY") or section_map.get("Professional Summary")
    if summary:
        # First non-empty substantive line
        for line in summary.split("\n"):
            line = line.strip()
            if not line or len(line) < 20:
                continue
            # Skip if it's just a name or contact info
            if re.match(r"^[A-Za-z\s\.]+$", line) and len(line.split()) <= 4:
                continue
            if "@" in line or "+91" in line or "linkedin" in line.lower():
                continue
            headline = line
            if len(headline) > 200:
                headline = headline[:200] + "..."
            candidate["headline"] = headline
            break
        # Fallback: use title line below the name if available
        if not candidate.get("headline"):
            for line in summary.split("\n"):
                line = line.strip()
                if line and len(line) > 10 and len(line) < 120:
                    candidate["headline"] = line
                    break

    # Location: grep for city patterns in the markdown
    location_patterns = [
        r"([A-Za-z\s]+,\s*(India|USA|United States|UK|Canada|Singapore|Germany))",
        r"([A-Za-z\s]+,\s*[A-Za-z\s]+)",
    ]
    for pat in location_patterns:
        m = re.search(pat, md_text)
        if m:
            loc = m.group(1).strip()
            if len(loc) < 60:
                candidate["location"] = loc
                break

    # Skills: parse Technical Skills section
    tech_skills_raw = section_map.get("Technical Skills") or section_map.get("Skills") or section_map.get("skills")
    if tech_skills_raw:
        # Split by newlines, commas, bullets
        lines = re.split(r"[\n,•\-–]", tech_skills_raw)
        for line in lines:
            line = line.strip().strip("*").strip()
            if line and len(line) < 80:
                all_skills.append(line)
                featured_skills.append(line)

    # Also scan entire markdown for skill keywords
    skill_keywords = [
        "python", "javascript", "typescript", "node.js", "nodejs", "node", "express", "express.js",
        "go", "golang", "java", "c++", "c#", "rust", "scala", "kotlin", "swift",
        "react", "angular", "vue", "aws", "gcp", "azure", "google cloud",
        "docker", "kubernetes", "k8s", "helm", "terraform", "ansible",
        "mongodb", "mongo", "postgres", "postgresql", "redis", "mysql", "sqlite", "dynamodb",
        "kafka", "rabbitmq", "sqs", "sns", "eventbridge",
        "graphql", "rest", "rest api", "api", "microservices", "serverless",
        "sql", "nosql", "elasticsearch", "opensearch", "solr",
        "ci/cd", "github actions", "gitlab ci", "jenkins", "travis",
        "git", "linux", "nginx", "apache", "tomcat",
        "distributed systems", "machine learning", "ml", "ai", "llm", "rag", "vector search",
        "data engineering", "data pipeline", "etl", "spark", "hadoop", "airflow",
        "snowflake", "bigquery", "redshift", "databricks",
        "fastapi", "django", "flask", "spring boot", "spring", "nestjs", "next.js", "nextjs",
        "react.js", "reactjs", "vue.js", "vuejs", "angularjs",
        "html", "html5", "css", "css3", "tailwind", "sass",
        "oauth", "jwt", "iam", "sso", "ldap", "rbac", "rebac", "zanzibar",
        "prometheus", "grafana", "datadog", "newrelic", "opentelemetry",
        "s3", "ec2", "lambda", "ecs", "eks", "vpc", "route53", "cloudfront", "sqs", "sns",
        "vertex ai", "veo", "bigtable", "firestore", "cloud run", "cloud functions",
        "vertex", "veo", "openai", "anthropic", "langchain", "llamaindex", "comfyui", "comfy",
    ]
    text_lower = md_text.lower()
    for sk in skill_keywords:
        if sk in text_lower and sk not in [s.lower() for s in all_skills]:
            all_skills.append(sk)
            featured_skills.append(sk)

    # Experience: look for sections with date ranges in body or title
    for title, content in section_map.items():
        if title.lower() in ("summary", "education", "skills", "technical skills", "certifications", "publications", "contact", "key projects", "projects"):
            continue
        # Search for dates in both title and content
        start_str, end_str = _parse_docling_date_range(content)
        if not start_str and not end_str:
            start_str, end_str = _parse_docling_date_range(title)
        if start_str or end_str:
            lines = content.splitlines()
            company = title
            job_title = title
            # Try " at " separator in title
            if " at " in title.lower():
                parts = title.split(" at ", 1)
                job_title = parts[0].strip()
                company = parts[1].strip()
            # Try extracting company from first content line if it has a pipe ("Company | Location | Dates")
            elif lines:
                first_line = lines[0].strip()
                if "|" in first_line:
                    parts = [p.strip() for p in first_line.split("|")]
                    if parts:
                        # First part before pipe is usually company if it doesn't look like a location
                        candidate_company = parts[0]
                        if not any(loc in candidate_company.lower() for loc in ["remote", "hybrid", "onsite", "present", "current"]):
                            company = candidate_company
            work_exp.append({
                "company": company,
                "title": job_title,
                "startDate": _fmt_date_str(start_str),
                "endDate": _fmt_date_str(end_str),
                "isCurrent": (end_str or "").lower() in ("present", "current", "now"),
            })

    # Education: look for Education section
    edu_section = section_map.get("Education") or section_map.get("education")
    if edu_section:
        for line in edu_section.splitlines():
            line = line.strip()
            if not line or line.startswith("-") or line.startswith("*"):
                continue
            # Look for degree keywords
            degree_keywords = ["bachelor", "master", "ph.d", "mba", "b.tech", "m.tech", "b.e.", "m.e.", "b.s.", "m.s.", "b.sc", "m.sc"]
            if any(k in line.lower() for k in degree_keywords):
                # Try to extract year
                year_match = re.search(r"(\d{4})", line)
                end_year = int(year_match.group(1)) if year_match else None
                education.append({
                    "school": line.split("·")[0].strip(),
                    "degree": line,
                    "startYear": None,
                    "endYear": end_year,
                })

    # Compute extraction quality score (0-1)
    quality = 0.0
    if candidate.get("firstName"):
        quality += 0.20
    if candidate.get("email"):
        quality += 0.15
    if candidate.get("headline"):
        quality += 0.15
    if all_skills:
        quality += 0.15
    if work_exp:
        quality += 0.20
    if education:
        quality += 0.15

    # Build normalized candidate dict
    return {
        "candidate": candidate,
        "hiringProject": {},
        "application": {},
        "resume": {"fileName": source_file},
        "workExperience": work_exp,
        "education": education,
        "featuredSkills": featured_skills,
        "allSkills": all_skills,
        "screenerQuestions": [],
        "pipeline": {},
        "matchInsights": {},
        "_source_file": source_file,
        "_extracted_from_pdf": True,
        "_extraction_quality": round(quality, 2),
    }


def load_all_pdf_candidates(resumes_dir):
    """Find orphan PDFs and extract candidate data using Docling."""
    candidates = []
    if not DOCLING_AVAILABLE:
        print("[WARN] Docling not available. Skipping PDF-only resumes.")
        return candidates

    # Map JSON basenames to detect orphans
    json_bases = set()
    for fname in os.listdir(resumes_dir):
        if fname.endswith(".json"):
            json_bases.add(fname.replace(".json", ""))

    pdf_files = [f for f in os.listdir(resumes_dir) if f.endswith(".pdf")]
    orphan_pdfs = [f for f in pdf_files if f.replace(".pdf", "") not in json_bases]

    if not orphan_pdfs:
        return candidates

    print(f"[INFO] Found {len(orphan_pdfs)} PDF-only resumes. Extracting with Docling...")
    for pdf_name in sorted(orphan_pdfs):
        pdf_path = os.path.join(resumes_dir, pdf_name)
        md_text = extract_pdf_with_docling(pdf_path)
        if md_text:
            cand = parse_docling_markdown(md_text, pdf_name)
            if cand:
                candidates.append(cand)
                print(f"  [DOC] {pdf_name}: {cand['candidate'].get('firstName')} {cand['candidate'].get('lastName')} — {len(cand['allSkills'])} skills, {len(cand['workExperience'])} jobs")
            else:
                print(f"  [WARN] Failed to parse {pdf_name}")
        else:
            print(f"  [WARN] Failed to extract {pdf_name}")
    return candidates


def deduplicate_candidates(candidates):
    """
    Remove duplicate candidates based on email.
    JSON-sourced candidates are preferred over PDF-extracted ones.
    If no email, use normalized name as fallback key.
    Returns deduplicated list.
    """
    seen = {}
    deduped = []
    for cand in candidates:
        email = (cand.get("candidate", {}).get("email") or "").lower().strip()
        name = (cand.get("candidate", {}).get("firstName") or "").lower().strip() + " " + (cand.get("candidate", {}).get("lastName") or "").lower().strip()
        name = name.strip()
        key = email if email else name
        if not key:
            deduped.append(cand)
            continue
        existing = seen.get(key)
        if existing:
            # Prefer JSON over PDF
            is_pdf = cand.get("_extracted_from_pdf", False)
            existing_is_pdf = existing.get("_extracted_from_pdf", False)
            if is_pdf and not existing_is_pdf:
                # Skip PDF duplicate, keep existing JSON
                continue
            elif not is_pdf and existing_is_pdf:
                # Replace PDF with JSON
                seen[key] = cand
                # Remove existing from deduped list and add new
                deduped = [c for c in deduped if c is not existing]
                deduped.append(cand)
                continue
            else:
                # Both same type (both PDF or both JSON) — keep first
                continue
        else:
            seen[key] = cand
            deduped.append(cand)
    return deduped


def apply_knockouts(candidate, knockouts):
    """Apply knockout rules. Returns (passed, [flags])."""
    if not knockouts:
        return True, []

    flags = []
    c = candidate.get("candidate", {})
    screeners = candidate.get("screenerQuestions", [])
    work = candidate.get("workExperience", [])
    total_years = compute_experience_years(work)

    for ko in knockouts:
        ktype = ko.get("type", "soft")
        field = ko.get("field", "")

        # Onsite knockout
        if field == "screener_onsite":
            must_eq = ko.get("must_equal")
            for sq in screeners:
                if ko.get("question_contains", "").lower() in (sq.get("question") or "").lower():
                    if sq.get("answer") != must_eq:
                        flags.append(f"KNOCKOUT: onsite = {sq.get('answer')} (need {must_eq})")
                        if ktype == "hard":
                            return False, flags

        # Node.js knockout
        elif field == "screener_nodejs":
            min_num = ko.get("min_numeric", 0)
            for sq in screeners:
                if ko.get("question_contains", "").lower() in (sq.get("question") or "").lower():
                    try:
                        val = float(sq.get("answer", 0))
                        if val < min_num:
                            flags.append(f"KNOCKOUT: Node.js = {val}y (need >= {min_num}y)")
                            if ktype == "hard":
                                return False, flags
                    except Exception:
                        pass

        # Total years knockout
        elif field == "total_years":
            min_val = ko.get("min_value", 0)
            if total_years < min_val:
                flags.append(f"SOFT: total_years = {total_years} (need >= {min_val})")

        # CTC knockout
        elif field == "ctc_max":
            max_val = ko.get("max_value", 999)
            for sq in screeners:
                if "ctc" in (sq.get("question") or "").lower():
                    try:
                        ctc = float(sq.get("answer", 0))
                        # Handle lakhs vs absolute numbers
                        if ctc > 1000:  # Likely absolute rupees
                            ctc = ctc / 100000
                        if ctc > max_val:
                            flags.append(f"SOFT: CTC = {ctc}L (max {max_val}L)")
                    except Exception:
                        pass

    return True, flags


def score_single(candidate, requirements, weights, jd_text, deep_read=False, resumes_dir=""):
    """Score one candidate. Returns dict or None if knocked out."""
    c = candidate["candidate"]
    skills = candidate.get("allSkills", []) + candidate.get("featuredSkills", [])
    work = candidate.get("workExperience", [])
    screeners = candidate.get("screenerQuestions", [])

    # Knockouts
    knockouts = requirements.get("knockouts", [])
    passed_ko, ko_flags = apply_knockouts(candidate, knockouts)
    if not passed_ko:
        return {
            "name": f"{c.get('firstName', '')} {c.get('lastName', '')}".strip(),
            "email": c.get("email"),
            "composite_score": 0.0,
            "knockout": True,
            "knockout_flags": ko_flags,
            "source_file": candidate.get("_source_file"),
            "extracted_from_pdf": candidate.get("_extracted_from_pdf", False),
            "extraction_quality": candidate.get("_extraction_quality", 1.0 if not candidate.get("_extracted_from_pdf") else 0.5),
        }

    req_skills = requirements.get("required_skills", [])
    pref_skills = requirements.get("preferred_skills", [])
    req_years = requirements.get("required_years", 0)
    seniority = requirements.get("seniority", "")
    domain_kw = requirements.get("domain_keywords", [])
    screener_cfg = requirements.get("screeners", [])

    # 1. Skill match
    req_skill_score, pref_bonus = skill_match_score(skills, req_skills, pref_skills)
    skill_score = min(req_skill_score + pref_bonus, 1.0)

    # 2. Experience relevance
    total_years = compute_experience_years(work)
    exp_score = experience_score(total_years, req_years)
    domain_score = domain_experience_score(work, domain_kw)
    experience_score_val = (exp_score + domain_score) / 2

    # 3. Weighted screener pass rate
    screener_score_val, screener_flags = weighted_screener_score(screeners, screener_cfg)

    # 4. Seniority alignment
    headline = c.get("headline", "")
    current_title = work[0].get("title", "") if work else ""
    seniority_score_val = max(
        seniority_score(headline, seniority),
        seniority_score(current_title, seniority),
    )

    # 5. Project impact (default, overridden by PDF deep read if enabled)
    project_score = 0.5
    if deep_read:
        base = candidate.get("_source_file", "").replace(".json", ".pdf")
        pdf_path = os.path.join(resumes_dir, base)
        if os.path.exists(pdf_path):
            pdf_text = extract_pdf_text(pdf_path)
            # Simple heuristic: count quantified achievements
            numbers = re.findall(r'\$[\d.]+[BMK]?|\d+%|\d+x|\d+\s*(million|billion|k)', pdf_text, re.IGNORECASE)
            ownership = len(re.findall(r'owned|architected|led|built|shipped|designed', pdf_text, re.IGNORECASE))
            project_score = min(0.3 + len(numbers) * 0.05 + ownership * 0.02, 1.0)

    # 6. Culture fit (default, overridden by binary.so form if available)
    culture_score = 0.5
    form = candidate.get("binarySoForm")
    if form and "raw_answers" in form:
        raw = " ".join(form["raw_answers"])
        # Heuristic: growth/ownership language
        growth_words = len(re.findall(r'growth|ownership|impact|scale|challenge|learn|build|ship', raw, re.IGNORECASE))
        culture_score = min(0.3 + growth_words * 0.05, 1.0)

    # Semantic similarity
    semantic_score = 0.0
    headline_text = c.get("headline", "")
    if headline_text and jd_text:
        emb1 = MODEL.encode([headline_text], convert_to_tensor=True)
        emb2 = MODEL.encode([jd_text], convert_to_tensor=True)
        semantic_score = float(util.cos_sim(emb1, emb2)[0][0])

    # Weighted composite
    composite = (
        skill_score * (weights.get("skill_match", 0) / 100) +
        experience_score_val * (weights.get("experience_relevance", 0) / 100) +
        screener_score_val * (weights.get("screener_pass_rate", 0) / 100) +
        seniority_score_val * (weights.get("seniority_alignment", 0) / 100) +
        project_score * (weights.get("project_impact", 0) / 100) +
        culture_score * (weights.get("culture_fit", 0) / 100)
    )
    composite = min(composite + (semantic_score * 0.05), 1.0)

    return {
        "name": f"{c.get('firstName', '')} {c.get('lastName', '')}".strip(),
        "email": c.get("email"),
        "headline": c.get("headline"),
        "location": c.get("location"),
        "skill_match": round(skill_score, 2),
        "experience_relevance": round(experience_score_val, 2),
        "screener_pass_rate": round(screener_score_val, 2),
        "seniority_alignment": round(seniority_score_val, 2),
        "project_impact": round(project_score, 2),
        "culture_fit": round(culture_score, 2),
        "semantic_similarity": round(semantic_score, 2),
        "composite_score": round(composite, 2),
        "total_years": total_years,
        "knockout": False,
        "knockout_flags": ko_flags,
        "screener_flags": screener_flags,
        "source_file": candidate.get("_source_file"),
        "extracted_from_pdf": candidate.get("_extracted_from_pdf", False),
        "extraction_quality": candidate.get("_extraction_quality", 1.0 if not candidate.get("_extracted_from_pdf") else 0.5),
    }


def generate_questions_for_candidate(candidate, requirements, scored_data, resumes_dir=""):
    """
    Generate strategic interview questions based on skill gaps, screener gaps,
    career patterns, and JD-specific probes. Returns list of question strings.
    """
    questions = []
    c = candidate
    name = c.get("name", "Candidate")

    # 1. Skill gaps — probe missing required skills
    # We need the original candidate object to access allSkills; scored_data only has scores
    # For now, infer from low skill_match score
    skill_match = c.get("skill_match", 0)
    if skill_match < 0.6:
        questions.append(
            f"[{name}] You scored {skill_match:.0%} on skill match. "
            f"Which of these required skills — {', '.join(requirements.get('required_skills', [])[:5])} — "
            f"are you least confident in, and how would you ramp up in 30 days?"
        )

    # 2. Screener gaps — failed or low answers
    for flag in c.get("screener_flags", []) + c.get("knockout_flags", []):
        flag_lower = flag.lower()
        if "ctc" in flag_lower:
            questions.append(
                f"[{name}] Your current CTC is flagged as high. What is your expectation for this role, "
                f"and are you open to equity-heavy compensation?"
            )
        elif "nodejs" in flag_lower or "node.js" in flag_lower:
            questions.append(
                f"[{name}] Your Node.js experience appears limited on paper. Walk me through "
                f"your most complex Node.js production system — architecture, scale, and a war story."
            )
        elif "gcp" in flag_lower or "google cloud" in flag_lower:
            questions.append(
                f"[{name}] The role requires GCP (Vertex AI, Veo). You have limited GCP exposure. "
                f"How do you plan to bridge that gap, and what's your experience with cloud-agnostic patterns?"
            )
        elif "onsite" in flag_lower:
            questions.append(
                f"[{name}] This is an onsite role in Gurugram. Confirm your willingness and "
                f"any constraints (notice period, relocation timeline)."
            )

    # 3. Project impact probe (if score is low or high, verify)
    project_score = c.get("project_impact", 0.5)
    if project_score >= 0.8:
        questions.append(
            f"[{name}] Your project impact score is very high. Pick one quantified achievement from your resume "
            f"and walk me through the before/after numbers, the architecture decision, and the trade-offs."
        )
    elif project_score < 0.5:
        questions.append(
            f"[{name}] Tell me about a time you owned a backend module end-to-end — "
            f"from design to production to cost optimization. What were the metrics?"
        )

    # 4. Culture / motivation probe
    culture_score = c.get("culture_fit", 0.5)
    total_years = c.get("total_years", 0)
    if total_years > 10:
        questions.append(
            f"[{name}] You have {total_years} years of experience. Why an IC-as-architect role "
            f"rather than a people-management path?"
        )
    questions.append(
        f"[{name}] Flixstock is a 350-person profitable AI company with high engineering ownership. "
        f"Why this company, and why now?"
    )

    # 5. Role-specific deep dives from JD
    questions.append(
        f"[{name}] The first 90 days here involve understanding a media pipeline at scale, "
        f"identifying cost/latency bottlenecks, and proposing architectural moves. "
        f"How would you approach diagnosing a queue system that is dropping jobs under load?"
    )
    questions.append(
        f"[{name}] We integrate AI/ML APIs (Vertex, Veo) with strict cost discipline. "
        f"Describe a time you had to cut inference costs by 50% or more without dropping quality."
    )
    questions.append(
        f"[{name}] You will own an entire product module from architecture to production. "
        f"What does 'end-to-end ownership' mean to you, and when have you lived it?"
    )

    return questions


def generate_html_report(scored, weights, requirements, output_path, questions_map=None):
    """Generate an interactive HTML report with radar charts and interview questions."""
    top = [s for s in scored if s.get("in_top_percentile")]
    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>ATS Report — {len(scored)} Candidates</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; }}
  h1 {{ font-size: 1.5rem; }}
  .candidate {{ border: 1px solid #ddd; border-radius: 12px; padding: 16px; margin-bottom: 16px; }}
  .candidate h2 {{ margin: 0 0 8px; font-size: 1.1rem; }}
  .score {{ font-size: 1.5rem; font-weight: 700; color: #1a73e8; }}
  .flags {{ color: #c5221f; font-size: 0.85rem; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.9rem; }}
  th, td {{ padding: 8px 12px; border-bottom: 1px solid #eee; text-align: left; }}
  th {{ color: #666; font-weight: 500; }}
  .top {{ background: #e6f4ea; border-left: 4px solid #137333; }}
  canvas {{ max-width: 300px; max-height: 300px; }}
  .questions {{ background: #f5f5f5; border-radius: 8px; padding: 12px; margin-top: 12px; }}
  .questions h3 {{ margin: 0 0 8px; font-size: 1rem; color: #333; }}
  .questions ol {{ margin: 0; padding-left: 20px; }}
  .questions li {{ margin-bottom: 6px; color: #444; }}
</style>
</head>
<body>
<h1>ATS Scoring Report — {len(scored)} Candidates Scored</h1>
<p>Weights: {json.dumps(weights)}</p>
<p>Required Skills: {', '.join(requirements.get('required_skills', []))}</p>
<p>Top {len(top)} candidates shortlisted.</p>
"""

    for s in scored:
        cls = "candidate top" if s.get("in_top_percentile") else "candidate"
        flags_html = ""
        if s.get("knockout_flags"):
            flags_html += f'<div class="flags">{" | ".join(s["knockout_flags"])}</div>'
        if s.get("screener_flags"):
            flags_html += f'<div class="flags">{" | ".join(s["screener_flags"])}</div>'

        chart_id = f"chart_{s['rank']}"
        sm = s.get('skill_match', 0)
        er = s.get('experience_relevance', 0)
        sp = s.get('screener_pass_rate', 0)
        sa = s.get('seniority_alignment', 0)
        pi = s.get('project_impact', 0)
        cf = s.get('culture_fit', 0)

        # Interview questions section
        q_html = ""
        if questions_map and s.get("name") in questions_map:
            q_list = questions_map[s["name"]]
            q_items = "".join(f"<li>{q}</li>" for q in q_list)
            q_html = f"""
<div class="questions">
  <h3>Strategic Interview Questions</h3>
  <ol>{q_items}</ol>
</div>
"""

        html += f"""
<div class="{cls}">
  <h2>#{s['rank']} {s['name']} <span class="score">{s['composite_score']}</span></h2>
  <p>{s.get('headline', '')} — {s.get('location', '')} — {s.get('total_years', '')} YOE</p>
  {flags_html}
  <canvas id="{chart_id}"></canvas>
  <script>
    new Chart(document.getElementById('{chart_id}'), {{
      type: 'radar',
      data: {{
        labels: ['Skill', 'Exp', 'Screener', 'Seniority', 'Project', 'Culture'],
        datasets: [{{
          label: 'Score',
          data: [{sm},{er},{sp},{sa},{pi},{cf}],
          backgroundColor: 'rgba(26,115,232,0.2)',
          borderColor: '#1a73e8',
          pointBackgroundColor: '#1a73e8'
        }}]
      }},
      options: {{ scales: {{ r: {{ suggestedMin: 0, suggestedMax: 1 }} }} }}
    }});
  </script>
  {q_html}
</div>
"""

    html += "</body></html>"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[INFO] Wrote HTML report to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="ATS deterministic scoring pipeline v2")
    parser.add_argument("--requirements", required=True)
    parser.add_argument("--resumes", required=True)
    parser.add_argument("--weights", default="ats_weights.json")
    parser.add_argument("--top-percentile", type=float, default=10)
    parser.add_argument("--output", default="ats_results.csv")
    parser.add_argument("--report", default="report.html", help="Path to HTML report")
    parser.add_argument("--deep-read", action="store_true", help="Read PDFs for project impact")
    parser.add_argument("--anonymous", action="store_true", help="Strip PII for bias audit")
    parser.add_argument("--binaryso", default="/Users/vik/binary_so_data.txt", help="binary.so form dump")
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers")
    args = parser.parse_args()

    requirements = load_requirements(args.requirements)
    weights = load_weights(args.weights)
    candidates = load_all_resumes(args.resumes, args.binaryso, anonymous=args.anonymous)

    # Merge PDF-only candidates
    pdf_candidates = load_all_pdf_candidates(args.resumes)
    candidates.extend(pdf_candidates)

    # Deduplicate by email (JSON preferred over PDF)
    before_dedup = len(candidates)
    candidates = deduplicate_candidates(candidates)
    removed = before_dedup - len(candidates)
    if removed:
        print(f"[INFO] Removed {removed} duplicate candidates (JSON preferred over PDF)")

    if not candidates:
        print("[ERROR] No candidates found.")
        sys.exit(1)

    pdf_count = sum(1 for c in candidates if c.get("_extracted_from_pdf"))
    print(f"[INFO] Loaded {len(candidates)} candidates ({len(candidates) - pdf_count} JSON + {pdf_count} PDF)")
    print(f"[INFO] Weights: {json.dumps(weights, indent=2)}")
    print(f"[INFO] Model: {MODEL_NAME}")
    print(f"[INFO] Deep read: {args.deep_read}")
    print(f"[INFO] Anonymous: {args.anonymous}")

    # Build JD text for semantic similarity
    jd_text = " ".join(
        requirements.get("required_skills", [])
        + requirements.get("domain_keywords", [])
        + [requirements.get("seniority", "")]
    )

    # Batch semantic pre-compute for speed
    headlines = [c["candidate"].get("headline") or "" for c in candidates]
    semantic_scores = semantic_similarity(headlines, [jd_text] * len(headlines))

    # Concurrent scoring
    def score_one(args_tuple):
        cand, idx = args_tuple
        return score_single(cand, requirements, weights, jd_text, deep_read=args.deep_read, resumes_dir=args.resumes)

    scored = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = ex.map(score_one, [(c, i) for i, c in enumerate(candidates)])
        scored = list(results)

    # Apply pre-computed semantic scores
    for i, s in enumerate(scored):
        s["semantic_similarity"] = round(semantic_scores[i], 2)
        if s.get("knockout"):
            continue
        # Recompute composite with correct semantic
        composite = (
            s["skill_match"] * (weights.get("skill_match", 0) / 100) +
            s["experience_relevance"] * (weights.get("experience_relevance", 0) / 100) +
            s["screener_pass_rate"] * (weights.get("screener_pass_rate", 0) / 100) +
            s["seniority_alignment"] * (weights.get("seniority_alignment", 0) / 100) +
            s["project_impact"] * (weights.get("project_impact", 0) / 100) +
            s["culture_fit"] * (weights.get("culture_fit", 0) / 100)
        )
        composite = min(composite + (s["semantic_similarity"] * 0.05), 1.0)
        s["composite_score"] = round(composite, 2)

    # Ensure knockouts have composite_score for sorting
    for s in scored:
        if s.get("knockout"):
            s["composite_score"] = 0.0

    # Sort
    scored.sort(key=lambda x: x["composite_score"], reverse=True)

    # Knockouts to bottom
    knocked = [s for s in scored if s.get("knockout")]
    passed = [s for s in scored if not s.get("knockout")]
    scored = passed + knocked

    # Rank and flag top percentile
    cutoff_idx = max(1, int(len(passed) * (args.top_percentile / 100)))
    for i, s in enumerate(scored):
        s["rank"] = i + 1
        s["in_top_percentile"] = (not s.get("knockout")) and (i < cutoff_idx)

    # Write CSV
    fieldnames = [
        "rank", "name", "email", "headline", "location",
        "composite_score", "skill_match", "experience_relevance",
        "screener_pass_rate", "seniority_alignment", "project_impact",
        "culture_fit", "semantic_similarity", "total_years",
        "knockout", "knockout_flags", "screener_flags",
        "in_top_percentile", "source_file", "extracted_from_pdf", "extraction_quality",
    ]
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in scored:
            writer.writerow(s)

    # Write JSON
    json_path = args.output.replace(".csv", ".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(scored, f, indent=2)

    # Generate strategic interview questions for top candidates
    questions_map = {}
    md_lines = ["# Strategic Interview Questions\n", f"**Role:** Flixstock Backend Lead | **JD:** Node.js + MongoDB + Redis + AWS/GCP + Distributed Systems\n", f"**Generated for top {cutoff_idx} shortlisted candidates**\n"]
    for s in scored[:cutoff_idx]:
        if s.get("knockout"):
            continue
        qs = generate_questions_for_candidate(s, requirements, s, resumes_dir=args.resumes)
        questions_map[s["name"]] = qs
        md_lines.append(f"\n---\n\n## {s['name']} (Score: {s['composite_score']})\n")
        md_lines.append(f"**Headline:** {s.get('headline', '')}\n")
        md_lines.append(f"**Location:** {s.get('location', '')} | **YOE:** {s.get('total_years', '')}\n")
        if s.get("screener_flags"):
            md_lines.append(f"**Flags:** {', '.join(s['screener_flags'])}\n")
        md_lines.append("\n### Questions to Ask:\n")
        for i, q in enumerate(qs, 1):
            md_lines.append(f"{i}. {q}\n")

    md_path = args.report.replace(".html", "_interview_questions.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.writelines(md_lines)
    print(f"[INFO] Wrote interview questions to {md_path}")

    # Generate HTML report
    generate_html_report(scored, weights, requirements, args.report, questions_map)

    print(f"[INFO] Wrote {len(scored)} rows to {args.output}")
    print(f"[INFO] Knockouts: {len(knocked)}")
    print(f"[INFO] Top {args.top_percentile}% cutoff: {cutoff_idx} candidates")
    for s in scored[:cutoff_idx]:
        ko = " [KNOCKOUT]" if s.get("knockout") else ""
        print(f"  #{s['rank']} {s['name']} — {s['composite_score']}{ko}")
        if s.get("knockout_flags"):
            print(f"      Flags: {s['knockout_flags']}")


if __name__ == "__main__":
    main()
