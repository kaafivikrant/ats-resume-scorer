#!/usr/bin/env python3
"""
Comprehensive PDF Resume Extraction Benchmark v3
Tests all locally-installable methods on Python 3.14:
1. pdfplumber
2. PyMuPDF (fitz)
3. Docling
4. PyPDF2 (MiningResume baseline)

Ground truth: LinkedIn JSON exports
Metrics: text quality, structure recovery, entity accuracy, skill recall, speed
"""

import json
import os
import re
import time
from pathlib import Path

import pdfplumber
import fitz
import PyPDF2
from docling.document_converter import DocumentConverter


docling_converter = None

def get_docling():
    global docling_converter
    if docling_converter is None:
        docling_converter = DocumentConverter()
    return docling_converter


def extract_pdfplumber(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    return text.strip()


def extract_pymupdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text.strip()


def extract_docling(pdf_path):
    converter = get_docling()
    result = converter.convert(pdf_path)
    return result.document.export_to_markdown()


def extract_pypdf2(pdf_path):
    text = ""
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text.strip()


def heuristic_parse(text):
    """Parse raw text into structured fields."""
    result = {
        "name": None,
        "email": None,
        "phone": None,
        "skills": set(),
        "experience_years": None,
    }
    lines = text.splitlines()
    if lines:
        result["name"] = lines[0].strip()

    email_match = re.search(r"[\w.-]+@[\w.-]+\.[a-zA-Z]{2,}", text)
    if email_match:
        result["email"] = email_match.group(0)

    phone_match = re.search(r"[\+]?[\d\s\-\(\)]{10,20}", text)
    if phone_match:
        result["phone"] = phone_match.group(0).strip()

    skill_keywords = [
        "python", "javascript", "typescript", "node.js", "nodejs", "node", "express", "express.js",
        "go", "golang", "java", "c++", "c#", "react", "angular", "vue", "aws", "gcp", "azure",
        "docker", "kubernetes", "k8s", "mongodb", "mongo", "postgres", "postgresql", "redis",
        "kafka", "graphql", "rest", "rest api", "api", "microservices", "sql",
        "terraform", "helm", "ci/cd", "git", "linux", "nginx",
        "distributed systems", "machine learning", "ml", "ai", "llm",
        "spring boot", "fastapi", "django", "flask",
        "elasticsearch", "trino", "presto", "iceberg", "rocksdb",
        "hnsw", "vector search", "rag", "bm25",
    ]
    text_lower = text.lower()
    for sk in skill_keywords:
        if sk in text_lower:
            result["skills"].add(sk)

    # Experience years: find patterns like "13+ years", "6 years"
    exp_match = re.search(r"(\d+)\+?\s*years?\s+of\s+experience", text, re.IGNORECASE)
    if not exp_match:
        exp_match = re.search(r"(\d+)\+?\s*years?\s+experience", text, re.IGNORECASE)
    if not exp_match:
        exp_match = re.search(r"(\d+)\+?\s*years?", text, re.IGNORECASE)
    if exp_match:
        result["experience_years"] = int(exp_match.group(1))

    return result


def compute_metrics(text, parsed, baseline):
    metrics = {}
    metrics["word_count"] = len(text.split())
    metrics["line_count"] = len(text.splitlines())

    # Space-joining errors: lowercase followed by uppercase without space
    joined = len(re.findall(r"[a-z][A-Z]", text))
    metrics["joined_word_errors"] = joined

    # Name match (case-insensitive)
    baseline_name = baseline.get("name", "")
    parsed_name = parsed.get("name", "")
    metrics["name_found"] = baseline_name.lower() == parsed_name.lower() if baseline_name and parsed_name else False

    # Email match
    metrics["email_found"] = parsed.get("email") == baseline.get("email")

    # Skill recall
    baseline_skills = set(s.lower() for s in baseline.get("skills", []))
    parsed_skills = parsed.get("skills", set())
    if baseline_skills:
        # Fuzzy: count how many baseline skills are substring-matched by any parsed skill
        matched = 0
        for bs in baseline_skills:
            for ps in parsed_skills:
                if bs in ps or ps in bs:
                    matched += 1
                    break
        metrics["skill_recall"] = round(matched / len(baseline_skills), 2)
    else:
        metrics["skill_recall"] = None
    metrics["skills_extracted"] = len(parsed_skills)
    metrics["skills_baseline"] = len(baseline_skills)

    # Experience years accuracy
    baseline_exp = None
    for we in baseline.get("experience", []):
        start = we.get("start", "")
        if start and len(start) >= 4:
            try:
                start_y = int(start[:4])
                if baseline_exp is None or start_y < baseline_exp:
                    baseline_exp = start_y
            except:
                pass
    if baseline_exp:
        metrics["baseline_start_year"] = baseline_exp
        metrics["parsed_exp_years"] = parsed.get("experience_years")
    else:
        metrics["baseline_start_year"] = None
        metrics["parsed_exp_years"] = parsed.get("experience_years")

    return metrics


def extract_baseline(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "candidate" in data:
        c = data["candidate"]
        return {
            "name": f"{c.get('firstName', '')} {c.get('lastName', '')}".strip(),
            "email": c.get("email"),
            "headline": c.get("headline"),
            "skills": list(set(data.get("allSkills", []) + data.get("featuredSkills", []))),
            "experience": data.get("workExperience", []),
        }
    else:
        profile = data.get("linkedInMemberProfileUrnResolutionResult", {})
        first = profile.get("firstName") or profile.get("unobfuscatedFirstName")
        last = profile.get("lastName") or profile.get("unobfuscatedLastName")
        skills = []
        for sk in profile.get("skills", []):
            name = sk.get("skillName")
            if name:
                skills.append(name)
        work = []
        for we in profile.get("workExperience", []):
            company = we.get("companyName")
            if not company:
                cr = we.get("companyResolutionResult", {})
                company = cr.get("name")
            start = None
            sd = we.get("startDateOn", {})
            if sd:
                y = sd.get("year")
                m = sd.get("month")
                if y and m:
                    start = f"{y}-{m:02d}"
                elif y:
                    start = str(y)
            work.append({"company": company, "title": we.get("title"), "start": start, "end": None})
        return {
            "name": f"{first or ''} {last or ''}".strip(),
            "email": None,
            "headline": profile.get("headline"),
            "skills": skills,
            "experience": work,
        }


def run_benchmark(resumes_dir, output_file="benchmark_results_v3.json"):
    candidates = ["Shubham_Kalra", "Mayank_Verma", "Bhavya_Chawla", "Anjani_Mittal", "Aashish_Mehtoliya"]
    methods = {
        "pdfplumber": extract_pdfplumber,
        "pymupdf": extract_pymupdf,
        "docling": extract_docling,
        "pypdf2": extract_pypdf2,
    }

    results = []
    for base in candidates:
        json_path = os.path.join(resumes_dir, base + ".json")
        pdf_path = os.path.join(resumes_dir, base + ".pdf")
        if not os.path.exists(pdf_path):
            print(f"[SKIP] PDF not found: {base}")
            continue

        baseline = extract_baseline(json_path) if os.path.exists(json_path) else {"name": None, "email": None, "skills": [], "experience": []}

        method_results = {}
        for method_name, extractor in methods.items():
            try:
                start = time.time()
                text = extractor(pdf_path)
                elapsed = round(time.time() - start, 2)
                parsed = heuristic_parse(text)
                metrics = compute_metrics(text, parsed, baseline)
                metrics["time_sec"] = elapsed
                method_results[method_name] = {
                    "text_preview": text[:600] + "..." if len(text) > 600 else text,
                    "metrics": metrics,
                }
            except Exception as e:
                method_results[method_name] = {"error": str(e)}

        results.append({
            "candidate": base,
            "baseline": baseline,
            "pdf_size_kb": round(os.path.getsize(pdf_path) / 1024, 1),
            "methods": method_results,
        })

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    # Print summary table
    print("\n" + "="*100)
    print(f"{'Candidate':<20} {'Method':<12} {'Words':>6} {'Lines':>5} {'JoinErr':>7} {'SkillRec':>8} {'EmailOK':>7} {'NameOK':>6} {'Time(s)':>7}")
    print("="*100)
    for r in results:
        for method_name in methods.keys():
            m = r["methods"].get(method_name, {})
            if "error" in m:
                print(f"{r['candidate']:<20} {method_name:<12} ERROR: {m['error']}")
                continue
            met = m["metrics"]
            print(f"{r['candidate']:<20} {method_name:<12} {met['word_count']:>6} {met['line_count']:>5} "
                  f"{met['joined_word_errors']:>7} {str(met['skill_recall']):>8} "
                  f"{str(met['email_found']):>7} {str(met['name_found']):>6} {met['time_sec']:>7.2f}")
    print("="*100)

    # Overall scores
    print("\n--- OVERALL RANKING (average skill recall, lower join errors = better) ---")
    for method_name in methods.keys():
        recalls = []
        errors = []
        times = []
        for r in results:
            m = r["methods"].get(method_name, {})
            if "error" not in m and m["metrics"]["skill_recall"] is not None:
                recalls.append(m["metrics"]["skill_recall"])
                errors.append(m["metrics"]["joined_word_errors"])
                times.append(m["metrics"]["time_sec"])
        if recalls:
            avg_recall = sum(recalls) / len(recalls)
            avg_errors = sum(errors) / len(errors)
            avg_time = sum(times) / len(times)
            print(f"{method_name:<12}: avg_skill_recall={avg_recall:.2f}  avg_join_errors={avg_errors:.1f}  avg_time={avg_time:.2f}s")

    print(f"\n[INFO] Full results written to {output_file}")


if __name__ == "__main__":
    import sys
    resumes_dir = sys.argv[1] if len(sys.argv) > 1 else "../resumes/"
    run_benchmark(resumes_dir)
