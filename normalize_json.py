#!/usr/bin/env python3
"""
Normalize LinkedIn Recruiter JSON exports into a single common schema.
Handles both the clean flattened format and the raw verbose API format.
Also parses binary.so form responses and merges them into candidates.
"""

import json
import os
import re
from datetime import datetime


def _ms_to_iso(ms):
    if not ms:
        return None
    try:
        return datetime.fromtimestamp(ms / 1000, tz=datetime.now().astimezone().tzinfo).isoformat()
    except Exception:
        return None


def _fmt_date_on(date_on):
    if not date_on:
        return None
    y = date_on.get("year")
    m = date_on.get("month")
    if y and m:
        return f"{y}-{m:02d}"
    if y:
        return str(y)
    return None


def _total_months(start_str, end_str):
    """Calculate total months between two YYYY-MM strings."""
    if not start_str:
        return 0
    try:
        start_parts = start_str.split("-")
        start_y = int(start_parts[0])
        start_m = int(start_parts[1]) if len(start_parts) > 1 else 1
        if end_str:
            end_parts = end_str.split("-")
            end_y = int(end_parts[0])
            end_m = int(end_parts[1]) if len(end_parts) > 1 else 1
        else:
            now = datetime.now()
            end_y, end_m = now.year, now.month
        return (end_y - start_y) * 12 + (end_m - start_m)
    except Exception:
        return 0


def transform_verbose(hit):
    """Flatten a raw verbose LinkedIn API hit into the clean schema."""
    profile = hit.get("linkedInMemberProfileUrnResolutionResult", {}) or {}
    hp = hit.get("hiringProjectRecruitingProfileResolutionResult", {}) or {}
    cur = hp.get("currentHiringProjectCandidate", {}) or {}
    chp = cur.get("hiringProjectResolutionResult", {}) or {}
    meta = chp.get("hiringProjectMetadata", {}) or {}
    src_chan = cur.get("sourcingChannelResolutionResult", {}) or {}
    state = cur.get("candidateHiringStateUrnResolutionResult", {}) or {}

    first_name = profile.get("firstName") or profile.get("unobfuscatedFirstName")
    last_name = profile.get("lastName") or profile.get("unobfuscatedLastName")

    job_app_info = {}
    for scc in hp.get("sourcingChannelCandidates", []):
        jai = scc.get("jobApplicationInfo", {})
        if jai.get("contactEmail"):
            job_app_info = jai
            break

    email = job_app_info.get("contactEmail")
    if not email:
        emails = hp.get("contactInfo", {}).get("emails", [])
        email = emails[0] if emails else None

    phone = None
    raw_phone = job_app_info.get("contactPhoneNumber")
    if isinstance(raw_phone, dict):
        phone = raw_phone.get("number")
    elif isinstance(raw_phone, str):
        phone = raw_phone
    if not phone:
        phones = hp.get("contactInfo", {}).get("phones", [])
        if phones:
            p = phones[0]
            phone = p.get("number") if isinstance(p, dict) else str(p)

    applied_at = None
    japp = job_app_info.get("jobApplicationResolutionResult", {})
    if japp:
        applied_at = japp.get("appliedAt")
    if not applied_at:
        created = cur.get("created", {})
        applied_at = created.get("time")

    channel_type = src_chan.get("channelType", "")
    source = job_app_info.get("source") or "ORGANIC"
    action_type_map = {
        "JOB_POSTING": "APPLIED",
        "CAREER_SITE": "APPLIED",
        "APPLY_STARTERS": "APPLIED",
        "JOB_POSTING_RECOMMENDED_MATCHES": "APPLIED",
        "RECRUITER_SEARCH": "SOURCED",
        "AUTOMATED_SOURCING": "SOURCED",
        "REFERRAL": "REFERRED",
    }
    action_type = action_type_map.get(channel_type, "APPLIED")

    docs = hp.get("resumeHiringDocumentsV2s", [])
    resume_doc = docs[0] if docs else {}

    work_exp = []
    for we in profile.get("workExperience", []):
        company = we.get("companyName")
        if not company:
            cr = we.get("companyResolutionResult", {})
            company = cr.get("name")
        start = _fmt_date_on(we.get("startDateOn"))
        end = _fmt_date_on(we.get("endDateOn"))
        work_exp.append({
            "company": company,
            "title": we.get("title"),
            "startDate": start,
            "endDate": end,
            "isCurrent": end is None,
        })

    education = []
    for ed in profile.get("educations", []):
        school = ed.get("schoolName")
        if not school:
            sr = ed.get("schoolResolutionResult", {})
            school = sr.get("name")
        if not school:
            orr = ed.get("organizationUrnResolutionResult", {})
            school = orr.get("name")
        start_year = ed.get("startDateOn", {}).get("year")
        end_year = ed.get("endDateOn", {}).get("year")
        education.append({
            "school": school,
            "degree": ed.get("degreeName"),
            "startYear": start_year,
            "endYear": end_year,
        })

    all_skills = []
    for sk in profile.get("skills", []):
        name = sk.get("skillName")
        if name:
            all_skills.append(name)

    featured_skills = []
    assessed = hp.get("assessedCandidate", {})
    for fs in assessed.get("featuredSkills", []):
        dn = fs.get("displayName")
        if dn:
            featured_skills.append(dn)

    screener = []
    for sq in hp.get("screenerQuestionAnswers", []):
        favorable = None
        fa = sq.get("favorableAnswer", {})
        if "favorableNumericAnswer" in fa:
            favorable = fa["favorableNumericAnswer"].get("favorableFloor")
        elif "favorableMultipleChoiceAnswer" in fa:
            favorable = fa["favorableMultipleChoiceAnswer"].get("favorableDisplayValues", [None])[0]

        answer = sq.get("textAnswer")
        if answer is None:
            answers = sq.get("textAnswers", [])
            answer = answers[0] if answers else None

        screener.append({
            "question": sq.get("displayQuestion"),
            "answer": answer,
            "result": sq.get("resultState"),
            "required": sq.get("requiredQualification", False),
            "favorableFloor": favorable,
        })

    pipeline_stages = []
    hpd = chp.get("hiringPipelineDecorated", {})
    for stage in hpd.get("fullHiringStatesDecorated", []):
        hs = stage.get("hiringState", {})
        pipeline_stages.append({
            "name": hs.get("customName"),
            "type": hs.get("statusType"),
            "canBeMovedTo": hs.get("canBeMovedTo", False),
        })

    current_stage = state.get("customName")
    current_can_move = state.get("canBeMovedTo", False)

    matched_skills_count = None
    relevant_exp_months = None
    for scc in hp.get("sourcingChannelCandidates", []):
        for reason in scc.get("jobPostingRelevanceReasons", []):
            du = reason.get("detailsUnion", {})
            if "matchingSkillsRelevanceReasonDetails" in du:
                matched_skills_count = len(du["matchingSkillsRelevanceReasonDetails"].get("matchedSkills", []))
            if "matchingPastPositionExperiencesRelevanceReasonDetails" in du:
                relevant_exp_months = du["matchingPastPositionExperiencesRelevanceReasonDetails"].get("monthsOfExperience")

    clean = {
        "candidate": {
            "firstName": first_name,
            "lastName": last_name,
            "email": email,
            "phone": phone,
            "headline": profile.get("headline"),
            "publicProfileUrl": profile.get("publicProfileUrl"),
            "location": profile.get("location", {}).get("displayName"),
            "networkDistance": profile.get("networkDistance"),
            "numConnections": profile.get("numConnections"),
        },
        "hiringProject": {
            "jobTitle": meta.get("titleResolutionResult", {}).get("titleName"),
            "companyName": meta.get("companyResolutionResult", {}).get("name"),
            "projectName": meta.get("name"),
            "location": meta.get("locationDescription"),
            "jobPostingUrn": src_chan.get("jobPostingChannelInfo", {}).get("jobPostingUrn"),
        },
        "application": {
            "appliedAt": applied_at,
            "appliedAtReadable": _ms_to_iso(applied_at),
            "source": source,
            "sourcingChannel": channel_type,
            "sourcingChannelActionType": action_type,
            "currentStatus": current_stage,
            "statusCustomName": current_stage,
        },
        "resume": {
            "fileName": resume_doc.get("fileName"),
            "downloadUrl": resume_doc.get("downloadUrl"),
            "type": resume_doc.get("type"),
        } if resume_doc else None,
        "workExperience": work_exp,
        "education": education,
        "featuredSkills": featured_skills,
        "allSkills": all_skills,
        "screenerQuestions": screener,
        "pipeline": {
            "currentStage": current_stage,
            "canBeMovedTo": current_can_move,
            "allStages": pipeline_stages,
        },
        "matchInsights": {
            "matchedSkillsCount": matched_skills_count,
            "relevantExperienceMonths": relevant_exp_months,
            "relevantExperienceYears": round(relevant_exp_months / 12, 2) if relevant_exp_months else None,
        } if matched_skills_count or relevant_exp_months else None,
    }
    return clean


def is_verbose_format(data):
    """Detect if JSON is the raw verbose LinkedIn API format."""
    return "hiringProjectRecruitingProfileResolutionResult" in data


def normalize_file(path):
    """Read a single JSON file and return the normalized clean schema."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if is_verbose_format(data):
        return transform_verbose(data)
    else:
        return data


def parse_binaryso_forms(path):
    """
    Parse binary.so form response text dump into a dict keyed by email.
    Returns {email_lower: {field_name: value, ...}}.
    """
    forms = {}
    if not os.path.exists(path):
        return forms

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # The file has blocks separated by blank lines. Each candidate block starts with a name,
    # followed by email, then fields in order.
    # We'll use a heuristic: find email lines, then read forward until the next email or "Applied via form".
    current_email = None
    current_form = {}
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if "@" in line and "." in line and not line.startswith("http"):
            # Likely an email — save previous and start new
            if current_email and current_form:
                forms[current_email.lower()] = current_form
            current_email = line.lower()
            current_form = {"email": current_email}
        elif current_email and line and line not in ("Candidate", "Email", "Created", "Source"):
            # Accumulate fields — simplistic: just capture non-empty non-header lines
            # For a richer parse, we'd need to map by position. But the text dump is
            # positional and inconsistent. We capture raw answers as a list.
            if "raw_answers" not in current_form:
                current_form["raw_answers"] = []
            current_form["raw_answers"].append(line)
        i += 1

    if current_email and current_form:
        forms[current_email.lower()] = current_form

    return forms


def merge_binaryso_forms(candidates, forms):
    """Merge binary.so form data into candidates by matching email."""
    for cand in candidates:
        email = (cand.get("candidate", {}).get("email") or "").lower()
        if email and email in forms:
            cand["binarySoForm"] = forms[email]
    return candidates


def anonymize(candidates):
    """Return a copy of candidates with PII redacted for bias-free scoring."""
    import copy
    anon = copy.deepcopy(candidates)
    for cand in anon:
        c = cand.get("candidate", {})
        c["firstName"] = "[REDACTED]"
        c["lastName"] = "[REDACTED]"
        c["email"] = "[REDACTED]"
        c["phone"] = "[REDACTED]"
        c["publicProfileUrl"] = "[REDACTED]"
        c["numConnections"] = None
    return anon


def load_all_resumes(resumes_dir, binaryso_path=None, anonymous=False):
    """Load and normalize all JSON resumes in a directory."""
    candidates = []
    for fname in sorted(os.listdir(resumes_dir)):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(resumes_dir, fname)
        try:
            clean = normalize_file(path)
            clean["_source_file"] = fname
            candidates.append(clean)
        except Exception as e:
            print(f"[WARN] Failed to normalize {fname}: {e}")

    # Merge binary.so forms if available
    if binaryso_path:
        forms = parse_binaryso_forms(binaryso_path)
        candidates = merge_binaryso_forms(candidates, forms)

    if anonymous:
        candidates = anonymize(candidates)

    return candidates


def compute_experience_years(work_experience):
    """Sum total months of work experience and return years."""
    total_months = 0
    for we in work_experience:
        total_months += _total_months(we.get("startDate"), we.get("endDate"))
    return round(total_months / 12, 1)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python3 normalize_json.py <resumes_dir> [binaryso_path]")
        sys.exit(1)
    resumes = load_all_resumes(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(f"Loaded {len(resumes)} candidates")
    for r in resumes[:3]:
        c = r["candidate"]
        print(f"  {c.get('firstName')} {c.get('lastName')} — {c.get('headline')}")
