"""HireSense AI: transparent resume parsing and job-specific candidate ranking.

Educational decision-support prototype. Scores are not hiring decisions.
"""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Iterable

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# Canonical vocabulary is deliberately explicit and reviewable. Extend aliases in
# data/skill_aliases.csv rather than hiding mappings inside model behaviour.
BUILTIN_SKILLS = {
    "python", "sql", "excel", "statistics", "javascript", "react", "html", "css",
    "linux", "docker", "aws", "networking", "java", "pytorch", "tensorflow",
    "machine learning", "kubernetes", "gcp", "postgresql", "kafka", "go",
    "c", "c++", "c#", ".net", "node.js", "typescript", "angular", "vue",
    "pandas", "numpy", "scikit-learn", "power bi", "tableau", "mongodb",
    "redis", "git", "github", "azure", "terraform", "jenkins", "airflow",
    "spark", "hadoop", "data analysis", "data visualization", "deep learning",
    "natural language processing", "nlp", "computer vision", "rest api", "graphql",
    "mysql", "sqlite", "oracle", "bash", "shell scripting", "figma", "agile",
}


def load_csv(name, data_dir=None):
    with (Path(data_dir or DATA_DIR) / name).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_dataset(data_dir=None):
    resumes, jobs = load_csv("resumes.csv", data_dir), load_csv("jobs.csv", data_dir)
    aliases = {
        r["alias"].strip().lower(): r["canonical"].strip().lower()
        for r in load_csv("skill_aliases.csv")
        if r.get("alias", "").strip() and r.get("canonical", "").strip()
    }
    return resumes, jobs, aliases


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").lower()).strip()


# Skills whose names are also ordinary English words or single letters. They only
# count when written like a skill: an item in a list, or next to a clear cue.
_LIST_START = r"(?:^(?:[ \t]*[-*])?|[,:;|/(\u2022]|\b(?i:and|in|with|using)\b)[ \t]*"
_LIST_END = r"(?=[ \t]*(?:$|[,;|/).]|\b(?i:and)\b))"
_AMBIGUOUS = {
    "go": re.compile(_LIST_START + r"(Go|GO)" + _LIST_END + r"|\b((?i:golang|go language|go programming))\b", re.M),
    "c": re.compile(_LIST_START + r"(C)(?![+#\w&'-])" + _LIST_END + r"|\b((?i:c language|c programming))\b", re.M),
}


def _phrase_pattern(phrase: str) -> re.Pattern:
    """Match a skill phrase as a phrase, allowing flexible whitespace."""
    parts = re.split(r"\s+", phrase.strip())
    body = r"\s+".join(re.escape(part) for part in parts if part)
    # "js" must not match inside "React.js" or "Node.js"; "c" not inside "C++"/"C#".
    tail = r"(?![a-z0-9+#])"
    if phrase.strip().lower() == "excel":
        tail += r"(?!\s+at\b)"  # "I excel at ..." is not the spreadsheet
    return re.compile(r"(?<![a-z0-9])(?<![a-z0-9]\.)" + body + tail, re.I)


# Phrases saying a skill is NOT held yet. They apply to the rest of their clause.
_NOT_HELD = re.compile(
    r"\b(?:no (?:prior |professional |hands[- ]on |practical )?(?:experience|knowledge|exposure) (?:with|in|of)"
    r"|(?:not|never) (?:yet )?(?:familiar with|worked (?:with|on)|used)"
    r"|(?:planning|plan|want|wants|hoping|hope|yet|aiming|aim) to learn"
    r"|(?:currently|now|am|also|started) learning(?= )"
    r"|interested in learning)\b", re.I)
# A sentence end, line break, semicolon or contrast word closes the clause.
_CLAUSE_END = re.compile(r"[.!?](?=\s|$)|[;\n]|\b(?:but|however|although|though|whereas)\b", re.I)


def _is_held(text: str, start: int) -> bool:
    clause = _CLAUSE_END.split(text[:start])[-1]
    # "machine learning" is a skill name, not a statement about learning.
    clause = re.sub(r"(?i)\b(machine|deep) learning\b", r"\1", clause)
    return not _NOT_HELD.search(clause)


def find_skill(skill: str, text: str, aliases: dict[str, str] | None = None):
    """Return the first match showing the skill is held, for the name or an alias."""
    skill = skill.strip().lower()
    text = str(text or "")
    names = [skill] + [a for a, c in (aliases or {}).items() if c.strip().lower() == skill]
    if skill == "natural language processing":
        names.append("nlp")
    for name in names:
        pattern = _AMBIGUOUS.get(name) or _phrase_pattern(name)
        for match in pattern.finditer(text):
            if _is_held(text, match.start()):
                return match
    return None


_YEARS = r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b\.?"
_MONTHS = r"(\d+)\s*\+?\s*months?\b"
# A duration is "N years", optionally followed by "M months", or just "M months".
_DURATION = rf"(?:{_YEARS}(?:\s*(?:,|and)?\s*{_MONTHS})?|{_MONTHS})"


def extract_years(text: str) -> float:
    """Extract an explicitly stated experience duration; never infer dates."""
    text = str(text or "")
    patterns = (
        rf"experience\s*[:\-\u2013]?\s*(?:of\s+)?{_DURATION}",
        # "3 years of experience", "5 years' experience", "4 yrs Python experience"
        rf"{_DURATION}['\u2019]?\s+(?:of\s+)?(?:[a-z+#./-]+\s+){{0,3}}?experience\b",
        rf"worked\s+(?:for\s+)?{_DURATION}",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            years, extra_months, only_months = match.groups()
            months = float(extra_months or only_months or 0)
            return round(float(years or 0) + months / 12, 2)
    return 0.0


def extract_skills(text: str, aliases: dict[str, str] | None = None) -> list[str]:
    aliases = aliases or {}
    canonical = {s.strip().lower() for s in BUILTIN_SKILLS}
    canonical.update(v.strip().lower() for v in aliases.values())
    # The original text keeps the line breaks and capitals that "Go" and "C" need.
    found = {skill for skill in canonical if skill and find_skill(skill, text, aliases)}
    # NLP is a common synonym for natural language processing.
    if "nlp" in found:
        found.add("natural language processing")
    return sorted(found)



def analyze_job_description(text: str, aliases=None) -> dict:
    """Create an explainable job profile from a job description.

    Skill detection uses the project's existing skill dictionary and aliases;
    it is not an LLM interpretation and may miss unrecognized terminology.
    """
    raw = str(text or "").strip()
    lines = [re.sub(r"\s+", " ", line).strip(" •\t-") for line in raw.splitlines() if line.strip()]
    skills = extract_skills(raw, aliases)
    years = extract_years(raw)
    sections = {
        "responsibilities": [],
        "qualifications": [],
    }
    current = None
    responsibility_heads = {"responsibilities", "what you will do", "key responsibilities", "role and responsibilities"}
    qualification_heads = {"requirements", "qualifications", "what we are looking for", "must have", "required qualifications"}
    for line in lines:
        heading = re.sub(r"[^a-z ]", "", line.lower()).strip()
        if heading in responsibility_heads:
            current = "responsibilities"
            continue
        if heading in qualification_heads:
            current = "qualifications"
            continue
        if current and len(line) >= 12:
            sections[current].append(line[:240])
    return {
        "word_count": len(re.findall(r"\b[\w+#.-]+\b", raw)),
        "detected_skills": skills,
        "detected_skill_count": len(skills),
        "explicit_experience_years": years,
        "responsibility_evidence": sections["responsibilities"][:8],
        "qualification_evidence": sections["qualifications"][:8],
        "analysis_method": "Rule-based extraction from the supplied text; verify all detected requirements manually.",
    }


def parse_resume(text: str, aliases=None) -> dict:
    text = str(text or "")
    email = re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", text)
    phone = re.search(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)", text)
    return {
        "years_experience": extract_years(text),
        "skills": extract_skills(text, aliases),
        "email": email.group(0) if email else None,
        "phone": phone.group(0) if phone else None,
    }


# Skills that transfer partly to one another. Used only when partial credit is switched on.
RELATED_SKILLS = (
    ("react", "angular", "vue"),
    ("aws", "azure", "gcp"),
    ("mysql", "postgresql", "sqlite", "oracle"),
    ("pytorch", "tensorflow"),
    ("power bi", "tableau"),
)


# Holding the first skill strongly implies the others.
IMPLIED_SKILLS = {
    "pytorch": ("python", "machine learning"),
    "tensorflow": ("machine learning",),
    "scikit-learn": ("python", "machine learning"),
    "pandas": ("python",),
    "numpy": ("python",),
    "react": ("javascript",),
    "angular": ("javascript",),
    "vue": ("javascript",),
    "typescript": ("javascript",),
    "node.js": ("javascript",),
    "postgresql": ("sql",),
    "mysql": ("sql",),
}


def inferred_skills(held) -> dict:
    """Skills not written in the resume, each with the skill that implies it."""
    found = {}
    for source in sorted(held):
        for skill in IMPLIED_SKILLS.get(source, ()):
            if skill not in held:
                found.setdefault(skill, source)
    return found


def skill_durations(text: str, aliases=None) -> dict:
    """Years stated for a particular skill, e.g. "3 years of Python" or "SQL (2 years)"."""
    result = {}
    amount = r"(\d+(?:\.\d+)?)\s*\+?\s*(years?|yrs?|months?)"
    after = re.compile(amount + r"\s+(?:of\s+|in\s+|with\s+|using\s+)?(?:experience\s+(?:in|with|using)\s+)?"
                       r"((?:(?!\band\b)[^,.;()\n\d]){1,40})", re.I)
    before = re.compile(r"([A-Za-z+#.][A-Za-z+#. ]{0,30}?)\s*[(:\-\u2013]\s*" + amount, re.I)

    def add(words, number, unit):
        years = float(number) / (12 if unit.lower().startswith("month") else 1)
        for skill in extract_skills(words, aliases):
            result[skill] = max(result.get(skill, 0), round(years, 2))

    text = str(text or "")
    for number, unit, tail in after.findall(text):
        add(" ".join(tail.split()[:2]), number, unit)
    for words, number, unit in before.findall(text):
        add(words.strip(), number, unit)
    return result


def related_matches(missing, held) -> dict:
    """For each missing skill, name a related skill the candidate does have."""
    found = {}
    for skill in missing:
        for group in RELATED_SKILLS:
            others = sorted(set(group) & set(held) - {skill})
            if skill in group and others:
                found[skill] = others[0]
    return found


def similar_candidates(target_id: str, resumes: list[dict], limit: int = 5) -> list[dict]:
    """Resumes worded most like the chosen one (TF-IDF, personal details removed)."""
    target = next(r for r in resumes if r["resume_id"] == target_id)
    others = [r for r in resumes if r["resume_id"] != target_id]
    scores = _cosine_tfidf(_ranking_text(target["text"]), [_ranking_text(r["text"]) for r in others])
    ordered = sorted(zip(others, scores), key=lambda x: (-x[1], x[0]["resume_id"]))[:limit]
    return [{"resume_id": r["resume_id"], "similarity": round(100 * float(s), 1)} for r, s in ordered]


def decision_agreement(records: list[dict]) -> dict:
    """How often an advanced candidate outscores a rejected one for the same job."""
    wins, pairs = 0.0, 0
    advanced = {"Shortlisted", "Interview", "Offer", "Hired"}
    for a in (r for r in records if r["status"] in advanced):
        for b in (r for r in records if r["status"] == "Rejected" and r["job_id"] == a["job_id"]):
            pairs += 1
            wins += 1.0 if a["fit_score"] > b["fit_score"] else 0.5 if a["fit_score"] == b["fit_score"] else 0.0
    return {"pairs": pairs, "agreement": round(wins / pairs, 3) if pairs else None}


def draft_outreach(job: dict, matched_skills: list[str], projects: list[str]) -> str:
    """A template email for a recruiter to edit. Nothing is sent by the app."""
    title = job.get("title", "open")
    lines = ["Subject: Your experience and our " + title + " role", "", "Hello [candidate name],", "",
             f"We are hiring for a {title} position and your profile caught our attention."]
    if matched_skills:
        lines.append("In particular, your experience with " + ", ".join(matched_skills) + " is relevant to this role.")
    if projects:
        lines.append(f'We also noticed this work: "{projects[0]}"')
    lines += ["", "Would you be open to a short conversation this week?", "", "Kind regards,", "[your name]"]
    return "\n".join(lines)


def _ranking_text(text: str) -> str:
    """Remove common direct identifiers and obvious name/contact header lines."""
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", " ", str(text or ""))
    text = re.sub(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)", " ", text)
    lines = []
    for line in text.splitlines():
        # Remove explicitly labelled direct identifiers, but preserve ordinary
        # short lines such as section headings, job titles and skill lists.
        # The previous heuristic discarded every short line until it found a
        # colon; many PDF resumes therefore lost almost all ranking text.
        if re.match(r"\s*(?:name|full name|candidate name|display name|email|phone|mobile|contact|address|date of birth|dob|age|gender|sex|marital status|nationality|religion|linkedin)\s*:", line, re.I):
            continue
        if re.match(r"\s*anonymous candidate\s+\S+", line, re.I):
            continue
        # Links can contain names; four-digit years can reveal age.
        line = re.sub(r"(?i)\b(?:https?://|www\.|linkedin\.com/)\S+", " ", line)
        line = re.sub(r"(?<![\w.])(?:19[5-9]\d|20[0-3]\d)(?![\w.]\w)", " ", line)
        lines.append(line)
    return "\n".join(lines)


def _cosine_tfidf(job_text: str, resume_texts: list[str]) -> list[float]:
    """TF-IDF lexical relevance proxy; this is not transformer semantic similarity."""
    if not resume_texts:
        return []
    docs = [str(job_text or "")] + [str(t or "") for t in resume_texts]
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        matrix = TfidfVectorizer(ngram_range=(1, 2), stop_words="english").fit_transform(docs)
        return cosine_similarity(matrix[0:1], matrix[1:]).ravel().tolist()
    except (ImportError, ValueError):
        def toks(s):
            return set(re.findall(r"[a-z0-9+#.]+", s.lower()))
        terms = toks(docs[0])
        return [len(terms & toks(t)) / math.sqrt(max(1, len(terms)) * max(1, len(toks(t)))) for t in docs[1:]]


# Explicit, reviewable domain phrase groups. These provide a lightweight
# contextual bridge when a resume describes the same work with different words.
# They are not a substitute for a pretrained language model.
CONTEXT_GROUPS = (
    ("data analysis", "analyze data", "analysed data", "analyzed data", "analytics", "business analysis"),
    ("data visualization", "data visualisation", "dashboard", "dashboards", "charts", "reports", "reporting"),
    ("machine learning", "predictive modeling", "predictive modelling", "model training", "ml"),
    ("web development", "web application", "web applications", "frontend", "front end", "user interface", "ui"),
    ("cloud computing", "cloud infrastructure", "aws", "azure", "gcp"),
    ("team collaboration", "collaborate", "cross functional", "stakeholder communication"),
    ("automation", "automated", "automating", "workflow automation", "scripts"),
    ("database querying", "query databases", "sql queries", "database management"),
)

def _expand_context(text: str) -> str:
    """Append known equivalent phrases for transparent contextual matching."""
    normalized = _norm(text)
    additions = []
    for group in CONTEXT_GROUPS:
        pattern = re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(x) for x in sorted(group, key=len, reverse=True)) + r")(?![a-z0-9])", re.I)
        if pattern.search(normalized):
            additions.extend(group)
    return normalized + " " + " ".join(additions)

def _hybrid_relevance(job_text: str, resume_texts: list[str]) -> list[float]:
    """Blend literal TF-IDF and explicit phrase-expansion relevance signals."""
    literal = _cosine_tfidf(job_text, resume_texts)
    contextual = _cosine_tfidf(_expand_context(job_text), [_expand_context(t) for t in resume_texts])
    return [0.65 * a + 0.35 * b for a, b in zip(literal, contextual)]


SECTION_HEADINGS = {
    "projects": ("projects", "personal projects", "academic projects", "key projects", "project experience"),
    "experience": ("experience", "work experience", "professional experience", "employment history", "internship", "internships"),
    "education": ("education", "academic background", "qualifications"),
    "certifications": ("certifications", "certificates", "licenses", "professional certifications"),
}


def analyze_resume_profile(text: str, aliases=None) -> dict:
    """Extract transparent, evidence-backed profile signals using local rules.

    This is heuristic analysis, not an LLM judgement. Evidence snippets are
    returned so a recruiter can verify every detected signal.
    """
    raw = str(text or "")
    lines = [re.sub(r"\s+", " ", x).strip(" •\t-") for x in raw.splitlines()]
    sections = {key: [] for key in SECTION_HEADINGS}
    current = None
    heading_map = {h: key for key, vals in SECTION_HEADINGS.items() for h in vals}
    for line in lines:
        clean = re.sub(r"[^a-z ]", "", line.lower()).strip()
        if clean in heading_map:
            current = heading_map[clean]
            continue
        # A new all-caps or short title-like line ends the previous section.
        if current and line and len(line) < 55 and line.isupper() and clean not in heading_map:
            current = None
        if current and line:
            sections[current].append(line)

    def unique_snippets(items, limit=5):
        out, seen = [], set()
        for item in items:
            item = item.strip()
            key = item.lower()
            if len(item) >= 18 and key not in seen:
                out.append(item[:240])
                seen.add(key)
            if len(out) >= limit:
                break
        return out

    project_lines = unique_snippets(sections["projects"])
    experience_lines = unique_snippets(sections["experience"])
    education_lines = unique_snippets(sections["education"], 4)
    certification_lines = unique_snippets(sections["certifications"], 4)
    # Resume sections are often absent; cautiously find action-oriented evidence.
    if not project_lines:
        project_lines = unique_snippets([x for x in lines if re.search(r"\b(built|developed|created|implemented|designed|deployed)\b", x, re.I) and re.search(r"\b(project|application|dashboard|model|system|website|pipeline|platform)\b", x, re.I)])
    achievement_patterns = re.compile(r"\b(?:increased|improved|reduced|saved|generated|achieved|delivered|optimized|optimised|boosted|cut)\b|\b\d+(?:\.\d+)?\s*(?:%|percent|x\b|hours?|days?|weeks?|months?|users?|customers?|records?)\b", re.I)
    achievements = unique_snippets([x for x in lines if achievement_patterns.search(x)], 6)
    skills = extract_skills(raw, aliases)
    skill_evidence = {}
    for skill in skills:
        match = find_skill(skill, raw, aliases)
        if match:
            start, end = match.span()
            left = max(0, raw.rfind("\n", 0, start) + 1)
            right = raw.find("\n", end)
            if right < 0:
                right = min(len(raw), end + 100)
            skill_evidence[skill] = raw[left:right].strip()[:220]
    strengths = []
    if project_lines:
        strengths.append("Project or build evidence is present")
    if experience_lines or extract_years(raw) > 0:
        strengths.append("Work or internship experience is documented")
    if achievements:
        strengths.append("Outcome-oriented or measurable achievement statements are present")
    if len(skills) >= 4:
        strengths.append("Multiple supported technical skills were detected")
    gaps = []
    if not project_lines:
        gaps.append("No clearly identifiable project evidence found")
    if not achievements:
        gaps.append("No clearly measurable achievement statement found")
    if not education_lines:
        gaps.append("Education section was not detected")
    evidence_flags = {
        "projects": bool(project_lines),
        "experience": bool(experience_lines) or extract_years(raw) > 0,
        "education": bool(education_lines),
        "certifications": bool(certification_lines),
        "achievements": bool(achievements),
        "skills": bool(skills),
    }
    word_count = len(re.findall(r"\b[\w+#.%-]+\b", raw))
    if len(raw.strip()) < 250 or word_count < 35:
        extraction_confidence = "Low"
    elif len(raw.strip()) < 700 or word_count < 100:
        extraction_confidence = "Medium"
    else:
        extraction_confidence = "Higher"
    completeness = round(100 * sum(evidence_flags.values()) / len(evidence_flags), 1)
    return {
        "projects": project_lines,
        "experience_evidence": experience_lines,
        "education_evidence": education_lines,
        "certification_evidence": certification_lines,
        "achievement_evidence": achievements,
        "skill_evidence": skill_evidence,
        "profile_strengths": strengths,
        "profile_gaps": gaps,
        "evidence_completeness_score": completeness,
        "evidence_sections_detected": [k for k, v in evidence_flags.items() if v],
        "evidence_sections_not_detected": [k for k, v in evidence_flags.items() if not v],
        "extraction_confidence": extraction_confidence,
        "word_count_estimate": word_count,
        "analysis_method": "Rule-based evidence extraction; verify snippets manually. Completeness/confidence describe document evidence only, not candidate quality.",
    }


def rank_candidates(job: dict, resumes: list[dict], aliases=None, weights=(0.50, 0.30, 0.20),
                    relevance_mode="auto", related_credit=0.0, count_inferred=False) -> list[dict]:
    """Rank candidates using text relevance, experience and required-skill coverage.

    The third component is required-skill recall (matched / required), not Jaccard.
    This avoids penalizing a candidate merely for possessing additional skills.
    Weights are (text relevance, experience, required-skill coverage).
    """
    aliases = aliases or {}
    if len(weights) != 3 or any((not isinstance(w, (int, float)) or w < 0) for w in weights):
        raise ValueError("weights must contain three non-negative values")
    if not math.isclose(sum(weights), 1.0, abs_tol=1e-8):
        raise ValueError("weights must sum to 1.0")
    required_raw = [s.strip().lower() for s in str(job.get("required_skills", "")).split("|") if s.strip()]
    # Normalize job-side aliases as well as resume-side aliases.
    alias_map = {str(k).strip().lower(): str(v).strip().lower() for k, v in aliases.items()}
    required = {alias_map.get(skill, skill) for skill in required_raw}
    min_years = max(0.0, float(job.get("minimum_years", 0) or 0))
    texts = [_ranking_text(r.get("text", "")) for r in resumes]

    # Build a complete query for lexical relevance. Some job records have a
    # blank/generic description even though their title and required skills
    # are populated. Previously, an existing-but-empty description prevented
    # the title fallback and could make every text relevance score zero.
    # Including required skills also aligns the relevance signal with the
    # explicit skill coverage component without using evaluation labels.
    job_title = str(job.get("title", "") or "").strip()
    job_description = str(job.get("description", "") or "").strip()
    required_terms = " ".join(sorted(required))
    job_text = " ".join(part for part in (job_title, job_description, required_terms) if part)
    lexical_relevance = _hybrid_relevance(job_text, texts)
    embedding_relevance = None
    relevance_backend = "TF-IDF + contextual phrase matching"
    if relevance_mode not in {"auto", "hybrid", "transformer"}:
        raise ValueError("relevance_mode must be 'auto', 'hybrid' or 'transformer'")
    if relevance_mode in {"auto", "transformer"} and resumes:
        try:
            from semantic_engine import semantic_similarity
            embedding_relevance, relevance_backend = semantic_similarity(job_text, texts)
        except Exception as exc:
            # Optional model failures must never make the core recruitment app unusable.
            relevance_backend = f"Lexical fallback (transformer unavailable: {type(exc).__name__})"
    if embedding_relevance is not None:
        # Blend dense semantic meaning with transparent lexical/contextual evidence.
        relevance = [0.55 * dense / 100.0 + 0.45 * lexical
                     for dense, lexical in zip(embedding_relevance, lexical_relevance)]
    else:
        relevance = lexical_relevance
    results = []
    for index, (resume, text_score) in enumerate(zip(resumes, relevance)):
        dense_score = embedding_relevance[index] if embedding_relevance is not None else None
        parsed = parse_resume(resume.get("text", ""), aliases)
        profile = analyze_resume_profile(resume.get("text", ""), aliases)
        candidate_skills = set(parsed["skills"])
        # A job may require a skill the dictionary does not list, e.g. "salesforce".
        candidate_skills |= {s for s in required - candidate_skills if find_skill(s, resume.get("text", ""), aliases)}
        inferred = inferred_skills(candidate_skills)
        if count_inferred:
            candidate_skills |= set(inferred)
        matched = sorted(required & candidate_skills)
        missing = sorted(required - candidate_skills)
        related = {}
        if related_credit and missing:
            # Skills the job does not list still need detecting to earn partial credit.
            related = related_matches(missing, candidate_skills)
        coverage = (len(matched) + related_credit * len(related)) / len(required) if required else 1.0
        precision = len(matched) / len(candidate_skills) if candidate_skills else 0.0
        union = required | candidate_skills
        jaccard = len(required & candidate_skills) / len(union) if union else 1.0
        years = parsed["years_experience"]
        exp_score = min(1.0, years / min_years) if min_years > 0 else 1.0
        score = 100 * (weights[0] * text_score + weights[1] * exp_score + weights[2] * coverage)
        explanation = _explain(matched, missing, years, min_years, coverage)
        used = {s: inferred[s] for s in matched if count_inferred and s in inferred}
        if used:
            explanation += " Inferred, not written in the resume: " + ", ".join(f"{s} (from {src})" for s, src in used.items()) + "."
        if related:
            explanation += " Partial credit: " + ", ".join(f"{have} counts towards {need}" for need, have in related.items()) + "."
        results.append({
            "resume_id": resume.get("resume_id", "uploaded"),
            "score": round(score, 2),
            # Kept as a backwards-compatible alias for earlier reports/UI versions.
            "semantic_score": round(text_score * 100, 2),
            "text_relevance_score": round(text_score * 100, 2),
            "contextual_relevance_score": round(text_score * 100, 2),
            "embedding_similarity_score": round(dense_score, 2) if dense_score is not None else None,
            "lexical_relevance_score": round(lexical_relevance[index] * 100, 2),
            "relevance_backend": relevance_backend,
            "experience_score": round(exp_score * 100, 2),
            "skill_score": round(coverage * 100, 2),
            "skill_coverage_score": round(coverage * 100, 2),
            "skill_precision_score": round(precision * 100, 2),
            "skill_jaccard_score": round(jaccard * 100, 2),
            "years_experience": years,
            "matched_skills": matched,
            "missing_skills": missing,
            "related_skills": related,
            "inferred_skills": inferred,
            "skill_years": skill_durations(resume.get("text", ""), aliases),
            "all_skills": sorted(candidate_skills),
            "explanation": explanation,
            "profile_analysis": profile,
            "project_evidence_count": len(profile["projects"]),
            "achievement_evidence_count": len(profile["achievement_evidence"]),
            "score_method": ("Transformer + lexical relevance + experience + required-skill coverage"
                             if embedding_relevance is not None else
                             "Hybrid lexical/contextual relevance + experience + required-skill coverage"),
            "extraction_metadata": resume.get("extraction_metadata", {}),
        })
    return sorted(results, key=lambda x: (-x["score"], str(x["resume_id"]).lower()))


def build_skill_gap_report(ranked_candidates: list[dict]) -> dict:
    """Summarize required-skill coverage across a ranked candidate pool.

    The report is descriptive: it counts skills already detected by the
    transparent parser and does not infer competence or change candidate scores.
    """
    candidates = list(ranked_candidates or [])
    skills = sorted({
        str(skill).strip().lower()
        for candidate in candidates
        for skill in (candidate.get("matched_skills", []) + candidate.get("missing_skills", []))
        if str(skill).strip()
    })
    matrix = []
    summary = []
    for candidate in candidates:
        matched = {str(x).strip().lower() for x in candidate.get("matched_skills", [])}
        row = {"Candidate": candidate.get("resume_id", "uploaded")}
        row.update({skill: ("Detected" if skill in matched else "Not detected") for skill in skills})
        matrix.append(row)
    for skill in skills:
        covered = [c for c in candidates if skill in {str(x).strip().lower() for x in c.get("matched_skills", [])}]
        missing = [c.get("resume_id", "uploaded") for c in candidates if skill not in {str(x).strip().lower() for x in c.get("matched_skills", [])}]
        summary.append({
            "Required skill": skill,
            "Candidates with detected skill": len(covered),
            "Candidates without detected skill": len(candidates) - len(covered),
            "Coverage rate (%)": round(100 * len(covered) / len(candidates), 1) if candidates else 0.0,
            "Candidates to review": ", ".join(map(str, missing)),
        })
    summary.sort(key=lambda x: (x["Coverage rate (%)"], x["Required skill"]))
    return {"candidate_count": len(candidates), "skill_count": len(skills), "summary": summary, "matrix": matrix,
            "methodology": "Counts parser-detected required skills in the selected candidate pool. 'Not detected' means no matching text was found; it does not prove the person lacks the skill."}


def build_candidate_match_brief(job: dict, resume: dict, aliases=None) -> dict:
    """Build a requirement-by-requirement, evidence-linked review brief.

    This deliberately does not change rank_candidates() or claim semantic
    understanding. It shows literal parser evidence and clearly labels gaps.
    """
    aliases = aliases or {}
    raw = str(resume.get("text", "") or "")
    parsed = parse_resume(raw, aliases)
    required_raw = [x.strip().lower() for x in str(job.get("required_skills", "")).split("|") if x.strip()]
    alias_map = {str(k).strip().lower(): str(v).strip().lower() for k, v in aliases.items()}
    required = sorted({alias_map.get(x, x) for x in required_raw})
    evidence_rows = []
    for skill in required:
        match = find_skill(skill, raw, aliases)
        evidence = ""
        if match:
            start, end = match.span()
            left = max(0, raw.rfind("\n", 0, start) + 1)
            right = raw.find("\n", end)
            if right < 0:
                right = min(len(raw), end + 100)
            evidence = raw[left:right].strip()[:220]
        evidence_rows.append({
            "Requirement": skill,
            "Status": "Evidence found" if match else "Not detected",
            "Resume evidence": evidence or "No matching phrase found in extracted text",
        })
    minimum = max(0.0, float(job.get("minimum_years", 0) or 0))
    years = parsed["years_experience"]
    evidence_rows.append({
        "Requirement": f"Experience: {minimum:g}+ years" if minimum else "Explicit experience duration",
        "Status": ("Meets stated duration" if years >= minimum else "Below stated duration" if years > 0 else "Not detected"),
        "Resume evidence": f"Explicit duration detected: {years:g} year(s). Dates are not inferred.",
    })
    detected = sorted(set(parsed["skills"]) | {x for x in required if find_skill(x, raw, aliases)})
    missing = [x for x in required if x not in detected]
    profile = analyze_resume_profile(raw, aliases)
    suggestions = []
    if missing:
        suggestions.append("If accurate, add concrete project or work examples showing: " + ", ".join(missing) + ". Do not add skills you cannot demonstrate.")
    if not profile.get("projects"):
        suggestions.append("Add a Projects section with the problem, your contribution, tools used and a verifiable outcome.")
    if not profile.get("achievement_evidence"):
        suggestions.append("Where truthful, quantify outcomes (for example processing time reduced, records analysed or users supported).")
    if not profile.get("experience_evidence"):
        suggestions.append("Clarify internship, employment, volunteering or practical experience with dates and specific responsibilities, if applicable.")
    if not suggestions:
        suggestions.append("Keep the resume tailored to this role and ensure each claimed skill is supported by a specific example.")
    return {
        "candidate": resume.get("resume_id", "uploaded"),
        "detected_skills": detected,
        "missing_skills": missing,
        "experience_years": years,
        "minimum_years": minimum,
        "requirements": evidence_rows,
        "resume_suggestions": suggestions,
        "profile": profile,
        "methodology": "Evidence is based on explicit text extraction and the local skill dictionary. Not detected does not mean the candidate lacks a capability.",
    }


def generate_interview_kit(job: dict, match_brief: dict) -> list[dict]:
    """Generate structured, job-related interview prompts from detected gaps."""
    questions = []
    for skill in match_brief.get("missing_skills", [])[:5]:
        questions.append({
            "Focus": f"Validate {skill}",
            "Interview question": f"Tell me about a project or task where you used {skill}, or a closely related tool. What was your individual contribution?",
            "Evidence to listen for": "Specific context, personal contribution, technical decisions and verifiable outcome.",
        })
    for skill in match_brief.get("detected_skills", [])[:3]:
        questions.append({
            "Focus": f"Explore {skill}",
            "Interview question": f"Describe a real example of using {skill}. What challenge did you face, and how did you validate the result?",
            "Evidence to listen for": "Depth beyond keyword mention, trade-offs, testing and reflection.",
        })
    questions.extend([
        {"Focus": "Project ownership", "Interview question": "Choose one relevant project and explain the problem, your role, the approach, and the result.", "Evidence to listen for": "Clear ownership, technical detail and a credible outcome."},
        {"Focus": "Problem solving", "Interview question": "Describe a difficult technical problem related to this role and walk through how you investigated it.", "Evidence to listen for": "Structured reasoning, alternatives considered and lessons learned."},
        {"Focus": "Collaboration", "Interview question": "Tell me about a time you received feedback or had to coordinate work with others.", "Evidence to listen for": "Specific behaviour, communication and learning."},
    ])
    return questions[:10]


def _explain(matched, missing, years, minimum, coverage=None):
    parts = [f"Matched {len(matched)} required skill(s): {', '.join(matched) if matched else 'none'}."]
    parts.append(f"Experience detected: {years:g} year(s); job minimum: {minimum:g} year(s).")
    if coverage is not None:
        parts.append(f"Required-skill coverage: {coverage * 100:.1f}%.")
    if missing:
        parts.append("Missing listed required skills: " + ", ".join(missing) + ".")
    else:
        parts.append("All listed required skills were detected.")
    return " ".join(parts)


def dcg(grades: Iterable[int], k=5):
    return sum((2 ** int(g) - 1) / math.log2(i + 2) for i, g in enumerate(list(grades)[:k]))


def ndcg_at_k(ranked_ids, truth, job_id, k=5):
    actual = [truth.get((job_id, rid), 0) for rid in ranked_ids[:k]]
    ideal = sorted([truth.get((job_id, rid), 0) for rid in ranked_ids], reverse=True)[:k]
    denom = dcg(ideal, k)
    return dcg(actual, k) / denom if denom else 0.0


def evaluate(split="test", weights=(0.50, 0.30, 0.20)):
    resumes, jobs, aliases = load_dataset()
    relevance = load_csv("relevance.csv")
    truth = {(x["job_id"], x["resume_id"]): int(x["relevance_grade"]) for x in relevance}
    split_resumes = [r for r in resumes if r["split"] == split]
    output, per_job = [], {}
    for job in jobs:
        ranked = rank_candidates(job, split_resumes, aliases, weights)
        per_job[job["job_id"]] = round(ndcg_at_k([r["resume_id"] for r in ranked], truth, job["job_id"]), 4)
        for i, row in enumerate(ranked, 1):
            output.append({
                "split": split, "job_id": job["job_id"], "job_title": job["title"],
                "rank": i, **row,
                "relevance_grade_for_evaluation_only": truth.get((job["job_id"], row["resume_id"]), 0),
            })
    return output, per_job


_DATE_ONLY = re.compile(r"(?i)\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|\b(?:present|current|to|till)\b|[\d\W_]+")


def order_blocks(blocks: list[tuple], page_width: float) -> list[tuple]:
    """Read a two-column page column by column.

    blocks are (x0, y0, x1, y1, text). Looks for a vertical gap crossed by few
    blocks (headers, footers); text above such a block is read before it.
    """
    blocks = sorted(blocks, key=lambda b: (b[1], b[0]))
    best = None
    for step in range(25, 76):
        gutter = page_width * step / 100
        left = [b for b in blocks if b[2] <= gutter]
        right = [b for b in blocks if b[0] >= gutter]
        crossing = len(blocks) - len(left) - len(right)
        if len(left) < 3 or len(right) < 3 or crossing > 3:
            continue
        # Real columns sit side by side, not one above the other.
        if min(max(b[3] for b in left), max(b[3] for b in right)) <= max(min(b[1] for b in left), min(b[1] for b in right)):
            continue
        if sum(bool(_DATE_ONLY.sub("", b[4])) for b in right) < 3:
            continue
        key = (crossing, -min(len(left), len(right)))
        if best is None or key < best[0]:
            best = (key, gutter)
    if best is None:
        return blocks
    gutter = best[1]
    ordered, left, right = [], [], []
    for b in blocks:
        if b[2] <= gutter:
            left.append(b)
        elif b[0] >= gutter:
            right.append(b)
        else:  # a full-width block ends the columns above it
            ordered += left + right + [b]
            left, right = [], []
    return ordered + left + right


def page_text_in_reading_order(page) -> str:
    # Work line by line: PyMuPDF can merge side-by-side columns into one block.
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                lines.append((*line["bbox"], text))
    return "\n".join(line[4] for line in order_blocks(lines, page.rect.width))


def extract_text_from_upload(uploaded_file, return_metadata=False):
    """Extract text from PDF, DOCX or TXT and optionally return diagnostics.

    Diagnostics distinguish a genuinely low-match resume from a document that
    could not be read. OCR is attempted for sparse PDF pages when available.
    """
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()
    metadata = {
        "characters": 0,
        "method": "native text",
        "pages": 1,
        "status": "ok",
        "message": "",
        "ocr_pages": 0,
        "ocr_errors": [],
    }

    if name.endswith(".txt"):
        text = data.decode("utf-8-sig", errors="replace")
        metadata["method"] = "text file"
    elif name.endswith(".pdf"):
        try:
            import pymupdf
            import io
            from PIL import Image
            doc = pymupdf.open(stream=data, filetype="pdf")
            pages = []
            metadata["pages"] = len(doc)
            ocr_used = False
            for page_number, page in enumerate(doc, start=1):
                page_text = page_text_in_reading_order(page)
                # Scanned pages often have no text layer. Try OCR for sparse pages.
                if len(page_text) < 40:
                    try:
                        import pytesseract
                        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                        img = Image.open(io.BytesIO(pix.tobytes("png")))
                        ocr_text = pytesseract.image_to_string(img).strip()
                        if ocr_text:
                            page_text = ocr_text
                            metadata["ocr_pages"] += 1
                            ocr_used = True
                        else:
                            metadata["ocr_errors"].append(
                                f"Page {page_number}: OCR returned no readable text."
                            )
                    except Exception as exc:
                        metadata["ocr_errors"].append(
                            f"Page {page_number}: OCR unavailable or failed ({exc})."
                        )
                pages.append(page_text)
            text = "\n".join(pages).strip()
            metadata["method"] = "native PDF text + OCR" if ocr_used else "native PDF text"
            if metadata["ocr_errors"]:
                metadata["message"] = " ".join(metadata["ocr_errors"])
        except ImportError as exc:
            raise RuntimeError("PDF extraction requires PyMuPDF. Install it with: pip install pymupdf") from exc
        except Exception as exc:
            raise RuntimeError(f"Could not read this PDF: {exc}") from exc
    elif name.endswith(".docx"):
        try:
            from docx import Document
            import io
            doc = Document(io.BytesIO(data))
            chunks = [paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip()]
            # Resume templates frequently store skills and work history in tables.
            for table in doc.tables:
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if cells:
                        chunks.append(" | ".join(cells))
            text = "\n".join(chunks).strip()
            metadata["method"] = "DOCX paragraphs + tables"
        except ImportError as exc:
            raise RuntimeError("DOCX extraction requires python-docx. Install it with: pip install python-docx") from exc
        except Exception as exc:
            raise RuntimeError(f"Could not read this DOCX: {exc}") from exc
    else:
        raise ValueError("Supported formats: PDF, DOCX and TXT.")

    metadata["characters"] = len(text.strip())
    if metadata["characters"] < 80:
        metadata["status"] = "low text"
        if not metadata["message"]:
            metadata["message"] = (
                "Only a small amount of text was extracted. The file may be scanned, "
                "image-only, password-protected, or unusually formatted."
            )
    elif metadata["ocr_errors"]:
        metadata["status"] = "partial"
    else:
        metadata["status"] = "ok"

    return (text, metadata) if return_metadata else text
