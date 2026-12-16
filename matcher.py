"""The matching engine.

Everything here is plain Python + scikit-learn, so the app runs with no API
keys and no paid service.

How the score is built (this is also what the app shows the user):

1. Skill coverage - we pull the skills the job description asks for out of a
   dictionary (skills.py), weight the ones that look required more heavily
   than the ones that look optional, and measure how many of them the resume
   also mentions. This is the part ATS keyword screens actually look at.
2. Text similarity - TF-IDF cosine similarity over word pairs and character
   n-grams. Character n-grams catch "managing" vs "management" and small
   spelling differences, which word matching alone misses.
3. Final score = 70% skill coverage + 30% text similarity (rescaled to 0-100).
"""

from __future__ import annotations

import re
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from skills import SKILLS, label

# Lines in a job description that signal "you must have this".
REQUIRED_MARKERS = (
    "required", "requirement", "must have", "must-have", "essential",
    "minimum", "qualification", "who you are", "about you", "what you'll need",
    "what you will need", "you have", "you bring", "skills",
)
# Lines that signal "nice to have".
PREFERRED_MARKERS = (
    "preferred", "nice to have", "nice-to-have", "bonus", "plus", "desirable",
    "good to have", "advantage", "a plus",
)
# Headings that start a new block and reset the weight.
NEUTRAL_MARKERS = (
    "responsibilities", "what you'll do", "what you will do", "benefits",
    "about us", "about the company", "perks", "why join",
)

WEIGHT_REQUIRED = 2.0
WEIGHT_NEUTRAL = 1.5
WEIGHT_PREFERRED = 1.0

# How much the final score leans on skills vs wording.
COVERAGE_SHARE = 0.7
SIMILARITY_SHARE = 0.3
# The raw cosine similarity of a resume vs a JD is usually small (0.10 - 0.45),
# so it is stretched into a 0-1 range before it is used.
SIM_FLOOR = 0.10
SIM_CEILING = 0.45

FILLER_PHRASES = (
    "hard working", "hardworking", "team player", "good communication skills",
    "quick learner", "self motivated", "self-motivated", "passionate",
    "go-getter", "think outside the box", "results driven", "detail oriented",
)

# A concrete, honest way to show a skill you are missing (used for suggestions).
PROOF_TEMPLATES = {
    "docker": "Packaged one of your apps into a Docker image so it starts with one command: \"Containerised the Streamlit app with Docker, so it runs the same on any machine.\"",
    "git": "Show the workflow, not just the tool: \"Used Git branches and pull requests across N commits on a 3-person project.\"",
    "ci/cd": "Add a GitHub Actions workflow that runs your tests on every push, then say so: \"Added a GitHub Actions workflow that runs the test suite on every push.\"",
    "testing": "Write a handful of tests for one project and mention them: \"Wrote 12 unit tests with pytest covering the scoring logic; caught 3 bugs before release.\"",
    "rest api": "Wrap one of your models in a FastAPI endpoint and say: \"Exposed the model as a FastAPI REST endpoint that returns a prediction in under 100 ms.\"",
    "sql": "Move part of one project's data into SQLite/MySQL and describe a query you wrote.",
    "aws": "Deploy one small thing to a free-tier AWS service (S3 + Lambda) and name the services you used.",
    "kubernetes": "Only claim this after you have actually run something on it; a minikube cluster on your laptop counts if you say so.",
    "pandas": "Describe the data work: rows cleaned, columns engineered, and what improved.",
    "data visualization": "Name the chart and the decision it supported: \"Built a dashboard that showed which 3 features drove 80% of churn.\"",
    "llm": "Describe a small app that calls a model, including how you handled bad output.",
    "ai agents": "Describe an agent you built: the tools it can call, and what you did when it chose wrong.",
    "mlops": "Add monitoring to a deployed model (log predictions, check drift weekly) and say what you monitored.",
    "excel": "Only if you truly used it: pivot tables, lookups, and what the sheet decided.",
    "communication": "Replace the adjective with evidence: a presentation you gave, a doc you wrote, a client you handled.",
}

PROJECT_IDEAS = {
    "docker": "Take an app you already built and write a 10-line Dockerfile for it. One evening.",
    "ci/cd": "Add a GitHub Actions file that installs requirements and runs your tests.",
    "testing": "Write tests for the scoring function of one of your own projects.",
    "rest api": "Turn one of your scripts into a FastAPI service with one /predict endpoint.",
    "sql": "Load a CSV into SQLite and answer three questions with SQL instead of pandas.",
    "aws": "Put a model behind a Lambda function on the free tier and call it once from your laptop.",
    "kubernetes": "Run your Docker image on minikube and screenshot the pod running.",
    "llm": "Build a 100-line app that calls a model and validates the output before showing it.",
    "mlops": "Log every prediction from one app to a CSV and chart the input drift after a week.",
}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Normalise the odd characters that come out of PDFs and web pages."""
    text = (text or "").replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _alias_regex(alias: str) -> re.Pattern:
    """Match an alias as a whole word, so 'java' does not match 'javascript'."""
    return re.compile(r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])")


@lru_cache(maxsize=1)
def _patterns() -> tuple:
    compiled = []
    for canonical, meta in SKILLS.items():
        for alias in meta["aliases"]:
            compiled.append((canonical, alias, _alias_regex(alias)))
    # longest aliases first so "machine learning" wins over "ml"
    compiled.sort(key=lambda row: len(row[1]), reverse=True)
    return tuple(compiled)


def extract_skills(text: str) -> dict:
    """Return {canonical skill: how many times it appears}."""
    low = (text or "").lower()
    found: dict = {}
    for canonical, _alias, pattern in _patterns():
        hits = len(pattern.findall(low))
        if hits:
            found[canonical] = found.get(canonical, 0) + hits
    return found


def extract_skills_detail(text: str) -> dict:
    """Like extract_skills, but keeps the exact wording that matched."""
    low = (text or "").lower()
    found: dict = {}
    for canonical, _alias, pattern in _patterns():
        match = pattern.search(low)
        if not match:
            continue
        if canonical not in found:
            found[canonical] = {"count": 0, "term": text[match.start():match.end()]}
        found[canonical]["count"] += len(pattern.findall(low))
    return found


def phrase_window(text: str, term: str, width: int = 45) -> str:
    """A short excerpt of the line around the matched term."""
    low = (text or "").lower()
    pos = low.find((term or "").lower())
    if pos < 0:
        return (text or "")[:120]
    start = max(0, pos - width)
    end = min(len(text), pos + len(term) + width)
    excerpt = text[start:end].strip()
    if start > 0:
        excerpt = "..." + excerpt
    if end < len(text):
        excerpt = excerpt + "..."
    return excerpt


def _term_label(item: dict) -> str:
    """The job description's own wording for a skill, tidied for display."""
    term = (item.get("jd_term") or "").strip()
    if not term:
        return label(item["skill"])
    return term[:1].upper() + term[1:] if term.islower() else term


def experience_note(jd: str) -> str:
    """Flag postings that ask for years of experience a fresher cannot have."""
    match = re.search(r"(\d+)\s*(?:\+|plus)?\s*(?:-|to)?\s*(\d+)?\s*(?:years|yrs)", (jd or "").lower())
    if not match:
        return ""
    years = int(match.group(1))
    if years < 2:
        return ""
    return (f"This posting asks for {years}+ years of experience. As a fresher you will be "
            "screened out by some recruiters on that line alone, so lead with project evidence "
            "and look for postings that also accept equivalent practical experience.")


def _lines(text: str) -> list:
    out = []
    for raw in (text or "").splitlines():
        line = raw.strip(" \t-*•·>")
        if line:
            out.append(line)
    return out


def jd_requirements(jd: str) -> dict:
    """Find the skills the JD asks for, with a weight and the line they came from."""
    state = "neutral"
    found: dict = {}
    for line in _lines(jd):
        low = line.lower()
        if any(marker in low for marker in NEUTRAL_MARKERS) and len(low) < 80:
            state = "neutral"
        if any(marker in low for marker in PREFERRED_MARKERS):
            weight = WEIGHT_PREFERRED
            bucket = "preferred"
        elif any(marker in low for marker in REQUIRED_MARKERS) or state == "required":
            weight = WEIGHT_REQUIRED
            bucket = "required"
        else:
            weight = WEIGHT_NEUTRAL
            bucket = "mentioned"
        if any(marker in low for marker in REQUIRED_MARKERS) and len(low) < 80:
            state = "required"

        for canonical, detail in extract_skills_detail(line).items():
            term = detail["term"]
            current = found.get(canonical)
            if current is None or weight > current["weight"]:
                found[canonical] = {
                    "weight": weight,
                    "bucket": bucket,
                    "term": term,
                    "context": phrase_window(line, term),
                    "mentions": detail["count"],
                }
            else:
                current["mentions"] += detail["count"]
    return found


def text_similarity(resume: str, jd: str, resume_skills: dict, jd_skills: dict) -> dict:
    """TF-IDF cosine similarity, word n-grams and character n-grams."""
    # Append the canonical skill names so "ML" in the resume lines up with
    # "machine learning" in the JD even though the words differ.
    a = resume + " " + " ".join(sorted(resume_skills))
    b = jd + " " + " ".join(sorted(jd_skills))

    word_vec = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
        token_pattern=r"(?u)\b\w[\w+#.\-]*\b",
    )
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)

    word_cos = float(cosine_similarity(word_vec.fit_transform([a, b]))[0, 1])
    char_cos = float(cosine_similarity(char_vec.fit_transform([a, b]))[0, 1])
    combined = 0.55 * word_cos + 0.45 * char_cos
    return {"word": word_cos, "char": char_cos, "combined": combined}


def _scale_similarity(sim: float) -> float:
    return max(0.0, min(1.0, (sim - SIM_FLOOR) / (SIM_CEILING - SIM_FLOOR)))


def _snippets(text: str) -> list:
    out = []
    for line in (text or "").splitlines():
        line = line.strip(" \t-*•·")
        if len(line) >= 10:
            out.append(line)
    return out


def find_evidence(resume: str, canonical: str) -> str:
    """The resume line that shows this skill, if there is one."""
    aliases = SKILLS[canonical]["aliases"]
    for snippet in _snippets(resume):
        low = snippet.lower()
        for alias in aliases:
            if _alias_regex(alias).search(low):
                return snippet[:180]
    return ""


def _verdict(score: int) -> str:
    if score >= 80:
        return "Strong match"
    if score >= 65:
        return "Good match, small gaps"
    if score >= 45:
        return "Partial match, real gaps"
    return "Weak match"


def resume_checks(resume: str) -> list:
    """Plain-language checks a recruiter would make in the first ten seconds."""
    checks = []
    low = resume.lower()
    words = len(re.findall(r"\w+", resume))

    def add(status, text):
        checks.append({"status": status, "text": text})

    if re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", resume):
        add("good", "Email address found.")
    else:
        add("fix", "No email address found. Put it in the header, selectable text, not an image.")

    if re.search(r"(\+?\d[\d\s\-()]{8,}\d)", resume):
        add("good", "Phone number found.")
    else:
        add("fix", "No phone number found. Recruiters often call before they email.")

    if "linkedin.com" in low:
        add("good", "LinkedIn link found.")
    else:
        add("warn", "No LinkedIn link. Add the full URL in the header.")

    if "github.com" in low:
        add("good", "GitHub link found.")
    else:
        add("warn", "No GitHub link. For a fresher this is the first thing a technical recruiter opens.")

    if words < 250:
        add("warn", f"Only {words} words. A one-page fresher resume is usually 350-550 words.")
    elif words > 900:
        add("warn", f"{words} words is long for a fresher. Cut it to one page.")
    else:
        add("good", f"{words} words, a sensible one-page length.")

    sections = {
        "education": ("education", "b.tech", "bachelor", "university"),
        "projects": ("project",),
        "skills": ("skills", "technologies", "technical skills"),
    }
    missing_sections = [
        name for name, keys in sections.items() if not any(key in low for key in keys)
    ]
    if missing_sections:
        add("warn", "No clear section for: " + ", ".join(missing_sections) + ". Use plain headings.")
    else:
        add("good", "Education, projects and skills sections all present.")

    numbered = [line for line in _snippets(resume) if re.search(r"\d", line)]
    if len(numbered) < 3:
        add("warn", f"Only {len(numbered)} bullet(s) contain a number. Results with numbers are what people remember.")
    else:
        add("good", f"{len(numbered)} bullets contain numbers or metrics.")

    fillers = [phrase for phrase in FILLER_PHRASES if phrase in low]
    if fillers:
        add("warn", "Filler phrases to cut or replace with proof: " + ", ".join(fillers[:4]) + ".")
    else:
        add("good", "No obvious filler phrases.")

    if re.search(r"\b(i|my|me)\b", low):
        add("warn", "First person words (I, my, me) found. Resume bullets usually drop them and start with a verb.")
    else:
        add("good", "No first person wording.")

    return checks


def _jd_title(jd: str) -> str:
    for line in _lines(jd)[:4]:
        clean = line.strip(":# ")
        if 3 < len(clean) < 70 and not clean.lower().startswith(("about", "job description")):
            return clean
    return "this role"


def build_suggestions(missing: list, matched: list, resume: str, jd: str) -> list:
    """Concrete lines to add - only for skills the candidate can honestly show."""
    suggestions = []
    required = [m for m in missing if m["bucket"] == "required"]
    preferred = [m for m in missing if m["bucket"] == "preferred"]
    others = [m for m in missing if m["bucket"] == "mentioned"]

    # Soft skills ("People") are not something you list as a tool - leave them out.
    hard = [m for m in required + preferred + others if m["category"] != "People"]
    ordered = required + preferred + others
    if hard:
        names = [_term_label(m) for m in hard[:10]]
        suggestions.append({
            "title": "Skills line to add",
            "body": "Add these to your Skills section, but only the ones you can actually use: "
                    + ", ".join(names) + ".",
        })

    for item in ordered[:3]:
        skill = item["skill"]
        proof = PROOF_TEMPLATES.get(skill)
        if proof:
            suggestions.append({"title": f"How to show {label(skill)}", "body": proof})
        elif item["context"]:
            suggestions.append({
                "title": f"How to show {label(skill)}",
                "body": "The job description says: \"" + item["context"]
                        + "\". If you have done this, describe it with the result (time saved, "
                          "accuracy gained, users served). If not, do one small version of it first.",
            })

    idea_skills = [m["skill"] for m in ordered if m["skill"] in PROJECT_IDEAS][:2]
    for skill in idea_skills:
        suggestions.append({"title": f"Quick way to earn {label(skill)}", "body": PROJECT_IDEAS[skill]})

    if matched:
        # Mirror the JD's own wording for ATS screens.
        pairs = []
        for item in matched[:6]:
            if item["jd_term"] and item["jd_term"].lower() not in item["resume_phrase"].lower():
                pairs.append(f"{label(item['skill'])}: you wrote \"{item['resume_phrase']}\", the job says \"{item['jd_term']}\"")
        if pairs:
            suggestions.append({
                "title": "Use the job description's own wording",
                "body": "Keyword screens match exact phrases. Where your wording differs, use theirs: "
                        + "; ".join(pairs) + ".",
            })

    role = _jd_title(jd)
    top = [label(m["skill"]) for m in matched[:3]]
    if top:
        suggestions.append({
            "title": "Summary line you can adapt",
            "body": f"Edit this to fit: \"Final-year B.Tech AI & ML student with hands-on "
                    f"{', '.join(top)} experience, applying for {role}.\" Keep it true and specific.",
        })

    suggestions.append({
        "title": "Before you send it",
        "body": "Never list a skill you cannot show in a project or answer questions about. "
                "One honest project beats five borrowed keywords in an interview.",
    })
    return suggestions


def analyse(resume: str, jd: str) -> dict:
    """Run the whole thing and return everything the UI needs."""
    resume = clean_text(resume)
    jd = clean_text(jd)
    if len(resume.split()) < 30:
        raise ValueError("The resume looks too short to compare. Paste the full text.")
    if len(jd.split()) < 30:
        raise ValueError("The job description looks too short to compare. Paste the full text.")

    resume_skills = extract_skills(resume)
    requirements = jd_requirements(jd)

    total_weight = sum(item["weight"] for item in requirements.values())
    matched_weight = sum(
        item["weight"] for skill, item in requirements.items() if skill in resume_skills
    )
    coverage = (matched_weight / total_weight) if total_weight else 0.0

    sim = text_similarity(resume, jd, resume_skills, requirements)
    sim_scaled = _scale_similarity(sim["combined"])

    if total_weight:
        score = round(100 * (COVERAGE_SHARE * coverage + SIMILARITY_SHARE * sim_scaled))
    else:
        score = round(100 * sim_scaled)

    matched = []
    missing = []
    for skill, item in requirements.items():
        evidence = find_evidence(resume, skill)
        if evidence:
            matched.append({
                "skill": skill,
                "label": label(skill),
                "category": SKILLS[skill]["category"],
                "bucket": item["bucket"],
                "jd_term": item["term"],
                "jd_phrase": item["context"],
                "resume_phrase": evidence,
            })
        else:
            missing.append({
                "skill": skill,
                "label": label(skill),
                "category": SKILLS[skill]["category"],
                "bucket": item["bucket"],
                "weight": item["weight"],
                "jd_term": item["term"],
                "context": item["context"],
            })

    order = {"required": 0, "preferred": 1, "mentioned": 2}
    missing.sort(key=lambda m: (order[m["bucket"]], -m["weight"], m["label"]))
    matched.sort(key=lambda m: order[m["bucket"]])

    extra = [label(s) for s in sorted(resume_skills) if s not in requirements]

    return {
        "score": max(0, min(100, score)),
        "verdict": _verdict(score),
        "coverage": round(100 * coverage),
        "similarity": round(100 * sim_scaled),
        "raw_similarity": round(100 * sim["combined"], 1),
        "jd_skill_count": len(requirements),
        "matched": matched,
        "missing": missing,
        "extra_skills": extra,
        "checks": resume_checks(resume),
        "suggestions": build_suggestions(missing, matched, resume, jd),
        "role": _jd_title(jd),
        "experience_note": experience_note(jd),
        "resume_words": len(resume.split()),
        "jd_words": len(jd.split()),
    }
