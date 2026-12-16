# Resume vs Job Description Matcher

**Live app: https://krishna-resume-matcher.streamlit.app/**

Paste a resume and a job description. The app tells you:

- a **match score** out of 100,
- the **skills the job asks for that your resume does not show**, with the required ones first,
- the **lines to add**, in the job description's own wording,
- the basic checks a recruiter makes in the first ten seconds (email, phone, GitHub link, numbers in your bullets, filler phrases).

No API keys, no account, no data stored. Everything runs inside the app.

![The app after matching a resume against a job description](screenshots/app-live-result.png)

## What it does on real input

| Resume | Job description | Score | Skill coverage |
| --- | --- | --- | --- |
| Example fresher resume | ML intern posting (Hyderabad) | 56/100 - partial match | 68% |
| Example fresher resume | Real posting: Ensono, AI Software Engineer | 13/100 - weak match | 14% |

The second row is the useful one. The app does not just give a low number: it says the posting asks for 5+ years of experience, then lists the 27 skills the posting wants that the resume does not show, and it puts FastAPI, LLMs, RAG and PostgreSQL at the top of the list instead of the soft skills.

## How the score is built

**70% skill coverage.** The skills the job asks for are pulled out of a dictionary of 119 skills and 383 spellings (`skills.py`), so "ML", "machine learning" and "machine-learning" count as one skill. Skills on lines that look required ("Required:", "must have", "who you are") weigh 2.0, nice-to-haves 1.0, everything else 1.5. Coverage is the share of that weight the resume also mentions.

**30% text similarity.** TF-IDF cosine similarity over word pairs *and* character n-grams. Character n-grams are why "managing" and "management" still line up, and why a resume that says "I built a classifier" is not scored zero against a job that says "classification experience".

The raw cosine of a resume and a job description is small (usually 0.10 to 0.45), so it is stretched to a 0-1 range before it is used. That mapping is a judgement call, written down in `matcher.py` as `SIM_FLOOR` and `SIM_CEILING`, so anyone can change it and see the score move.

## Files

| File | What is in it |
| --- | --- |
| `app.py` | The Streamlit page: inputs, results, the downloadable report |
| `matcher.py` | Scoring, skill extraction, resume checks, suggestions |
| `skills.py` | The skill dictionary: 119 skills, 383 spellings |
| `samples/` | One example resume, one ML intern posting, one real posting |
| `tests/test_app.py` | Tests for the logic and a headless run of the whole app |

## Run it yourself

```bash
pip install -r requirements.txt
streamlit run app.py
python tests/test_app.py     # logic tests + a headless run of the app
```

## Limitations

- **The skill list is a dictionary, not a model.** A skill that is not in `skills.py` is invisible to the score. The fix is a bigger list, not a bigger model.
- **TF-IDF measures shared wording, not meaning.** A resume that describes a skill in completely different words can still be missed. A sentence-embedding model (for example `all-MiniLM-L6-v2`) would score meaning better. I started that install and it pulls in torch and transformers, hundreds of megabytes, plus a model download when the app boots. For a page a recruiter opens on a phone, a fast start mattered more, so the app stayed on TF-IDF.
- **The score bands are heuristics**, not calibrated probabilities. 56 does not mean "56% chance of an interview".
- **It cannot tell if a claim is true.** It checks that the wording is there, not that the project happened.

## What I would say about it in an interview

*"Recruiters and ATS filters both look for overlap between the resume and the job description, but candidates cannot see that overlap. So I built a tool that shows it, and shows the gaps as a list instead of a feeling.*

*The score is 70% skill coverage and 30% text similarity. I weighted coverage higher because that is what keyword screens actually check, and because similarity alone is easy to fool: two documents can share a lot of words and still be about different jobs.*

*Two decisions I would defend. First, I weighted required skills above nice-to-haves instead of counting every keyword equally, because a job that mentions Docker once under 'nice to have' is not the same as one that requires it. Second, I kept the app on TF-IDF instead of a transformer embedding model. The embedding model scores meaning better, but it adds a torch install and a model download to a free host, and the app has to open quickly for a recruiter on a phone. I would rather ship something that always loads.*

*The honest weakness is the skill dictionary. If a skill is not in my list, the app cannot see it. I would fix that by extracting noun phrases and clustering them, not by adding a bigger model."*
