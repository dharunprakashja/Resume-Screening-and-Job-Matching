# Resume Screening Demo (Streamlit)

A working demo of the **AI-Powered Resume Screening & Job Matching** system
(Khatri et al., IJRESM 2025). It turns a job description and a set of resumes
into **meaning-vectors** with **S-BERT**, scores each resume with **cosine
similarity**, then ranks and labels candidates **Fit / Close Fit / Not Fit**.

## What it does

1. **Parse** — extracts text + name/email/phone/skills from each resume.
2. **Pre-process** — lowercases, strips junk, removes stop words.
3. **Embed** — S-BERT (`all-MiniLM-L6-v2`) turns text into semantic vectors.
4. **Score** — cosine similarity between the job vector and each resume vector.
5. **Rank & classify** — sorts candidates and labels them Fit / Close Fit / Not Fit.

It ships with **4 built-in sample resumes**, so it works with zero setup. You
can also upload your own **PDF / DOCX / TXT** resumes.

## Setup & run

```bash
cd demo
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

> First run downloads the S-BERT model (~80 MB). If `sentence-transformers`
> isn't installed, the app automatically falls back to a TF-IDF keyword model
> so the demo still runs.

## How to use

1. Edit the **job description** (a sample is pre-filled).
2. Keep the **sample resumes** checked, and/or upload your own.
3. Adjust the **Fit / Close Fit thresholds** in the sidebar if you like.
4. Click **🚀 Screen & Rank Candidates**.
5. Review the ranked table, score chart, and download the **CSV report**.

## Files

| File | Purpose |
|------|---------|
| `app.py` | The full Streamlit application |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |
