# AI-Powered Resume Screening & Job Matching — Explained Simply

*Based on the paper: "AI-Powered Automated Resume Screening and Job Matching System Using NLP and Machine Learning" (Khatri et al., IJRESM, Vol. 8, Issue 10, October 2025)*

---

## 1. The Problem (Why this project exists)

Imagine a company posts **one** job opening and receives **2,000 resumes**.

A human recruiter now has to read all 2,000 to find the best few. This is:

- **Slow** — days of reading.
- **Expensive** — recruiter time costs money.
- **Biased & error-prone** — humans get tired, miss good candidates, and judge unfairly.
- **Not scalable** — what if 50 jobs open at once?

**Goal of the project:** Build software that reads resumes automatically, compares each one to the job description, scores them, and tells the recruiter who fits best — in seconds, not days.

---

## 2. The Big Idea (in one sentence)

> Turn the **job description** and each **resume** into numbers (vectors) that capture their *meaning*, then measure how "close" each resume is to the job. The closer it is, the better the candidate fits.

The two key tools that make this work:

| Tool | What it does (plain English) |
|------|------------------------------|
| **S-BERT** (Sentence-BERT) | Reads a sentence and converts its *meaning* into a list of numbers (a "vector"). Two sentences with similar meaning get similar numbers. |
| **Cosine Similarity** | A math formula that measures how similar two vectors are. Output is a score between 0 (totally different) and 1 (identical meaning). |

---

## 3. How It Works — Step by Step

The system runs as a 5-stage pipeline:

```
[1] Collect      → Gather resumes (PDF/DOCX) + the job description
[2] Pre-process  → Clean the text (remove junk, lowercase, tokenize)
[3] Embed        → Convert text to meaning-vectors using S-BERT
[4] Score        → Compare each resume to the job using cosine similarity
[5] Rank/Filter  → Sort candidates; label them Fit / Close Fit / Not Fit
```

### Stage details

1. **Resume Parsing** — Extract structured info from messy resume files:
   - Name & contact details
   - Education
   - Skills & certifications
   - Work experience

2. **Pre-processing (text cleaning)** — Make the text uniform:
   - Remove stop words ("the", "and", "of"), punctuation, special characters
   - Lowercase everything
   - **Tokenization** (split into words), **lemmatization/stemming** (reduce words to root form, e.g. "developing" → "develop")

3. **Embedding** — Feed the cleaned text into S-BERT → get a meaning-vector for each resume and for the job description.

4. **Scoring** — Use cosine similarity between the job vector and each resume vector → a match score.

5. **Classification & Ranking** — Based on the score, each candidate is bucketed:
   - **Fit** ✅ — high score, strongly matches
   - **Close Fit** ⚠️ — decent score, partial match
   - **Not Fit** ❌ — low score, rejected / low priority

A **web dashboard** (Flask/Django backend + React/HTML/CSS frontend) lets recruiters upload resumes, type the job description, and see ranked results in real time.

---

## 4. A Simple Worked Example

Let's say a company wants a **Python Developer**.

### The Job Description
> "Looking for a Python developer with experience in machine learning and data analysis."

### Three candidates apply

| Candidate | Resume summary |
|-----------|----------------|
| **Aisha** | "Python developer skilled in machine learning, data analysis, and building ML models." |
| **Ben**   | "Java developer experienced in Android apps and mobile UI design." |
| **Carlos**| "Python programmer who has done some data analysis and Excel reporting." |

### What the system does

**Step 1 — Clean the text** (remove stop words, lowercase):
- Job → `python developer experience machine learning data analysis`
- Aisha → `python developer skilled machine learning data analysis building ml models`
- Ben → `java developer experienced android apps mobile ui design`
- Carlos → `python programmer data analysis excel reporting`

**Step 2 — S-BERT turns each into a meaning-vector** (illustrative numbers):
```
Job    → [0.81, 0.12, 0.74, 0.33, ...]
Aisha  → [0.79, 0.15, 0.71, 0.30, ...]   (very close to Job)
Ben    → [0.10, 0.88, 0.05, 0.60, ...]   (far from Job)
Carlos → [0.65, 0.20, 0.40, 0.35, ...]   (somewhat close)
```

**Step 3 — Cosine similarity vs. the Job vector**:

| Candidate | Match Score | Label |
|-----------|-------------|-------|
| **Aisha** | 0.93 | ✅ **Fit** |
| **Carlos**| 0.71 | ⚠️ **Close Fit** |
| **Ben**   | 0.18 | ❌ **Not Fit** |

**Step 4 — Ranked result shown to recruiter:**
1. 🥇 Aisha (0.93) — Fit
2. 🥈 Carlos (0.71) — Close Fit
3. 🥉 Ben (0.18) — Not Fit

### Why this is smart (not just keyword matching)
Notice Aisha wrote **"ML models"** but the job said **"machine learning"**. A dumb keyword search might miss this. But S-BERT understands they *mean the same thing*, so Aisha still scores high. That semantic understanding is the whole advantage over old keyword-based systems.

---

## 5. The Web Dashboard

What the recruiter actually sees and uses:

- **Main Page** — landing/home screen
- **Resume Screening Page** — upload resume files + paste the job description
- **Resume Upload** — pick files from the computer
- **Resume Shortlist** — view ranked, scored, classified candidates
- **View Resume** — see the parsed details (name, email, skills) of any candidate

Plus: downloadable reports and real-time scoring.

---

## 6. Strengths & Honest Limitations

**Strengths**
- Fast, scalable, handles unstructured resumes in varied formats.
- Understands *meaning*, not just keywords.
- Reduces human bias and manual effort.

**Limitations (the paper is honest about these)**
- AI can't fully replace human judgment or read "situational" nuance.
- Should **support** recruiters, not replace them — final decision stays human.

---

## 7. Future Improvements (from the paper)

- **Multi-language support** (mBERT / XLM-RoBERTa) for resumes in any language.
- **Industry-specific tuning** to understand domain jargon.
- **Continuous learning** from recruiter feedback (learn from actual hires).
- **ATS & job-portal integration** for a smoother workflow.
- **Better dashboards** — skill-gap charts, fit distribution.
- **Bias detection** for fairer, more ethical hiring.
- **Chatbot / voice interfaces** for easier use.

---

## 8. One-Paragraph Summary

This project automates the painful task of screening thousands of resumes. It uses **S-BERT** to convert resumes and job descriptions into meaning-based number vectors, then uses **cosine similarity** to score how well each candidate matches the job. Candidates are ranked and labeled **Fit / Close Fit / Not Fit**, all through an easy **web dashboard**. The result: faster, fairer, and more scalable hiring — while still leaving the final call to a human recruiter.
