"""
AI-Powered Resume Screening & Job Matching — Streamlit Demo
-----------------------------------------------------------
Implements the pipeline from the paper (Khatri et al., IJRESM 2025):
  resume + job description  ->  clean text  ->  S-BERT embeddings
  ->  cosine similarity  ->  rank  ->  classify (Fit / Close Fit / Not Fit)

Run:
    streamlit run app.py

S-BERT (sentence-transformers) is used if installed. If it is missing, the
app automatically falls back to a TF-IDF model so the demo still runs.
"""

import re
import io
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Optional / heavy imports handled gracefully
# ----------------------------------------------------------------------------
try:
    from sentence_transformers import SentenceTransformer, util
    SBERT_AVAILABLE = True
except Exception:
    SBERT_AVAILABLE = False

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

# Optional file parsers
try:
    from pypdf import PdfReader
    PDF_AVAILABLE = True
except Exception:
    PDF_AVAILABLE = False

try:
    import docx  # python-docx
    DOCX_AVAILABLE = True
except Exception:
    DOCX_AVAILABLE = False


# ----------------------------------------------------------------------------
# 1. Text extraction (Resume Parsing module)
# ----------------------------------------------------------------------------
def extract_text(uploaded_file) -> str:
    """Pull raw text from an uploaded PDF / DOCX / TXT file."""
    name = uploaded_file.name.lower()
    data = uploaded_file.read()

    if name.endswith(".pdf") and PDF_AVAILABLE:
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    if name.endswith(".docx") and DOCX_AVAILABLE:
        document = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in document.paragraphs)

    # txt or fallback
    try:
        return data.decode("utf-8", errors="ignore")
    except Exception:
        return ""


STOP_WORDS = {
    "the", "and", "of", "to", "a", "in", "for", "with", "on", "at", "is",
    "an", "as", "by", "are", "be", "this", "that", "or", "from", "it",
}


def clean_text(text: str) -> str:
    """Pre-processing: lowercase, strip special chars, drop stop words."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)   # keep tech tokens like c++, c#, .net
    tokens = [t for t in text.split() if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


# ----------------------------------------------------------------------------
# 2. Lightweight entity extraction (name / email / phone / skills)
# ----------------------------------------------------------------------------
SKILL_BANK = [
    "python", "java", "c++", "c#", "javascript", "typescript", "sql", "nosql",
    "machine learning", "deep learning", "nlp", "data analysis", "data science",
    "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy", "react",
    "angular", "node.js", "django", "flask", "aws", "azure", "gcp", "docker",
    "kubernetes", "git", "linux", "tableau", "power bi", "excel", "spark",
    "hadoop", "html", "css", "rest api", "android", "ios", "communication",
    "leadership", "project management",
]


def extract_email(text: str) -> str:
    m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    return m.group(0) if m else "—"


def extract_phone(text: str) -> str:
    m = re.search(r"(\+?\d[\d\s-]{8,}\d)", text)
    return m.group(0).strip() if m else "—"


def extract_name(text: str) -> str:
    """Heuristic: first non-empty line that looks like a name."""
    for line in text.splitlines():
        line = line.strip()
        if 2 <= len(line.split()) <= 4 and re.match(r"^[A-Za-z .]+$", line):
            return line
    return "—"


def extract_skills(text: str) -> list:
    low = text.lower()
    return [s for s in SKILL_BANK if s in low]


# ----------------------------------------------------------------------------
# 3. Embedding + similarity engine
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading S-BERT model (first run only)...")
def load_sbert():
    return SentenceTransformer("all-MiniLM-L6-v2")


def score_resumes(job_text: str, resume_texts: list, use_sbert: bool) -> list:
    """Return a cosine-similarity score (0..1) for each resume vs the job."""
    clean_job = clean_text(job_text)
    clean_resumes = [clean_text(r) for r in resume_texts]

    if use_sbert:
        model = load_sbert()
        job_emb = model.encode(clean_job, convert_to_tensor=True)
        res_emb = model.encode(clean_resumes, convert_to_tensor=True)
        scores = util.cos_sim(job_emb, res_emb)[0].tolist()
        return scores

    # ---- TF-IDF fallback ----
    corpus = [clean_job] + clean_resumes
    tfidf = TfidfVectorizer().fit_transform(corpus)
    sims = sk_cosine(tfidf[0:1], tfidf[1:]).flatten()
    return sims.tolist()


def classify(score: float, fit_th: float, close_th: float) -> str:
    if score >= fit_th:
        return "✅ Fit"
    if score >= close_th:
        return "⚠️ Close Fit"
    return "❌ Not Fit"


# ----------------------------------------------------------------------------
# 4. Sample data (so the demo works with zero setup)
# ----------------------------------------------------------------------------
SAMPLE_JOB = (
    "Looking for a Python Developer with strong experience in machine learning, "
    "NLP, and data analysis. Should be comfortable with pandas, scikit-learn, "
    "and building ML models. Knowledge of SQL and cloud (AWS) is a plus."
)

SAMPLE_RESUMES = {
    "Aisha_Sharma.txt": (
        "Aisha Sharma\naisha.sharma@email.com\n+91 98765 43210\n"
        "Python developer skilled in machine learning, NLP and data analysis. "
        "Built ML models using scikit-learn, pandas and numpy. Experience with "
        "SQL databases and deploying models on AWS."
    ),
    "Ben_Carter.txt": (
        "Ben Carter\nben.carter@email.com\n+1 555 234 1190\n"
        "Java developer experienced in Android app development and mobile UI "
        "design. Worked with Kotlin, REST APIs and Firebase. Some exposure to Git."
    ),
    "Carlos_Mendez.txt": (
        "Carlos Mendez\ncarlos.m@email.com\n+34 612 345 678\n"
        "Python programmer focused on data analysis and Excel reporting. "
        "Familiar with pandas and basic SQL. Interested in learning machine learning."
    ),
    "Diana_Wong.txt": (
        "Diana Wong\ndiana.wong@email.com\n+65 8123 4567\n"
        "Data scientist with deep learning and NLP expertise. Uses PyTorch, "
        "TensorFlow, scikit-learn and pandas. Strong Python and SQL, deploys on AWS."
    ),
}


# ----------------------------------------------------------------------------
# 5. Streamlit UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="AI Resume Screening", page_icon="📄", layout="wide")

st.title("📄 AI-Powered Resume Screening & Job Matching")
st.caption(
    "S-BERT semantic embeddings + cosine similarity → ranks candidates as "
    "**Fit / Close Fit / Not Fit**.  (Based on Khatri et al., IJRESM 2025)"
)

# ---- Sidebar controls ----
with st.sidebar:
    st.header("⚙️ Settings")

    engine_label = "S-BERT (semantic)" if SBERT_AVAILABLE else "TF-IDF (fallback)"
    use_sbert = SBERT_AVAILABLE and st.toggle(
        "Use S-BERT semantic model", value=True,
        help="If off (or not installed), uses a TF-IDF keyword model.",
    )
    st.info(f"Active engine: **{engine_label if use_sbert else 'TF-IDF (fallback)'}**")

    if not SBERT_AVAILABLE:
        st.warning(
            "`sentence-transformers` not installed — running in TF-IDF mode.\n\n"
            "For full semantic matching:\n`pip install sentence-transformers`"
        )

    st.divider()
    st.subheader("Classification thresholds")
    fit_th = st.slider("Fit ≥", 0.0, 1.0, 0.55, 0.01)
    close_th = st.slider("Close Fit ≥", 0.0, 1.0, 0.35, 0.01)
    if close_th >= fit_th:
        st.error("‘Close Fit’ threshold must be below ‘Fit’.")

# ---- Job description ----
st.subheader("1️⃣ Job Description")
job_text = st.text_area("Paste the job description", value=SAMPLE_JOB, height=140)

# ---- Resume input ----
st.subheader("2️⃣ Candidate Resumes")
use_samples = st.checkbox("Use built-in sample resumes", value=True)

uploaded = st.file_uploader(
    "…or upload resumes (PDF / DOCX / TXT)",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
)

# Build the resume set
resumes = {}  # filename -> raw text
if use_samples:
    resumes.update(SAMPLE_RESUMES)
for f in uploaded or []:
    resumes[f.name] = extract_text(f)

# ---- Run ----
st.subheader("3️⃣ Results")
run = st.button("🚀 Screen & Rank Candidates", type="primary")

if run:
    if not job_text.strip():
        st.error("Please enter a job description.")
    elif not resumes:
        st.error("Please add at least one resume (use samples or upload).")
    else:
        names = list(resumes.keys())
        texts = list(resumes.values())

        with st.spinner("Embedding & scoring…"):
            scores = score_resumes(job_text, texts, use_sbert)

        rows = []
        for fname, raw, score in zip(names, texts, scores):
            rows.append({
                "Candidate": extract_name(raw),
                "File": fname,
                "Email": extract_email(raw),
                "Phone": extract_phone(raw),
                "Top Skills": ", ".join(extract_skills(raw)[:6]) or "—",
                "Match Score": round(float(score), 3),
                "Decision": classify(float(score), fit_th, close_th),
            })

        df = pd.DataFrame(rows).sort_values("Match Score", ascending=False)
        df.insert(0, "Rank", range(1, len(df) + 1))

        # Summary metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Candidates", len(df))
        c2.metric("✅ Fit", int((df["Decision"] == "✅ Fit").sum()))
        c3.metric("⚠️ Close Fit", int((df["Decision"] == "⚠️ Close Fit").sum()))
        c4.metric("❌ Not Fit", int((df["Decision"] == "❌ Not Fit").sum()))

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Match Score": st.column_config.ProgressColumn(
                    "Match Score", min_value=0.0, max_value=1.0, format="%.3f"
                )
            },
        )

        # Bar chart of scores
        st.bar_chart(df.set_index("Candidate")["Match Score"])

        # Download report
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download report (CSV)", csv,
            file_name="screening_report.csv", mime="text/csv",
        )

        # Per-candidate parsed details
        with st.expander("🔍 View parsed resume details"):
            for _, r in df.iterrows():
                st.markdown(
                    f"**{r['Rank']}. {r['Candidate']}**  —  {r['Decision']} "
                    f"(score {r['Match Score']})  \n"
                    f"📧 {r['Email']} · 📞 {r['Phone']}  \n"
                    f"🛠️ Skills: {r['Top Skills']}"
                )
                st.divider()
else:
    st.info("Set a job description, add resumes, then click **Screen & Rank Candidates**.")
