import joblib
import pandas as pd
import pdfplumber
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from clean import clean_resume
from gap import skill_gap

st.set_page_config(page_title="AI Resume Screening", layout="wide")


@st.cache_resource
def load_vectorizer():
    corpus = pd.read_csv("data/cleaned_resumes.csv")["Cleaned"].fillna("")
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
    vec.fit(corpus)
    return vec


@st.cache_resource
def load_model():
    return joblib.load("data/resume_classifier.joblib")


def read_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n"
    return text


st.title("AI-Based Resume Screening System")
st.write("Paste a job description, upload resumes, and get a ranked list with match scores and missing skills.")

job_description = st.text_area("Job description", height=200, placeholder="Paste the job description here...")
files = st.file_uploader("Upload resumes (PDF)", type="pdf", accept_multiple_files=True)

if st.button("Screen resumes", type="primary"):
    if not job_description.strip() or not files:
        st.warning("Please paste a job description and upload at least one PDF resume.")
    else:
        vec = load_vectorizer()
        model = load_model()
        jd_vec = vec.transform([clean_resume(job_description)])

        rows, details = [], {}
        for f in files:
            text = read_pdf(f)
            if not text.strip():
                st.warning(f"Could not read text from {f.name} (it may be a scanned image).")
                continue

            cleaned = clean_resume(text)
            match = cosine_similarity(jd_vec, vec.transform([cleaned]))[0][0] * 100
            gap = skill_gap(text, job_description)
            role = model.predict([cleaned])[0]

            rows.append({
                "Candidate": f.name,
                "Match score %": round(match, 1),
                "Skill coverage %": gap["coverage"],
                "Predicted role": role,
                "Missing skills": ", ".join(gap["missing"]) or "None",
            })
            details[f.name] = gap

        if rows:
            result = pd.DataFrame(rows).sort_values("Match score %", ascending=False).reset_index(drop=True)
            result.index += 1
            st.subheader("Ranked candidates")
            st.dataframe(result, use_container_width=True)

            st.subheader("Skill details")
            for name in result["Candidate"]:
                with st.expander(name):
                    st.markdown("**Matched skills:** " + (", ".join(details[name]["matched"]) or "None"))
                    st.markdown("**Missing skills:** " + (", ".join(details[name]["missing"]) or "None"))