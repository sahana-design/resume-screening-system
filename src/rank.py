import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from clean import clean_resume
from skills import extract_skills


def rank_resumes(job_description, df, top_n=10):
    jd_clean = clean_resume(job_description)
    jd_skills = set(extract_skills(jd_clean))

    # TF-IDF learned from the resumes, then applied to the job description too
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
    resume_vectors = vectorizer.fit_transform(df["Cleaned"])
    jd_vector = vectorizer.transform([jd_clean])

    # cosine similarity between the job description and every resume
    scores = cosine_similarity(jd_vector, resume_vectors).flatten()

    result = df[["Category"]].copy()
    result["Match %"] = (scores * 100).round(1)

    matched = []
    for skills_text in df["Skills"].fillna(""):
        resume_skills = set(s.strip() for s in skills_text.split(",") if s.strip())
        matched.append(", ".join(sorted(jd_skills & resume_skills)))
    result["Matched skills"] = matched

    return result.sort_values("Match %", ascending=False).head(top_n), sorted(jd_skills)


if __name__ == "__main__":
    df = pd.read_csv("data/resumes_with_skills.csv")

    job_description = """
    We are looking for a Data Scientist with strong Python skills.
    Experience with machine learning, pandas, numpy, scikit-learn and SQL is required.
    Knowledge of data visualization using matplotlib or Tableau, and NLP, is a plus.
    """

    top, jd_skills = rank_resumes(job_description, df)

    print("Skills found in the job description:", jd_skills)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 70)
    print("\nTop 10 matching resumes:\n")
    print(top.to_string())