import joblib

from clean import clean_resume
from skills import extract_skills


def skill_gap(resume_text, job_description):
    resume_skills = set(extract_skills(clean_resume(resume_text)))
    jd_skills = set(extract_skills(clean_resume(job_description)))

    matched = sorted(resume_skills & jd_skills)
    missing = sorted(jd_skills - resume_skills)
    coverage = round(100 * len(matched) / len(jd_skills), 1) if jd_skills else 0.0

    return {"matched": matched, "missing": missing, "coverage": coverage}


def predict_role(resume_text, model_path="data/resume_classifier.joblib", top_k=3):
    model = joblib.load(model_path)
    probs = model.predict_proba([clean_resume(resume_text)])[0]
    ranked = sorted(zip(model.classes_, probs), key=lambda x: x[1], reverse=True)
    return [(role, round(p * 100, 1)) for role, p in ranked[:top_k]]


if __name__ == "__main__":
    sample_resume = """
    Fresher with skills in Python, pandas, numpy, scikit-learn, SQL and matplotlib.
    Built NLP projects using TF-IDF. Familiar with Power BI and Streamlit.
    """

    job_description = """
    We need a Data Scientist with Python, machine learning, pandas, numpy,
    scikit-learn, SQL, Tableau, deep learning and tensorflow experience.
    """

    result = skill_gap(sample_resume, job_description)
    print("Matched skills:", result["matched"])
    print("Missing skills:", result["missing"])
    print("Skill coverage:", result["coverage"], "%")

    print("\nPredicted job roles for this resume:")
    for role, prob in predict_role(sample_resume):
        print(f"  {role}: {prob}%")