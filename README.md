# AI-Based Resume Screening System

An NLP system that ranks resumes against a job description, classifies each resume into a job role, and shows which required skills are missing.

## Features
- Text cleaning and duplicate removal (796 of 962 resumes in the dataset were duplicates)
- Skill extraction with spaCy PhraseMatcher
- Resume ranking using TF-IDF and cosine similarity
- Job-role classification with Logistic Regression (25 roles)
- Missing-skills report and skill-coverage percentage
- Streamlit interface that accepts multiple PDF resumes

## Results
- Test accuracy: 0.84 (50 test resumes)
- 3-fold stratified cross-validation, weighted F1: 0.87
- The dataset is small after de-duplication (166 unique resumes), so per-role scores vary.

## Tech stack
Python, spaCy, Scikit-learn, Pandas, pdfplumber, Streamlit

## How to run
```
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python src/clean.py
python src/skills.py
python src/classifier.py
streamlit run src/app.py
```

Dataset: Kaggle "Resume Dataset" (UpdatedResumeDataSet.csv), saved in the `data` folder.