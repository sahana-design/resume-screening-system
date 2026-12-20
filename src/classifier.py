import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

df = pd.read_csv("data/resumes_with_skills.csv")
X = df["Cleaned"]
y = df["Category"]


def build_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


# 1. Train/test split, stratified so every job role appears in both parts
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

model = build_model()
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Train size:", len(X_train), "| Test size:", len(X_test))
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print("\nPrecision / Recall / F1 per job role:\n")
print(classification_report(y_test, pred, zero_division=0))

# 2. Cross-validation: a more reliable score, because our dataset is small
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
scores = cross_val_score(build_model(), X, y, cv=cv, scoring="f1_weighted")
print("3-fold cross-validation weighted F1:", scores.round(3), "| average:", round(scores.mean(), 3))

# 3. Train the final model on all the data and save it for the Streamlit app
final_model = build_model()
final_model.fit(X, y)
joblib.dump(final_model, "data/resume_classifier.joblib")
print("\nSaved model to data/resume_classifier.joblib")