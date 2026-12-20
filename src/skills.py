import pandas as pd
import spacy
from spacy.matcher import PhraseMatcher
from clean import clean_resume

SKILLS = [
    # Programming
    "python", "java", "javascript", "c++", "c#", "sql", "html", "css", "php", "scala", "typescript",
    # Data / ML
    "machine learning", "deep learning", "nlp", "natural language processing", "pandas", "numpy",
    "scikit-learn", "tensorflow", "keras", "pytorch", "matplotlib", "seaborn", "power bi", "tableau",
    "data analysis", "data visualization", "statistics", "regression", "classification", "clustering",
    "neural networks", "computer vision", "tf-idf",
    # Big data / databases
    "hadoop", "spark", "hive", "pig", "sqoop", "kafka", "mysql", "oracle", "mongodb", "postgresql",
    "sql server", "cassandra", "hbase", "etl", "informatica", "data warehousing",
    # Web / backend
    "react", "angular", "node.js", "express", "django", "flask", "spring", "hibernate", "jquery",
    "bootstrap", "rest api", "microservices", ".net", "asp.net", "jsp", "servlets",
    # DevOps / cloud / tools
    "docker", "kubernetes", "jenkins", "git", "github", "aws", "azure", "gcp", "linux", "ansible",
    "terraform", "ci/cd", "maven", "nagios",
    # Testing
    "selenium", "junit", "testng", "manual testing", "automation testing", "jira", "test cases",
    # Business / other
    "excel", "sap", "blockchain", "ethereum", "solidity", "project management", "agile", "scrum",
    "communication", "leadership", "recruitment", "payroll", "autocad", "plc", "scada",
    "network security", "firewall", "streamlit",
]

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
matcher = PhraseMatcher(nlp.vocab, attr="LOWER")

# clean each skill the same way as the resumes, so the text matches exactly
for skill in SKILLS:
    matcher.add(skill, [nlp.make_doc(clean_resume(skill))])


def extract_skills(cleaned_text):
    doc = nlp.make_doc(cleaned_text)
    found = {nlp.vocab.strings[match_id] for match_id, start, end in matcher(doc)}
    return sorted(found)


if __name__ == "__main__":
    df = pd.read_csv("data/cleaned_resumes.csv")

    print("Resumes per category after removing duplicates:")
    print(df["Category"].value_counts())

    df["Skills"] = df["Cleaned"].apply(extract_skills)

    for i in range(3):
        print(f"\nResume {i} ({df['Category'][i]}):")
        print(df["Skills"][i])

    df["Skills"] = df["Skills"].apply(lambda s: ", ".join(s))
    df.to_csv("data/resumes_with_skills.csv", index=False)
    print("\nSaved to data/resumes_with_skills.csv")