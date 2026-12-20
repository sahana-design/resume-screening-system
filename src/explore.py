import pandas as pd

df = pd.read_csv("data/UpdatedResumeDataSet.csv")

print("Shape:", df.shape)
print("\nColumns:", list(df.columns))
print("\nMissing values:\n", df.isnull().sum())
print("\nJob categories:\n", df["Category"].value_counts())
print("\nSample resume (first 500 chars):\n", df["Resume"][0][:500])