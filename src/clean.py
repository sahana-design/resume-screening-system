import re
import pandas as pd


def clean_resume(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)       # remove links
    text = re.sub(r"\S+@\S+", " ", text)                # remove emails
    text = re.sub(r"[^\x00-\x7f]", " ", text)           # remove broken/non-English characters
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)         # keep letters, numbers, + # . (c++, c#, node.js)
    text = re.sub(r"\s+", " ", text)                    # collapse extra spaces and new lines
    words = [w.strip(".") for w in text.split()]        # "python." becomes "python"
    return " ".join(w for w in words if w)


if __name__ == "__main__":
    df = pd.read_csv("data/UpdatedResumeDataSet.csv")

    print("Total rows:", len(df))
    print("Duplicate resumes:", df.duplicated(subset="Resume").sum())

    df = df.drop_duplicates(subset="Resume").reset_index(drop=True)
    df["Cleaned"] = df["Resume"].apply(clean_resume)

    print("Rows after removing duplicates:", len(df))
    print("\nBEFORE:\n", df["Resume"][0][:300])
    print("\nAFTER:\n", df["Cleaned"][0][:300])

    df.to_csv("data/cleaned_resumes.csv", index=False)
    print("\nSaved to data/cleaned_resumes.csv")