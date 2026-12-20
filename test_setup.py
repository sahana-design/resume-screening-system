import pandas as pd
import sklearn
import spacy
import streamlit

nlp = spacy.load("en_core_web_sm")
doc = nlp("Python developer with machine learning experience")
print("pandas:", pd.__version__)
print("sklearn:", sklearn.__version__)
print("streamlit:", streamlit.__version__)
print("spaCy tokens:", [t.text for t in doc])
print("Setup OK!")