import streamlit as st
import pandas as pd
import os

file_path = os.path.join(os.path.dirname(__file__), "tmdb_5000_movies.csv") 

df = pd.read_csv(file_path)



print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())
print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()
print("\nMissing Values:")
print(df.isnull().sum())
print("\nPotential Text Columns:")
text_columns = df.select_dtypes(include=["str"]).columns.tolist()
print(text_columns)

import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
df["overview"] = df["overview"].fillna("")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    words = text.split()
    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]
    return " ".join(words)

df["clean_text"] = df["overview"].apply(clean_text)
print(df[["overview", "clean_text"]].head())
print("\nMissing values in clean_text:")
print(df["clean_text"].isnull().sum())

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)
tfidf_matrix = tfidf_vectorizer.fit_transform(
    df["clean_text"]
)
print("TF-IDF Matrix Shape:", tfidf_matrix.shape)

from sklearn.metrics.pairwise import cosine_similarity
similarity_matrix = cosine_similarity(tfidf_matrix)
print("Similarity Matrix Shape:", similarity_matrix.shape)

indices = pd.Series(
    df.index,
    index=df["title"]
).drop_duplicates()


def recommend(item_name, top_n=5):
    idx = indices[item_name]

    similarity_scores = list(
        enumerate(similarity_matrix[idx])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    top_movies = similarity_scores[1:top_n + 1]

    recommendations = []

    for movie_index, score in top_movies:
        recommendations.append(df.iloc[movie_index]["title"])

    return recommendations
print("Recommendations for Avatar:")
print(recommend("Avatar"))

print("\nRecommendations for Titanic:")
print(recommend("Titanic"))

print("\nRecommendations for The Dark Knight:")
print(recommend("The Dark Knight"))


st.title("Movie Recommendation System")

selected_movie = st.selectbox(
    "Select a movie:",
    df["title"].tolist()
)

if st.button("Recommend"):
    recommendations = recommend(selected_movie)

    st.subheader("Recommended Movies:")

    for movie in recommendations:
        st.write(movie)



## Final Validation

## The deployed Streamlit application was tested using multiple movie selections.
 ## Recommendations were generated successfully for different movies.

### Deployed Application

## https://tutedude-20.onrender.com/