import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
df=pd.read_csv("clean_books.csv")
embeddings=np.load("book_embeddings.npy")
model=SentenceTransformers("all-MiniLM-L6-v2")
def recommend(query,top_k=5):
    query_embedding=model.encode([query])
    scores= cosine_similarity(query_embedding,embeddings)[0]
    top_indices=scores.argsort[-top_k:][::-1]
    return df.iloc[top_indices][["title","author","rating"]]

