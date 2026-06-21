import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import re
import pickle

def clean_text(text):
    if not isinstance(text, str):
        return ""
    return re.sub(r'[^a-zA-Z0-9\s]', ' ', text.lower())

class FeatureExtractor:
    """
    Generates lexical and semantic features for query-document pairs.
    """
    def __init__(self, embedding_model_name="all-MiniLM-L6-v2"):
        self.embedding_model_name = embedding_model_name
        self.embedding_model = None
        self.tfidf_vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
        self.is_tfidf_fitted = False

    def fit_tfidf(self, corpus_texts):
        """Fits the TF-IDF vectorizer on the document corpus texts."""
        print("Fitting TF-IDF Vectorizer on document corpus...")
        cleaned_corpus = [clean_text(text) for text in corpus_texts]
        self.tfidf_vectorizer.fit(cleaned_corpus)
        self.is_tfidf_fitted = True
        print("TF-IDF Vectorizer fitted.")

    def _init_embedding_model(self):
        """Initializes the SentenceTransformer model lazily."""
        if self.embedding_model is None:
            print(f"Loading SentenceTransformer model: {self.embedding_model_name}...")
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
            print("SentenceTransformer loaded.")

    def generate_features(self, pairs_df, queries_df, documents_df, qrels_df=None, is_training=True):
        """
        Generates feature vector for each query-document pair in pairs_df.
        pairs_df columns: 'query_id', 'doc_id', 'bm25_score'
        
        Returns a DataFrame containing all features.
        """
        # Ensure we have the necessary context mapped
        query_map = dict(zip(queries_df["query_id"], queries_df["query_text"]))
        doc_map = dict(zip(documents_df["doc_id"], documents_df["doc_text"]))
        
        # Initialize lists for features
        bm25_scores = pairs_df["bm25_score"].tolist()
        
        # 1. Lexical features: text processing
        print("Extracting word count, character count, and overlap features...")
        query_len_chars = []
        query_len_words = []
        doc_len_chars = []
        doc_len_words = []
        term_overlaps = []
        term_overlap_ratios = []
        
        for _, row in tqdm(pairs_df.iterrows(), total=len(pairs_df), desc="Lexical features"):
            q_id = row["query_id"]
            d_id = row["doc_id"]
            
            q_text = query_map.get(q_id, "")
            d_text = doc_map.get(d_id, "")
            
            # Lengths
            q_len_c = len(q_text)
            q_words = q_text.split()
            q_len_w = len(q_words)
            
            d_len_c = len(d_text)
            d_words = d_text.split()
            d_len_w = len(d_words)
            
            query_len_chars.append(q_len_c)
            query_len_words.append(q_len_w)
            doc_len_chars.append(d_len_c)
            doc_len_words.append(d_len_w)
            
            # Overlaps (lowercase and clean)
            q_words_set = set(clean_text(q_text).split())
            d_words_set = set(clean_text(d_text).split())
            
            overlap = len(q_words_set.intersection(d_words_set))
            ratio = overlap / len(q_words_set) if len(q_words_set) > 0 else 0.0
            
            term_overlaps.append(overlap)
            term_overlap_ratios.append(ratio)
            
        # 2. TF-IDF Cosine Similarity
        if not self.is_tfidf_fitted:
            self.fit_tfidf(documents_df["doc_text"].tolist())
            
        print("Computing TF-IDF cosine similarities...")
        # To make it fast, we transform all unique queries and unique documents
        unique_q_ids = pairs_df["query_id"].unique()
        unique_d_ids = pairs_df["doc_id"].unique()
        
        unique_queries_text = [clean_text(query_map.get(q_id, "")) for q_id in unique_q_ids]
        unique_docs_text = [clean_text(doc_map.get(d_id, "")) for d_id in unique_d_ids]
        
        q_tfidf_matrix = self.tfidf_vectorizer.transform(unique_queries_text)
        d_tfidf_matrix = self.tfidf_vectorizer.transform(unique_docs_text)
        
        # Store in dicts for O(1) retrieval
        q_tfidf_dict = {q_id: q_tfidf_matrix[i] for i, q_id in enumerate(unique_q_ids)}
        d_tfidf_dict = {d_id: d_tfidf_matrix[i] for i, d_id in enumerate(unique_d_ids)}
        
        tfidf_similarities = []
        for _, row in tqdm(pairs_df.iterrows(), total=len(pairs_df), desc="TF-IDF Cosine Sim"):
            q_id = row["query_id"]
            d_id = row["doc_id"]
            
            q_vec = q_tfidf_dict[q_id]
            d_vec = d_tfidf_dict[d_id]
            
            # Dot product of L2 normalized sparse vectors is cosine similarity
            sim = float(q_vec.dot(d_vec.T).toarray()[0][0])
            tfidf_similarities.append(sim)
            
        # 3. Semantic Embedding Similarity
        self._init_embedding_model()
        print("Computing semantic embeddings and similarities...")
        
        # Embed unique queries and documents
        unique_q_embeddings = self.embedding_model.encode(
            unique_queries_text, 
            normalize_embeddings=True, 
            show_progress_bar=True
        )
        unique_d_embeddings = self.embedding_model.encode(
            unique_docs_text, 
            normalize_embeddings=True, 
            show_progress_bar=True
        )
        
        q_emb_dict = {q_id: unique_q_embeddings[i] for i, q_id in enumerate(unique_q_ids)}
        d_emb_dict = {d_id: unique_d_embeddings[i] for i, d_id in enumerate(unique_d_ids)}
        
        semantic_similarities = []
        for _, row in tqdm(pairs_df.iterrows(), total=len(pairs_df), desc="Semantic Cosine Sim"):
            q_id = row["query_id"]
            d_id = row["doc_id"]
            
            q_emb = q_emb_dict[q_id]
            d_emb = d_emb_dict[d_id]
            
            # Since embeddings are normalized, dot product is exactly cosine similarity
            sim = float(np.dot(q_emb, d_emb))
            semantic_similarities.append(sim)
            
        # Compile features into DataFrame
        features_df = pd.DataFrame({
            "query_id": pairs_df["query_id"],
            "doc_id": pairs_df["doc_id"],
            "bm25_score": bm25_scores,
            "tfidf_sim": tfidf_similarities,
            "semantic_sim": semantic_similarities,
            "query_len_chars": query_len_chars,
            "query_len_words": query_len_words,
            "doc_len_chars": doc_len_chars,
            "doc_len_words": doc_len_words,
            "term_overlap_count": term_overlaps,
            "term_overlap_ratio": term_overlap_ratios
        })
        
        # 4. Add labels if qrels are available
        if qrels_df is not None:
            # Map query_id & doc_id to relevance label
            qrels_map = dict(zip(zip(qrels_df["query_id"], qrels_df["doc_id"]), qrels_df["relevance"]))
            labels = []
            for _, row in pairs_df.iterrows():
                q_id = row["query_id"]
                d_id = row["doc_id"]
                labels.append(qrels_map.get((q_id, d_id), 0)) # Default to 0 (irrelevant)
            features_df["label"] = labels
        elif is_training:
            features_df["label"] = 0
            
        return features_df

    def save(self, filepath):
        """Saves the FeatureExtractor state (TF-IDF vectorizer) to a file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        # Avoid saving the large SentenceTransformer model, we only pickle TF-IDF
        state = {
            "tfidf_vectorizer": self.tfidf_vectorizer,
            "is_tfidf_fitted": self.is_tfidf_fitted,
            "embedding_model_name": self.embedding_model_name
        }
        with open(filepath, "wb") as f:
            pickle.dump(state, f)
        print(f"Saved FeatureExtractor state to {filepath}")

    @classmethod
    def load(cls, filepath):
        """Loads a FeatureExtractor state from a file."""
        with open(filepath, "rb") as f:
            state = pickle.load(f)
        extractor = cls(embedding_model_name=state["embedding_model_name"])
        extractor.tfidf_vectorizer = state["tfidf_vectorizer"]
        extractor.is_tfidf_fitted = state["is_tfidf_fitted"]
        print(f"Loaded FeatureExtractor from {filepath}")
        return extractor

if __name__ == "__main__":
    # Small test
    queries_df = pd.DataFrame([{"query_id": 1, "query_text": "python code"}])
    docs_df = pd.DataFrame([
        {"doc_id": 1, "doc_text": "Python is a great programming language"},
        {"doc_id": 2, "doc_text": "I like writing code in java"}
    ])
    pairs_df = pd.DataFrame([
        {"query_id": 1, "doc_id": 1, "bm25_score": 1.5},
        {"query_id": 1, "doc_id": 2, "bm25_score": 0.8}
    ])
    
    extractor = FeatureExtractor()
    features = extractor.generate_features(pairs_df, queries_df, docs_df, is_training=False)
    print(features)
