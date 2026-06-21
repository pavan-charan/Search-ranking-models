import os
import pandas as pd
import numpy as np
from pathlib import Path

from src.bm25 import BM25Searcher
from src.features import FeatureExtractor
from src.ranker import LambdaMARTRanker

class SearchInferenceEngine:
    """
    Online Search Inference Engine that implements the two-stage search architecture:
    1. Retrieve candidates using lexical BM25 index (Top 100).
    2. Extract lexical and semantic features.
    3. Re-rank using LightGBM LambdaMART.
    """
    def __init__(self, models_dir="models", data_dir="data"):
        self.models_dir = Path(models_dir)
        self.data_dir = Path(data_dir)
        
        self.bm25_path = self.models_dir / "bm25.pkl"
        self.extractor_path = self.models_dir / "features.pkl"
        self.ranker_path = self.models_dir / "lambdamart.txt"
        
        self.bm25_searcher = None
        self.feature_extractor = None
        self.ranker = None
        self.feature_cols = [
            "bm25_score", 
            "tfidf_sim", 
            "semantic_sim", 
            "query_len_chars", 
            "query_len_words", 
            "doc_len_chars", 
            "doc_len_words", 
            "term_overlap_count", 
            "term_overlap_ratio"
        ]

    def load_components(self):
        """Loads all index, extraction, and ranking models into memory."""
        print("Loading online search engine components...")
        
        if not self.bm25_path.exists():
            raise FileNotFoundError(f"BM25 index not found at {self.bm25_path}. Run training first.")
        if not self.extractor_path.exists():
            raise FileNotFoundError(f"Feature Extractor state not found at {self.extractor_path}. Run training first.")
        if not self.ranker_path.exists():
            raise FileNotFoundError(f"LambdaMART model not found at {self.ranker_path}. Run training first.")
            
        self.bm25_searcher = BM25Searcher.load(str(self.bm25_path))
        self.feature_extractor = FeatureExtractor.load(str(self.extractor_path))
        
        self.ranker = LambdaMARTRanker(model_dir=str(self.models_dir))
        self.ranker.load_model(str(self.ranker_path.name))
        print("All search engine components loaded successfully.")

    def search(self, query_text, top_n=10):
        """
        Processes a raw user query and returns the top_n re-ranked results.
        Returns a list of dicts.
        """
        if self.bm25_searcher is None or self.feature_extractor is None or self.ranker is None:
            self.load_components()
            
        # 1. Retrieve candidates using BM25
        # We retrieve top 100 candidate passages
        candidates = self.bm25_searcher.search(query_text, top_n=100)
        if not candidates:
            return []
            
        # Prepare inputs for Feature Extractor
        # candidate list of tuples: (doc_id, bm25_score, doc_text)
        pairs_list = []
        docs_list = []
        for doc_id, score, text in candidates:
            pairs_list.append({
                "query_id": 0, # Temp query_id for inference
                "doc_id": doc_id,
                "bm25_score": score
            })
            docs_list.append({
                "doc_id": doc_id,
                "doc_text": text
            })
            
        pairs_df = pd.DataFrame(pairs_list)
        queries_df = pd.DataFrame([{"query_id": 0, "query_text": query_text}])
        documents_df = pd.DataFrame(docs_list)
        
        # 2. Generate Features
        # Disable logging within features to keep clean or let tqdm show
        features_df = self.feature_extractor.generate_features(
            pairs_df, 
            queries_df, 
            documents_df, 
            qrels_df=None, 
            is_training=False
        )
        
        # 3. Score candidates with LambdaMART
        X = features_df[self.feature_cols]
        # Predict score
        if hasattr(self.ranker.model, "predict"):
            scores = self.ranker.model.predict(X)
        else:
            # booster prediction
            scores = self.ranker.model.predict(X)
            
        features_df["lambdamart_score"] = scores
        
        # Join doc_text for visualization/output
        features_df["doc_text"] = features_df["doc_id"].map(self.bm25_searcher.doc_texts)
        
        # 4. Re-rank and return Top N
        re_ranked_df = features_df.sort_values(by="lambdamart_score", ascending=False).head(top_n).copy()
        
        results = []
        for rank, (_, row) in enumerate(re_ranked_df.iterrows(), 1):
            results.append({
                "rank": rank,
                "doc_id": int(row["doc_id"]),
                "doc_text": row["doc_text"],
                "bm25_score": float(row["bm25_score"]),
                "tfidf_sim": float(row["tfidf_sim"]),
                "semantic_sim": float(row["semantic_sim"]),
                "term_overlap_ratio": float(row["term_overlap_ratio"]),
                "lambdamart_score": float(row["lambdamart_score"])
            })
            
        return results

if __name__ == "__main__":
    # Test script will only run if models are saved
    engine = SearchInferenceEngine()
    try:
        engine.load_components()
        res = engine.search("python decorators list")
        print("Search Results:")
        for r in res[:3]:
            print(f"Rank {r['rank']}: ID={r['doc_id']}, Score={r['lambdamart_score']:.4f}, Text={r['doc_text'][:100]}...")
    except Exception as e:
        print(f"Skipping test, components not trained yet. Exception: {e}")
