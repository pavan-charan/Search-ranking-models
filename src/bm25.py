import os
import re
import pickle
import pandas as pd
import numpy as np
from rank_bm25 import BM25Okapi
from tqdm import tqdm

def clean_and_tokenize(text):
    """
    Cleans the input text and splits it into lowercase alphanumeric tokens.
    """
    if not isinstance(text, str):
        return []
    # Lowercase and replace non-alphanumeric characters with spaces
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text.lower())
    # Split by whitespace and remove empty strings
    return [word for word in text.split() if word]

class BM25Searcher:
    """
    Wraps rank-bm25 to build a BM25 index on a document corpus,
    retrieve candidate documents, and compute lexical retrieval metrics.
    """
    def __init__(self):
        self.bm25 = None
        self.doc_ids = []
        self.doc_texts = {}
        self.tokenized_corpus = []

    def fit(self, documents_df):
        """
        Builds the BM25 index from a dataframe of documents.
        Expected columns: 'doc_id', 'doc_text'
        """
        print(f"Indexing {len(documents_df)} documents with BM25...")
        
        self.doc_ids = documents_df["doc_id"].tolist()
        self.doc_texts = dict(zip(documents_df["doc_id"], documents_df["doc_text"]))
        
        # Tokenize corpus
        self.tokenized_corpus = []
        for text in tqdm(documents_df["doc_text"], desc="Tokenizing documents"):
            self.tokenized_corpus.append(clean_and_tokenize(text))
            
        # Initialize BM25 Okapi
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        print("BM25 indexing completed successfully.")

    def search(self, query_text, top_n=100):
        """
        Retrieves top_n documents for a given query text.
        Returns a list of tuples: (doc_id, score, doc_text)
        """
        if self.bm25 is None:
            raise ValueError("BM25 index has not been built. Call fit() first.")
            
        tokenized_query = clean_and_tokenize(query_text)
        if not tokenized_query:
            # If query is empty, return top_n default documents
            return [(self.doc_ids[i], 0.0, self.doc_texts[self.doc_ids[i]]) for i in range(min(top_n, len(self.doc_ids)))]
            
        # Get scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Sort and get top_n
        top_indices = np.argsort(scores)[::-1][:top_n]
        
        results = []
        for idx in top_indices:
            doc_id = self.doc_ids[idx]
            results.append((doc_id, float(scores[idx]), self.doc_texts[doc_id]))
            
        return results

    def retrieve_candidates_for_queries(self, queries_df, top_n=100):
        """
        Retrieves top_n candidate documents for a list of queries.
        Returns a DataFrame with columns: query_id, doc_id, bm25_score
        """
        print(f"Retrieving candidate documents for {len(queries_df)} queries...")
        candidate_records = []
        
        for _, row in tqdm(queries_df.iterrows(), total=len(queries_df), desc="Retrieving candidates"):
            q_id = row["query_id"]
            q_text = row["query_text"]
            
            results = self.search(q_text, top_n=top_n)
            for doc_id, score, _ in results:
                candidate_records.append({
                    "query_id": q_id,
                    "doc_id": doc_id,
                    "bm25_score": score
                })
                
        return pd.DataFrame(candidate_records)

    def evaluate_retrieval(self, queries_df, qrels_df, top_n=100):
        """
        Evaluates retrieval Recall@top_n and Precision@top_n.
        qrels_df columns: query_id, doc_id, relevance (relevance >= 1 is considered positive)
        """
        print("Evaluating BM25 Candidate Retrieval...")
        
        # Build ground-truth relevant docs set per query
        positive_qrels = qrels_df[qrels_df["relevance"] >= 1]
        ground_truth = positive_qrels.groupby("query_id")["doc_id"].apply(set).to_dict()
        
        recalls = []
        precisions = []
        
        for _, row in tqdm(queries_df.iterrows(), total=len(queries_df), desc="Evaluating queries"):
            q_id = row["query_id"]
            q_text = row["query_text"]
            
            # If no ground truth positive labels, skip query
            if q_id not in ground_truth:
                continue
                
            gt_docs = ground_truth[q_id]
            results = self.search(q_text, top_n=top_n)
            retrieved_docs = [r[0] for r in results]
            
            # Count matches
            matching_docs = set(retrieved_docs).intersection(gt_docs)
            num_matches = len(matching_docs)
            
            # Calculate metrics
            recall = num_matches / len(gt_docs) if len(gt_docs) > 0 else 0.0
            precision = num_matches / top_n
            
            recalls.append(recall)
            precisions.append(precision)
            
        mean_recall = np.mean(recalls) if recalls else 0.0
        mean_precision = np.mean(precisions) if precisions else 0.0
        
        print(f"BM25 Retrieval Performance @ {top_n}:")
        print(f"- Mean Recall@{top_n}: {mean_recall:.4f}")
        print(f"- Mean Precision@{top_n}: {mean_precision:.4f}")
        
        return {
            f"recall_{top_n}": mean_recall,
            f"precision_{top_n}": mean_precision
        }

    def save(self, filepath):
        """Saves the BM25Searcher instance to a file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(self, f)
        print(f"Saved BM25 search index to {filepath}")

    @staticmethod
    def load(filepath):
        """Loads a BM25Searcher instance from a file."""
        with open(filepath, "rb") as f:
            searcher = pickle.load(f)
        print(f"Loaded BM25 search index from {filepath}")
        return searcher

if __name__ == "__main__":
    # Small test
    docs_df = pd.DataFrame([
        {"doc_id": 1, "doc_text": "Python is a great programming language"},
        {"doc_id": 2, "doc_text": "Machine learning and deep learning are cool"}
    ])
    searcher = BM25Searcher()
    searcher.fit(docs_df)
    res = searcher.search("learning")
    print(res)
