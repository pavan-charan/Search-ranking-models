import os
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

from src.data_loader import DataLoader
from src.bm25 import BM25Searcher
from src.features import FeatureExtractor
from src.ranker import LambdaMARTRanker
from src.evaluate import RankEvaluator

def run_pipeline(mode="synthetic", num_queries=500, num_docs=20000):
    """
    Runs the entire Search Ranking LTR pipeline end-to-end.
    """
    print(f"=== Starting Search Ranking LTR Pipeline (Mode: {mode}) ===")
    
    # 1. Initialize Paths
    data_dir = Path("data")
    models_dir = Path("models")
    results_dir = Path("results")
    
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Data Loading Stage
    dl = DataLoader(data_dir=str(data_dir))
    if mode == "msmarco":
        try:
            dl.download_msmarco()
            queries_df, documents_df, qrels_df = dl.load_msmarco_subset(
                num_queries=num_queries, 
                num_docs=num_docs
            )
        except Exception as e:
            print(f"❌ Error loading MS MARCO dataset: {e}")
            print("🔄 Falling back to synthetic dataset to complete pipeline execution...")
            queries_df, documents_df, qrels_df = dl.generate_synthetic_data(
                num_queries=300, 
                num_docs=3000
            )
    else:
        # Default synthetic mode
        queries_df, documents_df, qrels_df = dl.generate_synthetic_data(
            num_queries=300, 
            num_docs=3000
        )
        
    print(f"Loaded {len(queries_df)} queries, {len(documents_df)} documents, and {len(qrels_df)} relevance judgments.")
    
    # 3. BM25 Candidate Retrieval Stage
    bm25_searcher = BM25Searcher()
    bm25_searcher.fit(documents_df)
    
    # Retrieve top 100 candidate documents for each query
    # This forms the candidate pool we will re-rank
    pairs_df = bm25_searcher.retrieve_candidates_for_queries(queries_df, top_n=100)
    print(f"Candidate pairs retrieved: {len(pairs_df)}")
    
    # Save the BM25 model for inference
    bm25_searcher.save(str(models_dir / "bm25.pkl"))
    
    # Evaluate BM25 Candidate Retrieval metrics (Recall and Precision @ 100)
    bm25_searcher.evaluate_retrieval(queries_df, qrels_df, top_n=100)
    
    # 4. Feature Engineering Stage
    extractor = FeatureExtractor()
    # Fit TF-IDF on corpus
    extractor.fit_tfidf(documents_df["doc_text"].tolist())
    
    # Generate all lexical and semantic features
    features_df = extractor.generate_features(
        pairs_df=pairs_df,
        queries_df=queries_df,
        documents_df=documents_df,
        qrels_df=qrels_df,
        is_training=True
    )
    
    # Save feature vectors to processed data as parquet
    features_path = data_dir / "features" / "query_doc_features.parquet"
    features_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(features_path, index=False)
    print(f"Saved query-document feature vectors to {features_path}")
    
    # Save feature extractor state (for TF-IDF fit)
    extractor.save(str(models_dir / "features.pkl"))
    
    # 5. LambdaMART Training Stage
    ranker = LambdaMARTRanker(model_dir=str(models_dir), results_dir=str(results_dir))
    
    # Split queries into Train (70%), Val (15%), Test (15%)
    train_df, val_df, test_df = ranker.split_queries(
        features_df, 
        train_ratio=0.7, 
        val_ratio=0.15, 
        test_ratio=0.15
    )
    
    # Feature columns used for ranking
    feature_cols = [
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
    
    # Train the LGBMRanker
    ranker.train(train_df, val_df, feature_cols=feature_cols)
    ranker.save_model("lambdamart.txt")
    
    # Generate and save feature importance chart
    importance_df = ranker.plot_feature_importance()
    print("Feature Importance:")
    print(importance_df.to_string(index=False))
    
    # 6. Evaluation Stage
    # Predict relevance scores for the test queries candidate set
    test_predictions_df = ranker.predict(test_df, feature_cols=feature_cols)
    
    # Compare LTR predictions with BM25 Baseline
    evaluator = RankEvaluator(results_dir=str(results_dir))
    comparison_df = evaluator.compare_models(test_df, test_predictions_df)
    
    print("\n=== Pipeline Execution Completed Successfully ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Search Ranking LTR Pipeline")
    parser.add_argument(
        "--mode", 
        choices=["synthetic", "msmarco"], 
        default="synthetic", 
        help="Data loading mode: 'synthetic' (default) or 'msmarco'"
    )
    parser.add_argument(
        "--num_queries", 
        type=int, 
        default=500, 
        help="Number of queries to sample from MS MARCO (only in msmarco mode)"
    )
    parser.add_argument(
        "--num_docs", 
        type=int, 
        default=20000, 
        help="Number of documents to sample from MS MARCO (only in msmarco mode)"
    )
    
    args = parser.parse_args()
    run_pipeline(
        mode=args.mode,
        num_queries=args.num_queries,
        num_docs=args.num_docs
    )
