import os
import json
from pathlib import Path

def create_notebook(filename, cells):
    notebook_content = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(notebook_content, f, indent=2)
    print(f"Created notebook: {filename}")

def build_cell(cell_type, source):
    return {
        "cell_type": cell_type,
        "metadata": {},
        "source": source if isinstance(source, list) else [source]
    }

def main():
    notebooks_dir = Path("notebooks")
    notebooks_dir.mkdir(exist_ok=True)
    
    # --- NOTEBOOK 1: Data Loading ---
    nb1_cells = [
        build_cell("markdown", "# Stage 1: Data Loading & Exploratory Data Analysis (EDA)\n\nThis notebook demonstrates loading the search queries, passage documents, and relevance judgements (qrels). We'll set up a subset of the dataset and perform exploratory data analysis, plotting the distribution of query and document lengths."),
        build_cell("code", "import sys\nimport os\n# Add parent directory to path to import src modules\nsys.path.append(os.path.abspath('..'))\n\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom src.data_loader import DataLoader\n\n# Set plotting aesthetics\nsns.set_theme(style='whitegrid')\nplt.rcParams['figure.figsize'] = (10, 6)"),
        build_cell("markdown", "## 1. Load or Generate Dataset\n\nWe will use the `DataLoader` class to load the processed dataset. If processed files don't exist yet, we will generate a high-quality synthetic dataset of queries and documents to run the pipeline."),
        build_cell("code", "dl = DataLoader(data_dir='../data')\ntry:\n    # Try to load existing processed data\n    queries_df, documents_df, qrels_df = dl.load_processed_data()\n    print(\"Loaded existing processed dataset!\")\nexcept Exception as e:\n    print(f\"Processed data not found: {e}\")\n    print(\"Generating a new synthetic dataset...\")\n    queries_df, documents_df, qrels_df = dl.generate_synthetic_data(num_queries=300, num_docs=3000)"),
        build_cell("markdown", "## 2. Dataset Summary Statistics\n\nLet's print key statistics about our queries, passage corpus, and relevance judgments."),
        build_cell("code", "print(f\"Total Queries: {len(queries_df):,}\")\nprint(f\"Total Documents (Passages): {len(documents_df):,}\")\nprint(f\"Total Relevance Judgments (Qrels): {len(qrels_df):,}\")\n\nprint(\"\\nQueries Sample:\")\ndisplay(queries_df.head())\n\nprint(\"\\nDocuments Sample:\")\ndisplay(documents_df.head())\n\nprint(\"\\nRelevance Judgments Sample:\")\ndisplay(qrels_df.head())"),
        build_cell("markdown", "## 3. Exploratory Data Analysis (EDA)\n\nWe will analyze the lengths of the queries and documents in terms of both word count and character count to understand the text characteristics."),
        build_cell("code", "# Calculate lengths\nqueries_df['word_count'] = queries_df['query_text'].apply(lambda x: len(str(x).split()))\nqueries_df['char_count'] = queries_df['query_text'].apply(lambda x: len(str(x)))\n\ndocuments_df['word_count'] = documents_df['doc_text'].apply(lambda x: len(str(x).split()))\ndocuments_df['char_count'] = documents_df['doc_text'].apply(lambda x: len(str(x)))\n\nprint(\"Query Length Stats:\")\ndisplay(queries_df[['word_count', 'char_count']].describe())\n\nprint(\"\\nDocument Length Stats:\")\ndisplay(documents_df[['word_count', 'char_count']].describe())"),
        build_cell("markdown", "### Plot Length Distributions"),
        build_cell("code", "fig, axes = plt.subplots(1, 2, figsize=(15, 6))\n\nsns.histplot(data=queries_df, x='word_count', bins=10, ax=axes[0], color='#3498db', kde=True)\naxes[0].set_title('Query Word Count Distribution', fontsize=14, fontweight='bold')\naxes[0].set_xlabel('Number of Words')\naxes[0].set_ylabel('Frequency')\n\nsns.histplot(data=documents_df, x='word_count', bins=30, ax=axes[1], color='#e67e22', kde=True)\naxes[1].set_title('Document Word Count Distribution', fontsize=14, fontweight='bold')\naxes[1].set_xlabel('Number of Words')\naxes[1].set_ylabel('Frequency')\n\nplt.tight_layout()\nplt.savefig('../results/eda_length_distributions.png', dpi=300)\nplt.show()"),
        build_cell("markdown", "### Analyze Relevance Labels\n\nLet's check the distribution of the relevance scores in our dataset."),
        build_cell("code", "plt.figure(figsize=(6, 4))\nsns.countplot(data=qrels_df, x='relevance', palette='viridis')\nplt.title('Relevance Score Distribution', fontsize=12, fontweight='bold')\nplt.xlabel('Relevance Label')\nplt.ylabel('Count')\nplt.savefig('../results/relevance_distribution.png', dpi=300)\nplt.show()"),
    ]
    
    # --- NOTEBOOK 2: BM25 Retrieval ---
    nb2_cells = [
        build_cell("markdown", "# Stage 2: BM25 Candidate Retrieval\n\nIn this notebook, we implement candidate document retrieval using the BM25 algorithm (lexical matching). For each query, we will retrieve the Top 100 candidate documents. These candidates will then serve as the input corpus to our Stage-2 LTR ranking model."),
        build_cell("code", "import sys\nimport os\nsys.path.append(os.path.abspath('..'))\n\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom src.data_loader import DataLoader\nfrom src.bm25 import BM25Searcher\n\nsns.set_theme(style='whitegrid')"),
        build_cell("markdown", "## 1. Load Data\n\nLoad the processed dataset containing queries, documents, and relevance judgments."),
        build_cell("code", "dl = DataLoader(data_dir='../data')\nqueries_df, documents_df, qrels_df = dl.load_processed_data()"),
        build_cell("markdown", "## 2. Fit BM25 Index on Document Corpus\n\nWe instantiate the `BM25Searcher` and fit it on the corpus. Under the hood, this tokenizes all documents and builds the term frequency indices."),
        build_cell("code", "searcher = BM25Searcher()\nsearcher.fit(documents_df)"),
        build_cell("markdown", "## 3. Retrieve Candidate Documents (Top 100)\n\nWe run candidate retrieval for all queries. This retrieves the 100 highest-scoring documents per query using keyword overlaps. This drastically narrows down the corpus from thousands of passages to just 100 candidate documents for each query."),
        build_cell("code", "candidate_pairs_df = searcher.retrieve_candidates_for_queries(queries_df, top_n=100)\ndisplay(candidate_pairs_df.head())\nprint(f\"Total query-document pairs retrieved: {len(candidate_pairs_df):,}\")"),
        build_cell("markdown", "## 4. Evaluate BM25 Retrieval Performance\n\nWe calculate **Recall@100** and **Precision@100** on our queries to see if our BM25 step is successfully retrieving the relevant positive passages. Recall is the critical metric in Stage 1 retrieval, as we want to make sure the true relevant documents make it into our candidate list."),
        build_cell("code", "retrieval_metrics = searcher.evaluate_retrieval(queries_df, qrels_df, top_n=100)\nprint(retrieval_metrics)"),
        build_cell("markdown", "## 5. Visualize BM25 Scores\n\nLet's plot the distribution of BM25 scores for the retrieved candidate documents."),
        build_cell("code", "plt.figure(figsize=(8, 5))\nsns.histplot(data=candidate_pairs_df, x='bm25_score', color='#9b59b6', kde=True, bins=25)\nplt.title('BM25 Score Distribution of Retrieved Candidates', fontsize=14, fontweight='bold')\nplt.xlabel('BM25 Score')\nplt.ylabel('Count')\nplt.tight_layout()\nplt.savefig('../results/bm25_score_distribution.png', dpi=300)\nplt.show()"),
        build_cell("markdown", "## 6. Save BM25 Index\n\nWe persist the index to the `models/` folder so it can be loaded instantly during inference."),
        build_cell("code", "searcher.save('../models/bm25.pkl')")
    ]
    
    # --- NOTEBOOK 3: Feature Engineering ---
    nb3_cells = [
        build_cell("markdown", "# Stage 3: Feature Engineering\n\nIn this stage, we generate lexical and semantic features for each query-document pair in our candidate pool. These features will enable our LambdaMART model to learn complex re-ranking rules.\n\n### Features computed:\n- **Lexical**: BM25 Score, TF-IDF cosine similarity, character/word lengths, term overlap count and ratio.\n- **Semantic**: Cosine similarity of dense embeddings generated by `all-MiniLM-L6-v2` SentenceTransformer."),
        build_cell("code", "import sys\nimport os\nsys.path.append(os.path.abspath('..'))\n\nimport pandas as pd\nfrom src.data_loader import DataLoader\nfrom src.bm25 import BM25Searcher\nfrom src.features import FeatureExtractor"),
        build_cell("markdown", "## 1. Load Data and Candidates\n\nLoad the processed queries and documents, and load the BM25 searcher to get candidates."),
        build_cell("code", "dl = DataLoader(data_dir='../data')\nqueries_df, documents_df, qrels_df = dl.load_processed_data()\n\nsearcher = BM25Searcher.load('../models/bm25.pkl')\ncandidate_pairs_df = searcher.retrieve_candidates_for_queries(queries_df, top_n=100)"),
        build_cell("markdown", "## 2. Extract Features\n\nWe instantiate the `FeatureExtractor` and generate both lexical and semantic similarity features for all query-document candidate pairs."),
        build_cell("code", "extractor = FeatureExtractor()\n# Fit TF-IDF on corpus texts first\nextractor.fit_tfidf(documents_df[\"doc_text\"].tolist())\n\n# Generate features (includes SentenceTransformer embedding computation)\nfeatures_df = extractor.generate_features(\n    pairs_df=candidate_pairs_df,\n    queries_df=queries_df,\n    documents_df=documents_df,\n    qrels_df=qrels_df,\n    is_training=True\n)"),
        build_cell("markdown", "## 3. Analyze Generated Features\n\nLet's check the shape and inspect the feature matrices."),
        build_cell("code", "print(f\"Feature matrix shape: {features_df.shape}\")\ndisplay(features_df.head())\n\nprint(\"\\nNull values check:\")\nprint(features_df.isnull().sum())"),
        build_cell("markdown", "### Correlate Features with Relevance Labels\n\nLet's examine how correlated our engineered features are with the actual relevance label. Highly correlated features are great signals for LambdaMART!"),
        build_cell("code", "import matplotlib.pyplot as plt\nimport seaborn as sns\n\n# Drop query_id/doc_id for correlation matrix\ncorr_cols = [c for c in features_df.columns if c not in ['query_id', 'doc_id']]\ncorr_matrix = features_df[corr_cols].corr()\n\nplt.figure(figsize=(10, 8))\nsns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)\nplt.title('Feature Correlation with Relevance Label', fontsize=14, fontweight='bold')\nplt.tight_layout()\nplt.savefig('../results/feature_correlation.png', dpi=300)\nplt.show()"),
        build_cell("markdown", "## 4. Save Features & Extractor State\n\nWe save the generated features as a compressed Parquet file for high-efficiency reading, and serialize the extractor state (containing the fitted TF-IDF vocabulary)."),
        build_cell("code", "# Save features to Parquet\nfeatures_path = '../data/features/query_doc_features.parquet'\nos.makedirs(os.path.dirname(features_path), exist_ok=True)\nfeatures_df.to_parquet(features_path, index=False)\nprint(f\"Saved feature vectors to {features_path}\")\n\n# Save extractor state\nextractor.save('../models/features.pkl')")
    ]
    
    # --- NOTEBOOK 4: LambdaMART Training ---
    nb4_cells = [
        build_cell("markdown", "# Stage 4: LambdaMART LTR Model Training\n\nThis notebook shows how to format LTR data grouped by queries, split them into Train/Val/Test sets without leakage, and train the LambdaMART model (`LGBMRanker` with `objective='lambdarank'`) using LightGBM. Finally, we analyze feature importances."),
        build_cell("code", "import sys\nimport os\nsys.path.append(os.path.abspath('..'))\n\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nfrom src.ranker import LambdaMARTRanker\n\nplt.rcParams['figure.figsize'] = (10, 6)"),
        build_cell("markdown", "## 1. Load Features\n\nRead the engineered query-document feature dataframe saved as Parquet."),
        build_cell("code", "features_df = pd.read_parquet('../data/features/query_doc_features.parquet')\nprint(f\"Loaded {len(features_df):,} query-document pairs.\")"),
        build_cell("markdown", "## 2. Train/Validation/Test Split\n\nWe instantiate the `LambdaMARTRanker` and split the queries into 70% Train, 15% Validation, and 15% Test. We split by unique `query_id` to prevent leaking query info between splits."),
        build_cell("code", "ranker = LambdaMARTRanker(model_dir='../models', results_dir='../results')\ntrain_df, val_df, test_df = ranker.split_queries(features_df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)"),
        build_cell("markdown", "## 3. Train LambdaMART Ranker\n\nWe specify the features and fit the LightGBM LambdaMART ranker using the `lambdarank` objective. We leverage early stopping on the validation set to prevent overfitting."),
        build_cell("code", "feature_cols = [\n    \"bm25_score\", \"tfidf_sim\", \"semantic_sim\",\n    \"query_len_chars\", \"query_len_words\",\n    \"doc_len_chars\", \"doc_len_words\",\n    \"term_overlap_count\", \"term_overlap_ratio\"\n]\n\nranker.train(train_df, val_df, feature_cols=feature_cols)"),
        build_cell("markdown", "## 4. Analyze Feature Importances\n\nLet's analyze which features contribute the most information gain in the decision trees. This will output a feature importance plot."),
        build_cell("code", "importance_df = ranker.plot_feature_importance(\"feature_importance.png\")\nprint(\"\\nFeature Importance Breakdown:\")\ndisplay(importance_df)"),
        build_cell("markdown", "## 5. Save the LambdaMART Model\n\nWe persist the LightGBM booster model to `models/lambdamart.txt`."),
        build_cell("code", "ranker.save_model(\"lambdamart.txt\")")
    ]
    
    # --- NOTEBOOK 5: Evaluation ---
    nb5_cells = [
        build_cell("markdown", "# Stage 5: Evaluation & Baseline Comparison\n\nIn this notebook, we evaluate our trained LambdaMART LTR model on the held-out test dataset, and compare its search ranking quality directly against the BM25 Lexical Baseline using NDCG@5, NDCG@10, Mean Average Precision (MAP), and Mean Reciprocal Rank (MRR)."),
        build_cell("code", "import sys\nimport os\nsys.path.append(os.path.abspath('..'))\n\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom src.ranker import LambdaMARTRanker\nfrom src.evaluate import RankEvaluator"),
        build_cell("markdown", "## 1. Load Test Data and Models\n\nWe load the features, perform the exact same split to get the test queries, and load our LambdaMART ranker booster model."),
        build_cell("code", "features_df = pd.read_parquet('../data/features/query_doc_features.parquet')\n\nranker = LambdaMARTRanker(model_dir='../models', results_dir='../results')\n_, _, test_df = ranker.split_queries(features_df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)\n\nfeature_cols = [\n    \"bm25_score\", \"tfidf_sim\", \"semantic_sim\",\n    \"query_len_chars\", \"query_len_words\",\n    \"doc_len_chars\", \"doc_len_words\",\n    \"term_overlap_count\", \"term_overlap_ratio\"\n]\n\nranker.load_model(\"lambdamart.txt\")"),
        build_cell("markdown", "## 2. Predict LTR Relevance Scores\n\nPredict scoring values for our candidate test query-document pairs."),
        build_cell("code", "test_predictions_df = ranker.predict(test_df, feature_cols=feature_cols)\ndisplay(test_predictions_df[['query_id', 'doc_id', 'bm25_score', 'semantic_sim', 'score', 'label']].head(10))"),
        build_cell("markdown", "## 3. Compute Metrics and Compare Models\n\nWe instantiate the `RankEvaluator` to compute performance metrics for both algorithms. It will print out a comparison table showing metric gains and save a visual comparison bar chart."),
        build_cell("code", "evaluator = RankEvaluator(results_dir='../results')\ncomparison_df = evaluator.compare_models(test_df, test_predictions_df)\n\n# Display the evaluation table\ndisplay(comparison_df)"),
        build_cell("markdown", "## 4. Visualizing Results\n\nLet's load the generated plot and display it here to review LTR performance improvement."),
        build_cell("code", "from IPython.display import Image\nImage(filename='../results/ranking_comparison.png')")
    ]
    
    # Create notebooks
    create_notebook(notebooks_dir / "01_data_loading.ipynb", nb1_cells)
    create_notebook(notebooks_dir / "02_bm25_retrieval.ipynb", nb2_cells)
    create_notebook(notebooks_dir / "03_feature_engineering.ipynb", nb3_cells)
    create_notebook(notebooks_dir / "04_lambdamart_training.ipynb", nb4_cells)
    create_notebook(notebooks_dir / "05_evaluation.ipynb", nb5_cells)
    
    print("All Jupyter Notebooks created successfully in notebooks/ directory!")

if __name__ == "__main__":
    main()
