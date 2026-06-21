import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# --- Metric Implementations ---

def dcg_at_k(r, k):
    """
    Discounted Cumulative Gain at k.
    r: Relevance scores of documents in rank order
    k: Number of results to consider
    """
    r = np.asarray(r, dtype=float)[:k]
    if r.size:
        return np.sum((2**r - 1) / np.log2(np.arange(2, r.size + 2)))
    return 0.0

def ndcg_at_k(r, k):
    """
    Normalized Discounted Cumulative Gain at k.
    r: Relevance scores of documents in rank order
    k: Number of results to consider
    """
    dcg_max = dcg_at_k(sorted(r, reverse=True), k)
    if not dcg_max:
        return 0.0
    return dcg_at_k(r, k) / dcg_max

def average_precision(r):
    """
    Average Precision (AP) for a single query.
    r: Relevance judgments in rank order (binary relevance: 1 for relevant, 0 for not)
    """
    r = np.asarray(r, dtype=float) > 0 # Convert to binary labels
    out = [np.mean(r[:i + 1]) for i in range(r.size) if r[i]]
    if not out:
        return 0.0
    return np.mean(out)

def reciprocal_rank(r):
    """
    Reciprocal Rank (RR) for a single query.
    r: Relevance judgments in rank order (binary relevance: 1 for relevant, 0 for not)
    """
    r = np.asarray(r, dtype=float) > 0
    indices = np.nonzero(r)[0]
    if indices.size:
        return 1.0 / (indices[0] + 1) # 1-indexed rank
    return 0.0

# --- Evaluation Engine ---

class RankEvaluator:
    """
    Evaluates and compares different ranking algorithms (e.g. BM25 vs LambdaMART)
    using information retrieval metrics (NDCG, MAP, MRR).
    """
    def __init__(self, results_dir="results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def evaluate_predictions(self, scored_df, score_column="score"):
        """
        Calculates NDCG@5, NDCG@10, MAP, and MRR for a scored DataFrame.
        scored_df should contain: query_id, doc_id, label, and the score_column
        """
        # Sort within each query group by score in descending order
        # If scores are identical, default order is used
        sorted_df = scored_df.sort_values(by=["query_id", score_column], ascending=[True, False]).copy()
        
        ndcgs_5 = []
        ndcgs_10 = []
        aps = []
        rrs = []
        
        for q_id, group in sorted_df.groupby("query_id"):
            labels = group["label"].tolist()
            
            # If all documents for this query have 0 relevance in test set, skip or evaluate (typically skip/0)
            if sum(labels) == 0:
                ndcgs_5.append(0.0)
                ndcgs_10.append(0.0)
                aps.append(0.0)
                rrs.append(0.0)
                continue
                
            ndcgs_5.append(ndcg_at_k(labels, 5))
            ndcgs_10.append(ndcg_at_k(labels, 10))
            aps.append(average_precision(labels))
            rrs.append(reciprocal_rank(labels))
            
        return {
            "NDCG@5": float(np.mean(ndcgs_5)),
            "NDCG@10": float(np.mean(ndcgs_10)),
            "MAP": float(np.mean(aps)),
            "MRR": float(np.mean(rrs))
        }

    def compare_models(self, test_df, ltr_predictions_df, save_filename="ranking_comparison.png"):
        """
        Compares BM25 baseline vs. LambdaMART LTR.
        test_df: Contains 'bm25_score'
        ltr_predictions_df: Contains LightGBM predicted 'score'
        """
        print("Evaluating BM25 Baseline...")
        bm25_metrics = self.evaluate_predictions(test_df, score_column="bm25_score")
        
        print("Evaluating LambdaMART LTR...")
        ltr_metrics = self.evaluate_predictions(ltr_predictions_df, score_column="score")
        
        # Build comparison table
        comparison_records = []
        for metric in ["NDCG@5", "NDCG@10", "MAP", "MRR"]:
            val_bm25 = bm25_metrics[metric]
            val_ltr = ltr_metrics[metric]
            pct_improvement = ((val_ltr - val_bm25) / val_bm25 * 100) if val_bm25 > 0 else 0.0
            comparison_records.append({
                "Metric": metric,
                "BM25 Baseline": val_bm25,
                "LambdaMART LTR": val_ltr,
                "Improvement (%)": pct_improvement
            })
            
        comparison_df = pd.DataFrame(comparison_records)
        print("\n=== Ranking Performance Comparison ===")
        print(comparison_df.to_string(index=False, formatters={
            "BM25 Baseline": "{:.4f}".format,
            "LambdaMART LTR": "{:.4f}".format,
            "Improvement (%)": "{:+.2f}%".format
        }))
        
        # Save comparison results to CSV
        csv_path = self.results_dir / "evaluation_report.csv"
        comparison_df.to_csv(csv_path, index=False)
        print(f"\nSaved CSV evaluation report to {csv_path}")
        
        # Plot comparison chart
        self._plot_comparison(comparison_df, save_filename)
        
        return comparison_df

    def _plot_comparison(self, comparison_df, filename):
        # Melt the DataFrame for seaborn plotting
        plot_df = pd.melt(
            comparison_df, 
            id_vars=["Metric"], 
            value_vars=["BM25 Baseline", "LambdaMART LTR"],
            var_name="Model", 
            value_name="Score"
        )
        
        plt.figure(figsize=(10, 6))
        sns.set_theme(style="whitegrid")
        ax = sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", palette=["#34495e", "#2ecc71"])
        
        plt.title("Search Ranking System Evaluation: BM25 vs. LambdaMART", fontsize=14, fontweight="bold", pad=15)
        plt.xlabel("Metric", fontsize=12, labelpad=10)
        plt.ylabel("Value", fontsize=12, labelpad=10)
        plt.ylim(0, 1.05)
        
        # Add labels on top of bars
        for p in ax.patches:
            height = p.get_height()
            if height > 0:
                ax.annotate(f"{height:.3f}",
                            (p.get_x() + p.get_width() / 2., height),
                            ha='center', va='center',
                            xytext=(0, 9),
                            textcoords='offset points',
                            fontsize=10, fontweight="bold")
                            
        plt.tight_layout()
        save_path = self.results_dir / filename
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Saved evaluation comparison plot to {save_path}")

if __name__ == "__main__":
    # Test evaluation functions
    r = [2, 0, 1, 0, 0] # Rank labels
    print("DCG@5:", dcg_at_k(r, 5))
    print("NDCG@5:", ndcg_at_k(r, 5))
    print("AP:", average_precision([1, 0, 1]))
    print("RR:", reciprocal_rank([0, 0, 1]))
