import os
import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

class LambdaMARTRanker:
    """
    Handles LambdaMART model training, evaluation preparation, 
    and feature importance analysis using LightGBM.
    """
    def __init__(self, model_dir="models", results_dir="results"):
        self.model_dir = Path(model_dir)
        self.results_dir = Path(results_dir)
        
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.feature_names = []

    def split_queries(self, features_df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_seed=42):
        """
        Splits features_df by query_id to avoid data leakage.
        Returns train_df, val_df, test_df.
        """
        print("Splitting queries into Train/Val/Test...")
        unique_queries = features_df["query_id"].unique()
        
        # Shuffle queries
        np.random.seed(random_seed)
        np.random.shuffle(unique_queries)
        
        total_queries = len(unique_queries)
        train_end = int(total_queries * train_ratio)
        val_end = train_end + int(total_queries * val_ratio)
        
        train_queries = set(unique_queries[:train_end])
        val_queries = set(unique_queries[train_end:val_end])
        test_queries = set(unique_queries[val_end:])
        
        train_df = features_df[features_df["query_id"].isin(train_queries)].copy()
        val_df = features_df[features_df["query_id"].isin(val_queries)].copy()
        test_df = features_df[features_df["query_id"].isin(test_queries)].copy()
        
        print(f"Split Summary:")
        print(f"- Train: {len(train_queries)} queries, {len(train_df)} rows")
        print(f"- Val: {len(val_queries)} queries, {len(val_df)} rows")
        print(f"- Test: {len(test_queries)} queries, {len(test_df)} rows")
        
        return train_df, val_df, test_df

    def _prepare_lgb_data(self, df, feature_cols):
        """
        Sorts the DataFrame by query_id and extracts features, labels, and groups.
        LightGBM requires groups of contiguous query-document pairs.
        """
        # LightGBM needs rows sorted by query_id
        df_sorted = df.sort_values(by="query_id").reset_index(drop=True)
        
        X = df_sorted[feature_cols]
        y = df_sorted["label"]
        
        # Calculate group sizes (number of candidate docs per query)
        groups = df_sorted.groupby("query_id").size().values
        
        return X, y, groups, df_sorted

    def train(self, train_df, val_df, feature_cols, params=None):
        """
        Trains a LightGBM LambdaRank model.
        """
        self.feature_names = feature_cols
        print("Preparing LightGBM datasets (sorting by query_id)...")
        
        X_train, y_train, group_train, _ = self._prepare_lgb_data(train_df, feature_cols)
        X_val, y_val, group_val, _ = self._prepare_lgb_data(val_df, feature_cols)
        
        default_params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [10],
            "n_estimators": 200,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "random_state": 42,
            "verbose": -1
        }
        if params:
            default_params.update(params)
            
        print("Initializing LGBMRanker...")
        self.model = lgb.LGBMRanker(**default_params)
        
        print("Starting training...")
        self.model.fit(
            X_train,
            y_train,
            group=group_train,
            eval_set=[(X_val, y_val)],
            eval_group=[group_val],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=True)]
        )
        print("LambdaMART training completed.")

    def predict(self, test_df, feature_cols):
        """
        Predicts relevance scores for test_df.
        Returns a copy of the dataframe with a 'score' column.
        """
        if self.model is None:
            raise ValueError("Model is not trained or loaded. Call train() or load() first.")
            
        X, y, groups, df_sorted = self._prepare_lgb_data(test_df, feature_cols)
        
        scores = self.model.predict(X)
        df_sorted["score"] = scores
        
        return df_sorted

    def save_model(self, filename="lambdamart.txt"):
        """Saves the trained model to file."""
        if self.model is None:
            raise ValueError("Model is not trained. Cannot save.")
        filepath = self.model_dir / filename
        self.model.booster_.save_model(str(filepath))
        print(f"Saved LambdaMART model booster to {filepath}")

    def load_model(self, filename="lambdamart.txt"):
        """Loads a model booster from file."""
        filepath = self.model_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        self.model = lgb.Booster(model_file=str(filepath))
        print(f"Loaded LambdaMART model booster from {filepath}")

    def plot_feature_importance(self, save_filename="feature_importance.png"):
        """Plots and saves feature importance."""
        if self.model is None:
            raise ValueError("Model is not trained. Cannot plot feature importance.")
            
        # Depending on whether model is LGBMRanker or Booster, get importance
        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
        else:
            importances = self.model.feature_importance(importance_type="gain")
            
        # Create DataFrame
        importance_df = pd.DataFrame({
            "Feature": self.feature_names,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(data=importance_df, x="Importance", y="Feature", palette="viridis")
        plt.title("LambdaMART Feature Importance (Information Gain)")
        plt.xlabel("Importance Score")
        plt.ylabel("Features")
        plt.tight_layout()
        
        save_path = self.results_dir / save_filename
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Feature importance plot saved to {save_path}")
        
        return importance_df

if __name__ == "__main__":
    # Tiny test
    train_df = pd.DataFrame({
        "query_id": [1, 1, 2, 2],
        "doc_id": [101, 102, 103, 104],
        "feature_1": [0.5, 0.2, 0.9, 0.1],
        "feature_2": [1.2, 0.5, 2.1, 0.4],
        "label": [1, 0, 1, 0]
    })
    
    ranker = LambdaMARTRanker()
    ranker.train(train_df, train_df, ["feature_1", "feature_2"])
    ranker.save_model("test_model.txt")
    print("Done")
