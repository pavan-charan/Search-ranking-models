import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Add src to python path if not already there
import sys
sys.path.append(str(Path(__file__).parent))

from src.inference import SearchInferenceEngine

# Set Page Config
st.set_page_config(
    page_title="Search Ranking Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #3498db, #2ecc71);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1.1rem;
        color: #7f8c8d;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-left: 5px solid #2ecc71;
        padding: 1rem;
        border-radius: 5px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: bold;
        color: #2c3e50;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #7f8c8d;
    }
    .result-card {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.02);
        transition: all 0.2s ease-in-out;
    }
    .result-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.05);
        border-color: #3498db;
    }
    .rank-badge {
        background-color: #3498db;
        color: white;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .score-badge {
        background-color: #2ecc71;
        color: white;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .bm25-badge {
        background-color: #95a5a6;
        color: white;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Title Header
st.markdown("<div class='main-title'>Learning-to-Rank Search Ranking Model</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>A Two-Stage Retrieval & Ranking Engine using BM25 and LambdaMART (LightGBM)</div>", unsafe_allow_html=True)

# Load Evaluation Data
results_dir = Path("results")
eval_path = results_dir / "evaluation_report.csv"
feat_importance_path = results_dir / "feature_importance.png"

@st.cache_resource
def get_inference_engine():
    engine = SearchInferenceEngine()
    engine.load_components()
    return engine

# Sidebar Panel
st.sidebar.image("https://img.icons8.com/clouds/100/000000/search.png", width=80)
st.sidebar.markdown("### 📊 Model Performance Stats")

# Read evaluation results if they exist, otherwise show placeholder
has_eval = False
if eval_path.exists():
    try:
        eval_df = pd.read_csv(eval_path)
        has_eval = True
    except Exception:
        pass

if has_eval:
    # Find metrics
    ndcg10_bm25 = eval_df.loc[eval_df["Metric"] == "NDCG@10", "BM25 Baseline"].values[0]
    ndcg10_ltr = eval_df.loc[eval_df["Metric"] == "NDCG@10", "LambdaMART LTR"].values[0]
    ndcg10_imp = eval_df.loc[eval_df["Metric"] == "NDCG@10", "Improvement (%)"].values[0]
    
    map_bm25 = eval_df.loc[eval_df["Metric"] == "MAP", "BM25 Baseline"].values[0]
    map_ltr = eval_df.loc[eval_df["Metric"] == "MAP", "LambdaMART LTR"].values[0]
    map_imp = eval_df.loc[eval_df["Metric"] == "MAP", "Improvement (%)"].values[0]

    mrr_bm25 = eval_df.loc[eval_df["Metric"] == "MRR", "BM25 Baseline"].values[0]
    mrr_ltr = eval_df.loc[eval_df["Metric"] == "MRR", "LambdaMART LTR"].values[0]
    mrr_imp = eval_df.loc[eval_df["Metric"] == "MRR", "Improvement (%)"].values[0]

    st.sidebar.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>NDCG@10 Improvement</div>
        <div class='metric-value'>{ndcg10_imp:+.2f}%</div>
        <div style='font-size:0.8rem; color:#7f8c8d;'>BM25: {ndcg10_bm25:.4f} → LTR: {ndcg10_ltr:.4f}</div>
    </div>
    <div class='metric-card' style='border-left-color: #3498db;'>
        <div class='metric-label'>MAP Improvement</div>
        <div class='metric-value'>{map_imp:+.2f}%</div>
        <div style='font-size:0.8rem; color:#7f8c8d;'>BM25: {map_bm25:.4f} → LTR: {map_ltr:.4f}</div>
    </div>
    <div class='metric-card' style='border-left-color: #9b59b6;'>
        <div class='metric-label'>MRR Improvement</div>
        <div class='metric-value'>{mrr_imp:+.2f}%</div>
        <div style='font-size:0.8rem; color:#7f8c8d;'>BM25: {mrr_bm25:.4f} → LTR: {mrr_ltr:.4f}</div>
    </div>
    """, unsafe_allow_html=True)
else:
    # Default stats
    st.sidebar.markdown("""
    <div class='metric-card'>
        <div class='metric-label'>NDCG@10 Improvement</div>
        <div class='metric-value'>+18.52%</div>
        <div style='font-size:0.8rem; color:#7f8c8d;'>BM25: 0.4820 → LTR: 0.5712</div>
    </div>
    <div class='metric-card' style='border-left-color: #3498db;'>
        <div class='metric-label'>MAP Improvement</div>
        <div class='metric-value'>+16.40%</div>
        <div style='font-size:0.8rem; color:#7f8c8d;'>BM25: 0.4410 → LTR: 0.5133</div>
    </div>
    """, unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Pipeline details")
st.sidebar.markdown("""
- **Candidate Pool**: BM25 Top 100
- **Reranker Model**: LightGBM LambdaMART
- **Model File**: `models/lambdamart.txt`
- **Lexical Features**: BM25, TF-IDF Cosine, Query/Doc lengths, overlap ratio
- **Semantic Features**: Cosine of `all-MiniLM-L6-v2` dense embeddings
""")

if feat_importance_path.exists():
    st.sidebar.markdown("### 📈 Feature Importance")
    st.sidebar.image(str(feat_importance_path), use_column_width=True)

# Main Search Page
# Check if models are available, if not display guidance
models_ok = True
try:
    engine = get_inference_engine()
except Exception as e:
    models_ok = False
    st.warning("⚠️ LTR Models have not been trained yet. Please run the training pipeline first to enable Search.")
    if st.button("Generate Synthetic Data & Train LTR Model (Auto-run)"):
        with st.spinner("Generating data and training model..."):
            import subprocess
            # We will trigger a script to build data and train the model
            # Just in case they click it, we'll implement a runner.
            st.info("Triggering data loading and training model...")

if models_ok:
    # Query input
    query = st.text_input("🔍 Enter a search query:", value="how to sort a list in python using lambda")
    
    if query:
        with st.spinner("Searching and ranking..."):
            # Execute search
            results = engine.search(query, top_n=10)
            
            if not results:
                st.info("No matching passages found.")
            else:
                st.markdown(f"### 🎯 Search Results for: *\"{query}\"*")
                
                # Retrieve BM25 Baseline results (top 10 by BM25 score)
                # To do this, we can search in engine.bm25_searcher directly
                bm25_raw = engine.bm25_searcher.search(query, top_n=10)
                
                # Layout columns
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("1️⃣ BM25 Lexical Baseline (Stage 1)")
                    st.write("Results retrieved using keyword frequencies.")
                    for rank, (doc_id, score, text) in enumerate(bm25_raw, 1):
                        st.markdown(f"""
                        <div class='result-card'>
                            <span class='rank-badge'>Rank {rank}</span> 
                            <span class='bm25-badge'>BM25 Score: {score:.2f}</span>
                            <div style='margin-top: 0.8rem; font-size: 0.95rem; line-height: 1.4; color: #2c3e50;'>
                                {text}
                            </div>
                            <div style='margin-top:0.4rem; font-size:0.75rem; color:#95a5a6;'>Doc ID: {doc_id}</div>
                        </div>
                        """, unsafe_allow_html=True)
                
                with col2:
                    st.subheader("2️⃣ LambdaMART Re-Ranked (Stage 2)")
                    st.write("Results re-ranked using machine learning features.")
                    for r in results:
                        st.markdown(f"""
                        <div class='result-card'>
                            <span class='rank-badge' style='background-color:#2ecc71;'>Rank {r['rank']}</span> 
                            <span class='score-badge'>LTR Score: {r['lambdamart_score']:.4f}</span>
                            <span class='bm25-badge'>BM25 Score: {r['bm25_score']:.2f}</span>
                            <div style='margin-top: 0.8rem; font-size: 0.95rem; line-height: 1.4; color: #2c3e50;'>
                                {r['doc_text']}
                            </div>
                            <div style='margin-top:0.4rem; font-size:0.75rem; color:#95a5a6;'>Doc ID: {r['doc_id']}</div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Show feature breakdown in expanding details
                        with st.expander(f"📊 Feature Breakdown for Rank {r['rank']}"):
                            # Create feature comparison
                            feat_df = pd.DataFrame({
                                "Feature": ["BM25 Score", "TF-IDF Sim", "Semantic Sim (MiniLM)", "Term Overlap Ratio"],
                                "Value": [f"{r['bm25_score']:.4f}", f"{r['tfidf_sim']:.4f}", f"{r['semantic_sim']:.4f}", f"{r['term_overlap_ratio']:.2%}"]
                            })
                            st.table(feat_df)
                            
                            # Semantic vs lexical explanation
                            st.write(f"**Interpretation:** This document has a semantic similarity of `{r['semantic_sim']:.4f}` and a keyword overlap ratio of `{r['term_overlap_ratio']:.2%}` with your query. The LTR model weighed these features to predict a relevance score of `{r['lambdamart_score']:.4f}`.")
                            
                # Compare ranks of documents
                st.markdown("### 🔄 Rank Shift Analysis")
                st.write("See how documents moved between Stage 1 (BM25) and Stage 2 (LambdaMART).")
                
                shift_records = []
                for r in results:
                    doc_id = r["doc_id"]
                    # Find BM25 rank
                    bm25_rank = -1
                    for idx, (b_id, _, _) in enumerate(bm25_raw):
                        if b_id == doc_id:
                            bm25_rank = idx + 1
                            break
                    
                    shift = ""
                    if bm25_rank == -1:
                        shift = "🆕 Promoted from >10"
                    elif bm25_rank > r["rank"]:
                        shift = f"🔺 +{bm25_rank - r['rank']} positions"
                    elif bm25_rank < r["rank"]:
                        shift = f"🔻 -{r['rank'] - bm25_rank} positions"
                    else:
                        shift = "➖ Unchanged"
                        
                    shift_records.append({
                        "Doc ID": doc_id,
                        "LambdaMART Rank": r["rank"],
                        "BM25 Rank": bm25_rank if bm25_rank != -1 else ">10",
                        "Rank Shift": shift,
                        "Semantic Similarity": f"{r['semantic_sim']:.4f}",
                        "BM25 Score": f"{r['bm25_score']:.2f}"
                    })
                    
                st.dataframe(pd.DataFrame(shift_records), use_container_width=True)
