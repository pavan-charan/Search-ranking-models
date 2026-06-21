import os
import urllib.request
import tarfile
import pandas as pd
import numpy as np
from pathlib import Path
import random
from tqdm import tqdm

class DataLoader:
    """
    Handles data loading, downloading, sub-sampling, and synthetic data generation
    for the MS MARCO Passage Ranking LTR system.
    """
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        # Ensure directories exist
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # MS MARCO URLs
        self.urls = {
            "queries": "https://msmarco.blob.core.windows.net/msmarcoranking/queries.tar.gz",
            "collection": "https://msmarco.blob.core.windows.net/msmarcoranking/collection.tar.gz",
            "qrels": "https://msmarco.blob.core.windows.net/msmarcoranking/qrels.train.tsv"
        }

    def download_msmarco(self):
        """Downloads the required MS MARCO dataset files if they do not exist."""
        print("Checking/Downloading MS MARCO dataset files...")
        
        # Download qrels (tsv directly)
        qrels_path = self.raw_dir / "qrels.train.tsv"
        if not qrels_path.exists():
            print(f"Downloading qrels from {self.urls['qrels']}...")
            urllib.request.urlretrieve(self.urls['qrels'], qrels_path)
            print("Downloaded qrels.train.tsv")
        else:
            print("qrels.train.tsv already exists.")

        # Download and extract queries
        queries_tar = self.raw_dir / "queries.tar.gz"
        queries_tsv = self.raw_dir / "queries.train.tsv" # MS MARCO extracts to queries.train.tsv
        if not queries_tsv.exists():
            if not queries_tar.exists():
                print(f"Downloading queries from {self.urls['queries']}...")
                urllib.request.urlretrieve(self.urls['queries'], queries_tar)
            print("Extracting queries...")
            with tarfile.open(queries_tar, "r:gz") as tar:
                tar.extractall(path=self.raw_dir)
            print("Extracted queries.train.tsv")
        else:
            print("queries.train.tsv already exists.")

        # Download and extract collection (Passages)
        collection_tar = self.raw_dir / "collection.tar.gz"
        collection_tsv = self.raw_dir / "collection.tsv"
        if not collection_tsv.exists():
            if not collection_tar.exists():
                print(f"Downloading collection (large file: ~1GB) from {self.urls['collection']}...")
                print("This might take a while depending on your network connection...")
                # Download with progress bar
                self._download_with_progress(self.urls['collection'], collection_tar)
            print("Extracting collection...")
            with tarfile.open(collection_tar, "r:gz") as tar:
                tar.extractall(path=self.raw_dir)
            print("Extracted collection.tsv")
        else:
            print("collection.tsv already exists.")

    def _download_with_progress(self, url, filename):
        class DownloadProgressBar(tqdm):
            def update_to(self, b=1, bsize=1, tsize=None):
                if tsize is not None:
                    self.total = tsize
                self.update(b * bsize - self.n)
        
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=url.split('/')[-1]) as t:
            urllib.request.urlretrieve(url, filename=filename, reporthook=t.update_to)

    def load_msmarco_subset(self, num_queries=500, num_docs=20000):
        """
        Creates and returns a coherent subset of MS MARCO where:
        1. We sample 'num_queries' queries.
        2. We find their relevant documents (positive cases) in the qrels.
        3. We add these relevant documents to our passage pool.
        4. We fill the pool with random documents from collection.tsv up to 'num_docs'.
        5. This guarantees that each sampled query has its ground truth positive doc in the collection!
        """
        qrels_path = self.raw_dir / "qrels.train.tsv"
        queries_path = self.raw_dir / "queries.train.tsv"
        collection_path = self.raw_dir / "collection.tsv"

        if not (qrels_path.exists() and queries_path.exists() and collection_path.exists()):
            raise FileNotFoundError(
                "MS MARCO files not found. Call download_msmarco() first or generate_synthetic_data() instead."
            )

        print("Loading MS MARCO files and creating subset...")
        
        # 1. Load qrels
        print("Reading qrels...")
        qrels_df = pd.read_csv(qrels_path, sep="\t", names=["query_id", "ignored", "doc_id", "relevance"])
        # Relevance is typically 1 in MS MARCO train set, keep query_id and doc_id
        qrels_df = qrels_df.drop(columns=["ignored"])
        
        # Filter queries that actually have positive labels
        queries_with_rel = qrels_df["query_id"].unique()
        sampled_queries = np.random.choice(queries_with_rel, size=min(num_queries, len(queries_with_rel)), replace=False)
        
        # Filter qrels to only our sampled queries
        qrels_subset = qrels_df[qrels_df["query_id"].isin(sampled_queries)].copy()
        
        # 2. Find all positive doc_ids for these queries
        positive_doc_ids = set(qrels_subset["doc_id"].unique())
        print(f"Sampled {len(sampled_queries)} queries with {len(positive_doc_ids)} positive passages.")

        # 3. Load only relevant queries text
        print("Reading queries text...")
        queries_text_df = pd.read_csv(queries_path, sep="\t", names=["query_id", "query_text"])
        queries_subset_text = queries_text_df[queries_text_df["query_id"].isin(sampled_queries)].dropna()
        
        # Ensure we filter queries to only those that exist in our text file
        valid_query_ids = set(queries_subset_text["query_id"])
        qrels_subset = qrels_subset[qrels_subset["query_id"].isin(valid_query_ids)]
        positive_doc_ids = set(qrels_subset["doc_id"].unique())
        
        # 4. Load documents
        print("Streaming collection to build subset...")
        # Since collection.tsv is very large, we read it line-by-line or in chunks to avoid OOM
        sampled_docs = []
        positive_docs_loaded = {}
        
        # We need to collect positive docs and random docs
        all_doc_ids_to_load = positive_doc_ids.copy()
        
        # Let's stream and collect all positive docs first, and count total docs to sample random ones
        random_doc_candidates = []
        
        with open(collection_path, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc="Scanning collection"):
                parts = line.strip().split("\t")
                if len(parts) != 2:
                    continue
                d_id = int(parts[0])
                d_text = parts[1]
                
                if d_id in all_doc_ids_to_load:
                    positive_docs_loaded[d_id] = d_text
                else:
                    # Keep track of document IDs for random sampling later (limit pool size to 200k to save memory)
                    if len(random_doc_candidates) < 200000:
                        random_doc_candidates.append((d_id, d_text))
                    elif random.random() < 0.1: # reservoir sampling-like
                        idx = random.randint(0, len(random_doc_candidates) - 1)
                        random_doc_candidates[idx] = (d_id, d_text)

        # Build final document pool
        docs_pool = [{"doc_id": k, "doc_text": v} for k, v in positive_docs_loaded.items()]
        
        # Fill up with random documents
        needed_random = max(0, num_docs - len(docs_pool))
        if needed_random > 0 and len(random_doc_candidates) > 0:
            random_sample = random.sample(random_doc_candidates, min(needed_random, len(random_doc_candidates)))
            for d_id, d_text in random_sample:
                docs_pool.append({"doc_id": d_id, "doc_text": d_text})
        
        documents_df = pd.DataFrame(docs_pool)
        
        # Remove any duplicates or missing rows
        documents_df = documents_df.drop_duplicates(subset=["doc_id"]).dropna()
        queries_subset_text = queries_subset_text.drop_duplicates(subset=["query_id"]).dropna()
        
        print(f"Created subset: {len(queries_subset_text)} queries, {len(documents_df)} documents, {len(qrels_subset)} qrels.")
        
        # Save processed files
        queries_subset_text.to_csv(self.processed_dir / "queries.csv", index=False)
        documents_df.to_csv(self.processed_dir / "documents.csv", index=False)
        qrels_subset.to_csv(self.processed_dir / "qrels.csv", index=False)
        
        return queries_subset_text, documents_df, qrels_subset

    def generate_synthetic_data(self, num_queries=300, num_docs=3000):
        """
        Generates highly realistic synthetic data for testing the search engine end-to-end.
        Includes predefined technology topics, queries, and matching documents.
        """
        print("Generating realistic synthetic search ranking dataset...")
        
        topics = {
            "python": {
                "keywords": ["python", "list", "sort", "lambda", "dictionary", "decorators", "comprehension", "yield", "generator"],
                "queries": [
                    "how to sort a list in python using lambda",
                    "what is a generator and yield in python",
                    "python decorator function tutorial",
                    "dictionary comprehension syntax in python"
                ],
                "docs": [
                    "To sort a list in Python, you can use the sort() method or the sorted() function. A custom sorting key can be provided via a lambda function, for example: sorted(my_list, key=lambda x: x['age']).",
                    "Python generators are a simple tool for creating iterators. They are written like regular functions but use the yield statement whenever they want to return data, suspending their state and resuming later.",
                    "Decorators in Python are a design pattern that allows you to modify the behavior of a function or class. They wrap another function, extending its behavior without permanently modifying it.",
                    "Dictionary comprehensions provide a concise way to create dictionaries in Python. The syntax is {key_expr: value_expr for item in iterable}, which is clean and efficient.",
                    "Python lists are mutable sequences used to store collections of items. You can append, pop, sort, and slice lists using standard operators.",
                    "Memory management in Python is handled by the private heap space. The Python memory manager handles delegation of space, garbage collection, and reference counting."
                ]
            },
            "machine_learning": {
                "keywords": ["machine learning", "supervised", "regression", "classification", "overfitting", "random forest", "gradient boosting", "features", "dataset"],
                "queries": [
                    "supervised vs unsupervised machine learning",
                    "how to prevent overfitting in machine learning models",
                    "what is gradient boosting and random forest",
                    "difference between regression and classification"
                ],
                "docs": [
                    "Supervised learning uses labeled training data to learn mapping from inputs to outputs, while unsupervised learning finds hidden structures or patterns in unlabeled data, like clustering.",
                    "Overfitting occurs when a machine learning model learns the noise in the training data rather than the underlying pattern. It can be prevented using regularization, cross-validation, pruning, or dropout.",
                    "Random Forest is an ensemble learning method that fits multiple decision trees on dataset subsets and averages their predictions. Gradient Boosting trains trees sequentially, where each tree corrects errors of the prior tree.",
                    "In machine learning, regression predicts a continuous numeric output (like house prices), whereas classification predicts a discrete categorical label (like spam or not spam).",
                    "Feature engineering is the process of using domain knowledge to extract features from raw data, which helps improve the performance of machine learning algorithms.",
                    "Cross-validation is a resampling procedure used to evaluate machine learning models on a limited data sample, commonly using k-fold partitioning."
                ]
            },
            "sql_databases": {
                "keywords": ["sql", "database", "join", "index", "primary key", "foreign key", "query", "select", "nosql", "acid"],
                "queries": [
                    "difference between inner join and left join in sql",
                    "why do we use database indexes and primary keys",
                    "what are acid properties in relational databases",
                    "nosql vs sql database comparison"
                ],
                "docs": [
                    "An INNER JOIN in SQL returns records that have matching values in both tables. A LEFT JOIN returns all records from the left table, and the matched records from the right table, filling nulls if no match exists.",
                    "A database index is a data structure that improves the speed of data retrieval operations. A primary key uniquely identifies each record in a table, and databases automatically index primary keys.",
                    "ACID stands for Atomicity, Consistency, Isolation, and Durability. These properties guarantee that database transactions are processed reliably and maintain data integrity even during failures.",
                    "SQL relational databases are table-based and use structured query language, making them great for complex queries. NoSQL databases are document, key-value, or graph-based, offering horizontal scalability and flexible schemas.",
                    "A foreign key is a column or group of columns in a relational database table that provides a link between data in two tables, enforcing referential integrity.",
                    "Database normalization is the process of organizing columns and tables in a database to reduce data redundancy and improve data integrity."
                ]
            },
            "web_development": {
                "keywords": ["html", "css", "javascript", "react", "api", "rest", "http", "dom", "frontend", "backend", "framework"],
                "queries": [
                    "what is react state and props",
                    "rest api design principles and http methods",
                    "difference between client-side and server-side rendering",
                    "how does virtual dom work in react framework"
                ],
                "docs": [
                    "In React, state represents the local state of a component that can change over time, whereas props are read-only inputs passed from a parent component to child components to configure them.",
                    "REST APIs are designed around resources identified by URIs. They use standard HTTP methods: GET to retrieve, POST to create, PUT to update, and DELETE to remove resources, keeping requests stateless.",
                    "Client-side rendering (CSR) renders content in the user's browser using JavaScript, while server-side rendering (SSR) generates full HTML on the server for each request, improving SEO and initial load speed.",
                    "React's Virtual DOM is a lightweight programming concept where an ideal virtual representation of the user interface is kept in memory and synced with the real DOM by a library like ReactDOM via reconciliation.",
                    "CSS Grid Layout and Flexbox are modern CSS layouts. Grid is two-dimensional (columns and rows), while Flexbox is one-dimensional (either columns or rows), ideal for aligning content.",
                    "JavaScript is a lightweight, interpreted programming language with first-class functions, most well-known as the scripting language for Web pages, supporting dynamic content."
                ]
            },
            "git_version_control": {
                "keywords": ["git", "repository", "commit", "branch", "merge", "conflict", "rebase", "clone", "push", "pull"],
                "queries": [
                    "how to resolve git merge conflicts in a branch",
                    "difference between git merge and git rebase",
                    "what is git commit and git push command",
                    "how to undo last commit in git repository"
                ],
                "docs": [
                    "Git merge conflicts occur when changes are made to the same line of a file in different branches. You resolve conflicts by opening the files, editing the conflict markers (<<<<, ====, >>>>), staging, and committing.",
                    "Git merge combines two branches by creating a new merge commit, preserving complete history. Git rebase moves or combines a sequence of commits to a new base commit, creating a clean linear project history.",
                    "A git commit captures a snapshot of the staged changes in your local repository. A git push uploads these local commits to a remote repository (like GitHub) to share them with collaborators.",
                    "To undo the last commit in Git while keeping your changes in the working directory, use the command 'git reset --soft HEAD~1'. To discard changes completely, use 'git reset --hard HEAD~1'.",
                    "Git is a distributed version control system designed to handle everything from small to very large projects with speed and efficiency.",
                    "A Git branch is essentially a lightweight, movable pointer to one of your commits, allowing team members to work on features in parallel."
                ]
            }
        }
        
        # Build raw tables
        queries_list = []
        docs_list = []
        qrels_list = []
        
        query_id_counter = 1
        doc_id_counter = 1
        
        # To make a larger pool, we will duplicate and shuffle documents, and generate some filler docs
        filler_topics = [
            "Cooking recipes: to make chocolate chip cookies, preheat oven to 375 degrees, cream butter and sugar, add chocolate chips, and bake for 10 minutes.",
            "Hiking guide: when packing for a multi-day hike, ensure you have water filters, navigation tools, first-aid kits, and proper layering clothes.",
            "Space exploration: NASA's Artemis program aims to land the first woman and next man on the Moon, using the Space Launch System and Orion spacecraft.",
            "Healthy habits: drinking enough water, sleeping 8 hours, exercising daily, and eating vegetables are fundamental for physical and mental health.",
            "History of flight: the Wright brothers made the first controlled, sustained flight of a powered, heavier-than-air aircraft in 1903 in Kitty Hawk.",
            "Financial budgeting: saving 20% of your income, investing in index funds, and keeping expenses below earnings is a simple strategy for financial independence.",
            "Gardening tips: tomatoes need at least 6 hours of direct sunlight, consistent watering, and nutrient-rich soil to yield juicy fruits.",
            "Learning guitar: start with basic open chords like G, C, D, and Em, practice strumming patterns, and build finger strength through scales."
        ]
        
        # Add filler docs to doc pool
        all_docs = []
        for text in filler_topics:
            all_docs.append((doc_id_counter, text))
            doc_id_counter += 1
            
        topic_doc_map = {} # Maps topic to doc_ids
        
        for topic_name, topic_data in topics.items():
            topic_doc_map[topic_name] = []
            
            # Create documents for this topic
            for doc_text in topic_data["docs"]:
                d_id = doc_id_counter
                all_docs.append((d_id, doc_text))
                topic_doc_map[topic_name].append(d_id)
                doc_id_counter += 1
                
            # Create queries for this topic
            for q_text in topic_data["queries"]:
                q_id = query_id_counter
                queries_list.append({"query_id": q_id, "query_text": q_text})
                
                # Link relevant documents (queries under a topic are relevant to documents in the same topic)
                # Assign Relevance = 2 for exact topic docs, and Relevance = 1 for some overlap, 0 for others
                for d_idx, d_id in enumerate(topic_doc_map[topic_name]):
                    # Make some docs highly relevant, some partially
                    relevance = 2 if d_idx < 2 else 1
                    qrels_list.append({"query_id": q_id, "doc_id": d_id, "relevance": relevance})
                
                query_id_counter += 1
                
        # Expand corpus to match requested size using synthetic variations or noise
        current_docs_count = len(all_docs)
        extra_needed = num_docs - current_docs_count
        
        # Create randomized documents
        vocab = []
        for t in topics.values():
            vocab.extend(t["keywords"])
            
        for _ in range(extra_needed):
            # Generate a random sentence from vocabulary and filler words
            random_keywords = random.sample(vocab, min(3, len(vocab)))
            sentence = f"This document talks about {random_keywords[0]} and {random_keywords[1]} with some details on {random_keywords[2]}."
            all_docs.append((doc_id_counter, sentence))
            doc_id_counter += 1

        # Also generate some extra queries and query-doc relations to expand
        extra_queries_needed = num_queries - len(queries_list)
        for _ in range(extra_queries_needed):
            q_id = query_id_counter
            # Pick a random topic and generate a variation query
            topic_name = random.choice(list(topics.keys()))
            keywords = random.sample(topics[topic_name]["keywords"], 2)
            q_text = f"explain {keywords[0]} in relation to {keywords[1]}"
            queries_list.append({"query_id": q_id, "query_text": q_text})
            
            # Map queries to the documents of the matching topic
            for d_idx, d_id in enumerate(topic_doc_map[topic_name]):
                relevance = 1
                qrels_list.append({"query_id": q_id, "doc_id": d_id, "relevance": relevance})
            query_id_counter += 1
            
        # Convert lists to DataFrames
        queries_df = pd.DataFrame(queries_list)
        documents_df = pd.DataFrame(all_docs, columns=["doc_id", "doc_text"])
        qrels_df = pd.DataFrame(qrels_list)
        
        # Save processed files
        queries_df.to_csv(self.processed_dir / "queries.csv", index=False)
        documents_df.to_csv(self.processed_dir / "documents.csv", index=False)
        qrels_df.to_csv(self.processed_dir / "qrels.csv", index=False)
        
        print(f"Generated synthetic dataset successfully:")
        print(f"- Queries: {len(queries_df)}")
        print(f"- Documents: {len(documents_df)}")
        print(f"- Relevance judgments (qrels): {len(qrels_df)}")
        
        return queries_df, documents_df, qrels_df

    def load_processed_data(self):
        """Loads processed queries, documents, and qrels if they exist."""
        queries_path = self.processed_dir / "queries.csv"
        documents_path = self.processed_dir / "documents.csv"
        qrels_path = self.processed_dir / "qrels.csv"
        
        if not (queries_path.exists() and documents_path.exists() and qrels_path.exists()):
            raise FileNotFoundError("Processed files not found. Generate or load data first.")
            
        queries_df = pd.read_csv(queries_path)
        documents_df = pd.read_csv(documents_path)
        qrels_df = pd.read_csv(qrels_path)
        
        return queries_df, documents_df, qrels_df

if __name__ == "__main__":
    # Test data loader
    dl = DataLoader()
    queries, docs, qrels = dl.generate_synthetic_data(num_queries=100, num_docs=1000)
    print("Done")
