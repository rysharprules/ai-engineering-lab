# Text clustering and topic modelling

Explore how a collection of documents can be grouped by meaning without pre-existing labels, then turn those groups into interpretable topics.

Reference: Jay Alammar and Maarten Grootendorst, [Hands-On Large Language Models](https://www.oreilly.com/library/view/hands-on-large-language/9781098150952/), Chapter 5, **Text Clustering and Topic Modeling**.

The experiments use the book's ArXiv Computation and Language abstracts dataset from Hugging Face (`maartengr/arxiv_nlp`) and the `thenlper/gte-small` sentence embedding model.

## The two exercises

| Exercise | Module | What it does | Main learning point |
| --- | --- | --- | --- |
| 1. Text clustering | `cluster_documents` | Embeds abstracts, reduces the vectors with UMAP, then groups them with HDBSCAN. It prints example documents and can create a 2D plot. | Discover semantic groups without labels or deciding the number of clusters in advance. See how outliers are handled. |
| 2. Topic modelling | `topic_modeling` | Runs the same broad clustering approach through BERTopic, then represents each cluster with keywords or a generated label. | Understand how semantic clustering can be combined with bag-of-words and c-TF-IDF, plus alternative representation techniques. |

The exercises share the same downloaded dataset and cached document embeddings. Run Exercise 1 first if you want to see the pipeline in stages, then Exercise 2 to see how BERTopic builds on the idea. BERTopic performs its own UMAP and HDBSCAN fit; it does not simply import Exercise 1's cluster assignments. It does, however, reuse the expensive document embeddings.

## Setup

Complete the [shared project setup](../../../../README.md#shared-setup), including a suitable PyTorch installation, then install this experiment's optional dependencies from the repository root:

```bash
python -m pip install -e ".[text-clustering]"
```

This installs the Hugging Face dataset loader, sentence-transformers, UMAP, HDBSCAN, BERTopic and plotting support. No paid API key is required.

## Exercise 1: semantic text clustering

Run from the repository root:

```bash
python -m ai_engineering_lab.text_clustering.cluster_documents
```

The default run uses the first 3,000 abstracts to keep the initial experiment manageable. It follows the book's three-stage pipeline:

1. **Embeddings — Sentence Transformers.** `thenlper/gte-small` turns each abstract into a 384-dimensional vector. These vectors are intended to capture semantic similarity, not merely shared keywords.
2. **Dimensionality reduction — UMAP.** The 384-dimensional vectors are reduced to 5 dimensions before clustering. UMAP can preserve useful nonlinear structure, but it is an approximation and information is lost.
3. **Clustering — HDBSCAN.** HDBSCAN groups dense regions without requiring a fixed number of clusters. Documents that do not fit a sufficiently dense group are labelled `-1` as outliers rather than being forced into a cluster.

The script reports the number of clusters and outliers, writes a CSV containing each document's title/year/cluster assignment, and prints a few example abstracts from selected clusters. Read those examples: a cluster number alone does not tell you what the group means.

Optional commands:

```bash
# Use more of the book's 44,949 abstracts
python -m ai_engineering_lab.text_clustering.cluster_documents --limit 10000

# Create a 2D UMAP scatter plot as an additional visual aid
python -m ai_engineering_lab.text_clustering.cluster_documents --plot

# Adjust HDBSCAN's minimum cluster size
python -m ai_engineering_lab.text_clustering.cluster_documents --min-cluster-size 50
```

The 2D plot is created using a separate UMAP projection. It is for visual inspection only; it is not the 5-dimensional representation used by HDBSCAN. A 2D picture can make groups look closer or further apart than they really are, so use it alongside the original documents rather than treating it as proof of cluster quality.

## Exercise 2: topic modelling with BERTopic

Run:

```bash
python -m ai_engineering_lab.text_clustering.topic_modeling
```

BERTopic combines two largely independent stages:

1. **Semantic clustering:** document embeddings, UMAP dimensionality reduction and HDBSCAN clustering, as in Exercise 1.
2. **Topic representation:** documents in each cluster are treated as a class. BERTopic uses a bag-of-words representation and class-based TF-IDF (c-TF-IDF) to give greater weight to words that are distinctive to a cluster and less weight to words common across clusters.

The default `ctfidf` representation is the baseline. Try the alternatives:

```bash
# Improve keyword readability using semantic relationships
python -m ai_engineering_lab.text_clustering.topic_modeling --representation keybert

# Reduce redundant keywords and encourage diversity
python -m ai_engineering_lab.text_clustering.topic_modeling --representation mmr

# Generate a short label from representative documents and keywords
python -m ai_engineering_lab.text_clustering.topic_modeling --representation flan-t5
```

The alternatives demonstrate different ways to describe the same clusters:

| Representation | What changes | What to look for |
| --- | --- | --- |
| c-TF-IDF | Cluster-level word frequencies weighted by how distinctive terms are across clusters. | A useful keyword baseline, although it can contain stop words or near-duplicate terms. |
| KeyBERTInspired | Uses semantic similarity to refine/rerank the topic keywords. | Often more readable keywords, but it may remove meaningful specialist abbreviations such as NMT. |
| MMR | Selects a more diverse set of keywords rather than near-synonyms. | Less repetition; the `diversity` setting controls the trade-off. |
| Flan-T5 | Uses a local generative model to produce a concise label from keywords and representative documents. | Labels can be easier to understand, but may be too broad or inaccurate. Compare them with the original keywords. |

The Flan-T5 option downloads `google/flan-t5-small` the first time it is used. It runs locally and does not need an API key. It can take longer and use more memory than the keyword-only options.

Each run saves the original c-TF-IDF topic information and the selected representation's topic information as CSV files. For KeyBERTInspired, MMR and Flan-T5, the terminal also compares the original and updated topic names. Keep the keyword representations: a generated label is an interpretation, not ground truth.

## Data, caching and outputs

- The dataset is downloaded/cached by Hugging Face Datasets in its normal cache location.
- Sentence embeddings are cached under `~/.cache/ai-engineering-lab/text-clustering/` (Windows: usually under your user profile's `.cache` directory).
- Cluster assignments, topic CSV files and optional plots are written to that same experiment cache directory, not into the Git repository.
- Both exercises use the same cache key for a given dataset size and embedding model. If you change the number of abstracts, a different embedding cache is created.
- The first run downloads the dataset and embedding model. Subsequent runs reuse the dataset and embeddings, although UMAP and HDBSCAN are fitted again.

The default 3,000-document subset is a practical starting point, not a direct reproduction of the book's full 44,949-document run. Increase `--limit` to explore how results change with more data. The book uses a 5-dimensional UMAP projection and HDBSCAN with a minimum cluster size of 50; this implementation uses the same UMAP settings and a default minimum cluster size of 30 for the smaller initial subset.

## Suggested experiments

1. Inspect the sample abstracts from a few clusters. Do the documents genuinely share a topic, or are they grouped for a less obvious reason?
2. Run with a larger `--limit` and compare the number and sizes of clusters.
3. Change `--min-cluster-size`. Smaller values can produce more, smaller clusters; larger values tend to require more documents in each cluster.
4. Compare c-TF-IDF, KeyBERTInspired and MMR. Notice that a more readable list is not automatically a more accurate one.
5. Compare Flan-T5 labels with their keywords and representative documents. Identify labels that lose important detail.
6. Remember that HDBSCAN's `-1` documents are outliers, not necessarily bad or irrelevant documents.

## Differences from the book

| Book | This experiment |
| --- | --- |
| Runs on all 44,949 ArXiv abstracts | Defaults to 3,000 abstracts so the first run is more approachable; increase `--limit` to use more. |
| Embeds all abstracts in notebook cells | Caches embeddings on disk so both exercises can reuse them. |
| Runs clustering and topic modelling as notebook sections | Provides two runnable Python modules with command-line options. |
| Uses UMAP (5 dimensions) and HDBSCAN (minimum cluster size 50) | Keeps the same 5D UMAP settings; defaults to HDBSCAN minimum cluster size 30 for the smaller subset. |
| Explores c-TF-IDF, KeyBERTInspired, MMR and Flan-T5/GPT labels | Implements c-TF-IDF, KeyBERTInspired, MMR and local Flan-T5. The GPT API example is intentionally omitted. |
| Includes notebook visualisations | Offers an optional 2D UMAP plot for the clustering exercise and CSV outputs for inspection. |

## What this chapter demonstrates

This is a useful example of combining different kinds of techniques rather than expecting one model to do everything:

- An **encoder embedding model** represents semantic meaning.
- **UMAP** transforms the vector space to make clustering more tractable.
- **HDBSCAN** discovers dense groups and leaves uncertain points as outliers.
- **Bag-of-words and c-TF-IDF** describe what distinguishes each group.
- Optional **embedding-based reranking** and a **generative model** make topic representations easier to interpret.

The important distinction is that BERTopic's topic labels describe clusters; they do not create the semantic clusters themselves. Human inspection remains necessary, especially when interpreting outliers, specialist terminology and generated labels.
