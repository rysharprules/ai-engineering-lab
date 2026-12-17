"""Build BERTopic representations on top of semantic document clusters."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import DEFAULT_MODEL, default_cache_dir, load_arxiv_data, load_or_create_embeddings

PROMPT = """I have a topic that contains the following documents:
[DOCUMENTS]

The topic is described by the following keywords: [KEYWORDS].

Based on the documents and keywords, provide a concise, specific topic label."""


def make_representation(name: str):
    """Create an optional BERTopic representation model."""
    if name == "ctfidf":
        return None
    if name == "keybert":
        from bertopic.representation import KeyBERTInspired
        return KeyBERTInspired()
    if name == "mmr":
        from bertopic.representation import MaximalMarginalRelevance
        return MaximalMarginalRelevance(diversity=0.2)
    if name == "flan-t5":
        from bertopic.representation import TextGeneration
        from transformers import pipeline
        generator = pipeline("text2text-generation", model="google/flan-t5-small")
        return TextGeneration(generator, prompt=PROMPT, doc_length=50, tokenizer="whitespace")
    raise ValueError(f"Unknown representation: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Discover topics in ArXiv abstracts with BERTopic."
    )
    parser.add_argument("--limit", type=int, default=3000, help="Number of abstracts to use (default: 3000).")
    parser.add_argument(
        "--representation", choices=["ctfidf", "keybert", "mmr", "flan-t5"],
        default="ctfidf", help="Topic representation to use (default: ctfidf).",
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be a positive integer")

    abstracts, _, _ = load_arxiv_data(args.limit)
    print(f"Loaded {len(abstracts):,} ArXiv abstracts.")
    embeddings = load_or_create_embeddings(abstracts, limit=len(abstracts), model_name=DEFAULT_MODEL)

    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP

    print("\nFitting BERTopic: semantic clustering followed by topic representation...")
    topic_model = BERTopic(
        embedding_model=DEFAULT_MODEL,
        umap_model=UMAP(n_components=5, min_dist=0.0, metric="cosine", random_state=42),
        hdbscan_model=HDBSCAN(
            min_cluster_size=30, metric="euclidean", cluster_selection_method="eom"
        ),
        verbose=True,
    )
    topic_model.fit_transform(abstracts, embeddings)
    original_info = topic_model.get_topic_info().copy()

    if args.representation != "ctfidf":
        print(f"\nUpdating topic representations with {args.representation}...")
        topic_model.update_topics(
            abstracts, representation_model=make_representation(args.representation)
        )

    updated_info = topic_model.get_topic_info()
    output_dir = default_cache_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = output_dir / f"topics-ctfidf-{len(abstracts)}.csv"
    original_info.to_csv(baseline_path, index=False)
    print(f"Saved original c-TF-IDF topic information: {baseline_path}")

    result_path = output_dir / f"topics-{args.representation}-{len(abstracts)}.csv"
    updated_info.to_csv(result_path, index=False)
    print(f"Saved {args.representation} topic information: {result_path}")

    columns = [column for column in ["Topic", "Count", "Name", "Representation"] if column in updated_info.columns]
    print("\nTopic overview (first 15 rows):")
    print(updated_info[columns].head(15).to_string(index=False))
    if args.representation != "ctfidf":
        comparison = original_info[["Topic", "Name"]].merge(
            updated_info[["Topic", "Name"]], on="Topic", suffixes=("_ctfidf", f"_{args.representation}")
        )
        print("\nOriginal versus updated topic names (first 10):")
        print(comparison.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
