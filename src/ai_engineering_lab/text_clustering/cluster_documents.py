"""Cluster ArXiv abstracts using embeddings, UMAP and HDBSCAN."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from .data import DEFAULT_MODEL, default_cache_dir, load_arxiv_data, load_or_create_embeddings


def cluster_counts(labels: list[int]) -> tuple[int, int]:
    """Return (number of non-outlier clusters, number of outlier documents)."""
    unique_labels = set(labels)
    return len(unique_labels - {-1}), labels.count(-1)


def write_assignments(
    path: Path,
    titles: list[str],
    years: list[str],
    labels: list[int],
) -> None:
    """Write one row per document so clusters can be inspected separately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(["title", "year", "cluster"])
        writer.writerows(zip(titles, years, labels))


def print_examples(
    abstracts: list[str], titles: list[str], labels: list[int], per_cluster: int = 3
) -> None:
    """Print a few documents from the first several clusters for human inspection."""
    members: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        if label != -1:
            members.setdefault(label, []).append(index)

    print("\nExample documents from the first five clusters:")
    for cluster_id in sorted(members)[:5]:
        print(f"\nCluster {cluster_id} ({len(members[cluster_id])} documents)")
        for index in members[cluster_id][:per_cluster]:
            print(f"- {titles[index]}: {abstracts[index][:240].strip()}...")


def create_plot(embeddings, labels: list[int], output_path: Path) -> None:
    """Create a separate 2D UMAP projection for visual inspection only."""
    import matplotlib.pyplot as plt
    from umap import UMAP

    print("\nCreating a separate 2D projection for the plot...")
    points = UMAP(
        n_components=2, min_dist=0.0, metric="cosine", random_state=42
    ).fit_transform(embeddings)
    labels_array = __import__("numpy").asarray(labels)
    outliers = labels_array == -1
    plt.figure(figsize=(12, 8))
    plt.scatter(points[outliers, 0], points[outliers, 1], c="grey", alpha=0.15, s=3)
    plt.scatter(
        points[~outliers, 0], points[~outliers, 1],
        c=labels_array[~outliers], cmap="tab20b", alpha=0.65, s=3,
    )
    plt.axis("off")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()
    print(f"Saved 2D visualisation: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Discover groups of semantically similar ArXiv abstracts."
    )
    parser.add_argument("--limit", type=int, default=3000, help="Number of abstracts to use (default: 3000).")
    parser.add_argument("--min-cluster-size", type=int, default=30)
    parser.add_argument("--plot", action="store_true", help="Also create a 2D UMAP plot (an approximation).")
    args = parser.parse_args()
    if args.limit < 1 or args.min_cluster_size < 2:
        parser.error("--limit must be positive and --min-cluster-size must be at least 2")

    abstracts, titles, years = load_arxiv_data(args.limit)
    print(f"Loaded {len(abstracts):,} ArXiv abstracts.")
    embeddings = load_or_create_embeddings(abstracts, limit=len(abstracts), model_name=DEFAULT_MODEL)
    print(f"Embedding shape: {embeddings.shape}")

    from hdbscan import HDBSCAN
    from umap import UMAP

    print("\nReducing embeddings with UMAP (384 dimensions to 5)...")
    reduced_embeddings = UMAP(
        n_components=5, min_dist=0.0, metric="cosine", random_state=42
    ).fit_transform(embeddings)

    print("Clustering reduced embeddings with HDBSCAN...")
    labels = HDBSCAN(
        min_cluster_size=args.min_cluster_size,
        metric="euclidean",
        cluster_selection_method="eom",
    ).fit_predict(reduced_embeddings).tolist()

    cluster_count, outlier_count = cluster_counts(labels)
    print(f"Found {cluster_count} clusters and {outlier_count:,} outlier documents.")
    output_dir = default_cache_dir()
    assignments_path = output_dir / f"cluster-assignments-{len(abstracts)}.csv"
    write_assignments(assignments_path, titles, years, labels)
    print(f"Saved document assignments: {assignments_path}")
    print_examples(abstracts, titles, labels)

    if args.plot:
        create_plot(embeddings, labels, output_dir / f"clusters-2d-{len(abstracts)}.png")


if __name__ == "__main__":
    main()
