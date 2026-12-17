from ai_engineering_lab.text_clustering.cluster_documents import cluster_counts
from ai_engineering_lab.text_clustering.data import embedding_cache_path


def test_cluster_counts_excludes_outlier_label():
    assert cluster_counts([0, 0, 1, 1, 1, -1, -1]) == (2, 2)


def test_embedding_cache_path_includes_dataset_size_and_model():
    path = embedding_cache_path(3000, "thenlper/gte-small")
    assert path.name == "embeddings-3000-thenlper_gte-small.npy"
