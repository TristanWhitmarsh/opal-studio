"""Clustering cells by their marker means, without Qt.

Moved out of MainWindow._run_clustering so the GUI and the MCP server cluster
the same way. The algorithms themselves are opal_studio.clustering's.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

#: Methods and the parameters each takes, with the GUI's defaults.
METHOD_DEFAULTS = {
    "leiden": {"resolution": 0.5},
    "louvain": {"resolution": 0.5},
    "phenograph": {"k": 30},
    "flowsom": {"xdim": 10, "ydim": 10, "n_clusters": 10},
    "dbscan": {"eps": None, "min_samples": 10},
    "kmeans": {"n_clusters": 5},
    "hierarchical": {"n_clusters": 5, "linkage": "ward", "metric": "euclidean"},
}
NORMALIZATIONS = ("yeo-johnson", "arcsinh", "log-z", "zscore", "minmax", "none")


class ClusteringInputError(ValueError):
    """Nothing to cluster: no cells, no channels, or no such method."""


def cluster_cells(working_labels: np.ndarray, channels: list, params: dict, *, image_hw: tuple,
                  embed: bool = True,
                  on_type: Optional[Callable] = None, on_noise: Optional[Callable] = None,
                  on_state: Optional[Callable] = None, on_heatmap: Optional[Callable] = None,
                  on_embedding: Optional[Callable] = None, on_metrics: Optional[Callable] = None,
                  progress: Optional[Callable[[int, int], None]] = None) -> dict:
    """Cluster the cells of a label map by their mean intensity per channel.

    channels: [(name, read)] with read() the channel's full array. params as the
    GUI's Clustering tab sends them (method, normalization, cofactor,
    skewness_threshold, use_pca, pca_components, and the method's own).

    Callbacks, in this order: on_type(name, binary mask, colour) per cluster;
    on_noise(mask) for DBSCAN noise; on_state(cell_ids, labels, working_labels);
    on_heatmap(cluster ids, channel names, means); on_embedding(tsne, umap,
    labels, colours) when embed; on_metrics(text). Returns all of it as a dict.
    Raises ClusteringInputError when there are no cells, channels, or no such method.
    """
    import scipy.ndimage as ndi

    from opal_studio.clustering import (
        normalize_data, run_leiden, run_louvain, run_dbscan,
        run_kmeans, run_phenograph, run_flowsom, run_hierarchical,
    )
    from opal_studio.core.channels import generate_spaced_colors

    cell_ids = np.unique(working_labels)
    cell_ids = cell_ids[cell_ids > 0]
    if len(cell_ids) == 0:
        raise ClusteringInputError("No cells found in the selected mask.")

    max_label = int(working_labels.max())
    h, w = image_hw

    # ── Compute per-cell mean intensity for every image channel ──
    channel_names = []
    means_columns = []
    for name, read in channels:
        data = read().astype(np.float32)

        dh, dw = data.shape[:2]
        crop_h, crop_w = min(h, dh), min(w, dw)
        lab_crop = working_labels[:crop_h, :crop_w]
        dat_crop = data[:crop_h, :crop_w]

        means_list = ndi.mean(dat_crop, labels=lab_crop, index=cell_ids)
        if not isinstance(means_list, np.ndarray):
            means_list = np.array([means_list])
        means_list = np.nan_to_num(means_list)

        channel_names.append(name)
        means_columns.append(means_list)

    if len(means_columns) == 0:
        raise ClusteringInputError("No image channels found for clustering.")

    # Shape: (n_cells, n_channels)
    cell_means = np.column_stack(means_columns).astype(np.float32)

    # ── Normalize ────────────────────────────────────────────────
    norm_method = params.get("normalization", "zscore")
    cell_means_norm = normalize_data(
        cell_means,
        method=norm_method,
        cofactor=params.get("cofactor", 5),
        skewness_threshold=params.get("skewness_threshold", 1),
    )

    # ── PCA (always for DBSCAN, optional for others) ─────────────
    method = params["method"]
    use_pca = params.get("use_pca", False) or method == "dbscan"
    pca_n_used: int | None = None
    pca_auto = False
    if use_pca:
        from sklearn.decomposition import PCA as _PCA
        from opal_studio.dimensionality_reduction import parallel_analysis_n_components
        override = params.get("pca_components")  # None = use PA
        if override is None:
            n_comp = parallel_analysis_n_components(cell_means_norm)
            pca_auto = True
        else:
            n_comp = override
        n_comp = min(n_comp, cell_means_norm.shape[1], cell_means_norm.shape[0] - 1)
        n_comp = max(1, n_comp)
        cell_means_clust = _PCA(n_components=n_comp, random_state=42).fit_transform(cell_means_norm)
        pca_n_used = n_comp
    else:
        cell_means_clust = cell_means_norm

    # ── Cluster ──────────────────────────────────────────────────
    if method == "leiden":
        cluster_labels, n_clusters = run_leiden(
            cell_means_clust,
            resolution=params.get("resolution", 0.5),
        )
    elif method == "louvain":
        cluster_labels, n_clusters = run_louvain(
            cell_means_clust,
            resolution=params.get("resolution", 0.5),
        )
    elif method == "phenograph":
        cluster_labels, n_clusters = run_phenograph(
            cell_means_clust,
            k=params.get("k", 30),
        )
    elif method == "flowsom":
        cluster_labels, n_clusters = run_flowsom(
            cell_means_clust,
            xdim=params.get("xdim", 10),
            ydim=params.get("ydim", 10),
            n_clusters=params.get("n_clusters", 10),
        )
    elif method == "dbscan":
        cluster_labels, n_clusters = run_dbscan(
            cell_means_clust,
            eps=params.get("eps", None),
            min_samples=params.get("min_samples", 10),
        )
    elif method == "kmeans":
        cluster_labels, n_clusters = run_kmeans(
            cell_means_clust,
            n_clusters=params.get("n_clusters", 5),
        )
    elif method == "hierarchical":
        cluster_labels, n_clusters = run_hierarchical(
            cell_means_clust,
            n_clusters=params.get("n_clusters", 5),
            linkage=params.get("linkage", "ward"),
            metric=params.get("metric", "euclidean"),
        )
    else:
        raise ClusteringInputError(f"Unknown clustering method: {method}")

    # ── Build a type mask per cluster ─────────────────────────────
    unique_clusters = np.unique(cluster_labels)
    # For DBSCAN, -1 means noise
    real_clusters = unique_clusters[unique_clusters >= 0]
    colors = generate_spaced_colors(len(real_clusters) + 5)

    # Build a cell_id -> cluster_label lookup
    # cell_ids[j] has cluster cluster_labels[j]
    id_to_cluster = np.full(max_label + 1, -1, dtype=np.int32)
    for j, cid in enumerate(cell_ids):
        id_to_cluster[cid] = cluster_labels[j]

    types = []
    for ci, cluster_id in enumerate(real_clusters):
        # Binary mask: pixels belonging to cells in this cluster
        member_ids = cell_ids[cluster_labels == cluster_id]
        member_set = np.zeros(max_label + 1, dtype=bool)
        member_set[member_ids] = True
        type_data = member_set[working_labels].astype(np.uint8)

        cluster_name = f"Cluster {cluster_id}"
        types.append((cluster_name, type_data, tuple(colors[ci % len(colors)])))
        if on_type is not None:
            on_type(*types[-1])
        if progress is not None:
            progress(ci + 1, len(real_clusters))

    # Handle DBSCAN noise as a separate "Noise" type
    noise_data = None
    noise_ids = cell_ids[cluster_labels == -1] if -1 in cluster_labels else np.array([])
    if len(noise_ids) > 0:
        noise_set = np.zeros(max_label + 1, dtype=bool)
        noise_set[noise_ids] = True
        noise_data = noise_set[working_labels].astype(np.uint8)
        if on_noise is not None:
            on_noise(noise_data)

    if on_state is not None:
        on_state(cell_ids, cluster_labels, working_labels)

    # ── Heatmap: per-cluster mean of the ORIGINAL (pre-norm) data ──
    heatmap = np.zeros((len(real_clusters), len(channel_names)), dtype=np.float32)
    for ci, cluster_id in enumerate(real_clusters):
        member_mask = cluster_labels == cluster_id
        if np.any(member_mask):
            heatmap[ci] = cell_means[member_mask].mean(axis=0)
    if on_heatmap is not None:
        on_heatmap(list(real_clusters), channel_names, heatmap)

    # ── Dimensionality reduction (t-SNE & UMAP) ──────────────────
    cluster_colors_map = {
        int(cluster_id): colors[ci % len(colors)]
        for ci, cluster_id in enumerate(real_clusters)
    }
    # Noise cluster (-1) gets grey
    if -1 in cluster_labels:
        cluster_colors_map[-1] = (128, 128, 128)

    tsne_coords = umap_coords = None
    if embed:
        from opal_studio.dimensionality_reduction import run_tsne, run_umap
        tsne_coords = run_tsne(cell_means_clust)
        umap_coords = run_umap(cell_means_clust)
        if on_embedding is not None:
            on_embedding(tsne_coords, umap_coords, cluster_labels, cluster_colors_map)

    # ── Clustering quality metrics ────────────────────────────────
    metrics = quality_metrics(cell_means_clust, cluster_labels, cell_ids, real_clusters,
                              pca_n_used, pca_auto, cell_means_norm.shape[1])
    if on_metrics is not None:
        on_metrics(metrics)

    return {"cell_ids": cell_ids, "labels": cluster_labels, "working_labels": working_labels,
            "types": types, "noise": noise_data, "heatmap": heatmap,
            "heatmap_ids": list(real_clusters), "channels": channel_names,
            "tsne": tsne_coords, "umap": umap_coords, "metrics": metrics,
            "colors": cluster_colors_map, "pca_components": pca_n_used}


def quality_metrics(cell_means_clust, cluster_labels, cell_ids, real_clusters,
                    pca_n_used, pca_auto, n_features) -> str:
    """The Clustering tab's metrics text."""
    from sklearn.metrics import (
        silhouette_score, davies_bouldin_score, calinski_harabasz_score
    )
    valid_mask = cluster_labels >= 0
    X_valid = cell_means_clust[valid_mask]
    y_valid = cluster_labels[valid_mask]
    n_unique = len(np.unique(y_valid))

    lines = []
    lines.append(f"Cells: {len(cell_ids):,}  |  Clusters: {len(real_clusters)}")
    if pca_n_used is not None:
        pa_note = "Horn's PA, correlation shuffle" if pca_auto else "manual override"
        lines.append(f"PCA: {pca_n_used}/{n_features} components ({pa_note})")
    if -1 in cluster_labels:
        n_noise = int((cluster_labels == -1).sum())
        lines.append(f"Noise (DBSCAN): {n_noise:,} cells ({100*n_noise/len(cell_ids):.1f}%)")
    lines.append("")
    lines.append("Quality Metrics")
    lines.append("-" * 32)

    if n_unique >= 2:
        # Subsample silhouette for large datasets to stay responsive
        MAX_SIL = 10_000
        if len(X_valid) > MAX_SIL:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(X_valid), MAX_SIL, replace=False)
            sil = silhouette_score(X_valid[idx], y_valid[idx])
            lines.append(f"Silhouette Score:          {sil:+.3f}  (subsample {MAX_SIL:,})")
        else:
            sil = silhouette_score(X_valid, y_valid)
            lines.append(f"Silhouette Score:          {sil:+.3f}")
        lines.append(f"  ↑ higher is better  (−1 to 1)")
        db = davies_bouldin_score(X_valid, y_valid)
        lines.append(f"Davies-Bouldin Index:      {db:.3f}")
        lines.append(f"  ↓ lower is better")
        ch = calinski_harabasz_score(X_valid, y_valid)
        lines.append(f"Calinski-Harabasz Index: {ch:,.1f}")
        lines.append(f"  ↑ higher is better")
    else:
        lines.append("(need ≥ 2 clusters for quality metrics)")

    lines.append("")
    lines.append("Cluster Sizes")
    lines.append("-" * 32)
    n_total = len(cell_ids)
    for cluster_id in real_clusters:
        n = int((cluster_labels == cluster_id).sum())
        lines.append(f"  Cluster {cluster_id}: {n:>6,} cells  ({100*n/n_total:.1f}%)")
    return "\n".join(lines)
