"""The per-cell table: one row per cell with position, area, cluster, phenotype,
marker means and positivity. Qt-free; the GUI's cell export, its project save and
the MCP server build it here.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np


def cell_phenotypes(working_labels: np.ndarray, type_masks: Iterable[tuple[str, np.ndarray]]) -> dict:
    """{cell id: type name}: a cell takes every type mask it touches, the last one winning."""
    cell_phenotype: dict[int, str] = {}
    for type_name, type_data in type_masks:
        region_ids = np.unique(working_labels[type_data > 0])
        for cid in region_ids[region_ids > 0]:
            cell_phenotype[int(cid)] = type_name
    return cell_phenotype


def build_cell_dataframe(working_labels: Optional[np.ndarray], pixel_size: float, *,
                         cluster_cell_ids=None, cluster_labels=None, cluster_names: Optional[dict] = None,
                         type_masks: Iterable[tuple[str, np.ndarray]] = (),
                         markers: Iterable[tuple[str, Optional[np.ndarray], Optional[np.ndarray]]] = (),
                         thresholds: Optional[dict] = None):
    """Collect all per-cell data into a pandas DataFrame plus a metadata dict.

    working_labels: the cell label map. cluster_names: {cluster id: name}.
    type_masks: (name, binary mask) in layer order. markers: (name, per-cell mean
    LUT or None, positivity LUT or None) in channel order, for the markers that
    have either. thresholds: {marker name: threshold}.

    Returns (df, metadata), or (None, {}) when there are no cells.
    """
    import pandas as pd
    from skimage.measure import regionprops_table

    if working_labels is None or working_labels.max() == 0:
        return None, {}

    # Cell IDs, centroids, areas
    props = regionprops_table(
        working_labels, properties=("label", "centroid", "area")
    )
    cell_ids = props["label"]           # actual label values
    cx = props["centroid-1"]            # column → x
    cy = props["centroid-0"]            # row    → y
    areas = props["area"]

    data: dict = {
        "cell_id": cell_ids.astype(np.int32),
        "x_px":    cx.astype(np.float32),
        "y_px":    cy.astype(np.float32),
        "area_px": areas.astype(np.int32),
    }
    if pixel_size > 0:
        data["x_um"]     = (cx    * pixel_size     ).astype(np.float32)
        data["y_um"]     = (cy    * pixel_size     ).astype(np.float32)
        data["area_um2"] = (areas * pixel_size ** 2).astype(np.float32)

    df = pd.DataFrame(data)

    # Cluster assignments
    if cluster_cell_ids is not None and cluster_labels is not None:
        max_label = int(working_labels.max())
        id_to_cluster = np.full(max_label + 1, -1, dtype=np.int32)
        for j, cid in enumerate(cluster_cell_ids):
            if cid <= max_label:
                id_to_cluster[cid] = cluster_labels[j]
        cluster_ids = id_to_cluster[cell_ids]
        df["cluster_id"] = cluster_ids
        names_map = cluster_names or {}
        df["cluster_name"] = pd.Categorical([
            names_map.get(int(c), f"Cluster {c}") if c >= 0 else "Noise"
            for c in cluster_ids
        ])

    # Phenotypes from type-mask channels
    type_masks = list(type_masks)
    if type_masks:
        cell_phenotype = cell_phenotypes(working_labels, type_masks)
        df["phenotype"] = pd.Categorical([
            cell_phenotype.get(int(c), "Unknown") for c in cell_ids
        ])

    # Per-marker means and positivity, interleaved per marker
    marker_names: list[str] = []
    for name, mean_lut, pos_lut in markers:
        if mean_lut is None and pos_lut is None:
            continue
        marker_names.append(name)
        if mean_lut is not None:
            safe = np.clip(cell_ids, 0, len(mean_lut) - 1)
            df[f"{name}_mean"] = mean_lut[safe].astype(np.float32)
        if pos_lut is not None:
            safe = np.clip(cell_ids, 0, len(pos_lut) - 1)
            df[f"{name}_positive"] = (pos_lut[safe] == 2)

    metadata = {
        "pixel_size_um": float(pixel_size),
        "n_cells": len(cell_ids),
        "marker_names": marker_names,
        "thresholds": dict(thresholds or {}),
    }
    return df, metadata


def build_cells_anndata(df, metadata: dict, region_name: str | None = None):
    """Build a per-cell AnnData from the export DataFrame.

    When *region_name* is given, the table is linked to that labels element
    via SpatialData's ``uns['spatialdata_attrs']`` so a SpatialData reader
    can associate each row with its cell in the label map.
    """
    import anndata as ad
    import pandas as pd
    import datetime

    marker_names = metadata.get("marker_names", [])
    pixel_size   = metadata.get("pixel_size_um", 1.0)

    mean_cols = [f"{m}_mean" for m in marker_names if f"{m}_mean" in df.columns]
    var_names = [c[:-5] for c in mean_cols]
    X = df[mean_cols].values.astype(np.float32) if mean_cols else np.zeros((len(df), 0), dtype=np.float32)

    obs_keys = ["cell_id", "x_px", "y_px", "area_px"]
    for k in ("x_um", "y_um", "area_um2", "phenotype", "cluster_id", "cluster_name"):
        if k in df.columns:
            obs_keys.append(k)
    obs = df[obs_keys].copy()
    obs.index = obs["cell_id"].astype(str)
    # The index must not share a name with a column (the AnnData zarr writer
    # rejects that), so clear it; the integer cell_id stays as a column.
    obs.index.name = None

    var = pd.DataFrame(index=pd.Index(var_names, name="marker"))

    adata = ad.AnnData(X=X, obs=obs, var=var)

    if mean_cols:
        adata.layers["intensity"] = X
    pos_cols = [f"{m}_positive" for m in var_names if f"{m}_positive" in df.columns]
    if pos_cols and len(pos_cols) == len(var_names):
        adata.layers["positive"] = df[pos_cols].values.astype(bool)

    xy_cols = ("x_um", "y_um") if "x_um" in df.columns else ("x_px", "y_px")
    adata.obsm["spatial"] = df[list(xy_cols)].values.astype(np.float32)

    adata.uns["opal_studio"] = {
        "pixel_size_um": pixel_size,
        "thresholds":    metadata.get("thresholds", {}),
        "export_date":   datetime.datetime.now().isoformat(),
    }

    if region_name is not None:
        adata.obs["region"] = pd.Categorical([region_name] * len(adata))
        adata.uns["spatialdata_attrs"] = {
            "region": region_name,
            "region_key": "region",
            "instance_key": "cell_id",
        }

    return adata
