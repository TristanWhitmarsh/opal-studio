"""Clustering cells by their marker means."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from pydantic import Field

from opal_studio.core.cluster import METHOD_DEFAULTS
from opal_studio.mcp_server.tools._common import DEFAULT_WAIT, App, run_or_job, tool
from opal_studio.mcp_server.tools.data import DatasetRef

_METHOD_DOC = "; ".join(f"{m}: " + ", ".join(f"{k}={v!r}" for k, v in d.items())
                        for m, d in METHOD_DEFAULTS.items())


def cluster_summary(ds, result, top: int = 3) -> str:
    import numpy as np
    heat = np.asarray(result["heatmap"])
    names = result["channels"]
    lines = []
    if heat.size and len(heat) > 1:
        z = (heat - heat.mean(axis=0)) / (heat.std(axis=0) + 1e-9)
    else:
        z = heat
    for row, cid in enumerate(result["heatmap_ids"]):
        n = int((result["labels"] == cid).sum())
        order = np.argsort(-z[row])[:top] if z.size else []
        markers = ", ".join(names[i] for i in order)
        lines.append(f"  Cluster {cid}: {n:,} cells; highest: {markers}")
    if result["noise"] is not None:
        lines.append(f"  Noise: {int((result['labels'] == -1).sum()):,} cells")
    return "\n".join(lines)


def register(server, app: App) -> None:

    @tool(server)
    def cluster(
        mask: Annotated[str, Field(description="The cell mask whose cells to cluster.")],
        method: Annotated[Literal["leiden", "louvain", "phenograph", "flowsom", "dbscan", "kmeans",
                                  "hierarchical"], Field(description="Clustering method.")] = "leiden",
        params: Annotated[Optional[dict[str, Any]], Field(description=(
            "The method's parameters, defaults as the GUI: " + _METHOD_DOC + "."))] = None,
        channels: Annotated[Optional[list[str]], Field(description=(
            "Channels to cluster on. Default: every image channel (as the GUI starts); "
            "['active'] for the active ones."))] = None,
        normalization: Annotated[Literal["yeo-johnson", "arcsinh", "log-z", "zscore", "minmax", "none"],
                                 Field(description="Per-channel normalisation of the cell means.")] = "yeo-johnson",
        cofactor: Annotated[float, Field(gt=0, description="arcsinh cofactor.")] = 5.0,
        skewness_threshold: Annotated[float, Field(description="log-z: log-transform channels skewed beyond this.")] = 1.0,
        use_pca: Annotated[bool, Field(description="Reduce with PCA first (always for dbscan).")] = False,
        pca_components: Annotated[Optional[int], Field(ge=1, description=(
            "PCA components; null = Horn's parallel analysis."))] = None,
        embed: Annotated[bool, Field(description=(
            "Also compute t-SNE and UMAP coordinates (slow; the GUI always does, for its plots)."))] = False,
        dataset: DatasetRef = None,
        wait_seconds: Annotated[float, Field(ge=0, le=120)] = DEFAULT_WAIT,
    ) -> str:
        """Cluster cells by their mean intensity per channel, as the GUI's Clustering
        tab: a type mask per cluster (and 'Noise' for dbscan), replacing earlier type
        masks. Rename clusters with edit_layers (rename), or name them from the
        phenotype definitions with identify_cells(by='clusters'). PhenoGraph and UMAP
        are not repeatable from run to run (in the GUI too)."""
        from opal_studio.core.cluster import ClusteringInputError, cluster_cells
        from opal_studio.core.dataset import Clustering, Layer

        ds_id, ds = app.store.dataset(dataset)
        mask_layer = app.store.layer(ds, mask, kind="mask")
        given = dict(params or {})
        unknown = sorted(set(given) - set(METHOD_DEFAULTS[method]))
        if unknown:
            raise ValueError(f"{method} has no parameter(s) {', '.join(unknown)}; valid: "
                             f"{', '.join(METHOD_DEFAULTS[method])}")
        images = [l for l in ds.layers if l.kind in ("channel", "derived")]
        if channels == ["active"]:
            chosen = [l for l in images if l.active]
        elif channels:
            chosen = [app.store.layer(ds, c, kind="image") for c in channels]
        else:
            chosen = images
        run_params = dict(METHOD_DEFAULTS[method], **given)
        run_params.update(method=method, normalization=normalization, cofactor=cofactor,
                          skewness_threshold=skewness_threshold, use_pca=use_pca,
                          pca_components=pca_components)

        def work(job):
            job.step(f"measuring {len(chosen)} channels for the cells of {mask_layer.name}")
            try:
                result = cluster_cells(
                    mask_layer.labels().astype("int32"),
                    [(l.name, (lambda l=l: ds.read_channel(l))) for l in chosen], run_params,
                    image_hw=(ds.height, ds.width), embed=embed)
            except ClusteringInputError as e:
                raise ValueError(str(e)) from e
            job.check()
            ds.layers[:] = [l for l in ds.layers if l.kind != "type"]
            for name, data, color in result["types"]:
                app.store.add_layer(ds, Layer(name, "type", data=data, color=color, origin=f"{method} cluster"))
            if result["noise"] is not None:
                app.store.add_layer(ds, Layer("Noise", "type", data=result["noise"], color=(128, 128, 128),
                                              origin="dbscan noise"))
            ds.clustering = Clustering(
                cell_ids=result["cell_ids"], labels=result["labels"], working_labels=result["working_labels"],
                names={}, heatmap=result["heatmap"], heatmap_cluster_ids=[int(c) for c in result["heatmap_ids"]],
                heatmap_channels=list(result["channels"]), metrics=result["metrics"],
                embedding={k: result[k] for k in ("tsne", "umap") if result[k] is not None})
            head = (f"{method} on {len(result['cell_ids']):,} cells of {mask_layer.name} in {ds_id} "
                    f"({len(chosen)} channels, {normalization}"
                    + (f", PCA {result['pca_components']} components" if result["pca_components"] else "")
                    + f"): {len(result['heatmap_ids'])} clusters")
            metrics = [l for l in result["metrics"].splitlines() if any(
                k in l for k in ("Silhouette", "Davies", "Calinski"))]
            return "\n".join([head, cluster_summary(ds, result)] + ["Metrics: " + "; ".join(m.strip() for m in metrics)]
                             + (["t-SNE and UMAP computed."] if embed else []))

        return run_or_job(app, f"{method} clustering of {mask_layer.name}", work, wait_seconds)
