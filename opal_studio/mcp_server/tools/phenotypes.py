"""Phenotype definitions and cell identification (gating, cluster naming)."""

from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import Field

from opal_studio.mcp_server.tools._common import DEFAULT_WAIT, App, run_or_job, tool
from opal_studio.mcp_server.tools.data import DatasetRef

_STATE = {"+": 1, "pos": 1, "positive": 1, "1": 1, "-": 2, "neg": 2, "negative": 2, "2": 2}


def describe_definitions(ds) -> str:
    from opal_studio.core.phenotype import definitions, dict_to_state
    cell_types, states = dict_to_state(ds.phenotypes)
    if not cell_types:
        return "No cell types defined."
    markers = [l.name for l in ds.layers if l.kind in ("channel", "derived")]
    defs = definitions(cell_types, states, markers)
    lines = [f"{len(cell_types)} cell type(s):"]
    for ct in cell_types:
        crit = defs.get(ct, {})
        text = ", ".join(f"{m}{'+' if s == 1 else '-'}" for m, s in crit.items()) or "(no markers: never matched)"
        lines.append(f"  {ct}: {text}")
    return "\n".join(lines)


def register(server, app: App) -> None:

    @tool(server)
    def phenotypes(
        dataset: DatasetRef = None,
        define: Annotated[Optional[dict[str, dict[str, Union[str, int]]]], Field(description=(
            "Cell types: {type: {marker: '+' or '-'}}, e.g. {'T cells': {'CD3': '+'}, "
            "'Epithelial': {'panCK': '+', 'CD45': '-'}}. Markers are channel names or a unique "
            "part of one. Order matters: identify_cells gives a cell the last type it matches."))] = None,
        mode: Annotated[Literal["replace", "add"], Field(description=(
            "define: 'replace' the table, or 'add' these types (replacing ones of the same name)."))] = "replace",
        csv_in: Annotated[Optional[str], Field(description=(
            "Import the GUI's phenotype CSV (replaces the table; markers that are not channels "
            "are ignored and listed)."))] = None,
        csv_out: Annotated[Optional[str], Field(description="Export the table as the GUI's CSV.")] = None,
        clear: Annotated[bool, Field(description="Remove every cell type.")] = False,
    ) -> str:
        """Define cell types by marker positivity (the GUI's Phenotyping table), import
        or export it as CSV, or show it. Then identify_cells gates cells into types."""
        from opal_studio.core.phenotype import dict_to_state, read_csv, state_to_dict, write_csv

        ds_id, ds = app.store.dataset(dataset)
        markers = [l.name for l in ds.layers if l.kind in ("channel", "derived")]
        notes = []
        if clear:
            ds.phenotypes = state_to_dict([], {})
            notes.append("cleared")
        if csv_in:
            types, states, ignored = read_csv(csv_in, markers)
            ds.phenotypes = state_to_dict(types, states)
            notes.append(f"imported {len(types)} cell type(s) from {csv_in}")
            if ignored:
                notes.append(f"ignored {len(ignored)} marker(s) that are not channels: {', '.join(ignored[:10])}")
        if define:
            cell_types, states = dict_to_state(ds.phenotypes) if mode == "add" else ([], {})
            for ct, crit in define.items():
                states = {k: v for k, v in states.items() if k[1] != ct}
                if ct not in cell_types:
                    cell_types.append(ct)
                for marker, value in crit.items():
                    state = _STATE.get(str(value).strip().lower())
                    if state is None:
                        raise ValueError(f"{ct}/{marker}: use '+' or '-', not {value!r}")
                    name = app.store.layer(ds, marker, kind="image").name
                    states[(name, ct)] = state
            ds.phenotypes = state_to_dict(cell_types, states)
            notes.append(f"defined {len(define)} cell type(s)")
        if csv_out:
            cell_types, states = dict_to_state(ds.phenotypes)
            write_csv(csv_out, cell_types, markers, states)
            notes.append(f"exported to {csv_out}")
        head = f"{ds_id}: " + "; ".join(notes) + "." if notes else f"{ds_id}:"
        return head + "\n" + describe_definitions(ds)

    @tool(server)
    def identify_cells(
        dataset: DatasetRef = None,
        by: Annotated[Literal["gating", "clusters"], Field(description=(
            "'gating': each cell takes the cell types whose marker rules its positivity meets "
            "(a type mask per type, plus Unknown); replaces earlier type masks. 'clusters': "
            "name each cluster (from cluster) after the first type its cells' positivity "
            "matches."))] = "gating",
        positive_fraction_cutoff: Annotated[float, Field(ge=0, le=1, description=(
            "clusters: a marker is positive for a cluster when this share of its cells are."))] = 0.6,
        negative_fraction_cutoff: Annotated[float, Field(ge=0, le=1, description=(
            "clusters: ... and negative at or below this share."))] = 0.2,
        wait_seconds: Annotated[float, Field(ge=0, le=120)] = DEFAULT_WAIT,
    ) -> str:
        """Identify cell types from positivity and the phenotype definitions, as the
        GUI's Cell identification (Gating, or Clustering's identify). Reports the
        number of cells of each type."""
        from opal_studio.core.phenotype import cluster_types, definitions, dict_to_state, gate, positivity_maps

        ds_id, ds = app.store.dataset(dataset)
        cell_types, states = dict_to_state(ds.phenotypes)
        markers = [l.name for l in ds.layers if l.kind in ("channel", "derived")]
        defs = definitions(cell_types, states, markers)
        if not defs:
            raise ValueError("No cell types defined: define them with phenotypes")
        pos = [l for l in ds.layers if l.kind == "positivity" and l.data is not None and l.pos_lut is not None]
        if not pos:
            raise ValueError("No positivity layers: run positivity first")
        if by == "clusters" and ds.clustering is None:
            raise ValueError("No clustering: run cluster first")

        def work(job):
            from opal_studio.core.dataset import Layer
            from opal_studio.mcp_server.tools.summary import type_counts
            if by == "gating":
                ds.layers[:] = [l for l in ds.layers if l.kind != "type"]
                job.step("gating cells")
                maps = positivity_maps([(l.source_marker or l.name, l.data, l.pos_lut) for l in pos])
                types, unknown = gate(maps, defs)
                for name, data, color in types:
                    app.store.add_layer(ds, Layer(name, "type", data=data, color=color, origin="gating"))
                if unknown is not None:
                    app.store.add_layer(ds, Layer("Unknown", "type", data=unknown, color=(128, 128, 128),
                                                  origin="gating: matched no type"))
                tc = type_counts(ds)
                lines = [f"Gated cells of {ds_id} into {len(types)} type(s)"
                         + (" and Unknown" if unknown is not None else "") + ":"]
                if tc is not None:
                    counts, total, _ = tc
                    lines += [f"  {n}: {c:,} ({c / max(1, total):.1%})" for n, c in counts.items()]
                missing = [t for t in defs if t not in {n for n, _, _ in types}]
                if missing:
                    lines.append(f"  No cells matched: {', '.join(missing)}")
                return "\n".join(lines)
            cl = ds.clustering
            luts = {(l.source_marker or l.name): l.pos_lut for l in pos}
            mapping = cluster_types(cl.cell_ids, cl.labels, luts, defs,
                                    positive_fraction_cutoff, negative_fraction_cutoff)
            lines = [f"Named {len(mapping)} cluster(s) of {ds_id}:"]
            for cid, type_name in mapping.items():
                old = cl.names.get(cid, f"Cluster {cid}")
                layer = next((l for l in ds.layers if l.kind == "type" and l.name == old), None)
                if layer is not None:
                    layer.name = type_name
                cl.names[cid] = type_name
                n = int((cl.labels == cid).sum())
                lines.append(f"  cluster {cid} ({n:,} cells): {type_name}")
            return "\n".join(lines)

        return run_or_job(app, f"identify cells ({by}) in {ds_id}", work, wait_seconds)
