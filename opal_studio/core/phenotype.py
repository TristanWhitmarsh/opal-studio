"""Phenotypes: cell type definitions, gating cells into types, naming clusters.

Qt-free; moved out of PhenotypingTab and MainWindow (_run_cell_identification,
_run_cluster_cell_identification) so the GUI and the MCP server identify cells
the same way.

A definition is {cell type: {marker: state}} with state 1 = positive, 2 =
negative (0, "either", is left out). The table's state is (cell types in
order, {(marker, cell type): state}).
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

POS, NEG = 1, 2


def definitions(cell_types: list, states: dict, channel_names: list) -> dict:
    """{cell type: {marker: state}} for the markers in channel_names.

    Returns a mapping from cell_type -> dict(marker_name -> state).
    States are 1 for Pos, 2 for Neg. 0 is ignored.
    """
    defs = {}
    for c_type in cell_types:
        criteria = {}
        for ch_name in channel_names:
            state = states.get((ch_name, c_type), 0)
            if state != 0:
                criteria[ch_name] = state
        defs[c_type] = criteria
    return defs


def write_csv(path, cell_types: list, channel_names: list, states: dict) -> None:
    """The table as CSV: Marker, then one column per cell type; + / - / empty."""
    import csv
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        # Header: Marker, Type1, Type2, ...
        header = ["Marker"] + cell_types
        writer.writerow(header)

        for ch_name in channel_names:
            row = [ch_name]
            for c_type in cell_types:
                state = states.get((ch_name, c_type), 0)
                # Use symbols: + for Pos, - for Neg, empty for None
                val = ""
                if state == 1: val = "+"
                elif state == 2: val = "-"
                row.append(val)
            writer.writerow(row)


def read_csv(path, channel_names: list):
    """(cell types, states, ignored markers) from a CSV written by write_csv.

    The file replaces the table outright, keeping only markers that are
    channels (channel_names): merging would leave behind the cell types this
    file drops, and keeping unknown markers would carry ones a previous file
    or another image left in. ignored lists the markers dropped.
    """
    import csv
    with open(path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        if not header or header[0] != "Marker":
            raise ValueError("Invalid CSV format. First column must be 'Marker'.")

        new_types = header[1:]

        # Read all states from CSV into a temporary map
        csv_states = {}
        for row in reader:
            if not row: continue
            ch_name = row[0]
            for i, val in enumerate(row[1:]):
                if i >= len(new_types): break
                c_type = new_types[i]
                state = 0
                if val == "+": state = 1
                elif val == "-": state = 2
                csv_states[(ch_name, c_type)] = state

    known = set(channel_names)
    states = {(ch, ct): st for (ch, ct), st in csv_states.items() if st and ch in known}
    ignored = sorted({ch for ch, _ in csv_states} - known)
    return new_types, states, ignored


def state_to_dict(cell_types: list, states: dict) -> dict:
    """The JSON form a project saves (PhenotypingTab.export_state)."""
    return {"cell_types": list(cell_types),
            "states": [[ch, ct, int(st)] for (ch, ct), st in states.items() if st]}


def dict_to_state(state: dict):
    """(cell types, states) from state_to_dict's form."""
    cell_types = list(state.get("cell_types", []))
    states = {}
    for entry in state.get("states", []):
        try:
            ch, ct, st = entry
        except (TypeError, ValueError):
            continue
        states[(ch, ct)] = int(st)
    return cell_types, states


def gate(cell_positivity: dict, defs: dict,
         progress: Optional[Callable[[int, int], None]] = None,
         on_type: Optional[Callable] = None):
    """Gate cells into types by their positivity.

    cell_positivity: {marker: per-pixel state map} (0 background, 1 negative,
    2 positive). A type's cells are those matching every one of its criteria;
    a type with a marker that has no positivity is skipped. Returns
    ([(type name, binary mask, colour)], Unknown mask or None): types in
    definition order (those with no cells left out), and the cells that
    matched none. on_type(name, mask, colour) is called as each type is found.
    """
    from opal_studio.core.channels import generate_spaced_colors

    some_map = next(iter(cell_positivity.values()))
    h, w = some_map.shape

    colors = generate_spaced_colors(len(defs) + 10)

    total_types = len(defs)
    any_identified_mask = np.zeros((h, w), dtype=bool)
    types = []

    for i, (type_name, criteria) in enumerate(defs.items()):
        if not criteria:
            if progress:
                progress(i + 1, total_types)
            continue

        valid_mask = np.ones((h, w), dtype=bool)
        criteria_met = True
        for marker_name, required_state in criteria.items():
            if marker_name in cell_positivity:
                # pos_lut values: 1=negative, 2=positive
                target_val = 2 if required_state == 1 else 1
                valid_mask &= (cell_positivity[marker_name] == target_val)
            else:
                criteria_met = False
                break

        if criteria_met and np.any(valid_mask):
            any_identified_mask |= valid_mask
            type_data = np.zeros((h, w), dtype=np.uint8)
            type_data[valid_mask] = 1 # Binary mask for this type
            types.append((type_name, type_data, tuple(colors[i % len(colors)])))
            if on_type is not None:
                on_type(*types[-1])
        if progress:
            progress(i + 1, total_types)

    # Unknown: cells that matched nothing. some_map > 0 covers all pixels that
    # belong to any cell (negative or positive).
    is_cell = (some_map > 0)
    unknown_mask = is_cell & (~any_identified_mask)
    unknown = None
    if np.any(unknown_mask):
        unknown = np.zeros((h, w), dtype=np.uint8)
        unknown[unknown_mask] = 1
    return types, unknown


def positivity_maps(layers) -> dict:
    """{marker: per-pixel state map} from (key, label map, pos_lut) triples."""
    cell_positivity = {}
    for key, label_map, lut in layers:
        max_label = int(label_map.max())
        if max_label >= len(lut):
            safe_lut = np.zeros(max_label + 1, dtype=np.int16)
            safe_lut[:len(lut)] = lut
        else:
            safe_lut = lut
        cell_positivity[key] = safe_lut[label_map]
    return cell_positivity


def cluster_types(cell_ids, cluster_labels, marker_luts: dict, defs: dict,
                  pos_cutoff: float = 0.60, neg_cutoff: float = 0.20) -> dict:
    """{cluster id: cell type} from each cluster's share of positive cells.

    A marker is positive for a cluster when at least pos_cutoff of its
    classified cells are positive, negative at or below neg_cutoff, mixed in
    between. A cluster takes the first type all of whose criteria it meets,
    else "Unknown".
    """
    real_clusters = np.unique(cluster_labels)
    real_clusters = real_clusters[real_clusters >= 0]

    # Step 1: per-cluster, per-marker positivity fraction → state
    # State: 1 = positive, 2 = negative, 0 = neutral/mixed
    cluster_states: dict[int, dict[str, int]] = {}
    for cluster_id in real_clusters:
        cells = cell_ids[cluster_labels == cluster_id]
        states_for_cluster: dict[str, int] = {}
        for marker_name, lut in marker_luts.items():
            max_cell = int(cells.max()) if len(cells) else 0
            if max_cell >= len(lut):
                safe_lut = np.zeros(max_cell + 1, dtype=np.int16)
                safe_lut[:len(lut)] = lut
            else:
                safe_lut = lut
            cell_states = safe_lut[cells]
            valid = cell_states[cell_states > 0]
            if len(valid) == 0:
                states_for_cluster[marker_name] = 0
                continue
            pos_fraction = float(np.sum(valid == 2)) / len(valid)
            if pos_fraction >= pos_cutoff:
                states_for_cluster[marker_name] = 1
            elif pos_fraction <= neg_cutoff:
                states_for_cluster[marker_name] = 2
            else:
                states_for_cluster[marker_name] = 0
        cluster_states[int(cluster_id)] = states_for_cluster

    # Step 2: match each cluster to the first matching phenotype
    cluster_to_type: dict[int, str] = {}
    for cluster_id in real_clusters:
        c_states = cluster_states[int(cluster_id)]
        assigned = None
        for type_name, criteria in defs.items():
            if not criteria:
                continue
            if all(c_states.get(m, 0) == req for m, req in criteria.items()):
                assigned = type_name
                break
        cluster_to_type[int(cluster_id)] = assigned or "Unknown"
    return cluster_to_type
