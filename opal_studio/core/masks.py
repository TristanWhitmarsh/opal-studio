"""Label-map operations shared by the GUI and the MCP server.

Qt-free: plain NumPy label arrays in, label arrays out.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import find_boundaries


def expand_labels_watershed(labels, expansion_pixels=6):
    """
    Expand labeled regions using watershed, ensuring touching cells are separated.
    """
    # 1. Create the expansion mask
    mask = labels > 0
    distances = distance_transform_edt(~mask)
    expansion_mask = distances <= expansion_pixels

    # 2. Define the Topography
    elevation = distances

    # 3. Create Markers
    boundaries = find_boundaries(labels, mode='inner')
    markers = labels.copy()
    markers[boundaries] = 0
    
    # 3b. Safety: Resurrection for tiny cells
    unique_labels = np.unique(labels)
    unique_markers = np.unique(markers)
    if len(unique_labels) != len(unique_markers):
        lost_cells = np.setdiff1d(unique_labels, unique_markers)
        lost_cells = lost_cells[lost_cells != 0]
        
        if len(lost_cells) > 0:
            for cell_id in lost_cells:
                coords = np.argwhere(labels == cell_id)
                if len(coords) > 0:
                    center = coords.mean(axis=0).astype(int)
                    markers[center[0], center[1]] = cell_id

    # 4. Apply watershed with explicit types for Cython compatibility
    from skimage.segmentation import watershed
    expanded_labels = watershed(
        elevation.astype(np.float32),
        markers=markers.astype(np.int32),
        mask=expansion_mask,
        watershed_line=True
    )
    
    return expanded_labels


def expand_labels_labelmap(labels, expansion_pixels=6):
    """
    Expand labeled regions by simple dilation, preserving each cell's integer label value.
    Touching cells overwrite each other based on proximity (Voronoi-style via distance transform),
    with no watershed separation lines.
    """
    from skimage.segmentation import expand_labels
    return expand_labels(labels, distance=expansion_pixels)


def instance_labels(mask_ch):
    """The label map of a mask channel: one integer ID per cell.

    An expanded mask keeps its IDs in processed_data, and a label map is its own
    answer. Any other binary mask is separated into cells. That has to be
    4-connected: the watershed line of expand_labels_watershed only separates cells
    left/right and up/down, so neighbours can still meet at a corner, and counting
    corners as connected merges them, until a whole image can become one cell. Each
    expanded cell is itself 4-connected, so this does not split cells either.
    """
    if mask_ch.processed_data is not None:
        return mask_ch.processed_data
    labels = mask_ch.mask_data
    foreground = labels > 0
    if foreground.any() and labels.max() == labels[foreground].min():
        from scipy import ndimage
        return ndimage.label(foreground)[0].astype(np.int32)
    return labels


def _simple_merge_masks(masks: list[np.ndarray]) -> np.ndarray:
    """Overlay label masks in list order (top → bottom), later masks winning.

    Each mask is laid onto the running result in order.  Wherever a cell in the
    current mask overlaps one or more cells already placed by an earlier mask,
    those earlier cells are removed **in full** (not just the overlapping
    pixels) and the current cell takes their place.  Labels are offset per mask
    so every surviving cell keeps a unique id.

    Parameters
    ----------
    masks:
        2-D integer label arrays (0 = background), all the same shape, ordered
        top-to-bottom as shown in the Merge tab's list.

    Returns
    -------
    np.ndarray
        int32 label array with the merged cells.
    """
    result = np.zeros_like(np.asarray(masks[0]), dtype=np.int32)
    offset = 0
    for m in masks:
        m = np.asarray(m, dtype=np.int32)
        fg = m > 0
        if not fg.any():
            continue
        # Earlier cells that this mask's foreground touches — evict them whole.
        overlapped = np.unique(result[fg])
        overlapped = overlapped[overlapped > 0]
        if overlapped.size:
            result[np.isin(result, overlapped)] = 0
        # Place this mask's cells, offsetting ids to stay globally unique.
        result[fg] = m[fg] + offset
        offset = int(result.max())
    return result


def filter_size(labels: np.ndarray, min_size, max_size) -> np.ndarray:
    """Keep the objects whose area (pixels) is within [min_size, max_size]."""
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0 # Ignore background

    mask_keep = (sizes >= min_size) & (sizes <= max_size)

    valid_labels = np.where(mask_keep)[0]
    mapper = np.zeros(len(sizes), dtype=np.int32)
    mapper[valid_labels] = valid_labels
    return mapper[labels]


#: CellSampler strategies, as the GUI's Merge tab offers them, and the suffix
#: each result's name takes.
MERGE_STRATEGIES = {"simple": "Merged", "pop": "Sampled_Count", "j1": "Sampled_Jac",
                    "cstd": "Sampled_Var"}


def merge_masks(labels_list: list, merit: str = "pop", nsize: int = 40):
    """Merge several masks into one; returns (labels, name).

    "simple" lays the masks down in order, a later mask's cell evicting any
    earlier cell it overlaps. "pop" (largest cell count), "j1" (highest
    Jaccard) and "cstd" (minimum area variance) are CellSampler's strategies,
    which pick, in neighbourhoods of nsize pixels, the mask that does best.
    CellSampler numbers its cells in a random order, so the objects of two
    runs are the same but their IDs are not.
    """
    if merit == "simple":
        # Simple merge: lay each mask down top → bottom.  A new
        # cell that overlaps a cell from an earlier mask evicts
        # that earlier cell entirely and takes its place, so the
        # lower masks in the list win any overlap.
        return _simple_merge_masks(labels_list), "Merged"
    from opal_studio.uber import UBM
    carray = np.stack(labels_list)
    joint_mask, method_mask = UBM(carray).form_um(merit=merit, nsize=nsize)
    mask_result = joint_mask.astype(np.int32)

    merit_suffixes = {"pop": "_Count", "j1": "_Jac", "cstd": "_Var"}
    suffix = merit_suffixes.get(merit, f"_{merit}")
    return mask_result, f"Sampled{suffix}"

