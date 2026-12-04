"""Cell outlines from a label image, traced along the pixel edges.

Each outline follows the edges of the pixels (a staircase), like QuPath's own
contour tracing, so its area equals the pixel count and the polygon is always
valid: one-pixel-wide parts and corner-touching pixels never make the ring
cross or touch itself. Coordinates are pixel corners, so pixel (row r, col c)
spans x in [c, c+1] and y in [r, r+1].

Only the outer boundary is kept (holes are filled). A label made of several
separate pieces gets one ring per piece; pixels touching only at a corner count
as separate pieces.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

# Pixel sides in tracing order: top, right, bottom, left. The ring runs clockwise
# on screen (y down) with the cell on its right-hand side.
_DR = np.array([-1, 0, 1, 0])   # outward normal of each side (row, col)
_DC = np.array([0, 1, 0, -1])
_VX = np.array([0, 1, 1, 0])    # start corner of each side, relative to the pixel
_VY = np.array([0, 0, 1, 1])


@njit(nogil=True, cache=True)
def _trace_labels(labels, lids, boxes):
    """Trace the outlines of ``lids``; boxes[k] = (r0, c0, r1, c1) of lids[k].

    Returns the corner points of all rings (int32, N x 2, as x, y; each ring
    closed by repeating its first point), the end index of each ring in that
    array and the label of each ring.
    """
    xy = np.empty((4096, 2), np.int32)
    n = 0
    ring_ends = np.empty(256, np.int64)
    ring_lids = np.empty(256, np.int64)
    nr = 0
    for k in range(lids.size):
        lid = lids[k]
        r0, c0, r1, c1 = boxes[k, 0], boxes[k, 1], boxes[k, 2], boxes[k, 3]
        h = r1 - r0 + 2
        w = c1 - c0 + 2
        # Crop with a one-pixel border: 1 = cell, 2 = not yet reached.
        m = np.full((h, w), 2, np.uint8)
        for r in range(r0, r1):
            for c in range(c0, c1):
                if labels[r, c] == lid:
                    m[r - r0 + 1, c - c0 + 1] = 1

        # Flood the outside (0) from the corner, 4-connected. What stays 2 is a
        # hole and becomes part of the cell.
        stack = np.empty(h * w, np.int64)
        m[0, 0] = 0
        stack[0] = 0
        top = 1
        while top > 0:
            top -= 1
            r = stack[top] // w
            c = stack[top] % w
            for d in range(4):
                rr = r + _DR[d]
                cc = c + _DC[d]
                if 0 <= rr < h and 0 <= cc < w and m[rr, cc] == 2:
                    m[rr, cc] = 0
                    stack[top] = rr * w + cc
                    top += 1
        for r in range(h):
            for c in range(w):
                if m[r, c] == 2:
                    m[r, c] = 1

        # Each piece's first pixel in raster order has a top edge and a left
        # edge, so its top edge starts at a corner: start every ring there.
        seen = np.zeros((h, w), np.bool_)
        for r in range(1, h - 1):
            for c in range(1, w - 1):
                if m[r, c] != 1 or m[r - 1, c] != 0 or seen[r, c]:
                    continue
                pr, pc, s, prev = r, c, 0, -1
                ring_start = n
                while True:
                    if s == 0:
                        seen[pr, pc] = True
                    if s != prev:   # direction changed: this edge starts at a corner
                        if n == xy.shape[0]:
                            grown = np.empty((2 * n, 2), np.int32)
                            grown[:n] = xy
                            xy = grown
                        xy[n, 0] = pc + _VX[s] + c0 - 1
                        xy[n, 1] = pr + _VY[s] + r0 - 1
                        n += 1
                        prev = s
                    # Next edge: turn right (same pixel), go straight, or turn
                    # left (diagonal pixel). Turning right first keeps pixels
                    # that touch only at a corner apart.
                    t = (s + 1) % 4
                    ar = pr + _DR[t]
                    ac = pc + _DC[t]
                    if m[ar, ac] == 0:
                        s = t
                    elif m[ar + _DR[s], ac + _DC[s]] == 0:
                        pr, pc = ar, ac
                    else:
                        pr, pc, s = ar + _DR[s], ac + _DC[s], (s + 3) % 4
                    if pr == r and pc == c and s == 0:
                        break
                # Close the ring by repeating its first corner.
                if n == xy.shape[0]:
                    grown = np.empty((2 * n, 2), np.int32)
                    grown[:n] = xy
                    xy = grown
                xy[n] = xy[ring_start]
                n += 1
                if nr == ring_ends.size:
                    ring_ends = np.concatenate((ring_ends, np.empty(nr, np.int64)))
                    ring_lids = np.concatenate((ring_lids, np.empty(nr, np.int64)))
                ring_ends[nr] = n
                ring_lids[nr] = lid
                nr += 1
    return xy[:n], ring_ends[:nr], ring_lids[:nr]


@njit(nogil=True, cache=True)
def _bounding_boxes(labels, n):
    """Boxes (r0, c0, r1, c1) of labels 0..n; r1 is -1 for absent labels."""
    boxes = np.empty((n + 1, 4), np.int64)
    boxes[:, 0] = labels.shape[0]
    boxes[:, 1] = labels.shape[1]
    boxes[:, 2] = -1
    boxes[:, 3] = -1
    for r in range(labels.shape[0]):
        for c in range(labels.shape[1]):
            v = labels[r, c]
            if v > 0:
                b = boxes[v]
                b[0] = min(b[0], r)
                b[1] = min(b[1], c)
                b[2] = max(b[2], r + 1)
                b[3] = max(b[3], c + 1)
    return boxes


def _to_qpolygons(xy, ends):
    """One QPolygonF per ring, read from a single serialized buffer: much
    faster than creating every QPointF from Python."""
    from PySide6.QtCore import QByteArray, QDataStream
    from PySide6.QtGui import QPolygonF

    counts = np.diff(ends, prepend=0)
    # QDataStream format of a QPolygonF: big-endian uint32 count, then x, y doubles.
    buf = np.empty(4 * counts.size + 16 * len(xy), np.uint8)
    head = (4 * np.arange(counts.size) + 16 * (ends - counts))[:, None] + np.arange(4)
    is_head = np.zeros(buf.size, bool)
    is_head[head] = True
    buf[head] = counts.astype(">u4").view(np.uint8).reshape(-1, 4)
    buf[~is_head] = xy.astype(">f8").view(np.uint8).ravel()

    stream = QDataStream(QByteArray(buf.tobytes()))
    polygons = []
    for _ in range(counts.size):
        poly = QPolygonF()
        stream >> poly
        polygons.append(poly)
    return polygons


def label_rings(labels: np.ndarray, n_threads: int | None = None):
    """Trace all labels in parallel threads.

    Returns a list of (xy, ring_ends, ring_labels) chunks as from
    _trace_labels, in label order, and the boxes array of _bounding_boxes.
    """
    labels = np.asarray(labels)
    if labels.dtype == bool:
        labels = labels.view(np.uint8)
    n = int(labels.max()) if labels.size else 0
    if n <= 0:
        return [], None
    boxes = _bounding_boxes(labels, n)
    lids = np.flatnonzero(boxes[:, 2] >= 0)
    n_threads = n_threads or os.cpu_count() or 1
    chunks = np.array_split(lids, min(lids.size, n_threads * 4))
    with ThreadPoolExecutor(min(n_threads, len(chunks))) as pool:
        results = list(pool.map(lambda ids: _trace_labels(labels, ids, boxes[ids]), chunks))
    return results, boxes


def label_contours(labels: np.ndarray, n_threads: int | None = None) -> dict:
    """Outlines of every label, in the app's contour_data format:
    {label_id: {"polygons": [closed QPolygonF, ...], "bbox": [y0, x0, y1, x1]}}.
    """
    results, boxes = label_rings(labels, n_threads)
    out = {}
    for xy, ends, ring_lids in results:
        for lid, poly in zip(ring_lids.tolist(), _to_qpolygons(xy, ends)):
            entry = out.get(lid)
            if entry is None:
                r0, c0, r1, c1 = boxes[lid].tolist()
                entry = out[lid] = {"polygons": [], "bbox": [r0, c0, r1, c1]}
            entry["polygons"].append(poly)
    return out
