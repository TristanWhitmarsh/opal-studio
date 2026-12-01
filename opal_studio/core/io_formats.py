"""File formats of the File menu: label stacks (OME-TIFF), outlines (GeoJSON),
virtual brightfield. Qt-free; moved out of MainWindow's import/export handlers so
the GUI and the MCP server read and write the same files.

Outlines are rings: lists of [x, y] points in image coordinates (pixel centres
at +0.5), closed (the last point repeats the first).
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Label stacks (masks, cell masks, cell types) as OME-TIFF
# ──────────────────────────────────────────────────────────────────────────────

def ome_tif_path(path: str) -> str:
    """The path with an .ome.tif extension, as the export dialogs add it."""
    if not path.lower().endswith(".ome.tif") and not path.lower().endswith(".ome.tiff"):
        path += ".ome.tif"
    return path


def write_label_stack(path: str, masks: list, names: list, types: bool = False) -> None:
    """Masks as one OME-TIFF (C, H, W), each channel named. Label maps are
    uint16 (uint32 when an ID needs it); type masks uint8."""
    import tifffile
    if types:
        data = np.stack(masks).astype(np.uint8)
    else:
        data = np.stack(masks) # (C, H, W)
        # Ensure uint16 or uint32 if labels are large
        if data.max() < 65535:
            data = data.astype(np.uint16)
        else:
            data = data.astype(np.uint32)
    tifffile.imwrite(
        path,
        data,
        ome=True,
        metadata={'axes': 'CYX', 'Channel': {'Name': names}},
        compression='zlib'
    )


def read_label_stack(path: str, fallback: str = "Imported Mask {}"):
    """(data (C, H, W), names) from an OME-TIFF or TIFF label stack; channels
    without a name get fallback.format(i)."""
    import tifffile
    with tifffile.TiffFile(path) as tif:
        data = tif.series[0].asarray()
        if data.ndim == 2:
            data = data[np.newaxis, ...]
        names = []
        try:
            ome_xml = tif.ome_metadata
            if ome_xml:
                root = ET.fromstring(ome_xml)
                ns = {"ome": "http://www.openmicroscopy.org/Schemas/OME/2016-06"}
                channels = root.findall(".//ome:Channel", ns)
                if not channels:
                    channels = root.findall(".//{*}Channel")
                for ch_xml in channels:
                    names.append(ch_xml.get("Name") or ch_xml.get("ID"))
        except Exception:
            pass
    for i in range(len(names), data.shape[0]):
        names.append(fallback.format(i))
    return data, names


def mask_entries(data, names, target: str = "mask"):
    """[(name, is_cell, int32 label map)] from an imported mask stack.

    "Cell: " / "Mask: " name prefixes say what each was; without one, target
    ("mask" or "cell") decides.
    """
    out = []
    for i in range(data.shape[0]):
        name = names[i]
        # Determine if it's a cell mask or normal mask
        is_cell = name.startswith("Cell: ")
        is_reg_mask = name.startswith("Mask: ")

        # If prefix is missing, use the target requested by the user
        final_is_cell = is_cell
        if not is_cell and not is_reg_mask:
            final_is_cell = (target == "cell")

        # Clean up name
        clean_name = name
        if is_cell: clean_name = name[len("Cell: "):]
        elif is_reg_mask: clean_name = name[len("Mask: "):]
        out.append((clean_name, final_is_cell, data[i].astype(np.int32)))
    return out


def type_entries(data, names):
    """[(name, int32 mask)] from an imported cell-type stack ("Type: " stripped)."""
    out = []
    for i in range(data.shape[0]):
        name = names[i]
        clean_name = name[len("Type: "):] if name.startswith("Type: ") else name
        out.append((clean_name, data[i].astype(np.int32)))
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Outlines
# ──────────────────────────────────────────────────────────────────────────────

def label_contours(labels: np.ndarray) -> dict:
    """{label: {"polygons": [ring, ...], "bbox": [y0, x0, y1, x1]}} of a label map.

    Each ring is a closed [[x, y], ...] list at pixel centres (OpenCV external
    contours, simplified).
    """
    import cv2
    from scipy.ndimage import find_objects
    objs = find_objects(labels)
    contour_data = {}

    for i, loc in enumerate(objs):
        if loc is None: continue
        label_id = i + 1

        crop = labels[loc]
        binary_crop = (crop == label_id).astype(np.uint8)

        # Use OpenCV for much faster contour finding
        cnts, _ = cv2.findContours(binary_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts: continue

        polygons = []
        offset = (loc[1].start + 0.5, loc[0].start + 0.5)   # (x, y)
        for c in cnts:
            if len(c) < 3: continue
            # Offset back to original image space.
            pts = (c.reshape(-1, 2) + offset).tolist()
            # Close the polygon
            pts.append(pts[0])
            polygons.append(pts)

        if polygons:
            contour_data[label_id] = {
                "polygons": polygons,
                "bbox": [loc[0].start, loc[1].start, loc[0].stop, loc[1].stop] # [y0, x0, y1, x1]
            }
    return contour_data


def contours_geojson(contours: dict) -> dict:
    """Outlines of cells as QuPath detections: {label: [ring, ...]} -> GeoJSON."""
    features = []

    for label_id, polygons in contours.items():
        if not polygons: continue

        coordinates = []
        for poly in polygons:
            ring = [list(p) for p in poly]
            # GeoJSON rings must be closed (first and last coordinate identical)
            if ring and ring[0] != ring[-1]:
                ring.append(ring[0])

            if len(ring) >= 4: # Minimum 4 points for a valid closed polygon (triangle: a, b, c, a)
                coordinates.append(ring)

        if not coordinates: continue

        # Cells are QuPath detections, unnamed like QuPath's own. The label ID
        # goes in the measurement table rather than the Hierarchy view.
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": coordinates
            },
            "properties": {
                "objectType": "detection",
                "measurements": {"Label": int(label_id)}
            }
        }

        if len(coordinates) > 1:
            # If multiple disconnected parts, represent as MultiPolygon
            feature["geometry"]["type"] = "MultiPolygon"
            feature["geometry"]["coordinates"] = [[ring] for ring in coordinates]

        features.append(feature)

    return {
        "type": "FeatureCollection",
        "features": features
    }


def regions_geojson(regions: list) -> dict:
    """Regions as QuPath annotations: [(name, {id: [ring, ...]})] -> GeoJSON."""
    features = []
    for name, contour in regions:
        for label_id, polygons in contour.items():
            if not polygons: continue

            coordinates = []
            for poly in polygons:
                ring = [list(p) for p in poly]
                # GeoJSON rings must be explicitly closed (first coord == last coord).
                # Strip any existing closing duplicate first, then re-append, to avoid
                # a double-closing point when the stored polygon is already closed.
                if len(ring) >= 2 and ring[0][0] == ring[-1][0] and ring[0][1] == ring[-1][1]:
                    ring = ring[:-1]
                if len(ring) < 3:
                    continue
                ring.append(ring[0])  # explicit closure
                coordinates.append(ring)

            if not coordinates: continue

            feature = {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": coordinates},
                "properties": {"objectType": "annotation", "name": name}
            }
            if len(coordinates) > 1:
                feature["geometry"]["type"] = "MultiPolygon"
                feature["geometry"]["coordinates"] = [[ring] for ring in coordinates]
            features.append(feature)
    return {"type": "FeatureCollection", "features": features}


def write_geojson(path: str, collection: dict) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(collection, f)


def read_geojson_features(path: str) -> list:
    """The features of a GeoJSON file, in any of the shapes QuPath writes.

    Accept the several shapes QuPath emits as well as our own export:
      - a FeatureCollection: {"type": "FeatureCollection", "features": [...]}
      - a bare list of features: [{...}, {...}]   (QuPath multi-object export)
      - a single bare Feature: {"type": "Feature", ...}  (QuPath single-object export)
    """
    with open(path, 'r', encoding='utf-8') as f:
        geojson_data = json.load(f)
    if isinstance(geojson_data, list):
        return geojson_data
    if isinstance(geojson_data, dict) and geojson_data.get("type") == "Feature":
        return [geojson_data]
    return geojson_data.get("features", [])


def contours_from_features(features: list, h: int, w: int):
    """(label map, {label: {"rings": [ring, ...], "bbox": [...]}}) from outline
    features: each Polygon / MultiPolygon (outer rings) becomes one label,
    filled at the pixels whose centres it covers."""
    import cv2
    labels = np.zeros((h, w), dtype=np.int32)
    contour_data = {}

    label_id = 1
    for feat in features:
        geom = feat.get("geometry", {})
        geom_type = geom.get("type", "")
        coords = geom.get("coordinates", [])

        if geom_type == "Polygon" and coords:
            rings = [coords[0]]
        elif geom_type == "MultiPolygon" and coords:
            rings = [sub[0] for sub in coords if sub]
        else:
            continue

        polygons = []
        all_xs, all_ys = [], []
        for ring_coords in rings:
            if len(ring_coords) < 3:
                continue
            # Coordinates are stored at pixel-centres (+0.5 offset from the contours).
            # Subtract 0.5 before rounding so each centre maps back to its origin pixel.
            pts_np = np.array([[c[0] - 0.5, c[1] - 0.5] for c in ring_coords], dtype=np.float64)
            pts_np = np.round(pts_np).astype(np.int32)
            pts_np[:, 0] = np.clip(pts_np[:, 0], 0, w - 1)
            pts_np[:, 1] = np.clip(pts_np[:, 1], 0, h - 1)
            cv2.fillPoly(labels, [pts_np], label_id)

            points = [[c[0], c[1]] for c in ring_coords]
            # Ensure closed ring
            if points[0][0] != points[-1][0] or points[0][1] != points[-1][1]:
                points.append(points[0])
            polygons.append(points)
            all_xs.extend(c[0] for c in ring_coords)
            all_ys.extend(c[1] for c in ring_coords)

        if polygons:
            contour_data[label_id] = {
                "rings": polygons,
                "bbox": [min(all_ys), min(all_xs), max(all_ys), max(all_xs)]
            }
            label_id += 1
    return labels, contour_data


def region_parts(features: list, existing: int = 0) -> list:
    """[(name, closed ring)] for each part of each region feature, named from the
    feature (or "Region N" counting on from existing); parts under three points
    are dropped."""
    from opal_studio.region_io import geojson_region_parts
    parts = []
    for feat in features:
        fallback_name = f"Region {existing + len(parts) + 1}"
        parts.extend(geojson_region_parts(feat, fallback_name))
    out = []
    for name, ring_coords in parts:
        points = [[c[0], c[1]] for c in ring_coords]
        # Normalise: strip any existing closing duplicate, then always re-append it.
        if len(points) >= 2 and points[0][0] == points[-1][0] and points[0][1] == points[-1][1]:
            points = points[:-1]
        if len(points) < 3:
            continue
        points.append(points[0])  # explicit closure — first == last
        out.append((name, points))
    return out


def write_brightfield(path: str, rgb: np.ndarray) -> None:
    import tifffile
    tifffile.imwrite(
        path,
        rgb,
        ome=True,
        photometric="rgb",
        metadata={"axes": "YXS"},
    )
