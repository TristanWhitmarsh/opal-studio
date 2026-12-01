"""Server-side state: open datasets and their layers, under short IDs.

Arrays never leave the server; tools refer to them by ID (datasets "D1", layers
"L1") or by name, and get short text summaries back.
"""

from __future__ import annotations

import threading
from typing import Optional

from opal_studio.core.dataset import Dataset, Layer


class Store:
    def __init__(self):
        self._lock = threading.RLock()
        self._datasets: dict[str, Dataset] = {}
        self._next_dataset = 1
        self._next_layer = 1

    # ── Datasets ────────────────────────────────────────────────────────────
    def add_dataset(self, ds: Dataset) -> str:
        with self._lock:
            ds_id = f"D{self._next_dataset}"
            self._next_dataset += 1
            self._datasets[ds_id] = ds
            for layer in ds.layers:
                self._assign(layer)
            return ds_id

    def dataset(self, ref: Optional[str]) -> tuple[str, Dataset]:
        """The dataset *ref* names; the most recently opened one if ref is None."""
        with self._lock:
            if not self._datasets:
                raise ValueError("no dataset is open; use open_data first")
            if ref is None or ref == "":
                ds_id = next(reversed(self._datasets))
                return ds_id, self._datasets[ds_id]
            key = ref.strip().upper()
            if key in self._datasets:
                return key, self._datasets[key]
            raise ValueError(f"no dataset {ref!r}; open: {', '.join(self._datasets)}")

    def datasets(self) -> list[tuple[str, Dataset]]:
        with self._lock:
            return list(self._datasets.items())

    def close(self, ref: Optional[str]) -> tuple[str, Dataset]:
        """Forget a dataset and its layers; close its file if nothing else uses it."""
        with self._lock:
            ds_id, ds = self.dataset(ref)
            del self._datasets[ds_id]
            still_used = any(other.source is ds.source for other in self._datasets.values())
        if not still_used:
            ds.source.close()
        return ds_id, ds

    # ── Layers ──────────────────────────────────────────────────────────────
    def _assign(self, layer: Layer) -> None:
        if not layer.id:
            layer.id = f"L{self._next_layer}"
            self._next_layer += 1

    def add_layer(self, ds: Dataset, layer: Layer, unique: bool = True) -> Layer:
        """Add a layer, with an ID. unique=False keeps its name as is: a
        positivity layer is named after its marker, as in the GUI."""
        with self._lock:
            if unique:
                layer.name = ds.unique_name(layer.name)
            self._assign(layer)
            ds.layers.append(layer)
            return layer

    #: Groups of layer kinds a tool can ask for by one name.
    KIND_GROUPS = {"image": ("channel", "derived"),
                   "labels": ("mask", "positivity", "type")}

    @staticmethod
    def layer(ds: Dataset, ref: str, kind=None) -> Layer:
        """A layer by ID ("L3"), exact name, case-insensitive name, or a unique
        part of a name ("191Ir" for "191Ir_DNA").

        kind restricts the search: a layer kind, a tuple of kinds, or "image"
        (channels and derived channels) / "labels" (masks, positivity, types).
        """
        if isinstance(kind, str):
            kinds = Store.KIND_GROUPS.get(kind, (kind,))
        else:
            kinds = tuple(kind) if kind else None
        pool = [l for l in ds.layers if kinds is None or l.kind in kinds]
        what = f"{kind if isinstance(kind, str) else '/'.join(kinds)} layer" if kinds else "layer"
        r = ref.strip()
        for test in (lambda l: l.id.upper() == r.upper(),
                     lambda l: l.name == r,
                     lambda l: l.name.casefold() == r.casefold()):
            hits = [l for l in pool if test(l)]
            if len(hits) == 1:
                return hits[0]
        hits = [l for l in pool if r.casefold() in l.name.casefold()]
        if len(hits) == 1:
            return hits[0]
        # "DNA" once "191Ir_DNA_Median1" exists: the one original channel wins.
        originals = [l for l in hits if l.kind == "channel"]
        if len(originals) == 1:
            return originals[0]
        if len(hits) > 1:
            raise ValueError(f"{ref!r} matches several {what}s: "
                             + ", ".join(f"{l.id} {l.name}" for l in hits[:12]))
        names = ", ".join(f"{l.id} {l.name}" for l in pool[:40])
        raise ValueError(f"no {what} {ref!r}. Available: {names or 'none'}")
