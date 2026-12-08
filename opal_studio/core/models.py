"""Which models each segmentation method offers, and what input they take.

Qt-free. The GUI's segmentation tabs list these in their model menus, and the
MCP server's list_models / segment use the same lists and rules.
"""

from __future__ import annotations

#: Models the libraries ship (data None: the library fetches them itself), or
#: Opal Studio fetches from their authors (a store reference), listed first.
_FIXED = {
    "stardist": ["2D_versatile_fluo", "2D_paper_dsb2018", "2D_versatile_he"],
    "cellpose": ["nuclei", "cyto", "cyto2", "cyto3"],
    "omnipose": ["bact_phase_omni", "bact_fluor_omni", "worm_omni", "worm_bact_omni",
                 "worm_high_res_omni", "cyto2_omni", "plant_omni"],
    "instanseg": ["single_channel_nuclei", "fluorescence_nuclei_and_cells", "brightfield_nuclei"],
    "mesmer": ["Default (DeepCell)"],
    "maskrcnn": [],
    "hoverfast": [],
}

#: Models that take the brightfield RGB scan, and nothing else.
RGB_MODELS = {
    "stardist": {"2D_versatile_he"},
    "instanseg": {"brightfield_nuclei"},
    "maskrcnn": {"Tissue nucleus H&E", "Tissue nucleus IHC"},
    "hoverfast": {"Cross-tissue H&E"},
}

#: Models that take fluorescence channels only (never the RGB scan).
CHANNEL_ONLY_MODELS = {"maskrcnn": {"Fluorescent cytoplasm"}}

#: Cellpose models that take a membrane (or cytoplasm) channel and an optional
#: nuclear one; the others take one channel.
CELLPOSE_TWO_CHANNEL = {"cyto", "cyto2", "cyto3"}

#: InstanSeg models that take any number of channels as one image.
INSTANSEG_MULTICHANNEL = {"fluorescence_nuclei_and_cells"}

#: Cellpose's defaults per model: (diameter, cellprob_threshold, flow_threshold);
#: the GUI resets its fields to these when the model changes.
CELLPOSE_DEFAULTS = {"nuclei": ("6.5", "0.0", "0.4"), "cyto": ("30", "0.0", "0.4"),
                     "cyto2": ("30", "0.0", "0.4"), "cyto3": ("30", "0.0", "0.4")}


def _fixed_entries(method: str) -> list[tuple[str, object]]:
    from opal_studio import model_store as ms
    entries = []
    for name in _FIXED.get(method, []):
        key = f"{method}/{name}"
        entries.append((name, ms.ref(key) if key in ms.MODELS else None))
    return entries


def _dedupe(entries):
    """Drop repeated model names, keeping the first -- a published model and a
    stray local copy of it would otherwise both be listed."""
    seen, out = set(), []
    for name, data in entries:
        if name not in seen:
            seen.add(name)
            out.append((name, data))
    return out


def catalog(method: str) -> list[tuple[str, object]]:
    """[(name, data)] in menu order. data is None for a model the library fetches
    by name, a store reference ("store:...") for one Opal Studio fetches, or a
    path for a custom Omnipose model."""
    from opal_studio import model_store as ms
    entries = _fixed_entries(method)
    if method == "omnipose":
        # Omnipose models someone has placed in the models directory.
        for base in ms.search_dirs():
            models_dir = base / "omnipose"
            if not models_dir.is_dir():
                continue
            for path in sorted(models_dir.iterdir()):
                if path.is_file() and path.suffix not in (".txt", ".ipynb"):
                    entries.append((f"Custom: {path.name[:30]}...", str(path)))
        return entries
    entries += [(m.name, ms.ref(m.key)) for m in ms.for_method(method)]
    entries += [(k.split("/", 1)[1], ms.ref(k)) for k in ms.local_models(method)]
    return _dedupe(entries)


def takes_rgb(method: str, model: str) -> bool:
    return model in RGB_MODELS.get(method, set())


def model_status(data) -> str:
    """Where a catalogue entry's weights come from, and whether they are here."""
    from opal_studio import model_store as ms
    if data is None:
        return "fetched by the library on first use"
    if isinstance(data, str) and ms.is_ref(data):
        key = data[len(ms.STORE_PREFIX):]
        spec = ms.MODELS.get(key)
        here = ms.find(key) is not None
        origin = f"{spec.source}, {spec.licence}" if spec else "local folder"
        return f"{'installed' if here else 'downloaded on first use'} ({origin})"
    return f"custom file {data}"
