"""Channel preprocessing and virtual brightfield, without Qt.

Moved out of MainWindow (_run_preprocessing, _run_brightfield) so the GUI and
the MCP server filter channels the same way. A filter returns a new image and
the suffix its channel's name takes.
"""

from __future__ import annotations

import numpy as np

#: The Filter tab's filters, and their parameters with the GUI's defaults.
FILTERS = {
    "median": {"filter_value": 3},
    "opening": {"filter_value": 3},
    "clahe": {"p_low": 1.0, "p_high": 99.8, "apply_clahe": True, "clahe_clip": 0.05, "clahe_kernel": (20, 20)},
    "subtract background": {"sigma": 3.0, "radius": 15},
    "remove hotpixels": {"threshold": 10.0, "npass": 3, "filter_size": 5},
    "intensity rescale": {"p1": 2.0, "p2": 98.0},
}

#: Virtual brightfield presets (multiplex2brightfield's configurations).
BRIGHTFIELD_PRESETS = [
    "H&E", "IHC", "Aperio CS2", "Hamamatsu XR", "Hamamatsu S360",
    "Leica GT450", "3DHistech Pannoramic Scan II", "CyteFinder",
    "Axioscan 7", "Orion", "Masson Trichrome", "PAS",
    "Jones Silver", "Toluidine Blue",
]


def _equalize(data, params):
    from skimage import exposure
    # 1. Get raw values at percentiles for rescaling
    p_low_val = np.percentile(data, params["p_low"])
    p_high_val = np.percentile(data, params["p_high"])
    diff = p_high_val - p_low_val if p_high_val > p_low_val else 1.0

    # 2. Normalize to [0, 1]
    x = (data - p_low_val) / diff
    x = np.clip(x, 0.0, 1.0)

    # 3. Apply CLAHE
    if params["apply_clahe"]:
        x = exposure.equalize_adapthist(x, kernel_size=params["clahe_kernel"], clip_limit=params["clahe_clip"]).astype(np.float32)

    # 4. Rescale back to original intensity range
    return x * diff + p_low_val


def apply_filter(data: np.ndarray, filter_type: str, params: dict):
    """(filtered image, name suffix) for one of FILTERS on float32 data."""
    import scipy.ndimage as ndi
    from skimage.morphology import disk, opening

    if filter_type == 'median':
        filter_value = params["filter_value"]
        suffix = "_Median"
        # Use a disk/elliptical footprint for smoother results
        footprint = disk(max(1, filter_value // 2))
        x = ndi.median_filter(data, footprint=footprint, mode='reflect')
    elif filter_type == 'opening':
        filter_value = params["filter_value"]
        suffix = "_Open"
        # The user expects this filter to perform noise removal (subtraction).
        # Mathematically, this is an Opening operation.
        x = opening(data, footprint=disk(max(1, filter_value // 2)))
    elif filter_type == 'clahe':
        suffix = "_Equal"
        x = _equalize(data, params)
    elif filter_type == 'subtract background':
        from scipy.ndimage import gaussian_filter
        from skimage.restoration import rolling_ball
        suffix = "_BkgSub"
        sigma = params["sigma"]
        radius = params["radius"]
        image_gauss = gaussian_filter(data, sigma)
        bkg = rolling_ball(image_gauss, radius=radius)
        x = data - bkg
    elif filter_type == 'remove hotpixels':
        from opal_studio.remove_hotpixels import run as remove_hotpixels_run
        x = remove_hotpixels_run(
            data,
            threshold=params["threshold"],
            npass=params["npass"],
            filter_size=params["filter_size"],
        )
        suffix = "_Hotpix"
    elif filter_type == 'intensity rescale':
        from skimage import exposure
        p1 = params["p1"]
        p2 = params["p2"]
        p2_val, p98_val = np.percentile(data, (p1, p2))
        x = exposure.rescale_intensity(data, in_range=(p2_val, p98_val))
        suffix = "_Rescale"
    else:
        suffix = f"_{filter_type.capitalize()}"
        x = data
    return x, suffix


def equalize(data: np.ndarray, params: dict):
    """The Filter tab's equalisation without a filter type (CLAHE path)."""
    return _equalize(data, params), "_Equal"


def merge(data1: np.ndarray, data2: np.ndarray):
    """The mean of two channels (the Merge tab), and its suffix."""
    return (data1 + data2) / 2.0, "_Merge"


def brightfield(channel_names: list, channels_data: list, preset: str = "H&E", config_json=None):
    """A virtual brightfield RGB (H, W, 3) uint8 from marker channels.

    config_json, when given, is the configuration (JSON text) and the preset is
    ignored. Raises ValueError for invalid JSON or no channels.
    """
    import json
    from multiplex2brightfield import convert
    from multiplex2brightfield.configuration_presets import GetConfiguration

    if config_json:
        try:
            config = json.loads(config_json)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid config JSON: {e}") from e
    else:
        config = GetConfiguration(preset)
    if not channels_data:
        raise ValueError("No image channels found for brightfield generation.")

    # convert expects (n_slices, n_channels, H, W); single slice = (1, C, H, W)
    imc_image = np.stack(channels_data, axis=0)[np.newaxis]
    result = convert(
        imc_image,
        output_filename=None,
        channel_names=channel_names,
        config=config,
        AI_enhancement=False,
    )
    # result: (1, 3, H, W) -> (H, W, 3) uint8
    return np.transpose(result[0], (1, 2, 0)).astype(np.uint8)
