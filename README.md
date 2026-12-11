# Opal Studio

<img src="https://raw.githubusercontent.com/TristanWhitmarsh/opal-studio/main/screenshot.jpg" width="100%">

**Opal Studio** is a cross-platform viewer and analysis application for highly multiplexed imaging data, including Imaging Mass Cytometry (IMC), large OME-TIFF files, pyramid TIFF data, and SpatialData/Zarr V3 image directories.

The application combines fast multi-channel image rendering with practical workflows for preprocessing, segmentation, mask refinement, cell positivity, phenotype gating, clustering, and export.

## Quick Start

### Install From PyPI

Opal Studio needs Python 3.9 or 3.10 (TensorFlow 2.8, used by Mesmer, is not built for
newer versions).

```bash
conda create -n opal-env python=3.9
conda activate opal-env
pip install opal-studio
opal-studio
```

### Install From Source

```bash
git clone https://github.com/TristanWhitmarsh/opal-studio.git
cd opal-studio
conda create -n opal-env python=3.9
conda activate opal-env
pip install -r requirements.txt
pip install --no-deps -e .
python -m opal_studio
```

You can also launch an installed package with:

```bash
opal-studio
```

### Create A Desktop Launcher

```bash
python -m opal_studio --create-launcher
```

On Windows this creates an `Opal Studio.lnk` shortcut on the desktop. On Linux it creates an `OpalStudio.desktop` launcher.

The launcher runs Opal Studio in the environment that created it. On Windows it points to the first `opal-studio` program on your `PATH`, so activate the environment first (`conda activate opal-env`) rather than calling another environment's Python directly.

### University Server / Darkroom Setup

On the server, Opal Studio is deployed as a source checkout installed into a conda env,
so it can run the latest code rather than the last PyPI release. Install or update
with:

```bash
# 1) Get / update the code
cd /home/tristan/Storage/scratch.space/users/tristan/opal-studio
git pull        # first time instead: git clone https://github.com/TristanWhitmarsh/opal-studio.git .

# 2) Activate the conda env
source /opt/conda/etc/profile.d/conda.sh
conda activate /home/tristan/Storage/scratch.space/envs/opal-env-j4

# 3) Install the pinned dependencies, then the package itself
PIP_REQUIRE_VIRTUALENV=0 pip install -r requirements.txt
PIP_REQUIRE_VIRTUALENV=0 pip install --force-reinstall --no-deps --no-build-isolation .

# 4) Create the desktop launcher
python -m opal_studio --create-launcher
```

Then double-click the **Opal Studio** icon on the desktop.

Notes:
- `pip install -r requirements.txt` installs the full dependency stack; run it on the
  first install and whenever `requirements.txt` changes. (Skipping it is why clustering,
  phenotyping, brightfield, or project-save features may report missing modules.)
- `--force-reinstall --no-deps` reinstalls only the `opal_studio` code — picking up new
  code even when the version number is unchanged — without re-resolving dependencies.
- `--no-build-isolation` builds in place instead of copying the whole checkout to `/tmp`.
- Do **not** launch with `python -m opal_studio` from *inside* the checkout directory —
  that imports the checkout instead of the installed package. Use the desktop launcher,
  the `opal-studio` console script, or run from `~`.

#### Models

Model weights are not part of the package — they come to about 640 MB, plus 1 GB
for the four Mask R-CNN models. They are downloaded automatically the first time
they are needed:

- **Opal Studio's own models** (cell positivity, and the IMC / General segmentation
  models) come from the [`models-v1` release](https://github.com/TristanWhitmarsh/opal-studio/releases/tag/models-v1)
  of this repository.
- **StarDist, Cellpose and InstanSeg** fetch their own pretrained models into their own
  caches, from their own sources.
- **Mask R-CNN** uses nucleAIzer's pretrained models (CC BY 4.0), downloaded from
  [nucleAIzer's Zenodo record](https://zenodo.org/records/6800341).
- **HoverFast** uses HoverFast's cross-tissue model (BSD-3-Clause, 4 MB), downloaded
  from [HoverFast's repository](https://github.com/choosehappy/HoverFast).

Downloaded models are stored inside the installed package, in `opal_studio/models/`
under your environment's `site-packages` — next to the code, so nothing is left
elsewhere on the machine. Deleting the `opal_studio` folder deletes its models too.

pip only removes files it installed itself, so downloaded models survive
`--force-reinstall`, and `pip uninstall` leaves the `models/` folder behind in
`site-packages/opal_studio/`. To fetch a model again, delete its folder there; it is
downloaded afresh the next time it is used.

**Working offline, or on a cluster whose compute nodes have no internet:** run
**File → Download All Models** once on a machine that is online (a login node, say).
To keep the models somewhere else — shared storage, for instance — set
`OPAL_STUDIO_MODELS` to a directory before starting Opal Studio:

```bash
export OPAL_STUDIO_MODELS=/home/tristan/Storage/scratch.space/opal-models
```

To use a model you trained yourself, place its folder under
`<models>/<engine>/<name>/` (for example `stardist/MyModel/`) and it will appear in
that engine's model list. See [MODELS.md](https://github.com/TristanWhitmarsh/opal-studio/blob/main/MODELS.md) for every model, its source and
its licence.

## Supported Data

Opal Studio can open:

- OME-TIFF and plain TIFF image files, including multichannel and pyramidal data. Plain TIFFs may store channels as separate pages, as samples of one page (Y, X, C), or as an ImageJ hyperstack; for stacks with Z or T planes the first plane is shown.
- PNG, JPEG and BMP images.
- SpatialData directories containing Zarr V3 image groups under `images/`.
- RGB-style TIFF series for brightfield/H&E viewing.
- Imported mask and cell label maps from OME-TIFF files.
- Phenotyping definitions from CSV files.

Image files, SpatialData folders and Opal Studio projects (`.zarr`) can also be opened by dragging them onto the window.

Channel names are read from OME metadata, ImageJ labels or TIFF page names when available. For SpatialData, channel names are read from OME-Zarr metadata and can be enriched from `extras/mcd_schema.xml` when present.

## Project Format (SpatialData)

`File > Save Project` writes the whole session as a spec-compliant **SpatialData**
store (Zarr v3, OME-NGFF `0.5-dev-spatialdata`, store format `0.2`). The stores
Opal writes can be opened directly by the `spatialdata` / `squidpy` ecosystem —
Opal does not depend on the `spatialdata` package, it drives the underlying
standards (Zarr v3, GeoParquet, AnnData) directly.

Segmentation masks become `labels`, hand-drawn regions become `shapes`, processed
channels and the generated brightfield become `images`, and the per-cell table
becomes `tables` (linked to the cell mask via `region` / `region_key` /
`instance_key`, so e.g. `obs['region'].value_counts()` gives cells-per-region).

```
project.zarr/
├── zarr.json                      # root group: spatialdata_attrs (v0.2) +
│                                  #   opal_studio {source_image, session} +
│                                  #   consolidated_metadata (flat list of all nodes)
│
├── images/
│   ├── zarr.json                  # group
│   ├── derived/                   # one OME-NGFF image element per key
│   │   ├── zarr.json              #   ome (multiscales; axes c,y,x; omero channels;
│   │   │                          #        coordinateTransformations) + spatialdata_attrs v0.3
│   │   └── 0/                     # scale-0 array (C,Y,X)
│   │       ├── zarr.json
│   │       └── c/ …               # chunk files  (c/<c>/<y>/<x>)
│   └── brightfield/
│       ├── zarr.json
│       └── 0/ { zarr.json, c/… }
│
├── labels/
│   ├── zarr.json                  # group
│   └── Cell Mask/                 # OME-NGFF label element (axes y,x, no channel)
│       ├── zarr.json              #   ome + spatialdata_attrs v0.3
│       └── 0/ { zarr.json, c/… }  # scale-0 array (Y,X)
│
├── shapes/
│   ├── zarr.json                  # group
│   └── Region 1/                  # ngff:shapes element
│       ├── zarr.json              #   encoding-type ngff:shapes, axes, transforms, v0.3
│       └── shapes.parquet         # GeoParquet (WKB polygons) — NOT a zarr node
│
├── tables/
│   ├── zarr.json                  # group
│   └── cells/                     # anndata-encoded Zarr-v3 group (ngff:regions_table v0.2)
│       ├── zarr.json              #   encoding-type anndata + region/region_key/instance_key
│       ├── X/            { zarr.json, c/… }        # array
│       ├── obs/                                    # dataframe
│       │   ├── zarr.json          #   column-order, _index
│       │   ├── _index/ { zarr.json, c/… }          # string-array
│       │   ├── cell_id/ { zarr.json, c/… }         # array
│       │   ├── area_px/ { zarr.json, c/… }         # array
│       │   └── region/                             # categorical
│       │       ├── zarr.json
│       │       ├── categories/ { zarr.json, c/… }  # string-array
│       │       └── codes/      { zarr.json, c/… }  # array
│       ├── var/         { zarr.json, marker/ }     # dataframe
│       ├── obsm/        { zarr.json, spatial/ }    # dict → arrays
│       ├── layers/      { zarr.json, positive/ }   # dict → arrays
│       ├── uns/                                    # dict
│       │   ├── zarr.json
│       │   └── spatialdata_attrs/ { region, region_key, instance_key }  # string scalars
│       ├── obsp/ varm/ varp/  { zarr.json }        # empty dict groups
│       └── raw/         { zarr.json }              # null
│
└── opal_aux/                      # Opal-private (ignored by SpatialData readers)
    ├── zarr.json                  # group
    └── cluster_labels/            # plain Zarr-v3 array (+ opal_key, opal_orig_shape attrs)
        ├── zarr.json
        └── c/ …
```

Notes:

- `images`, `labels`, `shapes`, and `tables` are standard SpatialData elements.
  `opal_aux` and the `opal_studio` root attributes are Opal-private extras that
  SpatialData readers ignore.
- Element directory names are filesystem-sanitized; the true layer name is
  preserved in each element's attributes.
- Only the **root** `zarr.json` carries `consolidated_metadata`; every other group
  omits it (so readers that open a sub-group directly fall back to a disk scan).
- `shapes.parquet` is a regular GeoParquet file, deliberately not part of the zarr
  hierarchy.
- Element names must be unique across element types (a SpatialData requirement).

## Application Layout

The main window has three working areas:

- **Left panel**: layer management for Channels, Masks, Positivity, Types, and Regions.
- **Center tabs**: Multiplex, Brightfield, Phenotyping, Heatmap, t-SNE, and UMAP.
- **Right panel**: collapsible operation sections for Pre-processing, Segmentation, Mask Processing, Cell positivity, and Cell identification.

The status bar shows cursor position and the selected channel value while hovering over the image.

## Core Functionality

### Image Viewing

- Lazy, tiled rendering for large images.
- Pyramid-aware zooming so low-resolution levels are used when zoomed out.
- Background rendering with cached tiles to keep panning and zooming responsive.
- Mouse wheel zoom and left/middle mouse drag panning.
- Multi-channel compositing with per-channel color, alpha, and display limits. The limits slider spans each channel's full intensity range and starts at the 1st and 99.9th percentiles, so hot pixels do not set the brightness but the brightest pixels can still be reached. For a pyramidal image the range is first read from a lower-resolution level; the full-resolution minimum and maximum are then found in the background and extend the slider, keeping the limits at the same intensities.
- Global brightness control.
- Mask overlays with opacity and optional vector contours.
- Per-cell positivity overlays and phenotype/cluster type overlays.

### Layer Management

The left panel separates generated and source layers:

- **Channels**: raw and processed image channels. Mark channels active or inactive for positivity detection with the checkbox at the left of each row, toggle visibility, change color, adjust alpha, adjust intensity limits, and show/hide all source channels.
- **Masks**: segmentation masks. Toggle raster overlay and contour visibility, adjust mask opacity, and delete generated masks.
- **Positivity**: marker positivity cell layers. Positive and negative cells share the same label map but use a positivity lookup table for display.
- **Types**: phenotype or cluster masks. Adjust shared type opacity and show/hide all type layers.
- **Regions**: hand-drawn polygon regions used for selected-region segmentation.

Generated processed channels, masks, positivity layers, type masks, and regions can be selected from this panel and reused by later steps.

### Region Drawing

Use the **Regions** tab in the left panel to draw analysis regions:

1. Click the draw button.
2. Drag on the Multiplex tab to trace a polygon.
3. Release to create a region layer.
4. Select the region layer before running segmentation in **Region** mode, or use **Regions** mode to segment inside every region at once.

The simplification control reduces polygon point density. Existing region vertices can be dragged while draw mode is active.

## Recommended Workflow

1. **Open data** with `File > Open Image...` or `File > Open SpatialData...`.
2. **Set up display** in the Channels tab: choose visible markers, colors, alpha, brightness, and intensity limits.
3. **Preprocess channels** if needed: merge markers, remove hot pixels, subtract background, rescale intensity, or create CLAHE-enhanced channels.
4. **Draw regions** if you want to test or restrict analysis to a tissue area.
5. **Run segmentation** on a full image, visible viewport, or selected region.
6. **Refine masks** with size filtering, CellSampler mask fusion, or label expansion.
7. **Call marker positivity** with AI or threshold-based per-cell intensity calls.
8. **Define phenotypes** in the Phenotyping tab using marker positive/negative rules.
9. **Identify cells** to create phenotype type masks, or run clustering to discover unsupervised cell populations.
10. **Inspect analysis views** in Heatmap, t-SNE, and UMAP.
11. **Export results** as OME-TIFF masks/cells, GeoJSON contours, and CSV phenotyping definitions.

## File Menu

| Menu action | Purpose |
| --- | --- |
| `Open Image...` | Open OME-TIFF, TIFF, PNG or JPEG image data. |
| `Open SpatialData...` | Open a SpatialData root directory. |
| `Load Masks...` | Import label masks from OME-TIFF/TIFF. |
| `Load Cells...` | Import cell/positivity label maps from OME-TIFF/TIFF. |
| `Load Phenotyping...` | Import phenotype definitions from CSV. |
| `Save Masks...` | Export mask layers as OME-TIFF. |
| `Save Cells...` | Export cell/positivity layers as OME-TIFF. |
| `Save Contours...` | Export selected mask/cell contours as GeoJSON. |
| `Save Phenotyping...` | Export phenotype definitions as CSV. |

Mask and cell OME-TIFF exports are written as `CYX` data with channel names preserved in OME metadata.

## Pre-processing

Open **Pre-processing** in the right panel.

### Merge

The **Merge** tab averages two selected image channels and creates a new processed channel named from the source pair.

### Filter

The **Filter** tab creates a new processed channel from one source or processed channel. Available filters:

- **Median**: median filtering with a disk footprint.
- **Opening**: morphological opening for small-object/noise suppression.
- **CLAHE**: percentile normalization followed by contrast-limited adaptive histogram equalization.
- **Subtract Background**: Gaussian smoothing plus rolling-ball background subtraction.
- **Remove Hotpixels**: hot-pixel removal with threshold, pass count, and filter size controls.
- **Intensity Rescale**: percentile-based intensity rescaling.

Processed channels appear in the Channels tab and can be used for segmentation, positivity, and clustering.

## Segmentation

Open **Segmentation** in the right panel. Choose a region mode, a target mode, and one segmentation engine.

### Region Modes

- **Full**: segment the entire image.
- **Visible**: segment only the current canvas viewport, useful for fast parameter testing.
- **Region**: segment inside the selected polygon region. Only detections whose centroids fall inside the polygon are kept.
- **Regions**: segment inside all regions at once, in a single run over the area that contains them. Only detections whose centroids fall inside one of the regions are kept; no region needs to be selected.

### Target Modes

- **New mask**: create a new mask layer.
- **Overwrite selected mask**: update an existing selected mask. For region-based overwrite, existing cells in the affected area are removed and new detections are merged back in.

### Engines

| Engine | Inputs and controls | Typical use |
| --- | --- | --- |
| **Watershed** | One channel, Voronoi or Gaussian labeller, spot sigma, outline sigma, threshold, minimum mean intensity. | Fast classical nuclei/cell segmentation and parameter testing. |
| **InstanSeg** | Channels chosen from a drop-down with checkboxes (**All** / **None**), model name, pixel size, optional hole filling and largest-component cleanup. `fluorescence_nuclei_and_cells` takes any number of channels as one multi-channel image and returns separate nuclei and cell layers; the other models take one channel, so checking another unchecks the previous one. | Fast learned nuclei/cell segmentation. |
| **Mesmer** | Nuclear channel, optional membrane channel, DeepCell/default or local `.keras` model, nuclear or whole-cell compartment, pixel size, watershed post-processing. | Nuclear or whole-cell segmentation for multiplexed imaging. |
| **StarDist** | One channel, pretrained or local model, probability threshold, NMS threshold. | Nuclear segmentation with star-convex objects. |
| **Cellpose** | nuclei/cyto/cyto2/cyto3 or local model, diameter, cell probability threshold, flow threshold. `nuclei` and local models take one channel; `cyto`, `cyto2` and `cyto3` take a membrane (or cytoplasm) channel and an optional nuclear channel. Changing the model resets the parameters to its defaults (diameter 6.5 for `nuclei`, 30 for the cyto models). | Flexible cell or nuclei segmentation. |
| **Omnipose** | One channel, specialized Omnipose/custom model, diameter, mask threshold, flow threshold. | Bacteria, elongated objects, plant cells, worms, and other non-round shapes. |
| **Mask R-CNN** | One channel or the brightfield RGB scan, a nucleAIzer model (General nucleus; Tissue nucleus H&E or IHC for brightfield; Fluorescent cytoplasm, which also takes an optional nuclear channel), pixel size, object diameter in µm, smoothing, minimum confidence, NMS threshold, optional hole filling and largest-component cleanup. The image is rescaled so objects of the given diameter match the size the model was trained at, then segmented in overlapping tiles with live progress. Smoothing (σ = 1 by default for channels) matters for noisy, low-resolution channels such as IMC. | Nuclei in fluorescence and in H&E/IHC brightfield scans at any resolution; whole cells from a cytoplasm stain. |
| **HoverFast** | The brightfield RGB scan, stain (H&E, or the hematoxylin of an IHC/DAB scan), pixel size, minimum nucleus area in µm², optional hole filling and largest-component cleanup. The scan is rescaled to HoverFast's 40x (about 0.25 µm/px) and segmented in overlapping 1024 px tiles with live progress, on the GPU when there is one. | Fast nuclei in H&E (and IHC) whole-slide scans. |

Nuclei and cell layers from the same run are segmented independently: a cell can contain no nucleus or several, and a nucleus and a cell with the same label number are not related.

Deep-learning engines run in a separate worker process to reduce TensorFlow/PyTorch conflicts. Models are downloaded on first use (see [Models](#models)); your own model folders are auto-discovered under `<models>/<engine>/`.

## Mask Processing

Open **Mask Processing** in the right panel.

| Tab | Function |
| --- | --- |
| **Filter** | Remove labels below a minimum area or above a maximum area. |
| **Sampler** | Merge multiple masks with CellSampler/Ubermasking. Strategies include largest cell count, highest Jaccard, and minimum area variance. |
| **Expand** | Expand labels by a chosen number of pixels. Binary Mask mode uses watershed-style separation lines; Label Map mode preserves integer labels with label expansion. |

Expanded binary masks keep their internal label map so threshold positivity and clustering can still operate per cell.

## Cell Positivity

Open **Cell positivity** in the right panel after creating or importing a cell mask.

Choose the area to work on, for both the AI and threshold methods:

- **Full**: every cell in the image.
- **Visible**: cells whose centroid is in the current canvas viewport.
- **Region**: cells whose centroid is inside the selected region.
- **Regions**: cells whose centroid is inside any region; no region needs to be selected.

Cells outside the area are left unclassified, and automatic thresholds are computed from the cells inside it. Running **Detect Cell Positivity** or **Get Thresholds** first removes all existing positivity layers, so the layers that appear afterwards are the ones from that run.

Both methods work on the channels ticked as active in the **Channels** tab. An inactive original channel is not analysed, and its layer has every cell in the area set to negative. When an image names its channels `<metal>_<marker>`, channels without a marker name or with the marker `Empty` start inactive; otherwise all original channels start active. Channels you add, such as a filter's output or a merge, start inactive and get no layer unless ticked. The choice is saved with the project.

### AI Positivity

The **AI** tab runs the packaged marker-positivity model against the active raw image channels in their original channel order; the neighbouring channels the model sees skip inactive ones. Each channel is hot-pixel-filtered once (Bodenmiller's filter at 50 counts), and marker intensities are otherwise passed as raw float32 counts, without normalisation or clipping, matching the current `CellMarkerPositivity` training notebook. The checkpoint must have been trained with that same preprocessing. A ticked added channel is analysed too, but it was not what the model was trained on and it sits after the original channels, so it also becomes a neighbour of the last active original channels and can shift their results. Inference uses batches of up to 512 cells, prepares the next batch while the current batch runs, and automatically reduces the prediction batch size if GPU memory is insufficient. For each channel it creates a Positivity layer that stores positive/negative calls per cell while preserving the original cell label IDs and contours.

### Threshold Positivity

The **Thresholds** tab computes per-cell mean intensity for the active channels:

1. Select a mask.
2. Choose the threshold method: Otsu (the default), Triangle, Li, Yen, or IsoData.
3. Click **Get Thresholds**.
4. Opal Studio computes per-cell means and an automatic threshold for each channel.
5. Positivity layers are created immediately for all channels.
6. Use the channel dropdown, numeric threshold field, or threshold slider to adjust a channel interactively.

The count label shows positive cells over total signal-bearing cells in the chosen area for the selected marker.

## Phenotyping And Cell Identification

Use the **Phenotyping** center tab to define cell types:

1. Enter a cell type name and click **Add Cell Type**.
2. Click table cells to cycle marker rules through blank, `Pos`, and `Neg`.
3. Double-click a column header to rename a cell type.
4. Right-click a column header to delete a cell type.

Then open **Cell identification > Gating** and click **Identify Cells**. Opal Studio combines the marker positivity layers with the phenotype table and creates one Type mask per matching cell type. Cells that do not match any defined type are added to an `Unknown` type mask.

Phenotyping definitions can be saved and loaded as CSV files.

## Clustering

Open **Cell identification > Clustering** for unsupervised population discovery.

Inputs and options:

- Select the mask that defines individual cells.
- Choose which image or processed channels to include, from the **Channels** drop-down with checkboxes (**All** / **None**). All channels start checked.
- Choose a normalization method: Yeo-Johnson, arcsinh, log-z, z-score, min-max, or none.
- Optionally enable PCA. If the PCA component count is blank, Opal Studio uses parallel analysis; DBSCAN uses PCA automatically.
- Choose a clustering method: Leiden, Louvain, PhenoGraph, FlowSOM, KMeans, Hierarchical, or DBSCAN.

Outputs:

- Type masks for each cluster, plus a grey Noise mask for DBSCAN noise when present.
- A Heatmap tab showing per-cluster mean channel intensity.
- t-SNE and UMAP plots colored by cluster.
- Clustering metrics including cell count, cluster count, PCA details, silhouette score, Davies-Bouldin index, Calinski-Harabasz index, and cluster sizes.

Cluster names can be edited in the Heatmap tab. Type mask color changes in the left panel are synchronized to the t-SNE and UMAP plots.

## Model Selection Notes

For IMC datasets, start with models trained or tuned for IMC when available. If no custom model is available, a practical workflow is:

1. Test quickly with **Watershed** or **Visible** mode.
2. Try **InstanSeg** or **StarDist** for nuclei-rich marker channels.
3. Use **Mesmer**, **Cellpose** (`cyto3`), or **InstanSeg** (`fluorescence_nuclei_and_cells`) when nuclear and membrane/cytoplasm channels are available. The membrane channel should outline every cell; a marker present in only some cells finds only those cells.
4. Use **Cellpose** or **Omnipose** when object morphology differs from round nuclei.
5. Refine with size filtering, CellSampler, and expansion before positivity or clustering.

Indicative speed from local high-resolution testing:

| Segmentation Engine | Approximate Speed |
| --- | ---: |
| Watershed | 1 sec |
| InstanSeg | 10 sec |
| Mesmer | 26 sec |
| Cellpose | 14 sec |
| Omnipose | 25 sec |
| StarDist | 60 sec |

Typical IMC segmentation quality depends strongly on staining, tissue, resolution, and model weights. In earlier local testing, the rough ordering was:

```text
StarDist > InstanSeg > Mesmer > Cellpose > Watershed > Omnipose
```

Treat this as a starting point rather than a rule.

## Tips

- Use **Visible** segmentation to tune parameters before running a full image.
- Use **Overwrite selected mask** when iterating on a segmentation to avoid clutter.
- Draw and select a region before using **Region** mode; **Regions** mode uses all regions without selecting one.
- Use processed channels as segmentation inputs when raw channels are noisy or low contrast.
- Keep one clean cell label mask for downstream positivity, phenotyping, and clustering.
- Save masks/cells before closing if you want to reuse generated label maps in another session.

## MCP Server

Opal Studio's analysis can also run without the GUI, as tools for Claude and other
[MCP](https://modelcontextprotocol.io) clients: ask in plain language ("segment the
nuclei in this image with Cellpose, expand them by 3 px, call CD3 positivity and count
the CD3+ cells") and the client calls the tools. It needs Python 3.10 and the `mcp`
extra:

```bash
pip install -e ".[mcp]"        # in a Python 3.10 environment
opal-studio-mcp                # speaks MCP over stdio
```

To use it from Claude Code, register the command, either with
`claude mcp add --scope user opal-studio -- /path/to/env/bin/opal-studio-mcp` (every
folder) or with a `.mcp.json` in the project folder:

```json
{"mcpServers": {"opal-studio": {"type": "stdio", "command": "C:\\path\\to\\env\\Scripts\\opal-studio-mcp.exe"}}}
```

Images, masks and results stay on the server under short IDs (datasets `D1`, layers
`L1`); tools return short text summaries, never pixels. A project saved with
`save_project` opens in the GUI, and a GUI project opens with `open_data`, so you can
move between the two at any point.

| Area | Tools |
| --- | --- |
| Data | `open_data` (images, SpatialData, projects), `list_layers`, `crop`, `set_options` (pixel size), `save_project`, `close_dataset` |
| Pre-processing | `preprocess` (Filter and Merge tabs), `make_brightfield` |
| Segmentation | `segment` (watershed, StarDist, Cellpose, Omnipose, InstanSeg, Mesmer, Mask R-CNN, HoverFast; full image, box or regions; new mask or overwrite), `list_models`, `download_models` |
| Masks | `mask_op` (expand, filter by size, merge, CellSampler) |
| Positivity | `add_region`, `measure`, `positivity` (threshold or AI), `set_thresholds`, `edit_layers` (active, rename, delete) |
| Cell types | `phenotypes` (the phenotype table, CSV in/out), `identify_cells` (gating or from clusters), `cluster` (k-means, PhenoGraph, … with optional t-SNE/UMAP) |
| Files | `import_file`, `export` (the File menu's formats, plus the cell table as Parquet/AnnData) |
| Results | `summarize` (counts, sizes, intensities, cells per type) |
| Viewing | `render` (images of channels with masks, positivity, cell types and regions drawn on top, at a stored pyramid level, for the agent to look at; with the numbers behind them) |
| Jobs | `job` (status, wait, cancel): long operations run as background jobs |

Every tool, parameter and default is listed in [MCP_TOOLS.md](MCP_TOOLS.md) (generated
from the tools themselves by `python tools/mcp_reference.py`). [MCP_RECIPES.md](MCP_RECIPES.md)
has step-by-step approaches for common jobs (looking at the data, masks on crops,
tumour regions, HoverFast, finding missed nuclei), kept up to date as new ones are found.

The server and the GUI run the same code (`opal_studio/core/`), and the test suite
checks that they give the same results: identical for the CPU methods, and within a
small tolerance for deep-learning models. TensorFlow and PyTorch models run in worker
processes, as in the GUI. While serving, the process's stdout carries protocol messages
only: anything else written there (by libraries, C code or worker processes) goes to
stderr.

## License

Opal Studio is licensed under the **MIT License with the Commons Clause**.

- Free to use for research, internal analysis, and development.
- Free to inspect, modify, and build upon.
- You may not sell Opal Studio or offer it as a paid hosted service, paid software product, or commercial service whose value derives substantially from Opal Studio.

See `LICENSE` for the full license text.
