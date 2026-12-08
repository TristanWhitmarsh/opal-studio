# Models

Opal Studio uses three kinds of model weights. None is included in the Python
package; all are downloaded the first time they are needed.

## Opal Studio's own models

Trained for this project and published on the
[`models-v1` release](https://github.com/TristanWhitmarsh/opal-studio/releases/tag/models-v1)
of this repository, under the **MIT licence** — the same as the code. Each archive
contains a copy of the licence.

| Model | Used by | Asset |
|---|---|---|
| Cell positivity CNN | Cell positivity → AI | `cellpos.zip` |
| StarDist General | Segmentation → StarDist | `stardist-General.zip` |
| StarDist IMC | Segmentation → StarDist | `stardist-IMC.zip` |
| Cellpose General | Segmentation → Cellpose | `cellpose-General.zip` |
| Cellpose IMC | Segmentation → Cellpose | `cellpose-IMC.zip` |
| InstanSeg IMC | Segmentation → InstanSeg | `instanseg-IMC.zip` |
| Mesmer IMC | Segmentation → Mesmer | `mesmer-IMC.zip` |

To publish a new version: update the models under `opal_studio/models/`, run
`python tools/build_model_release.py`, create a release with a new tag, upload the
zips unchanged, and update `RELEASE_TAG` in `opal_studio/model_store.py`.

## Models that come with the segmentation libraries

These belong to their authors and are **not redistributed** by Opal Studio. Each
library downloads them from its own source into its own cache, under its own licence.

| Library | Models | Licence | Cached in |
|---|---|---|---|
| [StarDist](https://github.com/stardist/stardist) | `2D_versatile_fluo`, `2D_paper_dsb2018`, `2D_versatile_he` | BSD-3-Clause (code) | `~/.keras/models/StarDist2D/` |
| [Cellpose](https://github.com/MouseLand/cellpose) | `nuclei`, `cyto`, `cyto2`, `cyto3` | BSD-3-Clause | `~/.cellpose/models/` |
| [InstanSeg](https://github.com/instanseg/instanseg) | `fluorescence_nuclei_and_cells`, `brightfield_nuclei` | Apache-2.0 | InstanSeg's package directory |
| [DeepCell](https://github.com/vanvalenlab/deepcell-tf) | Mesmer (default) | Modified Apache 2.0 — **non-commercial, academic use** | needs a DeepCell access token |

InstanSeg's `single_channel_nuclei` is an exception in *how* it is fetched, not in
where from: it is published in InstanSeg's releases (`instanseg_models_v0.1.2`) but
missing from the model index of the installed InstanSeg version, so InstanSeg cannot
fetch it by name. Opal Studio downloads it directly from InstanSeg's release into its
own models directory. Apache-2.0.

**Citations.** InstanSeg asks that you cite it when you publish results from its
models — [arXiv:2408.15954](https://doi.org/10.48550/arXiv.2408.15954) for brightfield
nuclei and [bioRxiv 2024.09.04.611150](https://doi.org/10.1101/2024.09.04.611150) for
fluorescence. The StarDist, Cellpose and DeepCell papers apply likewise.

## nucleAIzer's Mask R-CNN models

The **Mask R-CNN** tab runs Matterport's Mask R-CNN (ResNet-101 FPN), whose code is
vendored in `opal_studio/maskrcnn/` (MIT, from the TensorFlow 2 port at
[akTwelve/Mask_RCNN](https://github.com/akTwelve/Mask_RCNN)) because no maintained
package runs it on TensorFlow 2.8. Its weights are nucleAIzer's, downloaded from
nucleAIzer's own [Zenodo record](https://zenodo.org/records/6800341) into
`<models>/maskrcnn/` and checked against the MD5 Zenodo publishes. Licence:
**CC BY 4.0** — commercial use is allowed, with attribution.

| Model | File | Trained on |
|---|---|---|
| General nucleus | `mask_rcnn_general.h5` | Fluorescent nuclei, and nuclei in brightfield tissue |
| Tissue nucleus H&E | `mask_rcnn_tissue_pink.h5` | Nuclei in H&E scans |
| Tissue nucleus IHC | `mask_rcnn_tissue_bluebrown.h5` | Nuclei in IHC scans |
| Fluorescent cytoplasm | `mask_rcnn_cytoplasm.h5` | Whole cells: cytoplasm in red/green, nuclei in blue |

Each file is 256 MB. nucleAIzer's `mask_rcnn_presegmentation.h5` is not offered:
it is the same file as its `mask_rcnn_fluo_simple.h5`, a Kaggle pre-segmentation
model with no object size to scale images to.

The weights were trained at one object size, 80 px across, so Opal Studio rescales
the image by that size over the diameter you give (in µm, with the pixel size) and
segments it in overlapping tiles. nucleAIzer's own pipeline adds style transfer and
U-Net refinement on top of these weights; Opal Studio uses the Mask R-CNN alone.

**Citation.** Hollandi R. *et al.* nucleAIzer: a parameter-free deep learning
framework for nucleus segmentation using image style transfer. *Cell Systems* 10,
453–458 (2020). [doi:10.1016/j.cels.2020.04.003](https://doi.org/10.1016/j.cels.2020.04.003)

## HoverFast

The **HoverFast** tab runs HoverFast's network (a small U-Net with HoVer-Net's
horizontal and vertical distance maps), vendored in `opal_studio/hoverfast/` (BSD-3-Clause,
from [choosehappy/HoverFast](https://github.com/choosehappy/HoverFast)) with its
watershed post-processing in `opal_studio/hoverfast_segmentation.py`; no HoverFast
package is installed. Its weights, `hoverfast_crosstissue_best_model.safetensors`
(4 MB), are downloaded from the HoverFast repository at a pinned commit into
`<models>/hoverfast/cross_tissue/` and checked against their MD5. Licence:
**BSD-3-Clause**.

| Model | Trained on |
|---|---|
| Cross-tissue H&E | Nuclei in H&E scans of several tissues (TCGA), at 40x |

The model works at 40x (about 0.25 µm/px), so scans at other resolutions are rescaled
by the nearest power of two, as HoverFast does, and the nuclei mapped back. Like
HoverFast on a whole slide, the scan is segmented in 1024 px tiles overlapping by
128 px, and each nucleus is kept from the tile whose middle it falls in. The IHC stain
option segments the hematoxylin alone, separated out of the RGB as HoverFast does.
On the same tile, the network output and the nuclei are identical to HoverFast's own.

**Citation.** Liakopoulos P. *et al.* HoverFast: an accurate, high-throughput,
clinically deployable nuclear segmentation tool for brightfield digital pathology
images. [arXiv:2405.14028](https://arxiv.org/abs/2405.14028) (2024).

**StarDist `2D_versatile_he`.** The model archive carries no licence of its own. It
was trained on the MoNuSeg and TNBC datasets, whose terms are worth checking before
commercial use.

## Where models are kept

In `opal_studio/models/` inside the installed package — under `site-packages` for a
pip install — next to the code, so nothing is left elsewhere on the machine.
Deleting the `opal_studio` folder deletes its models too.

Set `OPAL_STUDIO_MODELS` to use a different directory — shared storage on a cluster,
for instance. **File → Download All Models** fetches everything at once, for use on a
machine without internet access afterwards.

pip only removes files it installed itself, so downloaded models survive
`pip install --force-reinstall`, and `pip uninstall` leaves the `models/` folder
behind in `site-packages/opal_studio/`. To fetch a model again, delete its folder; it
is downloaded afresh the next time it is used.

A download is written to a temporary file and moved into place only once it has
arrived in full and every file in the archive has passed its CRC check, so an
interrupted download is retried rather than left behind as a broken model.

## Using your own models

Place a model folder under `<models>/<engine>/<name>/` and it is offered in that
engine's model list:

- StarDist — a folder with `config.json` and `weights_best.h5`
- Cellpose — a folder containing the weights file
- InstanSeg — a folder with `model_weights.pth` and `experiment_log.csv`, or `instanseg.pt`
- Mesmer — a folder containing a `.keras` file
- Mask R-CNN — a folder containing a Matterport Mask R-CNN `.h5` weights file with a
  ResNet-101 backbone and two classes (background and object), trained with objects
  80 px across
- HoverFast — a folder containing a HoverFast `.safetensors` weights file (its network
  settings are read from the file's metadata)
- Omnipose — the weights file itself, under `<models>/omnipose/`
