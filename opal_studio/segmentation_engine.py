import os
import sys
import traceback
import numpy as np
from pathlib import Path
import importlib.util

from opal_studio import preload_conda_cuda11, preload_torch_cudnn

def ensure_peakdetect_scipy_compat():
    spec = importlib.util.find_spec("peakdetect")
    if spec is None or not spec.origin:
        return

    peakdetect_py = Path(spec.origin).resolve().parent / "peakdetect.py"
    if not peakdetect_py.exists():
        return

    text = peakdetect_py.read_text(encoding="utf-8")

    replacements = {
        "from scipy import fft, ifft": "from scipy.fftpack import fft, ifft",
        "from scipy.fft import fft, ifft": "from scipy.fftpack import fft, ifft",
    }

    new_text = text
    for old, new in replacements.items():
        new_text = new_text.replace(old, new)

    if new_text != text:
        peakdetect_py.write_text(new_text, encoding="utf-8")

def ensure_instanseg_py39_compat():
    """
    Work around instanseg-torch 0.1.1 on Python 3.9 by ensuring
    `from __future__ import annotations` is present at the top of
    instanseg/utils/tiling.py before InstaSeg is imported.
    """
    spec = importlib.util.find_spec("instanseg")
    if spec is None or not spec.origin:
        return

    instanseg_dir = Path(spec.origin).resolve().parent
    tiling_py = instanseg_dir / "utils" / "tiling.py"
    if not tiling_py.exists():
        return

    wanted = "from __future__ import annotations\n"
    text = tiling_py.read_text(encoding="utf-8")

    if not text.startswith(wanted):
        tiling_py.write_text(wanted + text, encoding="utf-8")


def _postprocess_labels(labels, fill_holes=False, keep_largest=False):
    """
    Optional post-processing for label images.
    fill_holes: fills internal holes in each object mask.
    keep_largest: if an object ID is fragmented, only the largest component is kept.
    """
    if not (fill_holes or keep_largest):
        return labels
    
    from scipy.ndimage import binary_fill_holes, find_objects, label as cc_label
    new_labels = np.zeros_like(labels)
    H, W = labels.shape[:2]

    # Each object is worked on inside its bounding box grown by one pixel. Outside
    # the box there is only background for that object, so its holes and its
    # connected components are the same as over the whole image — at a fraction
    # of the cost when there are thousands of objects.
    ids = labels if np.issubdtype(labels.dtype, np.integer) else labels.astype(np.int64)
    for idx, box in enumerate(find_objects(ids), start=1):
        if box is None:
            continue
        ys, xs = box
        y0, y1 = max(ys.start - 1, 0), min(ys.stop + 1, H)
        x0, x1 = max(xs.start - 1, 0), min(xs.stop + 1, W)
        mask = labels[y0:y1, x0:x1] == idx

        if fill_holes:
            mask = binary_fill_holes(mask)

        if keep_largest:
            labeled_comp, num = cc_label(mask)
            if num > 1:
                sizes = np.bincount(labeled_comp.ravel())
                largest = sizes[1:].argmax() + 1
                mask = (labeled_comp == largest)

        new_labels[y0:y1, x0:x1][mask] = idx
    return new_labels

def run_segmentation_task_pipe(conn, params, input_channels_data, stop_event=None):
    """
    Worker function to run segmentation in a separate process.
    This prevents DLL conflicts between TensorFlow and PyTorch.
    """
    try:
        method = params.get("method")
        results = []

        if method == "stardist":
            preload_conda_cuda11()
            from stardist.models import StarDist2D
            model_folder = params.get("model_folder") or params["model_name"]
            # The main process has already resolved Opal Studio's own models to a
            # folder on disk (downloading them if needed). Anything else is one of
            # StarDist's pretrained models, which StarDist fetches and caches.
            if os.path.isdir(model_folder):
                model = StarDist2D(None, name=os.path.basename(os.path.normpath(model_folder)),
                                   basedir=os.path.dirname(os.path.normpath(model_folder)))
            else:
                model = StarDist2D.from_pretrained(params["model_name"])

            kwargs = {"nms_thresh": params["nms_thresh"]}
            if not params["use_default_thresh"]:
                kwargs["prob_thresh"] = params["prob_thresh"]
            
            x = input_channels_data[0]
            # Tiling for large images
            n_tiles = None
            if x.shape[0] > 1024 or x.shape[1] > 1024:
                n_tiles = (int(np.ceil(x.shape[0] / 1024)), int(np.ceil(x.shape[1] / 1024)))
                if x.ndim == 3:
                    # An H&E model takes RGB, so n_tiles needs an entry per axis;
                    # the colour axis is never split.
                    n_tiles = n_tiles + (1,)

            print(f"[StarDist] '{model_folder}' on a {x.shape[0]}x{x.shape[1]} "
                  f"{'RGB' if x.ndim == 3 else 'single-channel'} image"
                  f"{f', {n_tiles} tiles' if n_tiles else ''}…", flush=True)
            labels, _ = model.predict_instances(x, n_tiles=n_tiles, **kwargs)
            results.append((labels, params.get("override_name", "StarDist"), False))

        elif method == "cellpose":
            preload_torch_cudnn()
            from cellpose import models
            import torch
            use_gpu = torch.cuda.is_available()
            
            if params.get("model_path"):
                model = models.CellposeModel(pretrained_model=params["model_path"], gpu=use_gpu)
            else:
                model = models.Cellpose(model_type=params["model_name"], gpu=use_gpu)
            
            x = input_channels_data[0]
            # Membrane (or cytoplasm) and nucleus, for the cyto models: Cellpose
            # numbers them from 1 along the last axis; [0, 0] is one greyscale image.
            channels = [0, 0]
            if len(input_channels_data) > 1:
                x = np.stack(input_channels_data[:2], axis=-1)
                channels = [1, 2]
            res = model.eval([x],
                             diameter=params.get("diameter"),
                             channels=[channels],
                             channel_axis=-1 if x.ndim == 3 else None,
                             batch_size=64,
                             cellprob_threshold=params.get("cellprob_threshold", 0.0),
                             flow_threshold=params.get("flow_threshold", 0.4))
            labels = res[0][0]
            results.append((labels, params.get("override_name", "Cellpose"), False))

        elif method == "omnipose":
            preload_torch_cudnn()
            ensure_peakdetect_scipy_compat()
            from cellpose_omni import models
            import torch
            use_gpu = torch.cuda.is_available()
            
            if params.get("model_path"):
                model = models.CellposeModel(pretrained_model=params["model_path"], gpu=use_gpu, nchan=2, nclasses=4, omni=True)
            else:
                model = models.CellposeModel(model_type=params["model_name"], gpu=use_gpu, nchan=2, nclasses=4, omni=True)
            
            x = input_channels_data[0]
            # cellpose_omni eval arguments are similar to cellpose
            res = model.eval([x], 
                             diameter=params.get("diameter"), 
                             channels=[[0, 0]], 
                             batch_size=64, 
                             omni=True,
                             mask_threshold=params.get("mask_threshold", 0.0),
                             flow_threshold=params.get("flow_threshold", 0.4))
            labels = res[0][0]
            results.append((labels, params.get("override_name", "Omnipose"), False))

        elif method == "instanseg":
            preload_torch_cudnn()
            import torch
            ensure_instanseg_py39_compat()
            
            model_name = params["model_name"]
            model_path = params.get("model_path")

            # A resolved folder is either a model trained here (model_weights.pth,
            # loaded through the training code below) or one in InstanSeg's own
            # format (instanseg.pt, loaded by InstanSeg itself).
            zoo_dir = None
            if (model_path and os.path.isdir(model_path)
                    and os.path.exists(os.path.join(model_path, "instanseg.pt"))
                    and not os.path.exists(os.path.join(model_path, "model_weights.pth"))):
                zoo_dir, model_path = model_path, None

            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            x = input_channels_data[0]
            # Several checked channels are one multi-channel image (C, H, W).
            multichannel = len(input_channels_data) > 1
            if multichannel:
                x = np.stack(input_channels_data, axis=0)
                print(f"[InstanSeg] {x.shape[0]} channels stacked.", flush=True)

            if model_path and os.path.exists(model_path):
                from instanseg.utils.loss.instanseg_loss import InstanSeg as InstanSegPostProcessor
                from instanseg.utils.model_loader import load_model
                from instanseg.utils.utils import percentile_normalize
                import torch.nn.functional as F

                result = load_model(str(model_path))
                backbone = result[0] if isinstance(result, (tuple, list)) else result
                backbone.eval()
                backbone = backbone.to(device)

                postprocessor = InstanSegPostProcessor(
                    n_sigma=2, dim_coords=2, dim_seeds=1,
                    cells_and_nuclei=False, device=device,
                )
                postprocessor.initialize_pixel_classifier(backbone)
                postprocessor.pixel_classifier = postprocessor.pixel_classifier.to(device)

                n_in = 1
                for name, module in backbone.named_modules():
                    if isinstance(module, torch.nn.Conv2d):
                        n_in = module.in_channels
                        break

                raw = x
                if multichannel and raw.shape[0] != n_in:
                    raise ValueError(
                        f"This model takes {n_in} channel{'s' if n_in != 1 else ''}, "
                        f"but {raw.shape[0]} are checked.")
                if raw.ndim == 2 and n_in > 1:
                    raw_input = np.stack([raw] * n_in, axis=0)
                elif raw.ndim == 2:
                    raw_input = raw[np.newaxis, ...]
                else:
                    raw_input = raw

                TILE_SIZE = 128
                OVERLAP = 16
                H, W = raw_input.shape[-2], raw_input.shape[-1]

                def _run_tile(patch_np):
                    t = torch.from_numpy(patch_np).unsqueeze(0).float()
                    t = torch.stack([percentile_normalize(t[0])]).to(device)
                    ph, pw = t.shape[-2], t.shape[-1]
                    pad_h = (32 - ph % 32) % 32
                    pad_w = (32 - pw % 32) % 32
                    if pad_h or pad_w:
                        pad_mode = 'reflect' if ph > pad_h and pw > pad_w else 'constant'
                        t = F.pad(t, (0, pad_w, 0, pad_h), mode=pad_mode)
                    with torch.no_grad():
                        emb = backbone(t)
                    if pad_h or pad_w:
                        emb = emb[..., :ph, :pw]
                    with torch.no_grad():
                        inst = postprocessor.postprocessing(
                            emb[0], device=device, classifier=postprocessor.pixel_classifier,
                        )
                    return inst[0].cpu().numpy().astype(np.int32)

                if H <= TILE_SIZE and W <= TILE_SIZE:
                    cell_mask = _run_tile(raw_input)
                else:
                    cell_mask = np.zeros((H, W), dtype=np.int32)
                    next_id = 1
                    stride = TILE_SIZE - OVERLAP
                    ys = list(range(0, H, stride))
                    xs = list(range(0, W, stride))
                    n_tiles = len(ys) * len(xs)
                    tile_counter = 0
                    offset_y = params.get("crop_offset_y", 0)
                    offset_x = params.get("crop_offset_x", 0)
                    full_shape = params.get("full_shape") or [H, W]
                    for y0 in ys:
                        for x0 in xs:
                            if stop_event is not None and stop_event.is_set():
                                conn.send({"type": "cancelled"})
                                return
                            y1 = min(y0 + TILE_SIZE, H)
                            x1 = min(x0 + TILE_SIZE, W)
                            patch = raw_input[..., y0:y1, x0:x1]
                            tile_labels = _run_tile(patch)
                            # Only keep cells whose centroid falls in the non-overlap
                            # inner region to avoid duplicates at tile borders.
                            inner_y0 = OVERLAP // 2 if y0 > 0 else 0
                            inner_x0 = OVERLAP // 2 if x0 > 0 else 0
                            inner_y1 = (y1 - y0) - (OVERLAP // 2) if y1 < H else (y1 - y0)
                            inner_x1 = (x1 - x0) - (OVERLAP // 2) if x1 < W else (x1 - x0)
                            for obj_id in np.unique(tile_labels):
                                if obj_id == 0:
                                    continue
                                mask = tile_labels == obj_id
                                ys_obj, xs_obj = np.where(mask)
                                cy = int(np.mean(ys_obj))
                                cx = int(np.mean(xs_obj))
                                if inner_y0 <= cy < inner_y1 and inner_x0 <= cx < inner_x1:
                                    cell_mask[y0 + ys_obj, x0 + xs_obj] = next_id
                                    next_id += 1
                            conn.send({
                                "type": "tile_update",
                                "tile_idx": tile_counter,
                                "n_tiles": n_tiles,
                                "y0": y0 + offset_y,
                                "x0": x0 + offset_x,
                                "y1": y1 + offset_y,
                                "x1": x1 + offset_x,
                                "tile_labels": cell_mask[y0:y1, x0:x1].copy(),
                                "full_shape": full_shape,
                                "name": params.get("override_name", "InstanSeg"),
                                "is_cell_mask": False,
                                "target_mode": params.get("target_mode", "new"),
                                "target_mask_index": params.get("target_mask_index"),
                            })
                            tile_counter += 1

                    print(f"[InstanSeg] All {n_tiles} tiles processed. "
                          f"Stitching & post-processing…", flush=True)

                cell_mask = _postprocess_labels(
                    cell_mask,
                    fill_holes=params.get("fill_holes", False),
                    keep_largest=params.get("keep_largest", False)
                )
                print(f"[InstanSeg] Post-processing complete "
                      f"({int(cell_mask.max())} objects). Sending result…", flush=True)

                results.append((cell_mask, f"InstanSeg ({model_name})", False))
                
            else:
                from instanseg import InstanSeg
                # Either a folder the main process resolved, or the name of a model
                # InstanSeg fetches and caches for itself.
                if multichannel and "single_channel" in params["model_name"]:
                    raise ValueError(
                        f"{params['model_name']} takes one channel, but {x.shape[0]} are "
                        f"checked. Check one, or use fluorescence_nuclei_and_cells.")
                if zoo_dir:
                    model_name = zoo_dir

                model = InstanSeg(model_name, device=device)
                
                x_input = x
                if "brightfield" in params["model_name"].lower() and x.ndim == 2:
                    x_input = np.stack([x]*3, axis=-1)
                
                # A stacked image is (C, H, W); a single channel or an RGB is (H, W[, 3]).
                h, w = x.shape[-2:] if multichannel else x.shape[:2]
                if max(h, w) > 512:
                    print(f"[InstanSeg] Running '{model_name}' on a "
                          f"{h}×{w} image (tiled, no per-tile "
                          f"progress)… this may take a while.", flush=True)
                    out, _ = model.eval_medium_image(x_input, params.get("pixel_size", 1.0), tile_size=512, batch_size=16)
                else:
                    print(f"[InstanSeg] Running '{model_name}' on a "
                          f"{h}×{w} image…", flush=True)
                    out, _ = model.eval_small_image(x_input, params.get("pixel_size", 1.0))
                print("[InstanSeg] Inference complete. Building result…", flush=True)
                
                labels_tensor = out[0]
                if hasattr(labels_tensor, 'cpu'):
                    labels_tensor = labels_tensor.cpu().numpy()
                elif hasattr(labels_tensor, 'numpy'):
                    labels_tensor = labels_tensor.numpy()
                
                labels_tensor = np.squeeze(labels_tensor)
                
                # Apply post-processing to each channel if needed
                if params.get("fill_holes") or params.get("keep_largest"):
                    if labels_tensor.ndim == 3:
                        for i in range(labels_tensor.shape[0]):
                            labels_tensor[i] = _postprocess_labels(
                                labels_tensor[i], 
                                fill_holes=params.get("fill_holes"),
                                keep_largest=params.get("keep_largest")
                            )
                    else:
                        labels_tensor = _postprocess_labels(
                            labels_tensor, 
                            fill_holes=params.get("fill_holes"),
                            keep_largest=params.get("keep_largest")
                        )

                if labels_tensor.ndim == 3:
                    # First channel is nuclei, rest are cells. Both are plain
                    # segmentations, so neither is flagged as a cell mask — that
                    # flag means "per-cell positivity for one marker", which is
                    # what puts a channel in the Positivity panel and gives it a
                    # pos_lut. A segmentation has no marker and no positivity.
                    results.append((labels_tensor[0], "InstanSeg Nuclei", False))
                    for c in range(1, labels_tensor.shape[0]):
                        results.append((labels_tensor[c], "InstanSeg Cells", False))
                else:
                    results.append((labels_tensor, "InstanSeg", False))

        elif method == "maskrcnn":
            preload_conda_cuda11()
            # The Mask R-CNN graph makes TensorFlow's cost estimator print a page
            # of harmless warnings per run; keep the console readable.
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
            from opal_studio import maskrcnn_segmentation as mrcnn

            weights = params.get("model_path")
            if not weights or not os.path.isfile(weights):
                raise ValueError(f"No Mask R-CNN weights at {weights!r}.")
            name = params.get("model_name", "Mask R-CNN")
            # Diameter is given in micrometres; the network works in pixels.
            diameter = float(params.get("diameter", 8.0)) / float(params.get("pixel_size", 1.0) or 1.0)
            if diameter < 1.0:
                raise ValueError(f"A diameter of {diameter:.2f} px is too small to segment.")

            channels = mrcnn.smooth(list(input_channels_data), params.get("smoothing", 0.0))
            rgb = mrcnn.to_rgb8(channels)
            offset_y = params.get("crop_offset_y", 0)
            offset_x = params.get("crop_offset_x", 0)
            full_shape = params.get("full_shape") or list(rgb.shape[:2])
            preview = params.get("override_name", "Mask R-CNN")

            def on_tile(done, total, y0, x0, y1, x1, tile_labels):
                conn.send({
                    "type": "tile_update",
                    "tile_idx": done - 1,
                    "n_tiles": total,
                    "y0": y0 + offset_y, "x0": x0 + offset_x,
                    "y1": y1 + offset_y, "x1": x1 + offset_x,
                    "tile_labels": tile_labels.copy(),
                    "full_shape": full_shape,
                    "name": preview,
                    "is_cell_mask": False,
                    "target_mode": params.get("target_mode", "new"),
                    "target_mask_index": params.get("target_mask_index"),
                })

            print(f"[Mask R-CNN] '{name}' ({os.path.basename(weights)}), "
                  f"{len(input_channels_data)} input(s), diameter {diameter:.1f} px, "
                  f"smoothing {params.get('smoothing', 0.0)}…", flush=True)
            labels = mrcnn.segment(
                rgb, weights, diameter,
                confidence=params.get("confidence", 0.5),
                nms_threshold=params.get("nms_threshold", 0.35),
                on_tile=on_tile,
                should_stop=(stop_event.is_set if stop_event is not None else None))
            if labels is None:
                conn.send({"type": "cancelled"})
                return
            labels = _postprocess_labels(labels,
                                         fill_holes=params.get("fill_holes", False),
                                         keep_largest=params.get("keep_largest", False))
            results.append((labels, f"Mask R-CNN ({name})", False))

        elif method == "hoverfast":
            preload_torch_cudnn()
            from opal_studio import hoverfast_segmentation as hfseg

            weights = params.get("model_path")
            if not weights or not os.path.isfile(weights):
                raise ValueError(f"No HoverFast weights at {weights!r}.")
            rgb = input_channels_data[0]
            if rgb.ndim != 3 or rgb.shape[2] < 3:
                raise ValueError("HoverFast takes the brightfield RGB scan.")
            offset_y = params.get("crop_offset_y", 0)
            offset_x = params.get("crop_offset_x", 0)
            full_shape = params.get("full_shape") or list(rgb.shape[:2])
            preview = params.get("override_name", "HoverFast")

            def on_tile(done, total, y0, x0, y1, x1, tile_labels):
                conn.send({
                    "type": "tile_update",
                    "tile_idx": done - 1,
                    "n_tiles": total,
                    "y0": y0 + offset_y, "x0": x0 + offset_x,
                    "y1": y1 + offset_y, "x1": x1 + offset_x,
                    "tile_labels": tile_labels.copy(),
                    "full_shape": full_shape,
                    "name": preview,
                    "is_cell_mask": False,
                    "target_mode": params.get("target_mode", "new"),
                    "target_mask_index": params.get("target_mask_index"),
                })

            labels = hfseg.segment(
                rgb, weights, float(params.get("pixel_size", 0.25)),
                stain=params.get("stain", "he"),
                min_area_um2=float(params.get("min_area", hfseg.DEFAULT_MIN_AREA_UM2)),
                on_tile=on_tile,
                should_stop=(stop_event.is_set if stop_event is not None else None))
            if labels is None:
                conn.send({"type": "cancelled"})
                return
            labels = _postprocess_labels(labels,
                                         fill_holes=params.get("fill_holes", False),
                                         keep_largest=params.get("keep_largest", False))
            results.append((labels, "HoverFast", False))

        elif method == "mesmer":
            preload_conda_cuda11()
            import tensorflow as tf
            from deepcell.applications import Mesmer
            
            if params.get("api_key"):
                os.environ["DEEPCELL_ACCESS_TOKEN"] = params["api_key"]
            
            n_data = input_channels_data[0]
            m_data = np.zeros_like(n_data)  # default: zero-filled membrane
            if len(input_channels_data) > 1:
                m_data = input_channels_data[1]

            input_stack = np.stack([n_data, m_data], axis=-1)
            input_stack = np.expand_dims(input_stack, axis=0)  # (1, H, W, 2)

            model_path = params.get("model_path")
            if model_path and os.path.exists(model_path):
                # Local single-channel nuclear PanopticNet model.
                # It has 2 output heads (inner-distance, outer-distance) and expects
                # (None, 256, 256, 1) input — incompatible with Mesmer's 4-output / 2-channel
                # pipeline.  We run the full inference pipeline manually instead:
                #   histogram_normalization → 256×256 overlapping tiles → stitch → deep_watershed
                from deepcell import layers as dc_layers
                from deepcell_toolbox import histogram_normalization
                from deepcell_toolbox.deep_watershed import deep_watershed

                custom_objects = {
                    name: getattr(dc_layers, name)
                    for name in dir(dc_layers)
                    if not name.startswith("_") and isinstance(getattr(dc_layers, name), type)
                }
                keras_model = tf.keras.models.load_model(
                    model_path, compile=False, custom_objects=custom_objects
                )

                TILE = 256
                OVERLAP = 64  # half-tile overlap to avoid boundary artefacts
                STRIDE = TILE - OVERLAP

                # Preprocess: histogram_normalization on (1, H, W, 1) matching training
                nuc_4d = np.expand_dims(n_data, axis=(0, -1)).astype(np.float32)
                nuc_norm = histogram_normalization(nuc_4d)  # (1, H, W, 1)

                H, W = n_data.shape[:2]

                # Pad so every tile is exactly TILE×TILE
                pad_h = (TILE - H % STRIDE) % STRIDE
                pad_w = (TILE - W % STRIDE) % STRIDE
                nuc_pad = np.pad(nuc_norm, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)))
                PH, PW = nuc_pad.shape[1], nuc_pad.shape[2]

                # Collect tiles
                tiles, positions = [], []
                for y in range(0, PH - TILE + 1, STRIDE):
                    for x in range(0, PW - TILE + 1, STRIDE):
                        tiles.append(nuc_pad[0, y:y+TILE, x:x+TILE, :])
                        positions.append((y, x))

                tiles_arr = np.stack(tiles, axis=0)  # (N, 256, 256, 1)
                batch_size = params.get("batch_size", 16)
                preds = keras_model.predict(tiles_arr, batch_size=batch_size, verbose=0)
                # preds is a list of 2 arrays each (N, 256, 256, 1): [inner_dist, outer_dist]
                if isinstance(preds, (list, tuple)):
                    n_heads = len(preds)
                else:
                    # single-output model (unlikely but handle gracefully)
                    preds = [preds]
                    n_heads = 1

                # Stitch each head back to full image size with averaging in overlap regions
                stitched_heads = []
                for h_idx in range(n_heads):
                    acc = np.zeros((PH, PW, preds[h_idx].shape[-1]), dtype=np.float32)
                    cnt = np.zeros((PH, PW, 1), dtype=np.float32)
                    for i, (y, x) in enumerate(positions):
                        acc[y:y+TILE, x:x+TILE] += preds[h_idx][i]
                        cnt[y:y+TILE, x:x+TILE] += 1.0
                    cnt = np.maximum(cnt, 1.0)
                    stitched = (acc / cnt)[:H, :W]        # (H, W, C)
                    stitched_heads.append(np.expand_dims(stitched, 0))  # (1, H, W, C)

                # deep_watershed: maxima_index=0 (inner-distance), interior_index=-1 (last head)
                ws_kw = params.get("watershed_kwargs", {})
                label_map = deep_watershed(
                    stitched_heads,
                    radius=ws_kw.get("radius", 3),
                    maxima_threshold=ws_kw.get("maxima_threshold", 0.1),
                    maxima_smooth=ws_kw.get("maxima_smooth", 0),
                    interior_threshold=ws_kw.get("interior_threshold", 0.1),
                    interior_smooth=ws_kw.get("interior_smooth", 2),
                    small_objects_threshold=ws_kw.get("small_objects_threshold", 15),
                    fill_holes_threshold=ws_kw.get("fill_holes_threshold", 15),
                    exclude_border=ws_kw.get("exclude_border", False),
                )
                # deep_watershed returns (1, H, W, 1) — single nuclear mask
                labels = np.squeeze(label_map[0, ..., 0]).astype(np.int32)
                results.append((labels, "Mesmer Nuclei", False))
            else:
                ws_kw = params.get("watershed_kwargs", {})
                app = Mesmer()
                labeled_combined = app.predict(
                    input_stack,
                    image_mpp=params.get("pixel_size", 1.0),
                    batch_size=16,
                    compartment=params.get("compartment", "nuclear"),
                    postprocess_kwargs_nuclear=ws_kw,
                    postprocess_kwargs_whole_cell=ws_kw,
                )
                if labeled_combined.shape[-1] >= 2:
                    cell_labels = np.squeeze(labeled_combined[0, ..., 0]).astype(np.int32)
                    nuc_labels = np.squeeze(labeled_combined[0, ..., 1]).astype(np.int32)
                    results.append((nuc_labels, "Mesmer Nuclei", False))
                    results.append((cell_labels, "Mesmer Cells", True))
                else:
                    labels = np.squeeze(labeled_combined[0, ..., 0]).astype(np.int32)
                    results.append((labels, "Mesmer", False))

        conn.send({"type": "result", "results": results})
    except Exception as e:
        conn.send({"type": "error", "error": str(e), "traceback": traceback.format_exc()})
    finally:
        conn.close()

def run_positivity_task(queue, params, data):
    """
    Worker function for AI cell positivity detection.

    Mirrors Inferenceometiff.ipynb of CellMarkerPositivity: for every cell and
    every marker channel the model is handed a 64x64 crop centred on the cell
    holding the target channel with N_SIDE neighbouring metal channels on each
    side, the binary mask of the target cell and the binary mask of the other
    cells. Markers are hot-pixel-filtered once, as in training, and otherwise stay
    in raw counts (float32), without normalisation or clipping.

    ``markers`` holds the active channels only, so neighbours skip the inactive
    ones, as they skip excluded channels in the notebook. It is filtered in place.
    """
    shared = []
    try:
        preload_conda_cuda11()
        import tensorflow as tf
        from scipy import ndimage

        def _attach(key):
            # Large inputs arrive as shared-memory blocks: pickling them through
            # the spawn pipe fails on Windows once they pass a few GB (a 50-channel
            # whole-slide stack is tens of GB).
            ref = data[key]
            if isinstance(ref, np.ndarray):
                return ref
            from multiprocessing import shared_memory
            shm = shared_memory.SharedMemory(name=ref["name"])
            shared.append(shm)
            return np.ndarray(tuple(ref["shape"]), dtype=np.dtype(ref["dtype"]), buffer=shm.buf)

        labels = _attach("labels")
        markers = _attach("markers")

        # Take the GPU as it is needed rather than reserving all of it up front,
        # so a card shared with the rest of the application still works.
        for gpu in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass

        model_path = params.get("model_path")
        if not model_path:
            from opal_studio import model_store
            found = model_store.find("cellpos")
            if found is None:
                raise FileNotFoundError(
                    "The cell positivity model is not installed. It is downloaded "
                    "automatically when positivity is run, or from File > Download "
                    "All Models.")
            model_path = str(model_store.entrypoint("cellpos", found))
        from opal_studio.positivity import load_positivity_model, remove_hot_pixels
        model = load_positivity_model(tf, model_path)

        # The checkpoint records how it was trained. The marker channels are an
        # odd number, so the channel count alone says whether the mask of the
        # other cells is there as well.
        crop = int(model.input_shape[1])
        n_channels = int(model.input_shape[-1])
        use_other_cells = n_channels % 2 == 1
        n_markers = n_channels - 1 - int(use_other_cells)
        n_side = (n_markers - 1) // 2
        half = crop // 2

        threshold = float(params.get("threshold", 0.5))
        batch_size = max(1, int(params.get("batch_size", 512)))

        S = markers.shape[2]

        # Opal Studio hands over a label map, which is what the notebook's
        # connected component analysis reconstructs from its binary mask. Using
        # it directly keeps touching cells apart.
        cells = np.ascontiguousarray(labels).astype(np.int32)
        if cells.shape != markers.shape[:2]:
            raise ValueError(f"mask is {cells.shape}, markers are {markers.shape[:2]}")

        cell_ids = np.unique(cells)
        cell_ids = cell_ids[cell_ids > 0]
        # The caller can limit the run to some cells (an area of the image). The
        # others still count as surrounding cells in each crop.
        if params.get("cell_ids") is not None:
            cell_ids = np.intersect1d(cell_ids, np.asarray(params["cell_ids"]))
        n_cells = cell_ids.size

        if n_cells == 0:
            for z in range(S):
                queue.put({"type": "channel", "z": z, "positive": 0.0,
                           "lut": np.zeros(1, dtype=np.int16)})
            queue.put({"type": "done"})
            return

        total_predictions = int(n_cells) * S
        queue.put({"type": "progress", "completed": 0, "total": total_predictions})

        # Before any padding, so image borders are mirrored as in training. A
        # crop never reaches the edge of a box cut from a larger image: the box
        # has a margin wider than the crop.
        for z in range(S):
            markers[..., z] = remove_hot_pixels(markers[..., z])

        # Every crop is taken whole, so an image smaller than the crop is padded.
        orig_h, orig_w = cells.shape
        pad_y = max(0, crop - orig_h)
        pad_x = max(0, crop - orig_w)
        if pad_y or pad_x:
            cells = np.pad(cells, ((0, pad_y), (0, pad_x)))
            markers = np.pad(markers, ((0, pad_y), (0, pad_x), (0, 0)))
        height, width = cells.shape

        centres = np.asarray(ndimage.center_of_mass(
            cells > 0, cells, cell_ids)).astype(np.int32)

        from concurrent.futures import ThreadPoolExecutor
        from opal_studio.positivity import make_positivity_batch

        # Reuse crop coordinates for every marker instead of recomputing them
        # once per cell per channel.
        origins = np.clip(centres - half, 0,
                          np.array([height - crop, width - crop]))

        # One graph accepts full and partial batches, including smaller batches
        # after an out-of-memory retry. This avoids eager dispatch of each layer
        # and does not create a tf.data pipeline for every prediction.
        @tf.function(input_signature=[
            tf.TensorSpec((None, crop, crop, n_channels), tf.float32)])
        def infer(batch):
            return model(batch, training=False)

        def predict(batch, completed):
            """Predict bounded batches, reducing GPU use when a batch won't fit."""
            nonlocal batch_size
            probability = np.empty(len(batch), dtype=np.float32)
            start = 0
            while start < len(batch):
                stop = min(start + batch_size, len(batch))
                try:
                    probability[start:stop] = np.asarray(infer(batch[start:stop])).ravel()
                    start = stop
                    queue.put({"type": "progress", "completed": completed + stop,
                               "total": total_predictions})
                except tf.errors.ResourceExhaustedError:
                    if batch_size <= 16:
                        raise
                    batch_size = max(16, batch_size // 2)
                    print(f"[AI] GPU out of memory, retrying with batch {batch_size}",
                          flush=True)
            return probability

        call = np.zeros(int(cell_ids.max()) + 1, dtype=np.int16)

        # Fixed, so that predict() halving batch_size cannot move the staging
        # boundaries and leave cells out.
        chunk = batch_size

        # One preparation thread overlaps CPU gathering with GPU inference.
        # At most the current and next batch are staged, never the whole image.
        with ThreadPoolExecutor(max_workers=1) as preparation:
            for z in range(S):
                probability = np.empty(n_cells, dtype=np.float32)

                def prepare(start, stop):
                    return make_positivity_batch(
                        markers, cells, cell_ids[start:stop], origins[start:stop],
                        z, crop, n_side, use_other_cells)

                future = preparation.submit(prepare, 0, min(chunk, n_cells))
                for start in range(0, n_cells, chunk):
                    stop = min(start + chunk, n_cells)
                    batch = future.result()
                    if stop < n_cells:
                        future = preparation.submit(
                            prepare, stop, min(stop + chunk, n_cells))
                    probability[start:stop] = predict(batch, z * int(n_cells) + start)
                    del batch

                # 0 stays background, 1 is negative and 2 is positive, as in the
                # training masks.
                call[:] = 0
                call[cell_ids] = np.where(probability >= threshold, 2, 1)

                # Sent as it is finished rather than all at the end, so the caller
                # can show progress and neither side has to hold every channel.
                # The per-cell call (indexed by label ID) is all the caller needs;
                # a full-size image per channel would be hundreds of MB each.
                queue.put({"type": "channel", "z": z,
                           "positive": float((probability >= threshold).mean()),
                           "lut": call.copy()})

        queue.put({"type": "done"})
    except Exception as e:
        queue.put({"type": "error", "error": str(e), "traceback": traceback.format_exc()})
    finally:
        # Views onto the shared blocks must go before the blocks can close.
        labels = markers = cells = None
        for shm in shared:
            try:
                shm.close()
            except BufferError:
                pass
