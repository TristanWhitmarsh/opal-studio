"""Mask R-CNN nucleus / cell segmentation with nucleAIzer's pretrained weights.

The network is Matterport's Mask R-CNN (ResNet-101 FPN, vendored in
opal_studio.maskrcnn). The weights are nucleAIzer's (Hollandi et al., Cell Systems
2020; https://zenodo.org/records/6800341, CC BY 4.0). Each was trained on images
rescaled so that objects have one size, so an image is rescaled to that size
before it is segmented — that is what the diameter parameter is for — and cut
into overlapping tiles, so any image size works and memory stays bounded.

Runs inside the segmentation worker process (TensorFlow, graph mode).
"""

from __future__ import annotations

import math
import os

import numpy as np

#: Side of one tile as the network sees it, in pixels; a multiple of 64. Larger
#: tiles waste less work on overlap: measured on an IMC crop, 1024 px tiles ran
#: a third faster than 512 px ones for the same result.
NET_SIZE = 1024

#: Tiles per forward pass. Two 1024 px tiles fit comfortably in a few GB of GPU memory.
BATCH_SIZE = 2

#: Object diameter, in network pixels, that nucleAIzer's weights were trained at.
#: nucleAIzer's model profiles say 40 (Zenodo record 6790845) and later 80
#: (6800341). Measured on IMC and H&E nuclei: at 80 the objects found have the
#: diameter that was asked for (7 px -> 7.0 px, 13 px -> 14 px) and nearly all
#: nuclei are found; at 40 they come out twice as large and most are missed.
TRAINED_DIAMETER = 80.0

#: Mask R-CNN's per-object mask threshold, as in Matterport's unmold_mask.
MASK_THRESHOLD = 0.5

#: A detection whose mask is mostly covered by objects already placed is the same
#: object seen again (an overlapping box, or the neighbouring tile), so it is dropped.
MAX_COVERED = 0.5

#: Objects over this many times the area of a circle of the given diameter are
#: not nuclei or cells at that size but a box the mask filled — dropped.
MAX_AREA_FACTOR = 10.0

#: With two classes (background and object) a detection is kept only when the
#: object class wins, so every score is above 0.5 and lower confidences do nothing.
MIN_CONFIDENCE = 0.5


def _build_model(weights_path, batch_size, confidence, nms_threshold, max_instances):
    import tensorflow as tf
    # Matterport's graph is built for TF1-style graph mode.
    tf.compat.v1.disable_eager_execution()
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass
    print(f"[Mask R-CNN] TensorFlow {tf.__version__} on "
          f"{'GPU' if gpus else 'CPU (no GPU found — this will be slow)'}.", flush=True)

    from opal_studio.maskrcnn.config import Config
    from opal_studio.maskrcnn import model as mrcnn_model

    class InferenceConfig(Config):
        NAME = "nucleaizer"
        GPU_COUNT = 1
        IMAGES_PER_GPU = batch_size
        NUM_CLASSES = 2                     # background + object
        BACKBONE = "resnet101"
        # Tiles are resized to NET_SIZE here, before the model sees them.
        IMAGE_RESIZE_MODE = "none"
        IMAGE_MIN_DIM = NET_SIZE
        IMAGE_MAX_DIM = NET_SIZE
        # nucleAIzer's inference settings (NucleiConfig in nucleaizer_backend).
        RPN_NMS_THRESHOLD = 0.55
        DETECTION_MIN_CONFIDENCE = confidence
        DETECTION_NMS_THRESHOLD = nms_threshold
        DETECTION_MAX_INSTANCES = max_instances
        POST_NMS_ROIS_INFERENCE = max(1000, max_instances)

    model = mrcnn_model.MaskRCNN(mode="inference", config=InferenceConfig(),
                                 model_dir=os.path.dirname(weights_path))
    model.load_weights(weights_path, by_name=True)
    return model


def _resize(image, size):
    import cv2
    h, w = image.shape[:2]
    interp = cv2.INTER_AREA if size < max(h, w) else cv2.INTER_LINEAR
    return cv2.resize(image, (size, size), interpolation=interp)


def _positions(length, tile, stride):
    """Tile starts that cover [0, length) with full tiles, the last flush with the end."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def smooth(channels, sigma):
    """Gaussian-smooth single channels and stretch them back to 0..1.

    The weights were trained on clean, fairly high-resolution images. A noisy
    low-resolution channel — IMC at 1 um/px above all — is magnified many times
    before the network sees it, and its pixel noise then looks like texture the
    network never saw: on an IMC DNA channel, sigma 1 found four times as many
    nuclei. An RGB scan is left alone.
    """
    if not sigma or sigma <= 0:
        return channels
    from scipy import ndimage as ndi
    out = []
    for c in channels:
        c = np.asarray(c, dtype=np.float32)
        if c.ndim != 2:
            out.append(c)
            continue
        s = ndi.gaussian_filter(c, sigma)
        lo, hi = np.percentile(s, (1, 99.8))
        out.append(np.clip((s - lo) / (hi - lo + 1e-6), 0.0, 1.0))
    return out


def to_rgb8(channels):
    """The network's input: an 8-bit-range RGB image, as float32.

    channels — a list of images scaled to 0..1: one channel (grey), an (H, W, 3)
    RGB image, or two or three channels composed in R, G, B order. nucleAIzer's
    cytoplasm model expects cytoplasm in red/green and nuclei in blue, so two
    channels are composed as (cytoplasm, cytoplasm, nucleus).
    """
    first = np.asarray(channels[0], dtype=np.float32)
    if len(channels) == 1:
        rgb = first if first.ndim == 3 else np.repeat(first[..., None], 3, axis=-1)
    elif len(channels) == 2:
        cyto, nuc = first, np.asarray(channels[1], dtype=np.float32)
        rgb = np.stack([cyto, cyto, nuc], axis=-1)
    else:
        rgb = np.stack([np.asarray(c, dtype=np.float32) for c in channels[:3]], axis=-1)
    return np.clip(rgb[..., :3], 0.0, 1.0) * 255.0


def segment(rgb, weights_path, diameter, confidence=0.5, nms_threshold=0.35,
            max_instances=512, batch_size=BATCH_SIZE, on_tile=None, should_stop=None):
    """Label image of the objects in *rgb*.

    rgb — (H, W, 3) float32 in 0..255 (see to_rgb8).
    diameter — typical object diameter in image pixels.
    on_tile(done, total, y0, x0, y1, x1, labels) — progress after each tile.
    should_stop() — return True to abandon the run; segment then returns None.
    """
    import cv2

    H, W = rgb.shape[:2]
    confidence = max(float(confidence), MIN_CONFIDENCE)
    max_area = MAX_AREA_FACTOR * math.pi * (diameter / 2.0) ** 2
    scale = TRAINED_DIAMETER / float(diameter)
    tile = max(8, int(round(NET_SIZE / scale)))           # tile side in image pixels
    # Overlap enough for an object cut by one tile to lie whole inside the next.
    overlap = min(tile // 2, int(math.ceil(2.0 * diameter)) + 4)
    stride = max(1, tile - overlap)

    # Small images are padded up to one tile; the padding holds no objects that
    # are kept, since an object is kept only if its centre is in the image.
    pad_h, pad_w = max(0, tile - H), max(0, tile - W)
    if pad_h or pad_w:
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    PH, PW = rgb.shape[:2]

    ys, xs = _positions(PH, tile, stride), _positions(PW, tile, stride)
    tiles = [(y, x) for y in ys for x in xs]
    print(f"[Mask R-CNN] {H}x{W} image, diameter {diameter:g} px -> scale {scale:.2f}; "
          f"{len(tiles)} tile(s) of {tile} px ({NET_SIZE} px to the network), "
          f"overlap {overlap} px.", flush=True)

    model = _build_model(weights_path, batch_size, confidence, nms_threshold, max_instances)
    anchors = model.get_anchors((NET_SIZE, NET_SIZE, 3))
    anchors = np.broadcast_to(anchors, (batch_size,) + anchors.shape)

    labels = np.zeros((PH, PW), dtype=np.int32)
    next_id = 1
    half = overlap // 2
    px_per_net = tile / float(NET_SIZE)          # image pixels per network pixel

    for b0 in range(0, len(tiles), batch_size):
        if should_stop is not None and should_stop():
            return None
        batch = tiles[b0:b0 + batch_size]
        images = [_resize(rgb[y:y + tile, x:x + tile], NET_SIZE) for y, x in batch]
        while len(images) < batch_size:          # the graph has a fixed batch size
            images.append(np.zeros_like(images[0]))
        molded, metas, _ = model.mold_inputs(images)
        detections, _, _, masks, _, _, _ = model.keras_model.predict(
            [molded, metas, anchors], verbose=0)

        for i, (y0, x0) in enumerate(batch):
            # A tile keeps the objects whose centre is in its inner part; the rest
            # belong to its neighbours. At the image edge the inner part runs to the edge.
            iy0 = y0 + (half if y0 > 0 else 0)
            ix0 = x0 + (half if x0 > 0 else 0)
            iy1 = y0 + tile - (half if y0 + tile < PH else 0)
            ix1 = x0 + tile - (half if x0 + tile < PW else 0)

            det = detections[i]
            n = int(np.sum(det[:, 4] > 0))       # padded with zeros after the last one
            # Highest score first, so it wins where objects overlap.
            for j in np.argsort(-det[:n, 5]):
                # Boxes are normalised as Matterport's norm_boxes does: by
                # (size - 1), with the far corner shifted by one pixel.
                ny0, nx0, ny1, nx1 = det[j, :4] * (NET_SIZE - 1)
                by0, bx0 = ny0 * px_per_net, nx0 * px_per_net
                by1, bx1 = (ny1 + 1) * px_per_net, (nx1 + 1) * px_per_net
                ty0, tx0 = int(math.floor(by0)), int(math.floor(bx0))
                ty1, tx1 = int(math.ceil(by1)), int(math.ceil(bx1))
                ty0, tx0 = max(ty0, 0), max(tx0, 0)
                ty1, tx1 = min(ty1, tile), min(tx1, tile)
                if ty1 - ty0 < 1 or tx1 - tx0 < 1:
                    continue
                soft = masks[i, j, :, :, int(det[j, 4])]
                obj = cv2.resize(soft, (tx1 - tx0, ty1 - ty0),
                                 interpolation=cv2.INTER_LINEAR) >= MASK_THRESHOLD
                if not obj.any():
                    continue
                oy, ox = np.nonzero(obj)
                if oy.size > max_area:
                    continue
                cy, cx = y0 + ty0 + oy.mean(), x0 + tx0 + ox.mean()
                if not (iy0 <= cy < iy1 and ix0 <= cx < ix1) or cy >= H or cx >= W:
                    continue
                gy, gx = oy + y0 + ty0, ox + x0 + tx0
                free = labels[gy, gx] == 0
                if free.mean() < 1.0 - MAX_COVERED:
                    continue
                labels[gy[free], gx[free]] = next_id
                next_id += 1

            if on_tile is not None:
                yy1, xx1 = min(y0 + tile, H), min(x0 + tile, W)
                if y0 < H and x0 < W:
                    on_tile(b0 + i + 1, len(tiles), y0, x0, yy1, xx1, labels[y0:yy1, x0:xx1])

    print(f"[Mask R-CNN] {next_id - 1} objects.", flush=True)
    return labels[:H, :W]
