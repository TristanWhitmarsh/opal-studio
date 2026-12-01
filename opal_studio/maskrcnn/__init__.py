"""Matterport Mask R-CNN, TensorFlow 2 port, vendored for Opal Studio.

Taken from https://github.com/akTwelve/Mask_RCNN (commit d9f01dc), a TensorFlow 2
port of https://github.com/matterport/Mask_RCNN. MIT licence — see LICENSE in this
folder. Only config.py, model.py and utils.py are included; the few changes made
for TensorFlow 2.8 / NumPy 1.26 are marked "Opal Studio:" in the code.

Nothing is imported here: importing TensorFlow is left to the segmentation worker
process. Opal Studio drives the model from opal_studio.maskrcnn_segmentation.
"""
