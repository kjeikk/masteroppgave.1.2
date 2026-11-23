"""Carry annotation confidence through YOLO and optionally weight classification loss.

Label rows must be ``confidence x_center y_center width height``. This patch is
written for the Ultralytics version pinned in requirements.txt.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import numpy as np
import torch
import ultralytics
from ultralytics.data import augment as _augment
from ultralytics.data import dataset as _dataset
from ultralytics.data.augment import CutMix, Format, Instances, MixUp, Mosaic, RandomPerspective
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_image
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.ops import segments2boxes, xywh2xyxy
from ultralytics.utils.tal import make_anchors

_TESTED_VERSION = "8.4.107"
_USE_CONFIDENCE_WEIGHTING = True


def _verify_image_label(args: tuple):
    im_file, lb_file, prefix, keypoint, num_cls, nkpt, ndim, single_cls = args
    nm, nf, ne, nc, msg, segments, keypoints = 0, 0, 0, 0, "", [], None
    confidences = None
    try:
        msg, shape = check_image(im_file)
        msg = f"{prefix}{msg}" if msg else ""
        if os.path.isfile(lb_file):
            nf = 1
            with open(lb_file, encoding="utf-8") as file:
                rows = [row.split() for row in file.read().strip().splitlines() if row.strip()]
                if any(len(row) > 6 for row in rows) and not keypoint:
                    classes = np.array([row[0] for row in rows], dtype=np.float32)
                    segments = [np.array(row[1:], dtype=np.float32).reshape(-1, 2) for row in rows]
                    rows = np.concatenate((classes.reshape(-1, 1), segments2boxes(segments)), 1)
                labels = np.array(rows, dtype=np.float32)
            if len(labels):
                if keypoint:
                    assert labels.shape[1] == 5 + nkpt * ndim
                    points = labels[:, 5:].reshape(-1, ndim)[:, :2]
                else:
                    assert labels.shape[1] == 5, f"labels require 5 columns, got {labels.shape[1]}"
                    points = labels[:, 1:]
                    if not segments:
                        confidences = labels[:, 0].copy()
                        labels[:, 0] = 0.0
                assert points.max() <= 1.01, "label coordinates must be normalized"
                assert labels.min() >= -0.01, "labels cannot contain negative values"
                max_class = 0 if single_cls else labels[:, 0].max()
                assert max_class < num_cls, f"label class {int(max_class)} exceeds dataset class count {num_cls}"
                _, unique = np.unique(labels, axis=0, return_index=True)
                if len(unique) < len(labels):
                    labels = labels[unique]
                    if segments:
                        segments = [segments[index] for index in unique]
                    if confidences is not None:
                        confidences = confidences[unique]
                    msg = f"{prefix}{im_file}: {len(rows) - len(unique)} duplicate labels removed"
            else:
                ne = 1
                labels = np.zeros((0, 5 + nkpt * ndim if keypoint else 5), dtype=np.float32)
        else:
            nm = 1
            labels = np.zeros((0, 5 + nkpt * ndim if keypoint else 5), dtype=np.float32)
        if keypoint:
            keypoints = labels[:, 5:].reshape(-1, nkpt, ndim)
            if ndim == 2:
                mask = np.where((keypoints[..., 0] < 0) | (keypoints[..., 1] < 0), 0.0, 1.0).astype(np.float32)
                keypoints = np.concatenate([keypoints, mask[..., None]], axis=-1)
        if confidences is None and not keypoint and not segments:
            confidences = np.ones(len(labels), dtype=np.float32)
        labels = labels[:, :5]
        return im_file, labels, shape, segments, keypoints, confidences, nm, nf, ne, nc, msg
    except Exception as error:
        nc = 1
        msg = f"{prefix}{im_file}: ignoring corrupt image/label: {error}"
        return [None, None, None, None, None, None, nm, nf, ne, nc, msg]


def _result_to_label(self, result: list):
    im_file, labels, shape, segments, keypoints, confidences, nm, nf, ne, nc, msg = result
    label = {
        "im_file": im_file,
        "shape": shape,
        "cls": labels[:, 0:1],
        "bboxes": labels[:, 1:],
        "segments": segments,
        "keypoints": keypoints,
        "conf": confidences.reshape(-1, 1) if confidences is not None else None,
        "normalized": True,
        "bbox_format": "xywh",
    } if im_file else None
    return label, nm, nf, ne, nc, msg


def _collate_fn(batch: list[dict]):
    batch = [dict(sorted(item.items())) for item in batch]
    keys = batch[0].keys()
    values = list(zip(*[list(item.values()) for item in batch]))
    result = {}
    for key, value in zip(keys, values):
        if key in {"img", "text_feats", "semantic_mask", "sem_masks", "depth"}:
            value = torch.stack(value, 0)
        elif key == "visuals":
            value = torch.nn.utils.rnn.pad_sequence(value, batch_first=True)
        if key in {"masks", "keypoints", "bboxes", "cls", "conf", "segments", "obb"}:
            value = torch.cat(value, 0)
        result[key] = value
    if "batch_idx" in result:
        indices = list(result["batch_idx"])
        for index in range(len(indices)):
            indices[index] += index
        result["batch_idx"] = torch.cat(indices, 0)
    return result


def _mosaic_cat_labels(self, mosaic_labels: list[dict[str, Any]]):
    if not mosaic_labels:
        return {}
    size = self.imgsz * 2
    result = {
        "im_file": mosaic_labels[0]["im_file"],
        "ori_shape": mosaic_labels[0]["ori_shape"],
        "resized_shape": (size, size),
        "cls": np.concatenate([item["cls"] for item in mosaic_labels], 0),
        "instances": Instances.concatenate([item["instances"] for item in mosaic_labels], axis=0),
    }
    confidences = [item.get("conf") for item in mosaic_labels]
    if all(value is not None for value in confidences):
        result["conf"] = np.concatenate(confidences, 0)
    result["instances"].clip(size, size)
    keep = result["instances"].remove_zero_area_boxes()
    result["cls"] = result["cls"][keep]
    if "conf" in result:
        result["conf"] = result["conf"][keep]
    if "texts" in mosaic_labels[0]:
        result["texts"] = mosaic_labels[0]["texts"]
    return result


def _mixup_apply_instances(self, labels: dict[str, Any], params: dict | None = None):
    other = labels["mix_labels"][0]
    labels["instances"] = Instances.concatenate([labels["instances"], other["instances"]], axis=0)
    labels["cls"] = np.concatenate([labels["cls"], other["cls"]], 0)
    if labels.get("conf") is not None and other.get("conf") is not None:
        labels["conf"] = np.concatenate([labels["conf"], other["conf"]], 0)
    return labels


def _cutmix_apply_instances(self, labels: dict[str, Any], params: dict | None = None):
    if params.get("skip"):
        return labels
    other = labels["mix_labels"][0]
    width, height = params["w"], params["h"]
    x1, y1, x2, y2 = params["area"].astype(np.int32)
    instances = other["instances"][params["indexes2"]]
    instances.convert_bbox("xyxy")
    instances.denormalize(width, height)
    instances.add_padding(-x1, -y1)
    instances.clip(x2 - x1, y2 - y1)
    instances.add_padding(x1, y1)
    indices = params["indexes2"]
    labels["cls"] = np.concatenate([labels["cls"], other["cls"][indices]], axis=0)
    if labels.get("conf") is not None and other.get("conf") is not None:
        labels["conf"] = np.concatenate([labels["conf"], other["conf"][indices]], axis=0)
    labels["instances"] = Instances.concatenate([labels["instances"], instances], axis=0)
    return labels


def _random_perspective_apply_instances(self, labels: dict[str, Any], params: dict | None = None):
    classes = labels["cls"]
    confidences = labels.get("conf")
    instances = labels.pop("instances")
    instances.convert_bbox(format="xyxy")
    instances.denormalize(*params["orig_shape"][::-1])
    boxes = self.apply_bboxes(instances.bboxes, params["M"])
    segments, keypoints = instances.segments, instances.keypoints
    if len(segments):
        boxes, segments = self.apply_segments(segments, params["M"], params["size"])
    if keypoints is not None:
        keypoints = self.apply_keypoints(keypoints, params["M"], params["size"])
    transformed = Instances(boxes, segments, keypoints, bbox_format="xyxy", normalized=False)
    transformed.clip(*params["size"])
    instances.scale(scale_w=params["scale"], scale_h=params["scale"], bbox_only=True)
    keep = self.box_candidates(
        box1=instances.bboxes.T,
        box2=transformed.bboxes.T,
        area_thr=0.01 if len(segments) else 0.10,
    )
    labels["instances"] = transformed[keep]
    labels["cls"] = classes[keep]
    if confidences is not None:
        labels["conf"] = confidences[keep]
    return labels


def _format_apply_instances(self, labels: dict[str, Any], params: dict | None = None):
    classes = params.get("cls", np.array([]))
    instances = params.get("instances")
    assert instances is not None, "instances are required for Format.apply_instances"
    height, width, count = params.get("h", 0), params.get("w", 0), params.get("nl", 0)
    confidences = labels.pop("conf", None)
    if self.return_mask:
        if self.mask_ratio > min(height, width):
            raise ValueError(f"mask_ratio={self.mask_ratio} downsamples image to zero-sized masks")
        if count:
            masks, instances, classes = self._format_segments(instances, classes, width, height)
            masks = torch.from_numpy(masks)
            cls_tensor = torch.from_numpy(classes.squeeze(1))
            if not masks.shape[0] or not cls_tensor.numel():
                sem_masks = torch.zeros(height // self.mask_ratio, width // self.mask_ratio)
            elif self.mask_overlap:
                sem_masks = cls_tensor[masks[0].long() - 1]
            else:
                sem_masks = (masks * cls_tensor[:, None, None]).max(0).values
                overlap = masks.sum(dim=0) > 1
                if overlap.any():
                    weights = masks.sum(axis=(1, 2))
                    weighted = masks * weights[:, None, None]
                    weighted[masks == 0] = weights.max() + 1
                    smallest = weighted.argmin(dim=0)
                    sem_masks[overlap] = cls_tensor[smallest[overlap]]
        else:
            masks = torch.zeros(1 if self.mask_overlap else count, height // self.mask_ratio, width // self.mask_ratio)
            sem_masks = torch.zeros(height // self.mask_ratio, width // self.mask_ratio)
        labels["masks"] = masks
        labels["sem_masks"] = sem_masks.float()
    labels["cls"] = torch.from_numpy(classes) if count else torch.zeros(count, 1)
    labels["bboxes"] = torch.from_numpy(instances.bboxes) if count else torch.zeros((count, 4))
    if confidences is not None:
        labels["conf"] = torch.from_numpy(confidences) if count else torch.zeros(count, 1)
    if self.return_keypoint:
        labels["keypoints"] = torch.empty(0, 3) if instances.keypoints is None else torch.from_numpy(instances.keypoints)
        if self.normalize:
            labels["keypoints"][..., 0] /= width
            labels["keypoints"][..., 1] /= height
    if self.return_obb:
        labels["bboxes"] = (
            _augment.xyxyxyxy2xywhr(torch.from_numpy(instances.segments))
            if len(instances.segments)
            else torch.zeros((0, 5))
        )
    if self.normalize:
        labels["bboxes"][:, [0, 2]] /= width
        labels["bboxes"][:, [1, 3]] /= height
    if self.batch_idx:
        labels["batch_idx"] = torch.zeros(count)
    return labels


def _preprocess(self, targets: torch.Tensor, batch_size: int, scale_tensor: torch.Tensor):
    count, elements = targets.shape
    if count == 0:
        return torch.zeros(batch_size, 0, elements - 1, device=self.device)
    batch_indices = targets[:, 0].long()
    _, counts = batch_indices.unique(return_counts=True)
    counts = counts.to(dtype=torch.int32)
    output = torch.zeros(batch_size, counts.max(), elements - 1, device=self.device)
    offsets = torch.zeros(batch_size + 1, dtype=torch.long, device=self.device)
    offsets.scatter_add_(0, batch_indices + 1, torch.ones_like(batch_indices))
    offsets = offsets.cumsum(0)
    within = torch.arange(count, device=self.device) - offsets[batch_indices]
    output[batch_indices, within] = targets[:, 1:]
    output[..., 1:5] = xywh2xyxy(output[..., 1:5].mul_(scale_tensor))
    return output


def _get_assigned_targets_and_loss(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]):
    loss = torch.zeros(3, device=self.device)
    pred_boxes, pred_scores = preds["boxes"].permute(0, 2, 1).contiguous(), preds["scores"].permute(0, 2, 1).contiguous()
    anchors, strides = make_anchors(preds["feats"], self.stride, 0.5)
    dtype, batch_size = pred_scores.dtype, pred_scores.shape[0]
    image_size = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
    confidences = batch.get("conf") if _USE_CONFIDENCE_WEIGHTING else None
    if confidences is not None:
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"], confidences.view(-1, 1)), 1)
    else:
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
    targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=image_size[[1, 0, 1, 0]])
    if confidences is not None:
        gt_labels, gt_boxes, gt_conf = targets.split((1, 4, 1), 2)
    else:
        gt_labels, gt_boxes = targets.split((1, 4), 2)
    mask_gt = gt_boxes.sum(2, keepdim=True).gt_(0.0)
    decoded = self.bbox_decode(anchors, pred_boxes)
    _, target_boxes, target_scores, foreground, target_gt_idx = self.assigner(
        pred_scores.detach().sigmoid(),
        (decoded.detach() * strides).type(gt_boxes.dtype),
        anchors * strides,
        gt_labels,
        gt_boxes,
        mask_gt,
    )
    score_sum = max(target_scores.sum(), 1)
    cls_targets = target_scores
    if confidences is not None and gt_conf.shape[1] > 0:
        max_boxes = gt_conf.shape[1]
        batch_offsets = torch.arange(batch_size, dtype=torch.int64, device=self.device)[..., None] * max_boxes
        assigned_conf = gt_conf.flatten()[target_gt_idx + batch_offsets]
        assigned_conf = assigned_conf * foreground.to(assigned_conf.dtype)
        cls_targets = target_scores * assigned_conf.unsqueeze(-1)
    bce = self.bce(pred_scores, cls_targets.to(dtype))
    if self.class_weights is not None:
        bce *= self.class_weights
    loss[1] = bce.sum() / score_sum
    if foreground.sum():
        loss[0], loss[2] = self.bbox_loss(
            pred_boxes,
            decoded,
            anchors,
            target_boxes / strides,
            target_scores,
            score_sum,
            foreground,
            image_size,
            strides,
        )
    loss[0] *= self.hyp.box
    loss[1] *= self.hyp.cls
    loss[2] *= self.hyp.dfl
    return (
        (foreground, target_gt_idx, target_boxes, anchors, strides),
        loss,
        dict(zip(self.loss_names, loss.detach())),
    )


def apply(use_confidence_weighting: bool = True):
    global _USE_CONFIDENCE_WEIGHTING
    if ultralytics.__version__ != _TESTED_VERSION:
        warnings.warn(
            f"Confidence-loss patch tested with ultralytics=={_TESTED_VERSION}; "
            f"installed version is {ultralytics.__version__}.",
            stacklevel=2,
        )
    _USE_CONFIDENCE_WEIGHTING = use_confidence_weighting
    _dataset.verify_image_label = _verify_image_label
    _dataset.DATASET_CACHE_VERSION = "1.0.4-conf"
    YOLODataset.result_to_label = _result_to_label
    YOLODataset.collate_fn = staticmethod(_collate_fn)
    Mosaic._cat_labels = _mosaic_cat_labels
    MixUp.apply_instances = _mixup_apply_instances
    CutMix.apply_instances = _cutmix_apply_instances
    RandomPerspective.apply_instances = _random_perspective_apply_instances
    Format.apply_instances = _format_apply_instances
    v8DetectionLoss.preprocess = _preprocess
    v8DetectionLoss.get_assigned_targets_and_loss = _get_assigned_targets_and_loss
