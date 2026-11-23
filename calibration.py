"""calibration of the trained detector: LaECE₀ / D-ECE metrics and calibration plots

1. export_split write the gt and the (almost unthresholded) detections of a split as COCO json
2. quantify_calibration picks the oLRP detection threshold on val set, applies it to the test detections,
   computes the calibration metrics and saves the plots and their data (CSV) in calibration/test/.
   Optionally a post-hoc calibrator (e.g. isotonic regression) is fitted on val first, its results go to
   calibration/test/<calibrator>/.

dataset has a one class, oil, so every box gets COCO category id 1
"""

from __future__ import annotations
import contextlib
import csv
import io
import json
import re
from pathlib import Path
import numpy as np

# fiveai github repositorty imports:
import detection_calibration.coco_calibration as coco_calibration
from detection_calibration.DetectionCalibration import DetectionCalibration
from detection_calibration.coco_calibration import CalibrationCOCO
from detection_calibration.pycocotools_lrp.coco import COCO
from detection_calibration.utils import COCO_evaluation, get_detection_thresholds
# codebase imports:
import utils
from evaluate import box_iou, list_images, predict, read_yolo_labels

BIN_COUNT = 25    								# bins for reliability diagram
BINS = np.linspace(0.0, 1.0, BIN_COUNT + 1)
# post-hoc calibrators of the library, identity = uncalibrated
CALIBRATORS = ("identity", "isotonic_regression", "platt_scaling", "temperature_scaling", "linear_regression")

# with one class the library squeezes its oLRP thresholds to a 0-d array and fit()/transform() then fail
# indexing it per class, so keep it 1-d
coco_calibration.get_detection_thresholds = lambda *args, **kwargs: np.atleast_1d(get_detection_thresholds(*args, **kwargs))

def export_split(model, dataset_yaml, output_dir, split, imgsz):
	"""write annotations.json (gt) and detections.json (preds with confidence >= 0.001) for one split
	Each annotation also stores `label_confidence` in column 0 of its YOLO label line
	"""
	output_dir.mkdir(parents = True, exist_ok = True)
	images_dir = dataset_yaml.parent / "images" / split
	labels_dir = dataset_yaml.parent / "labels" / split
	image_paths = list_images(images_dir)
	if not image_paths:
		raise FileNotFoundError(f"No images found in {images_dir}")

	images, annotations, detections = [], [], []
	for image_id, (path, result) in enumerate(predict(model, image_paths, conf = 0.001, imgsz = imgsz, max_det = 300), start = 1):  # max 300 boxes per im
		height, width = result.orig_shape
		images.append({"id": image_id, "file_name": path.name, "width": width, "height": height})
		for value, (x1, y1, x2, y2) in read_yolo_labels(labels_dir / f"{path.stem}.txt", width, height):
			annotations.append({
				"id": len(annotations) + 1, 
				"image_id": image_id, 
				"category_id": 1, 
				"bbox": [x1, y1, x2 - x1, y2 - y1],
				"area": (x2 - x1) * (y2 - y1), 
				"iscrowd": 0, 
				"label_confidence": value,
			})
		for (x1, y1, x2, y2), score in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
			detections.append({"image_id": image_id, "category_id": 1, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score})

	coco = {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "oil"}]}
	(output_dir / "annotations.json").write_text(json.dumps(coco), encoding = "utf-8")
	(output_dir / "detections.json").write_text(json.dumps(detections), encoding = "utf-8")


def _match(annotations, detections):
	"""match detections to ground truth the way LaECE₀ does
	At IoU threshold 0 the library also pairs a detection with a box it does not touch, iou 0, such a pair is
	counted here as a fp/missede box. LaECE₀ itself is unaffected: an IoU-0 match counts as 0 anyway.
	"""
	evaluation = CalibrationCOCO(annotations, annotations, bin_count = BIN_COUNT, tau = 0.0)
	evaluation.cocoDt = COCO(annotations).loadRes(detections)
	evaluation.evaluate()
	detection_matches, truth_matches = [], []
	for image in evaluation.evalImgs:
		if image is None:
			continue
		iou_by_detection = {}
		for detection_id, score, iou, truth_id, ignored in zip(
			image["dtIds"], image["dtScores"], image["dtIoUs"][0], image["dtMatches"][0], image["dtIgnore"][0]
		):
			if ignored:
				continue
			if iou <= 0:
				truth_id = 0   # matched without any overlap, not a real hit
			iou_by_detection[detection_id] = iou
			detection_matches.append((score, iou if truth_id else 0.0, int(truth_id)))
		for truth_id, detection_id, ignored in zip(image["gtIds"], image["gtMatches"][0], image["gtIgnore"]):
			if not ignored:
				truth_matches.append((truth_id, iou_by_detection.get(int(detection_id), 0.0) > 0))
	return detection_matches, truth_matches


def _dece(annotations, detections):
	"""D-ECE as in the library's D-ECE protocol: TP at IoU >= 0.5, 10 bins"""
	evaluation = CalibrationCOCO(annotations, annotations, "bbox", 10, 0.5, True, False, 100)
	evaluation.cocoDt = COCO(annotations).loadRes(detections)
	evaluation.evaluate()
	evaluation.prepare_input()
	evaluation.compute_single_errors()
	return evaluation.accumulate_errors()


def _levels(annotations):
	"""Map every gt id to its confidence level, using the label confidence stored in annotations.json
	The smallest value is "undefined", the largest "probable spill" and anything in between "possible spill",
	so this works whatever numbers a dataset uses
	"""
	value_by_id = {item["id"]: round(item["label_confidence"], 4) for item in json.loads(Path(annotations).read_text())["annotations"]}
	values = sorted(set(value_by_id.values()))
	if len(values) < 2:
		return {}
	level_by_value = {value: "possible spill" for value in values}
	level_by_value[values[0]] = "undefined"
	level_by_value[values[-1]] = "probable spill"
	return {truth_id: level_by_value[value] for truth_id, value in value_by_id.items()}   # returns mapping from id box to level name

# helper functions
def _write_csv(path, header, rows):
	with path.open("w", newline = "", encoding = "utf-8") as file:
		writer = csv.writer(file)
		writer.writerow(header)
		writer.writerows(rows)

def _histogram_rows(columns):
	"""One row per bin, bin edges followed by the count of each column's scores in that bin"""
	counts = [np.histogram(scores, bins = BINS)[0] for scores in columns]
	return [[f"{BINS[i]:.4f}", f"{BINS[i + 1]:.4f}", *(int(count[i]) for count in counts)] for i in range(BIN_COUNT)]

def _plot_reliability(output_dir, detection_matches):
	scores = np.array([score for score, _, _ in detection_matches])
	ious = np.array([iou for _, iou, _ in detection_matches])
	means = np.full(BIN_COUNT, np.nan)
	for index in range(BIN_COUNT):
		# bins are (low, high]; the first bin also includes 0
		in_bin = (scores > BINS[index] if index else scores >= 0) & (scores <= BINS[index + 1])
		if in_bin.any():
			means[index] = ious[in_bin].mean()
	utils.plot_reliability(output_dir / "reliability_diagram.png", (BINS[:-1] + BINS[1:]) / 2, means)

def _plot_confidence_histograms(output_dir, detection_matches):
	all_scores = [score for score, _, _ in detection_matches]
	tp_scores = [score for score, _, truth_id in detection_matches if truth_id]
	fp_scores = [score for score, _, truth_id in detection_matches if not truth_id]

	utils.plot_histogram(output_dir / "confidence_histogram.png", {"all detections": all_scores}, BINS, "Confidence score distribution")
	_write_csv(output_dir / "confidence_histogram.csv", ["bin_low", "bin_high", "count"], _histogram_rows([all_scores]))

	utils.plot_histogram(
		output_dir / "confidence_histogram_tp_fp.png", {"true positive": tp_scores, "false positive": fp_scores},
		BINS, "Confidence distribution by TP/FP", density = True,
	)
	_write_csv(output_dir / "confidence_histogram_tp_fp.csv", ["bin_low", "bin_high", "tp_count", "fp_count"], _histogram_rows([tp_scores, fp_scores]))


def _plot_confidence_by_level(output_dir: Path, detection_matches: list, level_by_id: dict[int, str]):
	tp_by_level = {level: [] for level in utils.lvls}
	fp_scores = []
	for score, _, truth_id in detection_matches:
		if truth_id:
			tp_by_level[level_by_id[truth_id]].append(score)
		else:
			fp_scores.append(score)
	utils.plot_tp_fp_by_level(output_dir / "confidence_histogram_tp_fp_by_level.png", tp_by_level, fp_scores, BINS)
	header = ["bin_low", "bin_high", "fp_count", *(f"tp_count_{level.replace(' ', '_')}" for level in utils.lvls)]
	_write_csv(output_dir / "confidence_histogram_tp_fp_by_level.csv", header, _histogram_rows([fp_scores, *tp_by_level.values()]))


def _plot_recall_by_level(output_dir: Path, truth_matches: list, level_by_id: dict[int, str]):
	tp, fn = dict.fromkeys(utils.lvls, 0), dict.fromkeys(utils.lvls, 0)
	for truth_id, detected in truth_matches:
		(tp if detected else fn)[level_by_id[truth_id]] += 1
	utils.plot_recall_by_label_confidence(output_dir / "recall_by_label_confidence.png", tp, fn)
	rows = [[level, tp[level], fn[level], tp[level] / (tp[level] + fn[level]) if tp[level] + fn[level] else ""] for level in utils.lvls]
	_write_csv(output_dir / "recall_by_label_confidence.csv", ["level", "tp_count", "fn_count", "recall"], rows)


def _plot_detection_scatter(output_dir, annotations, all_detections, threshold, level_by_id):
	"""Predicted confidence vs gt confidence, for every prediction that overlaps an oil box with IoU >= 0.5
	- true positive:  a prediction above the threshold matched to a box (highest score first, one match per box)
	- false positive: a prediction above the threshold on an already matched box 
	- false negative: a box with no match; x is the highest score any prediction (also below the threshold) gave it
	Predictions on background and boxes that no prediction overlaps have no pair, so they are not drawn
	"""
	to_xyxy = lambda box: [box[0], box[1], box[0] + box[2], box[1] + box[3]]
	truths_by_image, detections_by_image = {}, {}
	for truth in json.loads(Path(annotations).read_text())["annotations"]:
		truths_by_image.setdefault(truth["image_id"], []).append(truth)
	for detection in sorted(all_detections, key = lambda detection: -detection["score"]):
		detections_by_image.setdefault(detection["image_id"], []).append(detection)

	points = []   # (pred confidence, gt level, outcome)
	not_drawn = 0
	for image_id, truths in truths_by_image.items():
		detections = detections_by_image.get(image_id, [])
		matched_ids = set()
		for detection in (detection for detection in detections if detection["score"] >= threshold):
			ious = {truth["id"]: box_iou(to_xyxy(detection["bbox"]), to_xyxy(truth["bbox"])) for truth in truths}
			overlapping = [truth_id for truth_id, iou in ious.items() if iou >= 0.5]
			if not overlapping:
				continue
			free = [truth_id for truth_id in overlapping if truth_id not in matched_ids]
			best = max(free or overlapping, key = ious.get)
			matched_ids.add(best)
			points.append((detection["score"], level_by_id[best], "true positive" if free else "false positive"))

		for truth in truths:
			if truth["id"] in matched_ids:
				continue
			# detections are sorted by score, so the first overlapping one has the highest score
			best = next((d for d in detections if box_iou(to_xyxy(d["bbox"]), to_xyxy(truth["bbox"])) >= 0.5), None)
			if best is None:
				not_drawn += 1
			else:
				points.append((best["score"], level_by_id[truth["id"]], "false negative"))

	print(f"Detection scatter: {not_drawn} false negatives have no prediction with IoU >= 0.5 and are not drawn")
	scores, levels, outcomes = zip(*points) if points else ((), (), ())
	utils.plot_detection_scatter(output_dir / "detection_scatter.png", scores, levels, outcomes, threshold)
	_write_csv(output_dir / "detection_scatter.csv", ["predicted_confidence", "ground_truth_level", "outcome"], points)


def quantify_calibration(calibration_dir, calibrator = "identity"):
	"""calibrator (one of CALIBRATORS) is fitted post-hoc on the val detections and applied to the test detections,
	identity leaves the scores as they are. Results go to calibration/test/, or calibration/test/<calibrator>/
	for any other calibrator
	"""
	val_annotations, val_detections = str(calibration_dir / "val" / "annotations.json"), str(calibration_dir / "val" / "detections.json")
	test_annotations, test_detections = str(calibration_dir / "test" / "annotations.json"), str(calibration_dir / "test" / "detections.json")
	output_dir = calibration_dir / "test" if calibrator == "identity" else calibration_dir / "test" / calibrator
	output_dir.mkdir(parents = True, exist_ok = True)

	# fit() keeps the val detections above the val oLRP threshold, fits the calibrator on them and picks the
	# operating threshold as the oLRP threshold of the calibrated val detections. transform() does the same on test
	calibration = DetectionCalibration(val_annotations, test_annotations)
	fitted, thresholds = calibration.fit(val_detections, calibrator)
	threshold = float(thresholds[1][0])
	detections = calibration.transform(test_detections, fitted, thresholds)
	all_detections = calibration.transform(test_detections, fitted, [np.zeros(1), np.zeros(1)])   # every test detection, calibrated

	buffer = io.StringIO()
	with contextlib.redirect_stdout(buffer):   # the library prints its metrics; capture them to save to file
		calibration.evaluate_calibration(detections, is_dece = True)
	library_output = buffer.getvalue().replace("D-ECE     @[ IoU=0.0", "D-ECE     @[ IoU=0.5")   # library prints the wrong IoU

	# D-ECE paper protocol: a separate calibrator fitted on TP/FP targets (IoU 0.5), fixed threshold 0.3 before and after
	dece_calibration = DetectionCalibration(val_annotations, test_annotations, tau = 0.5, bin_count = 10, is_dece = True)
	dece_fitted, dece_thresholds = dece_calibration.fit(val_detections, calibrator, threshold_type = [0.3, 0.3])
	dece_paper = _dece(test_annotations, dece_calibration.transform(test_detections, dece_fitted, dece_thresholds))
	metrics = (
		f"Post-hoc calibrator: {calibrator}\n"
		f"Validation-selected oLRP confidence threshold: {threshold:.4f}\n{library_output}"
		f"D-ECE (paper protocol: fixed threshold 0.3, IoU 0.5, 10 bins) = {dece_paper * 100:.1f}\n"
	)
	print(metrics)
	(output_dir / "calibration_metrics.txt").write_text(metrics, encoding = "utf-8")

	detection_matches, truth_matches = _match(test_annotations, detections)
	summary = {
		"calibrator": calibrator,
		"operating_threshold": threshold,
		**_counts(detection_matches, truth_matches),
		**_library_metrics(library_output),
		"D-ECE_paper": dece_paper * 100,
		**_average_precision(test_annotations, all_detections),
	}
	_plot_reliability(output_dir, detection_matches)
	_plot_confidence_histograms(output_dir, detection_matches)

	level_by_id = _levels(test_annotations)
	if not level_by_id:
		print("Skipped certainty-level plots: the labels hold fewer than two different confidence values")
		return summary
	_plot_confidence_by_level(output_dir, detection_matches, level_by_id)
	_plot_recall_by_level(output_dir, truth_matches, level_by_id)
	_plot_detection_scatter(output_dir, test_annotations, all_detections, threshold, level_by_id)
	return summary


def _counts(detection_matches, truth_matches):
	"""detections kept at the operating threshold, their TP/FP/FN at IoU > 0 and mean confidence vs mean IoU"""
	tp = sum(1 for _, _, truth_id in detection_matches if truth_id)
	return {
		"detections": len(detection_matches), "tp": tp, "fp": len(detection_matches) - tp,
		"fn": sum(1 for _, detected in truth_matches if not detected),
		"mean_confidence": float(np.mean([score for score, _, _ in detection_matches])) if detection_matches else float("nan"),
		"mean_iou": float(np.mean([iou for _, iou, _ in detection_matches])) if detection_matches else float("nan"),
	}

def _library_metrics(library_output):
	"""the numbers evaluate_calibration printed, in percent, e.g. {"LRP": 41.2, "LaECE_0": 7.3, ...}"""
	return {name.replace(" ", "_"): float(value) for name, value in
		re.findall(r"^(LRP(?: Loc| FP| FN)?|LaECE_0|LaACE_0|D-ECE)\s+@.*=\s*(\S+)$", library_output, re.MULTILINE)}

def _average_precision(annotations, all_detections):
	"""COCO AP of all (unthresholded) test detections with the calibrated scores. It only depends on the score
	ranking, which a monotone calibrator keeps except where it maps different scores to the same value (ties)
	"""
	if not all_detections:
		return {"AP50": float("nan"), "AP50-95": float("nan")}
	with contextlib.redirect_stdout(io.StringIO()):
		evaluator = COCO_evaluation(annotations, [dict(detection) for detection in all_detections])
	return {"AP50": evaluator.stats[1] * 100, "AP50-95": evaluator.stats[0] * 100}


COMPARISON_ROWS = (   # (key, description), percentages are as the library prints them
	("operating_threshold", "oLRP threshold chosen on val, in the (calibrated) score space"),
	("detections", "test detections kept at that threshold"),
	("tp", "true positives (IoU > 0)"),
	("fp", "false positives"),
	("fn", "missed boxes"),
	("mean_confidence", "mean confidence of kept detections"),
	("mean_iou", "mean IoU of kept detections (0 for FP), what LaECE_0 wants the confidence to match"),
	("LRP", "LRP, lower is better"),
	("LRP_Loc", "LRP localisation component"),
	("LRP_FP", "LRP false positive component"),
	("LRP_FN", "LRP false negative component"),
	("LaECE_0", "LaECE_0, lower is better"),
	("LaACE_0", "LaACE_0, lower is better"),
	("D-ECE", "D-ECE (IoU 0.5) at the oLRP threshold"),
	("D-ECE_paper", "D-ECE, paper protocol (fixed threshold 0.3)"),
	("AP50", "AP50 of all test detections, no threshold"),
	("AP50-95", "AP50-95 of all test detections, no threshold"),
)

def write_comparison(calibration_dir, summaries):
	"""one table of the test results per calibrator, plus the change from uncalibrated (identity), saved as
	calibration/test/calibrator_comparison.csv and .txt
	"""
	output_dir = calibration_dir / "test"
	names = [summary["calibrator"] for summary in summaries]
	base = next((summary for summary in summaries if summary["calibrator"] == "identity"), None)
	others = [summary for summary in summaries if summary is not base] if base else []
	header = ["metric", *names, *(f"change_{summary['calibrator']}" for summary in others), "description"]
	rows = []
	for key, description in COMPARISON_ROWS:
		values = [summary.get(key, float("nan")) for summary in summaries]
		changes = [summary.get(key, float("nan")) - base.get(key, float("nan")) for summary in others]
		rows.append([key, *(f"{value:.4g}" for value in values), *(f"{change:+.4g}" for change in changes), description])
	_write_csv(output_dir / "calibrator_comparison.csv", header, rows)

	widths = [max(len(str(row[i])) for row in [header, *rows]) for i in range(len(header) - 1)]
	lines = ["  ".join(str(cell).ljust(width) for cell, width in zip(row, widths)) + "  " + row[-1] for row in [header, *rows]]
	text = (
		"Test set results per post-hoc calibrator (fitted on val). LRP/LaECE/LaACE/D-ECE/AP are in percent.\n"
		"The calibrator only changes the scores, never the boxes: accuracy (LRP, counts) can only change through\n"
		"the operating threshold re-chosen on the calibrated val scores, and AP only through score ties.\n\n"
		+ "\n".join(lines) + "\n"
	)
	(output_dir / "calibrator_comparison.txt").write_text(text, encoding = "utf-8")
	print(text)


def run_calibration(model, dataset_yaml, output_dir, imgsz, calibrator = None):
	"""always quantifies the uncalibrated detector, and with a calibrator also the post-hoc calibrated one"""
	calibration_dir = output_dir / "calibration"
	for split in ("val", "test"):
		export_split(model, dataset_yaml, calibration_dir / split, split, imgsz)
	summaries = [quantify_calibration(calibration_dir)]
	if calibrator and calibrator != "identity":
		summaries.append(quantify_calibration(calibration_dir, calibrator))
	write_comparison(calibration_dir, summaries)
	return summaries
