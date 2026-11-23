"""plotting functions for the evaluation and calibration of the model:)
each function only use numbers that is already computed, and saves the figure to some decided path
"""

from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# confidence levels, descending order 
lvls = ["undefined", "possible spill", "probable spill"]

def _save(figure, path: Path):		# _ means internal helper - only used inside file
	figure.tight_layout()
	figure.savefig(path, dpi = 150)   # check if this dpi is suitable for thesis
	plt.close(figure)


def plot_reliability(path, centers, means):
	"""reliability diagram, showing predicted confidence vs mean IoU of matched boxes, one point per bin
	    also displaying perfect calibration line in red"""
	figure, axis = plt.subplots(figsize = (6, 6))
	axis.plot([0, 1], [0, 1], "--", color = "black", label = "perfect calibration")
	axis.plot(centers, means, "o-", color = "red", label = "mean IoU per bin")
	axis.set(xlabel = "Predicted confidence", ylabel = "Mean matched IoU", xlim = (0, 1), ylim = (0, 1))
	axis.set_title("Reliability diagram (LaECE₀)")
	axis.legend(loc = "upper left")
	_save(figure, path)


def plot_detection_scatter(path, scores, levels, outcomes, threshold):
	"""plotting the predicted confidence of instances vs ground truth confidence, 
	where predicted confidence (x) vs ground truth confidence level (y)"""

	scores, outcomes = np.array(scores), np.array(outcomes)           # (predicted confidence, fp/tp/fn)
	y = np.array([lvls.index(level) for level in levels])

	figure, axis = plt.subplots(figsize = (8, 5))
	for outcome, color in [("true positive", "tab:blue"), ("false positive", "tab:red"), ("false negative", "tab:green")]:
		chosen = outcomes == outcome
		axis.scatter(scores[chosen], y[chosen], s = 6, alpha = 0.4, color = color, label = f"{outcome} (n={chosen.sum()})")
	axis.axvline(threshold, linestyle = "--", color = "gray", label = "detection threshold (oLRP)")
	axis.set_yticks(range(len(lvls)), lvls)
	axis.set(xlabel = "Predicted confidence", ylabel = "GT confidence", xlim = (0, 1))
	axis.set_title("Model vs annotator confidence at IoU ≥ 0.5")
	axis.legend(loc = "upper center", bbox_to_anchor = (0.5, -0.15), ncols = 2, fontsize = 8)   # below the plot, off the points
	_save(figure, path)


def plot_histogram(path, groups, bins, title, density = False):
	"""confidence histograms, one per group, where group is tp/fp/fn"""
	figure, axis = plt.subplots(figsize = (7, 5))
	for label, scores in groups.items():
		axis.hist(scores, bins = bins, density = density, alpha = 0.5, label = f"{label} (n = {len(scores)})")
	axis.set(xlabel = "Predicted confidence", ylabel = "Density" if density else "Detection count", xlim = (0, 1), title = title)
	axis.legend()
	_save(figure, path)


def plot_tp_fp_by_level(path, tp_by_level, fp_scores, bins):
	"""plotting the predicted confidence of tp and fp detections, one histogram per gt conf level"""
	figure, axes = plt.subplots(1, len(lvls), figsize = (18, 5), sharex = True, sharey = True)    # share means sharing axis
	for axis, level in zip(axes, lvls):
		axis.hist(tp_by_level[level], bins = bins, alpha = 0.5, label = f"true positive (n={len(tp_by_level[level])})")
		axis.hist(fp_scores, bins = bins, alpha = 0.5, label = f"false positive (n={len(fp_scores)})")
		axis.set(xlabel = "Predicted confidence", xlim = (0, 1), title = level)
		axis.legend(fontsize = 8)
	axes[0].set_ylabel("Detection count")
	figure.suptitle("Confidence distribution by annotation confidence level")
	_save(figure, path)


def plot_recall_by_label_confidence(path, tp, fn):
	"""stacked bars per confidence level, detected (TP) and missed (FN) gt boxes"""
	tp_counts = np.array([tp[level] for level in lvls])
	fn_counts = np.array([fn[level] for level in lvls])
	names = [
		f"{level}\nrecall {t / (t + f):.2f}" if t + f else f"{level}\n(no boxes)"
		for level, t, f in zip(lvls, tp_counts, fn_counts)
	]

	figure, axis = plt.subplots(figsize = (7, 5))
	axis.bar(names, tp_counts, label = f"true positive (n = {tp_counts.sum()})")
	axis.bar(names, fn_counts, bottom = tp_counts, label = f"false negative (n = {fn_counts.sum()})")
	axis.set(xlabel = "Annotation confidence", ylabel = "Ground-truth box count", title = "Recall per ground-truth confidence")
	axis.legend()
	_save(figure, path)
