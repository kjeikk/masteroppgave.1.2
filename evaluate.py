"""this script evaluates a model on chosen split and saves the results to a folder in output_dir
	contain: detection metrics (mAP, precision, recall) and images of the best and worst predicted test samples,
	where ground truth is green and preds are red
	also holds helpers for reading labels and running the model that calibration.py shares
"""

from __future__ import annotations
from pathlib import Path
import cv2

def list_images(images_dir):
	return sorted(path for ext in ("*.png", "*.jpg", "*.jpeg") for path in images_dir.glob(ext))

def read_yolo_labels(label_path, image_width, image_height):
	"""read a YOLO label file as one pair per box and converts to pixel format
	first column is the annotator confidence in the yolo_dataset_w_conf* datasets and the class id else
	"""
	if not label_path.exists():
		return []                 # no label means no boxes
	labels = []
	for line in label_path.read_text().splitlines():  
		if not line.strip():            
			continue 
		# converting to pixel level coordinates
		value, center_x, center_y, width, height = (float(number) for number in line.split()[:5])
		center_x, width = center_x * image_width, width * image_width
		center_y, height = center_y * image_height, height * image_height
		labels.append((value, [center_x - width / 2, center_y - height / 2, center_x + width / 2, center_y + height / 2]))
	return labels

def box_iou(first, second):
	"""IoU of two boxes given in pixel format"""
	width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
	height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
	intersection = width * height
	union = (first[2] - first[0]) * (first[3] - first[1]) + (second[2] - second[0]) * (second[3] - second[1]) - intersection
	return intersection / union if union > 0 else 0.0

def predict(model, image_paths, batch_size = 16, **options):    # ** options allows passing arguments like conf, imgsz to model
	"""run the model on image_paths a chunk at a time and yield (path, result) per image"""
	for start in range(0, len(image_paths), batch_size):
		chunk = image_paths[start : start + batch_size]
		yield from zip(chunk, model([str(path) for path in chunk], stream = True, verbose = False, **options))  # yield is like return but allows multiple returns

def evaluate_model(model, dataset_yaml, imgsz, split, output_dir):
	"""ultralytics validation on chosen split, also the summary is written to evaluation/run_summary.txt."""
	metrics = model.val(
		data = str(dataset_yaml), 
		imgsz = imgsz, 
		split = split, 
		project = str(output_dir), 
		name = "evaluation", 
		exist_ok = True
	)
	summary = (
		f"dataset: {dataset_yaml}\nsplit: {split}\n"
		f"mAP50: {metrics.box.map50:.4f}\nmAP50-95: {metrics.box.map:.4f}\n"
		f"precision: {metrics.box.mp:.4f}\nrecall: {metrics.box.mr:.4f}\n"
	)
	(output_dir / "evaluation" / "run_summary.txt").write_text(summary, encoding = "utf-8")
	return metrics

def _image_score(truth_boxes, predicted_boxes):
	"""mean IoU over the gt boxes, each paired with its best still-unused prediction (0 if none is left)"""
	unused = list(predicted_boxes)
	ious = []
	for truth in truth_boxes:
		best = max(unused, key = lambda box: box_iou(truth, box), default = None)   # pick pred with highest iou to gt box, if any 
		ious.append(box_iou(truth, best) if best is not None else 0.0)    # 0 means no pred left
		if best is not None and ious[-1] > 0:
			unused.remove(best)
	return sum(ious) / len(ious)      # returns average iou over gt boxes, 0 if no gt boxe

def _has_boxes(label_path):
	"""return True if label file exist and is not empty, else False"""
	return label_path.exists() and bool(label_path.read_text().strip())

def save_best_worst_samples(model, dataset_yaml, output_dir, split, imgsz = 480, top_n: int = 10):
	"""saves top_n labelled images with highest and lowest _image_score, ground truth in green and preds in red"""
	images_dir = dataset_yaml.parent / "images" / split
	labels_dir = dataset_yaml.parent / "labels" / split
	image_paths = [path for path in list_images(images_dir) if _has_boxes(labels_dir / f"{path.stem}.txt")]
	if not image_paths:
		print(f"No labelled images found in {images_dir}")
		return

	samples = []
	for image_path, result in predict(model, image_paths, conf = 0.25, imgsz = imgsz):   # note, only uses conf  = 0.25 for the preds, ok since this is only for visualisation of best/worst samples, not for metrics
		height, width = result.orig_shape
		truth = [box for _, box in read_yolo_labels(labels_dir / f"{image_path.stem}.txt", width, height)]
		boxes, confidences = result.boxes.xyxy.tolist(), result.boxes.conf.tolist()
		samples.append((_image_score(truth, boxes), image_path, truth, boxes, confidences))
	samples.sort(key = lambda sample: sample[0])  # sort by the score, lowest first, so worst samples first, best last

	for folder, chosen in (("worst_samples", samples[:top_n]), ("best_samples", samples[::-1][:top_n])):
		sample_dir = output_dir / folder
		sample_dir.mkdir(parents = True, exist_ok = True)
		for score, image_path, truth, boxes, confidences in chosen:
			image = cv2.imread(str(image_path))
			if image is None:
				continue
			for x1, y1, x2, y2 in truth:
				# drawning the ground truth boxes in green and pred boxes in red, with confi score above pred box
				cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
			for (x1, y1, x2, y2), confidence in zip(boxes, confidences):
				cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
				cv2.putText(image, f"{confidence:.2f}", (int(x1), max(0, int(y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
			cv2.imwrite(str(sample_dir / f"{image_path.stem}_iou_{score:.2f}.jpg"), image)
		print(f"Saved {len(chosen)} images to {sample_dir}")
