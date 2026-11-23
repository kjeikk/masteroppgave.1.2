"""training a YOLOv8 MEDIUN model for oil-spill detection 
in SAR imagery, evaluating in typical metrics and
quantifying its calibration, in one run"""

import argparse
import gc
import json
from pathlib import Path
import torch
""" own modules  """
import confidence_loss
from calibration import CALIBRATORS, run_calibration
from evaluate import evaluate_model, save_best_worst_samples
from train import train_model


def parse_args():
	parser = argparse.ArgumentParser()   			# creating parser
	parser.add_argument("--dataset-yaml", required = True, type = Path,
		help = "dataset.yaml of a YOLO format dataset -> yolo_dataset OR one of the yolo_dataset_w_conf* folders")
	parser.add_argument("--output-dir", default = "runs", type = Path, help = "dir for all outputs")
	parser.add_argument("--epochs", type = int, default = 50)
	parser.add_argument("--batch", type = int, default = 8)     # larger values ran out of GPU memory
	parser.add_argument("--imgsz", type = int, default = 480)   # actual image size
	parser.add_argument("--device", default = "cuda")
	parser.add_argument("--split", choices = ["train", "val", "test"], default = "test",
		help = "Split for detection metrics and sample images (use val while tuning)")
	parser.add_argument("--optimizer", choices = ["auto", "SGD", "AdamW"], default = "auto")
	parser.add_argument("--lr0", type = float, default = None, help = "Initial learning rate, require --optimizer SGD or AdamW")
	parser.add_argument("--use-confidence-loss", action = argparse.BooleanOptionalAction, default = None,
		help = "Weight the classification loss by the annotator confidence in the labels "
			"(default is on for datasets inside a yolo_dataset_w_conf* folder)")
	parser.add_argument("--post-hoc-calibrator", choices = CALIBRATORS[1:], default = None,
		help = "Also fit this post-hoc calibrator on val and save the calibrated test results in "
			"calibration/test/<calibrator>/, next to the uncalibrated ones")
	args = parser.parse_args()

	# error if --lr0 is set but --optimiser is not sgd or  adam:
	if args.lr0 is not None and args.optimizer == "auto":
		parser.error("--lr0 requires --optimizer SGD or AdamW")
	# set confidence loss weighting to True if dataset chosen is dataset with conf scores. else  false:
	if args.use_confidence_loss is None:
		args.use_confidence_loss = any(folder.name.startswith("yolo_dataset_w_conf") for folder in args.dataset_yaml.resolve().parents)
	return args


def free_gpu_memory(model):
	"""dropping cached GPU memory between the steps since  
	the model else runs out of memory"""
	if hasattr(model, "trainer"):
		del model.trainer
	gc.collect()
	if torch.cuda.is_available():
		torch.cuda.empty_cache()


def main():
	args = parse_args()
	if not args.dataset_yaml.is_file():
		raise SystemExit(f"dataset.yaml file not found: {args.dataset_yaml}")
	args.output_dir.mkdir(parents = True, exist_ok = True) # creating output folder

	confidence_loss.apply(use_confidence_weighting = args.use_confidence_loss)
	print(f"confidence weighted classification loss: {'turned on' if args.use_confidence_loss else 'turned off'}")

	# returns the trained yolo model 
	model = train_model(
		args.dataset_yaml, 
		args.output_dir, 
		args.epochs, 
		args.batch, 
		args.imgsz, 
		args.device, 
		args.optimizer, 
		args.lr0, 
	)
	
	free_gpu_memory(model)
	# evaluating/inferencing the model on chosen split and saving metrics
	metrics = evaluate_model(
		model, 
		args.dataset_yaml, 
		args.imgsz, 
		args.split, 
		args.output_dir
	)

	summary = {
		"map50-95": float(metrics.box.map),
		"map50": float(metrics.box.map50),
		"map75": float(metrics.box.map75),
		"precision": float(metrics.box.mp),
		"recall": float(metrics.box.mr),
		"use_confidence_loss": args.use_confidence_loss,
	}
	# saving metrics to json file 
	(args.output_dir / "metrics.json").write_text(json.dumps(summary, indent = 2), encoding = "utf-8")
	
	free_gpu_memory(model)

	# saving n best and worst samples of the model predictions on the chosen split, gt = green, preds = red
	save_best_worst_samples(
		model, 
		args.dataset_yaml, 
		args.output_dir, 
		args.split, 
		args.imgsz
	)

	free_gpu_memory(model)

	# running calibration on model and saving results to output_dir/calibration
	run_calibration(model, args.dataset_yaml, args.output_dir, args.imgsz, args.post_hoc_calibrator)

# standard
if __name__ == "__main__":
	main()
