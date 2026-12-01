import matplotlib.pyplot as plt
import pandas as pd
from ultralytics import YOLO
import random

seed = random.randint(0, 2**32 - 1)

def save_loss_curve(run_dir):
	"""ploting box loss and class loss per epoch from results.csv"""
	results_path = run_dir / "results.csv"
	if not results_path.exists():
		print(f"Warning: {results_path} not found")
		return None

	results = pd.read_csv(results_path)         		# convert to df
	results.columns = results.columns.str.strip() 

	# creating plots for box loss and class loss
	figure, (loss_axis, class_axis) = plt.subplots(1, 2, figsize = (12, 5))

	loss_axis.plot(results["epoch"], results["train/box_loss"], label = "training set data", linewidth = 1.5)
	loss_axis.plot(results["epoch"], results["val/box_loss"], label = "validation set data", linewidth = 1.5)
	loss_axis.set(xlabel = "Epoch", ylabel = "Loss", title = "Box loss")
	loss_axis.legend()
	loss_axis.grid(True)

	class_axis.plot(results["epoch"], results["train/cls_loss"], label = "training set data", linewidth = 1.5)
	class_axis.plot(results["epoch"], results["val/cls_loss"], label = "validation set data", linewidth = 1.5)
	class_axis.set(xlabel = "Epoch", ylabel = "Loss", title = "Class loss")
	class_axis.legend()
	class_axis.grid(True)

	figure.tight_layout()
	output_path = run_dir / "box_class_loss_curve.png"
	figure.savefig(output_path)
	plt.close(figure)
	return output_path

def train_model(dataset_yaml, output_dir, epochs, batch, imgsz, device, optimizer, lr0 = None, wandb_run = None):
	"""fine tuning COCO pretrained YOLOv8m, weights and logs end up in output_dir"""
	model = YOLO("yolov8m.pt")
	# set optim and lr if specified in argparse
	options = {} if optimizer == "auto" else {"optimizer": optimizer}
	if lr0 is not None:
		options["lr0"] = lr0

	model.train(
		data = str(dataset_yaml), 
		epochs = epochs, 
		imgsz = imgsz, 
		batch = batch, 
		device = device,
		project = str(output_dir.parent), 
		name = output_dir.name, 
		exist_ok = True, 
		plots = False,   # overflødig, dont need for training curve, since we plot it manually
		seed = seed,
		deterministic = True,
		**options,
	)
	print(f"Training with seed {seed}")

	curve_path = save_loss_curve(output_dir)
	if wandb_run is not None and curve_path is not None:
		import wandb
		wandb_run.log({"loss_curve": wandb.Image(str(curve_path))})

	return model
