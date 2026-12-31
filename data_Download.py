import fiftyone as fo
import fiftyone.zoo as foz

train_dataset = foz.load_zoo_dataset(
    "open-images-v7",
    split="train",
    label_types=["detections"],
    classes=["Duck"],
    max_samples=200
)

train_dataset.export(
    export_dir="./duck_yolo_boxes",
    dataset_type=fo.types.YOLOv5Dataset,
    label_field="ground_truth",
    split="train",
    classes=["Duck"]
)

val_dataset = foz.load_zoo_dataset(
    "open-images-v7",
    split="validation",
    label_types=["detections"],
    classes=["Duck"],
    max_samples=50
)

val_dataset.export(
    export_dir="./duck_yolo_boxes",
    dataset_type=fo.types.YOLOv5Dataset,
    label_field="ground_truth",
    split="val",
    classes=["Duck"]
)
