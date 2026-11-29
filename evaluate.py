from pathlib import Path
from roboflow import Roboflow
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

rf = Roboflow(api_key="CX5Wj6QpMpDlvIRL5y4T")
project = rf.workspace("zouzo-ljtwj").project("pothole-ks92t")
version = project.version(1)
dataset = version.download("yolo26", location=str(BASE_DIR / "pothole-1"))

DATA_YAML = Path(dataset.location) / "data.yaml"
print("Dataset at:", dataset.location, "| data.yaml exists:", DATA_YAML.exists())

WEIGHTS = {
    "YOLO26s": BASE_DIR / "weights" / "yolo26s_best.pt",
    "YOLO26n": BASE_DIR / "weights" / "yolo26n_best.pt",
}

for name, path in WEIGHTS.items():
    r = YOLO(str(path)).val(data=str(DATA_YAML), split="test", verbose=False)
    print(
        name,
        "| mAP50:", round(r.box.map50, 3),
        "| mAP50-95:", round(r.box.map, 3),
        "| precision:", round(r.box.mp, 3),
        "| recall:", round(r.box.mr, 3),
        "| inference ms/img:", round(r.speed["inference"], 1),
    )