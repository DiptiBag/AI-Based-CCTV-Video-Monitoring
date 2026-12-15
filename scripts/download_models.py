"""Download optional face and YOLO models with stable public URLs."""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import settings  # noqa: E402

ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
FILES = {
    "face_detection_yunet_2023mar.onnx": f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": f"{ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}


def fetch(name, url):
    dest = settings.models_dir / name
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[ok]   {name} already present")
        return
    print(f"[get]  {name}")
    urllib.request.urlretrieve(url, dest)
    if dest.stat().st_size < 100_000:      # a Git-LFS pointer file is only ~130 bytes
        dest.unlink()
        raise SystemExit(f"{name}: download looks like a Git-LFS pointer. Download it manually from {url}")
    print(f"[ok]   {name} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    if "--faces" in sys.argv:
        for n, u in FILES.items():
            fetch(n, u)
    else:
        print("Skipping legacy face models (pass --faces to download them).")
    if "--yolo" in sys.argv:
        from ultralytics import YOLO
        for w in (settings.yolo_pose_model, settings.yolo_det_model):
            m = YOLO(w.name)                       # downloads into the CWD
            src = Path(w.name)
            if src.exists():
                src.replace(settings.models_dir / w.name)
            print(f"[ok]   {w.name}")
    print("\nOptional AI enhancement models (not auto-downloaded) - see models/README.md:")
    print("  DehazeFormer ONNX  -> models/dehazeformer.onnx   (export from the official PyTorch repo)")
    print("  Real-ESRGAN ONNX   -> models/realesrgan_x4.onnx  (export from the official PyTorch repo)")
