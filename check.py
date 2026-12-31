"""Tells whether this computer has everything the scripts need. Changes nothing.      Run it with:  python check.py"""
import glob, importlib, importlib.metadata, os, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# import name: (package name, the version the scripts were tested with)
NEEDED = {"ultralytics": ("ultralytics", "8.4.227"), "torch": ("torch", "2.3.1"), "torchvision": ("torchvision", "0.18.1"), "numpy": ("numpy", "1.26.4"),
          "cv2": ("opencv-python-headless", "4.11.0"), "onnx": ("onnx", "1.16.2"), "tensorflow": ("tensorflow", "2.15.1"), "tf_keras": ("tf_keras", "2.15.1"),
          "onnx2tf": ("onnx2tf", "1.28.8"), "onnx_graphsurgeon": ("onnx_graphsurgeon", "0.6.1"), "sng4onnx": ("sng4onnx", "2.0.1"), "onnxsim": ("onnxsim", "0.7.3"),
          "onnxruntime": ("onnxruntime", "1.18.1"), "psutil": ("psutil", "7.2.2"), "ai_edge_litert": ("ai-edge-litert", "2.3.0")}
problems = []

print(f"Python {sys.version.split()[0]} (tested with 3.11)   {sys.executable}\n")
for name, (package, tested) in NEEDED.items():
    try:
        module = importlib.import_module(name)
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = getattr(module, "__version__", "?")
        print(f"  ok        {package:<24} {version:<16} tested with {tested}")
    except Exception as error:
        print(f"  MISSING   {package:<24} {'':<16} tested with {tested}   ({type(error).__name__}: {str(error)[:90]})")
        problems.append(f"{package} is missing in this Python")

models = glob.glob("put_pt_files_here/*.pt")
print(f"\nModels in put_pt_files_here: {len(models)}")
if len(models) != 1:
    problems.append("put_pt_files_here must hold exactly one .pt file")
for file in models:
    try:
        from ultralytics import YOLO
        yolo = YOLO(file)
        kind = type(yolo.model.model[-1]).__name__
        print(f"  {os.path.basename(file)}: {kind}, {len(yolo.names)} class(es), trained at size {yolo.overrides.get('imgsz')}")
        trained = yolo.overrides.get("imgsz")
        if "SIZE" in os.environ:
            print(f"  You chose SIZE={os.environ['SIZE']}")
        elif isinstance(trained, int) and trained != 640:
            problems.append(f"{os.path.basename(file)} was trained at {trained}, but the scripts use 640. Start with:  SIZE={trained} bash run.sh")
        if kind != "OBB26":
            problems.append(f"{os.path.basename(file)} is not a YOLO26 OBB model")
    except Exception as error:
        print(f"  {os.path.basename(file)}: cannot be opened ({type(error).__name__}: {str(error)[:120]})")
        problems.append(f"{os.path.basename(file)} cannot be opened (Ultralytics 8.3 cannot open YOLO26, 8.4 can)")

pictures = len(glob.glob("put_calibration_pictures_here/*"))
print(f"Pictures in put_calibration_pictures_here: {pictures}  (40 or more is good)")
if pictures == 0:
    problems.append("put_calibration_pictures_here is empty")

print("\nREADY" if not problems else "\nNOT READY\n  - " + "\n  - ".join(problems))
sys.exit(1 if problems else 0)
