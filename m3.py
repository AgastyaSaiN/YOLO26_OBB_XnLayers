"""M3: a YOLO26 OBB model in INT8, except 15 layers at the very end, which stay float.      Run it with:  python m3.py"""
import glob, os, shutil, subprocess, sys
import cv2, numpy as np, onnx, tensorflow as tf
from tensorflow.lite.tools import flatbuffer_utils
from ultralytics import YOLO

MODELS   = glob.glob("put_pt_files_here/*.pt")      # your trained model, any name
SIZE     = int(os.environ.get("SIZE", 640))         # the picture size it was trained with. Another size: SIZE=1024 python m3.py
PICTURES = "put_calibration_pictures_here"          # 40 or more typical pictures, no labels needed
assert len(MODELS) == 1, f"Put exactly one .pt file in put_pt_files_here. Found: {len(MODELS)}"
assert glob.glob(PICTURES + "/*"), f"There are no pictures in {PICTURES}."
NAME     = os.path.basename(MODELS[0])[:-3]
RESULT   = f"results/{NAME}_m3.tflite"            # my_model.pt becomes results/my_model_m3.tflite

# YOLO26n and YOLO26s have 111 layers with weights (numbers 0 to 110). These 15 stay float: they make the final boxes, scores and angles,
# where INT8 costs the most accuracy. All others become INT8.
FLOAT_LAYERS = [107, 100, 101, 94, 95,          # boxes  (large, medium, small map)
                62, 75, 76, 77, 90, 91, 92,     # scores (large, medium, small map)
                110, 104, 98]                   # angle  (large, medium, small map)


# ==================== STEP 1: .pt -> ONNX ====================
shutil.rmtree("work", ignore_errors=True)            # "work" holds the files in between, made new on every run
os.makedirs("work")
os.makedirs("results", exist_ok=True)
shutil.copy(MODELS[0], "work/model.pt")
yolo = YOLO("work/model.pt")
head = yolo.model.model[-1]
assert type(head).__name__ == "OBB26", "This is not a YOLO26 OBB model."
head.end2end = False                      # plain output: one row per position, without YOLO26's built-in filtering
head.stride = head.stride / SIZE          # boxes come out as 0-1 instead of 0-640: small numbers survive INT8 better
yolo.export(format="onnx", imgsz=SIZE, opset=13, simplify=False, device="cpu")

# The model ends by gluing boxes, scores and angle together. Take the angle out, so it gets an INT8 scale of its own.
net = onnx.load("work/model.onnx")
glue = next(n for n in net.graph.node if "output0" in n.output)
angle = glue.input.pop()
net.graph.node.append(onnx.helper.make_node("Identity", [angle], ["angle"]))
_, rows, positions = [d.dim_value for d in net.graph.output[0].type.tensor_type.shape.dim]
del net.graph.output[:]
net.graph.output.append(onnx.helper.make_tensor_value_info("output0", onnx.TensorProto.FLOAT, [1, rows - 1, positions]))
net.graph.output.append(onnx.helper.make_tensor_value_info("angle", onnx.TensorProto.FLOAT, [1, 1, positions]))
onnx.save(net, "work/model.onnx")


# ==================== STEP 2: ONNX -> TensorFlow (folder work/tf_model) ====================
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]
np.save("work/calibration_image_sample_data_20x128x128x3_float32.npy", np.random.rand(20, 128, 128, 3).astype("float32"))   # onnx2tf would download this file; a dummy is enough
subprocess.run([sys.executable, "-m", "onnx2tf", "-i", "model.onnx", "-o", "tf_model", "-osd"], check=True, cwd="work")


# ==================== STEP 3: find the 15 layers and everything behind them ====================
plain = tf.lite.Interpreter(model_content=tf.lite.TFLiteConverter.from_saved_model("work/tf_model").convert())       # a float copy, only to read the layer names
names = {t["index"]: t["name"] for t in plain.get_tensor_details()}
stays_float, number = set(), 0
for op in plain._get_ops_details():                                            # walk through the model from the picture to the result
    has_weights = op["op_name"] in ("CONV_2D", "DEPTHWISE_CONV_2D")
    if (has_weights and number in FLOAT_LAYERS) or stays_float.intersection(op["inputs"]):
        stays_float.update(op["outputs"])                                      # one of the 15, or something fed by one of them
    number += has_weights
assert number == 111, f"This model has {number} layers, not 111: the numbers in FLOAT_LAYERS do not fit it."


# ==================== STEP 4: TensorFlow -> INT8, except those layers ====================
def pictures():
    """The converter looks at these pictures to learn how large the numbers in each layer get."""
    for file in sorted(glob.glob(PICTURES + "/*")):
        img = cv2.imread(file)
        if img is None:                                                        # not a picture
            continue
        h, w = img.shape[:2]
        scale = min(SIZE / h, SIZE / w)
        nh, nw = round(h * scale), round(w * scale)
        top, left = (SIZE - nh) // 2, (SIZE - nw) // 2
        square = np.full((SIZE, SIZE, 3), 114, np.uint8)                       # grey border around the picture
        square[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
        yield [square[None, :, :, ::-1].astype("float32") / 255]               # BGR -> RGB, 0-255 -> 0-1


converter = tf.lite.TFLiteConverter.from_saved_model("work/tf_model")
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = pictures
options = tf.lite.experimental.QuantizationDebugOptions(denylisted_nodes=[names[i] for i in stays_float])       # <- the "keep these float" list
debugger = tf.lite.experimental.QuantizationDebugger(converter=converter, debug_dataset=pictures, debug_options=options)
open(RESULT, "wb").write(debugger.get_nondebug_quantized_model())


# Outputs in a fixed order: first boxes + scores, then the angle
model = flatbuffer_utils.read_model(RESULT)
main = model.subgraphs[0]
if main.tensors[main.outputs[0]].shape[1] == 1:
    main.outputs = main.outputs[::-1]
flatbuffer_utils.write_model(model, RESULT)


# ==================== CHECK: how many layers are INT8? ====================
result = tf.lite.Interpreter(RESULT)
kind = {t["index"]: t["dtype"] for t in result.get_tensor_details()}
layers = [kind[op["outputs"][0]] for op in result._get_ops_details() if op["op_name"] in ("CONV_2D", "DEPTHWISE_CONV_2D")]
print(f"\n{RESULT}: {layers.count(np.int8)} layers INT8, {layers.count(np.float32)} layers float, {os.path.getsize(RESULT) / 1e6:.1f} MB")
