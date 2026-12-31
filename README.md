# Simple OBB

Put your model in, run one command, and get all versions plus a report. Each script also works alone and does its whole job from top to bottom.

| Script | Makes (in `results`) | What |
|---|---|---|
| `fp32.py` | `<your model>_fp32.tflite` | the unchanged model, all 111 layers float. The benchmark compares with it |
| `m1.py` | `<your model>_m1.tflite` | all 111 layers INT8 |
| `m3.py` | `<your model>_m3.tflite` | 96 layers INT8, 15 layers float |
| `m3_6L.py` | `<your model>_m3_6L.tflite` | 105 layers INT8, 6 float: boxes and scores |
| `m3_3L.py` | `<your model>_m3_3L.tflite` | 108 layers INT8, 3 float: boxes |
| `m3_2L.py` | `<your model>_m3_2L.tflite` | 109 layers INT8, 2 float: boxes, medium map (recommended) |
| `m3_1L.py` | `<your model>_m3_1L.tflite` | 110 layers INT8, 1 float: boxes, medium map |

## Run

1. Put your `.pt` file in `put_pt_files_here`, with any name. Only one at a time: remove `vehicle_test.pt`, it is a test model.
2. Put 40 or more of your own typical pictures in `put_calibration_pictures_here`, without labels. Remove the ones that are there, they are public aerial photos.
3. Optional: labelled test pictures in `put_test_pictures_here`, to measure the real accuracy (see the README.txt there).
4. Start:

```bash
bash run.sh
```

It checks the computer, makes all versions (about 3 minutes each) and measures them. Then open `results/report.html`.

| Command | What it does |
|---|---|
| `bash run.sh` | all versions and the report |
| `bash run.sh m3_2L m1` | only these two (and FP32) and the report |
| `SIZE=1024 bash run.sh` | for a model that was trained at 1024 instead of 640 |
| `PYTHON=/path/to/python bash run.sh` | with another Python |
| `python check.py` | only checks the computer |
| `python m3_2L.py` | only makes this one version |
| `python benchmark.py` | only measures what is in `results` and writes the report |

`my_model.pt` becomes `results/my_model_m3_2L.tflite`. Making a version again replaces its file. The messages of each conversion are in `results/logs`. Run one script at a time, because they share the folder `work`.

## Speed on the i.MX8

On a normal PC the report shows CPU times. They do not tell which version is fastest on the i.MX8. For that, copy `benchmark.py`, `results` and one of the picture folders (`put_test_pictures_here` or `put_calibration_pictures_here`) to the i.MX8 and run this there:

```bash
python3 benchmark.py
```

It uses the INT8 chip if its driver is at `/usr/lib/libvx_delegate.so`. The report says at the top what was used. It needs numpy, opencv and a TFLite runtime, nothing else.

## What happens inside

```
your .pt  --STEP 1-->  ONNX  --STEP 2-->  TensorFlow  --STEP 3-->  results/..._m1.tflite
         ultralytics         onnx2tf                  INT8
```

The M3 scripts have one step more. STEP 3 finds the layers listed in `FLOAT_LAYERS` and everything behind them. STEP 4 makes everything INT8 except those.

Nothing is cut or joined. **`FLOAT_LAYERS` is the only real difference between M1 and the M3 versions.** The folder `work` holds the files in between and can be deleted.

## Needs

**One** Python that has all packages listed in `check.py`, above all ultralytics 8.4 (not 8.3), tensorflow 2.15.1 and onnx2tf 1.28.8. No internet needed.

Made for YOLO26n and YOLO26s OBB. Another model stops with a message.
