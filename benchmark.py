"""Measures every model in "results" (speed, size, accuracy) and writes results/report.html and results/benchmark.csv.

    python benchmark.py          uses the INT8 chip of the i.MX8 if there is one, otherwise the CPU
    python benchmark.py --cpu    never uses the INT8 chip

Test pictures: put_test_pictures_here. With labels (a .txt per picture, next to it or in "labels" beside "images") it measures the real accuracy.
Without labels it only compares each model with FP32. If the folder is empty, the calibration pictures are used.
This file works alone. It needs numpy, opencv, and one of tflite_runtime / ai_edge_litert / tensorflow.
"""
import csv, glob, html, os, platform, re, subprocess, sys, tempfile, time
import cv2, numpy as np

DRIVER       = "/usr/lib/libvx_delegate.so"      # the i.MX8's INT8 chip
MAX_PICTURES = 100                               # more are not used
SURE         = 0.25                              # an object counts as found from this score on
GOOD         = 0.90                              # a version is "good" if it keeps at least this much of FP32's accuracy
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.chdir(os.path.dirname(os.path.abspath(__file__)))
CHIP = os.path.exists(DRIVER) and "--cpu" not in sys.argv


# ==================== PICTURES AND LABELS ====================
def find_pictures():
    for folder in ("put_test_pictures_here", "put_calibration_pictures_here"):
        files = [f for f in sorted(glob.glob(folder + "/**/*", recursive=True)) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        if files:
            return files[:MAX_PICTURES], folder
    sys.exit("No pictures in put_test_pictures_here or put_calibration_pictures_here.")


def read_label(picture, width, height):
    """One object per line: x1 y1 x2 y2 x3 y3 x4 y4, with or without the class number in front. 0-1 or pixels. -> [(class, corners)], None = no label file"""
    beside = os.path.splitext(picture)[0] + ".txt"
    parts = beside.replace("\\", "/").split("/")
    if "images" in parts:
        parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    file = next((f for f in (beside, "/".join(parts)) if os.path.exists(f)), None)
    if file is None:
        return None
    objects = []
    for line in open(file, encoding="utf-8-sig"):
        v = [float(x) for x in line.replace(",", " ").split()]
        if not v:
            continue
        if len(v) not in (8, 9):
            sys.exit(f"{file}: a line has {len(v)} numbers. Expected 8 corner numbers, or a class number and 8 corner numbers.")
        corners = np.array(v[-8:], np.float32).reshape(4, 2)
        if np.abs(corners).max() <= 2:
            corners *= (width, height)
        objects.append((int(v[0]) if len(v) == 9 else -1, cv2.convexHull(corners.astype(np.float32)).reshape(-1, 2)))
    return objects


# ==================== ONE MODEL (runs in a process of its own, so a crash does not stop the others) ====================
def measure(file, save_to):
    for name in ("tflite_runtime.interpreter", "ai_edge_litert.interpreter", "tensorflow.lite.python.interpreter"):
        try:
            tfl = __import__(name, fromlist=["Interpreter"])
            break
        except ImportError:
            tfl = None
    assert tfl, "No TFLite runtime found (tflite_runtime, ai_edge_litert or tensorflow)."

    plain = tfl.Interpreter(model_path=file)                                                  # count the INT8 and the float layers
    kind = {t["index"]: t["dtype"] for t in plain.get_tensor_details()}
    layers = [kind[op["outputs"][0]] for op in plain._get_ops_details() if op["op_name"] in ("CONV_2D", "DEPTHWISE_CONV_2D")]

    threads = min(4, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count())
    start = time.perf_counter()
    chip = {}
    if CHIP:
        try:
            chip = {"experimental_delegates": [tfl.load_delegate(DRIVER)]}
        except Exception as error:
            raise RuntimeError(f"the driver of the INT8 chip, {DRIVER}, does not load ({error}). Without the chip: python benchmark.py --cpu")
    model = tfl.Interpreter(model_path=file, num_threads=threads, **chip)
    model.allocate_tensors()
    inp = model.get_input_details()[0]
    size = int(inp["shape"][1])
    out = sorted(model.get_output_details(), key=lambda d: d["shape"][1] == 1)                # first boxes + scores, then the angle
    classes = int(out[0]["shape"][1]) - 4
    model.set_tensor(inp["index"], np.zeros(inp["shape"], inp["dtype"]))
    model.invoke()                                                                            # the first run also prepares the chip, so it is timed apart
    first = time.perf_counter() - start

    times, found = [], []
    pictures = find_pictures()[0]
    for n, picture in enumerate(pictures):
        img = cv2.imdecode(np.fromfile(picture, np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        scale = min(size / h, size / w)
        nh, nw = round(h * scale), round(w * scale)
        top, left = (size - nh) // 2, (size - nw) // 2
        x = np.full((size, size, 3), 114, np.uint8)
        x[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
        x = x[None, :, :, ::-1].astype("float32") / 255
        if inp["dtype"] != np.float32:
            x = np.clip(np.round(x / inp["quantization"][0]) + inp["quantization"][1], -128, 127).astype(inp["dtype"])
        model.set_tensor(inp["index"], x)
        t = time.perf_counter()
        model.invoke()
        times.append((time.perf_counter() - t) * 1000)
        y = [model.get_tensor(d["index"]) if d["dtype"] == np.float32 else (model.get_tensor(d["index"]).astype("float32") - d["quantization"][1]) * d["quantization"][0] for d in out]
        rows = find_objects(np.concatenate(y, 1)[0].T, size)
        rows[:, :4] = (rows[:, :4] - (left, top, 0, 0)) / scale
        found.append(np.concatenate([np.full((len(rows), 1), n), rows], 1))
    while len(times) < 30 and np.median(times) < 1000:                                        # few pictures: time the last one a few times more
        t = time.perf_counter()
        model.invoke()
        times.append((time.perf_counter() - t) * 1000)
    np.savez(save_to, ms=np.median(times), first=first, int8=layers.count(np.int8), float=layers.count(np.float32), size=size, classes=classes, threads=threads, found=np.concatenate(found))


def find_objects(y, size):
    """y: one row per position with x, y, w, h (0-1), the class scores, the angle -> x, y, w, h, angle, score, class. Removes double boxes per class."""
    score, cls = y[:, 4:-1].max(1), y[:, 4:-1].argmax(1)
    k = np.nonzero(score > 0.001)[0]
    k = k[np.argsort(-score[k], kind="stable")][:1000]
    box, angle, keep = y[:, :4] * size, y[:, -1], []
    for c in np.unique(cls[k]):
        i = k[cls[k] == c]
        rects = [((float(box[j, 0]), float(box[j, 1])), (float(box[j, 2]), float(box[j, 3])), float(np.degrees(angle[j]))) for j in i]
        keep += list(i[np.array(cv2.dnn.NMSBoxesRotated(rects, score[i].astype(float).tolist(), 0.001, 0.6), int).reshape(-1)])
    keep = np.array(sorted(keep, key=lambda j: -score[j])[:300], int)
    return np.concatenate([box[keep], angle[keep, None], score[keep, None], cls[keep, None]], 1).astype("float64")


# ==================== SCORES ====================
def corners(b):
    c, s = np.cos(b[4]), np.sin(b[4])
    a, d = np.array([b[2] * c, b[2] * s]) / 2, np.array([-b[3] * s, b[3] * c]) / 2
    return np.stack([b[:2] + a + d, b[:2] + a - d, b[:2] - a - d, b[:2] - a + d]).astype(np.float32)


def overlap(a, b):
    """Shared area of two shapes divided by their total area: 1 = the same box."""
    areas = cv2.contourArea(a), cv2.contourArea(b)
    if min(areas) <= 0:
        return 0.0
    both = cv2.intersectConvexConvex(a, b)[0]
    return both / (sum(areas) - both + 1e-9)


def match(found, truth, limits):
    """found: [(class, corners)] with the best score first. truth: the same. -> for each found object and each limit: is it a real one?"""
    table = np.array([[overlap(f[1], t[1]) if f[0] == t[0] else 0 for t in truth] for f in found]).reshape(len(found), len(truth))
    right, used = np.zeros((len(found), len(limits)), bool), np.zeros((len(limits), len(truth)), bool)
    for i in range(len(found)):
        for j, limit in enumerate(limits):
            free = np.nonzero((table[i] >= limit) & ~used[j])[0]
            if len(free):
                used[j, free[table[i][free].argmax()]] = right[i, j] = True
    return right


def accuracy(found, truth):
    """mAP50-95 and mAP50, the usual way: 101 points per class, then the average over the classes."""
    limits, rows = np.linspace(0.5, 0.95, 10), {}
    for f, t in zip(found, truth):
        for (c, _, s), r in zip(f, match(f, t, limits)):
            rows.setdefault(c, []).append((s, r))
    result = []
    for c in sorted({c for t in truth for c, _ in t}):
        total = sum(k == c for t in truth for k, _ in t)
        right = np.array([r for _, r in sorted(rows.get(c, []), key=lambda x: -x[0])]).reshape(-1, 10)
        ap = []
        for j in range(10):
            hits = np.cumsum(right[:, j])
            recall, precision = np.concatenate([[0], hits / total, [1]]), np.concatenate([[1], hits / np.arange(1, len(hits) + 1), [0]])
            y = np.interp(np.linspace(0, 1, 101), recall, np.maximum.accumulate(precision[::-1])[::-1])
            ap.append(((y[1:] + y[:-1]) / 2).mean())
        result.append(ap)
    return (float(np.mean(result)), float(np.mean(result, 0)[0])) if result else (None, None)


# ==================== REPORT ====================
def bars(title, hint, rows, best):
    """rows: [(name, value or None, text)]"""
    top = max([v for _, v, _ in rows if v] or [1])
    lines = "".join(f'<tr{" class=best" if n in best else ""}><th>{html.escape(n)}</th><td>' + (f'<i style="width:{v / top * 65:.1f}%"></i>' if v is not None else "") + f"{t}</td></tr>" for n, v, t in rows)
    return f"<div><h3>{title}</h3><p class=small>{hint}</p><table class=bars>{lines}</table></div>"


def main():
    models = sorted(glob.glob("results/*.tflite"))
    if not models:
        sys.exit("No .tflite files in results. Make them first: bash run.sh")
    pictures, folder = find_pictures()
    order = ["fp32", "m3", "m3_6L", "m3_3L", "m3_2L", "m3_1L", "m1"]
    where = "INT8 chip of the i.MX8" if CHIP else "CPU of this computer"
    truth = []
    for p in pictures:
        img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"Cannot read {p}")
        truth.append(read_label(p, img.shape[1], img.shape[0]))
    labels = sum(t is not None for t in truth)
    truth = [t or [] for t in truth]
    labelled = any(truth)
    no_class = any(c < 0 for t in truth for c, _ in t)
    print(f"{len(models)} models, {len(pictures)} pictures from {folder} ({labels} with labels), measured on: {where}\n")

    groups = {}                                                          # my_model_m3_2L.tflite belongs to "my_model", version "m3_2L"
    for file in models:
        stem = os.path.basename(file)[:-7]
        m = re.match(r"(.+?)_(fp32|m1|m3(?:_\d+L)?)$", stem)
        groups.setdefault(m[1] if m else "other", {})[m[2] if m else stem] = file

    page, table = "", []
    for name, versions in groups.items():
        print(name)
        done = []
        for v in sorted(versions, key=lambda v: (order.index(v) if v in order else 99, v)):
            print(f"  {v:<8}", end="", flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                run = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", versions[v], tmp + "/out.npz"] + sys.argv[1:], capture_output=True, text=True, errors="replace")
                row = dict(model=name, version=v, mb=os.path.getsize(versions[v]) / 1e6)
                if run.returncode or not os.path.exists(tmp + "/out.npz"):
                    lines = [l[6:] for l in run.stdout.splitlines() if l.startswith("ERROR ")] or run.stderr.strip().splitlines()[-1:] or ["no message"]
                    row["error"] = f"{lines[0][:300]} (stopped with code {run.returncode})"
                    print("FAILED:", row["error"])
                    done.append(row)
                    continue
                with np.load(tmp + "/out.npz") as z:
                    row.update({k: float(z[k]) if k in ("ms", "first") else int(z[k]) for k in ("ms", "first", "int8", "float", "size", "classes", "threads")})
                    rows = z["found"]
            one_class = no_class or row["classes"] == 1                  # labels without a class number: only the boxes are compared
            row["found"] = [[(0 if one_class else int(r[7]), corners(r[1:6]), r[6]) for r in rows[rows[:, 0] == n]] for n in range(len(pictures))]
            row["objects"] = sum(s >= SURE for f in row["found"] for *_, s in f)
            if labelled:
                row["map"], row["map50"] = accuracy(row["found"], [[(0 if one_class else c, k) for c, k in t] for t in truth])
            done.append(row)
            print(f"{row['ms']:8.1f} ms   {row['mb']:5.1f} MB   {row['int8']:>3} INT8 / {row['float']:>3} float layers   {row['objects']:>5} objects" + (f"   mAP50-95 {row['map']:.3f}" if labelled else ""))

        base = next((r for r in done if r["version"] == "fp32" and "ms" in r), None)
        good = []
        for r in done:
            if "ms" in r and base:
                r["faster"] = base["ms"] / r["ms"]
                sure = [[[o for o in f if o[2] >= SURE] for f in x["found"]] for x in (r, base)]
                same = sum(int(match(a, b, [0.5]).sum()) for a, b in zip(*sure))
                r["same"], r["extra"] = same / max(base["objects"], 1), r["objects"] - same
                r["kept"] = r["map"] / max(base["map"], 1e-9) if labelled else r["same"]
                if r is not base and r["kept"] >= GOOD and (labelled or r["extra"] <= (1 - GOOD) * base["objects"]):
                    good.append(r)
        fastest = min(good, key=lambda r: r["ms"])["version"] if good and CHIP else None
        table += done

        # ---- the page
        ok = [r for r in done if "ms" in r]
        what = "accuracy" if labelled else "objects"
        if not base:
            text = "There is no FP32 model to compare with. Make it with <code>python fp32.py</code>."
        elif not good:
            text = f"No version keeps at least {GOOD:.0%} of FP32's {what}."
        else:
            text = f"Keeps at least {GOOD:.0%} of FP32's {what}: <b>{', '.join(r['version'] for r in good)}</b>." + (f" The fastest of them is <b>{fastest}</b>." if fastest else "")
        cell = lambda r, k, f: f.format(r[k]) if r.get(k) is not None else "-"
        head = ["Version", "INT8 / float layers", "File size", "Time per picture", "Against FP32", "First run"] + (["mAP50-95", "mAP50", "Accuracy kept"] if labelled else []) + ["FP32's objects found", "Extra objects"]
        body = ""
        for r in done:
            if "ms" not in r:
                body += f"<tr><td>{html.escape(r['version'])}</td><td colspan={len(head) - 1}>Failed: {html.escape(r['error'])}</td></tr>"
                continue
            cells = [html.escape(r["version"]), f"{r['int8']} / {r['float']}", f"{r['mb']:.1f} MB", f"{r['ms']:.1f} ms", cell(r, "faster", "{:.1f}x"), f"{r['first']:.1f} s"] + ([cell(r, "map", "{:.3f}"), cell(r, "map50", "{:.3f}"), cell(r, "kept", "{:.0%}")] if labelled else []) + [cell(r, "same", "{:.0%}"), cell(r, "extra", "{}")]
            body += f"<tr{' class=best' if r['version'] == fastest else ''}>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
        charts = bars("Time per picture", f"Lower is better. {where}", [(r["version"], r["ms"], f"{r['ms']:.1f} ms") for r in ok], [fastest])
        if labelled:
            charts += bars("Accuracy (mAP50-95)", "Higher is better", [(r["version"], r["map"], f"{r['map']:.3f}") for r in ok], [fastest])
        elif base:
            charts += bars("FP32's objects found", "Higher is better", [(r["version"], r["same"], f"{r['same']:.0%}") for r in ok], [fastest])
        size = f", {ok[0]['size']} x {ok[0]['size']}, {ok[0]['classes']} class{'es' if ok[0]['classes'] > 1 else ''}" if ok else ""
        page += f"<h2>{html.escape(name)}{size}</h2><p class=lead>{text}</p><div class=two>{charts}</div><table class=all><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr>{body}</table>"
        print("  ->", re.sub("<.*?>", "", text), "\n")

    notes = [f"Speed: the middle value of at least 30 runs (fewer if one run takes over a second), {ok[0]['threads'] if ok else '?'} CPU threads. Only the model itself is timed, not reading the picture or drawing."]
    if not CHIP:
        notes.append("<b>These are CPU times. They do not tell which version is fastest on the i.MX8.</b> For that, copy this folder to the i.MX8 and run <code>python3 benchmark.py</code> there.")
    if labelled:
        notes.append(f"Accuracy: {labels} labelled pictures from {folder}, {sum(map(len, truth))} objects. With few pictures, small differences can be chance." + (" The labels have no class numbers, so only the boxes are checked." if no_class else ""))
    else:
        notes.append("There are no labels, so this only shows how similar each version is to FP32, not how right it is. For the real accuracy, put labelled pictures in put_test_pictures_here.")
    if folder.startswith("put_cal"):
        notes.append("The calibration pictures were used for this test. The INT8 versions have already seen them, so real results can be slightly worse.")
    notes.append(f"FP32's objects found: objects with a score of at least {SURE} that FP32 also finds, in the same place (overlap at least 0.5). Extra objects: found by this version, but not by FP32.")
    css = """body{font:16px/1.5 "Segoe UI",Arial,sans-serif;color:#191919;background:#fff;max-width:1150px;margin:32px auto;padding:0 24px}h1{font-size:28px;margin:0}h2{font-size:21px;margin:36px 0 4px}h3{font-size:16px;margin:0}
.small,li{font-size:14px;color:#555}.small{margin:0 0 8px}.lead{font-size:18px;margin:0 0 20px}.two{display:flex;flex-wrap:wrap;gap:28px 48px}.two>div{flex:1 1 420px}table{border-collapse:collapse;width:100%}
.bars th{font-weight:400;text-align:right;width:70px;padding:4px 10px 4px 0;border-right:1px solid #c2c2c2;white-space:nowrap}.bars td{padding:4px 0}.bars i{display:inline-block;height:20px;border-radius:0 4px 4px 0;background:#257de0;margin-right:9px;vertical-align:middle;min-width:2px}
.all{margin-top:26px;font-size:15px}.all th{font-size:13px;color:#555;font-weight:600;vertical-align:bottom}.all td,.all th{text-align:right;padding:8px 0 8px 14px;border-bottom:1px solid #e7e7e7}.all td:first-child,.all th:first-child{text-align:left;padding-left:0}.best th,.best td{font-weight:700}code{background:#f4f4f4;padding:1px 5px;border-radius:4px}ul{padding-left:20px;margin-top:30px}"""
    open("results/report.html", "w", encoding="utf-8").write(f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Benchmark report</title><style>{css}</style><h1>Benchmark report</h1><p class=small>{time.strftime("%Y-%m-%d %H:%M")}, measured on: {where} ({platform.machine()}, {platform.system()})</p>{page}<ul>{"".join(f"<li>{n}</li>" for n in notes)}</ul></html>')
    keys = ["model", "version", "int8", "float", "mb", "ms", "faster", "first", "map", "map50", "kept", "same", "objects", "extra", "error"]
    with open("results/benchmark.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in table])
    print("Report: results/report.html   (numbers also in results/benchmark.csv)")


if __name__ == "__main__":
    if "--one" in sys.argv:
        i = sys.argv.index("--one")
        try:
            measure(sys.argv[i + 1], sys.argv[i + 2])
        except Exception as error:
            print(f"ERROR {type(error).__name__}: {' '.join(str(error).split())}", flush=True)
            sys.exit(1)
    else:
        main()
