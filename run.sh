#!/usr/bin/env bash
# Checks this computer, makes all versions of your model, measures them, and writes results/report.html
#
#   bash run.sh                  all versions (about 3 minutes each)
#   bash run.sh m3_2L m1         only these. FP32 is always made too, the benchmark needs it
#   SIZE=1024 bash run.sh        for a model that was trained at 1024
#   PYTHON=/path/to/python bash run.sh       to choose the Python
cd "$(dirname "$0")" || exit 1
PYTHON=${PYTHON:-$(command -v python || command -v python3)}

"$PYTHON" check.py || { echo; echo "Stopped: fix the points above, then start again."; exit 1; }

versions=("$@")
[ $# -eq 0 ] && versions=(m3 m3_6L m3_3L m3_2L m3_1L m1)
model=$(basename put_pt_files_here/*.pt .pt)
mkdir -p results/logs
failed=0
echo
for v in fp32 "${versions[@]}"; do
    [ "$v" = fp32 ] && [ "$done_fp32" = 1 ] && continue
    done_fp32=1
    if [ ! -f "$v.py" ]; then echo "$v: there is no $v.py"; failed=1; continue; fi
    printf "Making %-7s" "$v"
    rm -f "results/${model}_$v.tflite"                    # so that an old file is never measured by mistake
    start=$SECONDS
    if "$PYTHON" "$v.py" > "results/logs/$v.txt" 2>&1 < /dev/null; then
        echo "ok, $((SECONDS - start)) s   $(tail -1 "results/logs/$v.txt")"
    else
        rm -f "results/${model}_$v.tflite"
        echo "FAILED. Last line: $(tail -1 "results/logs/$v.txt")   (everything: results/logs/$v.txt)"
        failed=1
    fi
done

echo
"$PYTHON" benchmark.py || failed=1
exit $failed
