#!/bin/bash
# Fetch KernelBenchX (tasks + the parts of its harness we run) into data/kbx/ (gitignored; third-party code).
#   tasks + metadata: https://huggingface.co/datasets/BonnieWang/KernelBenchX
#   harness files:    https://github.com/BonnieW05/KernelBenchX (EVAL/1_exe_acc.py, utils/*)
set -e
D=data/kbx; H=https://huggingface.co/datasets/BonnieWang/KernelBenchX/resolve/main
G=https://raw.githubusercontent.com/BonnieW05/KernelBenchX/main
mkdir -p $D/data $D/EVAL $D/utils
curl -sfL -o $D/data/kernelbenchx_v1.json $H/kernelbenchx_v1.json
for f in EVAL/1_exe_acc.py utils/correction_utils.py utils/quantization_checker.py utils/data_utils.py; do curl -sfL -o $D/$f $G/$f; done
python3 - <<P
import json, os, subprocess
for x in json.load(open("$D/data/kernelbenchx_v1.json")):
    p = "$D/data/kernelbenchx/" + x["file"]; os.makedirs(os.path.dirname(p), exist_ok=True)
    if not os.path.exists(p) or os.path.getsize(p) < 100:
        subprocess.run(["curl", "-sfL", "-o", p, "$H/kernelbenchx/" + x["file"]], check=True)
P
echo "tasks: $(find $D/data/kernelbenchx -name '*.py' | wc -l)"
