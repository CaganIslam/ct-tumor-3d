"""Check round 0 of the loop with a real promptable model and a synthetic candidate mask.

No region finder is trained yet. This script only checks the mechanism: it builds
a candidate mask from the expert mask of one case (half of the lesion, plus a
ball that hits no lesion), runs the loop from it and prints the rounds. The
numbers say nothing about a finder.

Usage: python scripts/check_finder_slot.py data/adrenal_acc/nifti Adrenal_Ki67_Seg_016 out/check_finder_slot
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

import prompts as pr  # noqa: E402
from promptable import load_model  # noqa: E402
from session import run_session  # noqa: E402

data, case, out = sys.argv[1], sys.argv[2], sys.argv[3]
ct = nib.load(os.path.join(data, case + "_ct.nii.gz"))
target = np.asanyarray(nib.load(os.path.join(data, case + "_seg.nii.gz")).dataobj) > 0
lesion = pr.lesion_components(target)[0]
centre = pr.center_point(lesion)
half = lesion & (np.indices(lesion.shape)[0] <= centre[0])           # one half of the lesion
g = np.indices(lesion.shape)
far = (min(centre[0] + 150, lesion.shape[0] - 20), centre[1], centre[2])
ball = sum((g[i] - far[i]) ** 2 for i in range(3)) <= 8 ** 2          # a candidate that hits nothing
ball &= ~target
model = load_model("nninteractive")
model.set_volume(np.asanyarray(ct.dataobj).astype(np.float32))
rec = run_session(model, target, ct.affine, float(np.prod(ct.header.get_zooms()[:3])) / 1000, out,
                  proposal=half | ball, log=lambda s: None)
for r in rec["rounds"]:
    print(json.dumps({k: r[k] for k in ("round", "dice", "mask_ml") if k in r}
                     | ({"candidates": r["candidates"]} if r["round"] == 0 else {"positive": r["prompt"]["positive"]})))
print(json.dumps({"approved": rec["approved"]}))
