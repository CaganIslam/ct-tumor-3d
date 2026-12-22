"""One case through the correction loop with the simulated clinician (FR-4, FR-5, FR-10).

Without a region finder, round 1 is the first click on the main lesion. With a
finder, its candidate regions are round 0: the simulated clinician keeps the
candidates that hit an expert lesion (IoU of at least 0.1, the rule of froc.py)
and rejects the others; the kept regions are the starting mask of the
promptable model, and round 1 is the first correction. After every round the simulated
clinician compares the mask with the expert mask: at Dice >= approve_dice the
mask is approved; otherwise the next prompt goes to the largest error region.
The loop stops at max_rounds. If no round was approved, the round with the
highest Dice is kept and marked as not accepted (a later correction can make a
mask worse). Every round is stored: its prompt, its mask (NIfTI), Dice and time.
"""
from __future__ import annotations

import json
import os

import nibabel as nib
import numpy as np

import prompts as pr


def save_mask(mask: np.ndarray, affine: np.ndarray, path: str):
    img = nib.Nifti1Image(mask.astype(np.uint8), affine)
    img.header.set_data_dtype(np.uint8)
    nib.save(img, path)


def review_proposal(proposal: np.ndarray, target: np.ndarray, min_iou: float = 0.1):
    """Simulated review of the finder's candidate regions; returns the kept mask and the decisions."""
    lesions = pr.lesion_components(target, min_voxels=1)
    kept, decisions = np.zeros(target.shape, bool), []
    for i, cand in enumerate(pr.lesion_components(proposal, min_voxels=1), start=1):
        best = 0.0
        for les in lesions:
            inter = int((cand & les).sum())
            if inter:
                best = max(best, inter / float(int(cand.sum()) + int(les.sum()) - inter))
        hit = best >= min_iou
        decisions.append({"candidate": i, "voxels": int(cand.sum()), "iou": round(best, 3), "kept": hit})
        if hit:
            kept |= cand
    return kept, decisions


def run_session(model, target: np.ndarray, affine: np.ndarray, voxel_ml: float, out_dir: str,
                max_rounds: int = 5, approve_dice: float = 0.90, log=print,
                proposal: np.ndarray | None = None) -> dict:
    """Run the loop on a volume already given to the model; returns the session record.

    proposal is the binary mask of the region finder's candidates, or None when no finder ran.
    """
    os.makedirs(out_dir, exist_ok=True)
    rounds = []
    plist = None
    limit = max_rounds
    if proposal is not None:
        kept, decisions = review_proposal(proposal, target)
        d = pr.dice(kept, target)
        save_mask(kept, affine, os.path.join(out_dir, "round_0.nii.gz"))
        rec = {"round": 0, "source": "finder", "candidates": decisions, "dice": round(d, 4), "seconds": 0.0,
               "mask": "round_0.nii.gz", "mask_ml": round(float(kept.sum()) * voxel_ml, 2)}
        rounds.append(rec)
        log(json.dumps({"event": "round", **rec}))
        nxt = pr.correction_click(kept, target)
        if d >= approve_dice or nxt is None:
            max_rounds = 0  # the kept regions are approved as they are
        elif kept.any():
            model.set_initial_mask(kept)
            plist = [pr.Prompt(round=1, kind="point", ijk=nxt[0], positive=nxt[1], rule="largest error region")]
    if plist is None and max_rounds:
        plist = [pr.first_prompt(target)]
    for r in range(1, max_rounds + 1):
        mask, seconds = model.segment(plist)
        d = pr.dice(mask, target)
        path = os.path.join(out_dir, f"round_{r}.nii.gz")
        save_mask(mask, affine, path)
        rec = {"round": r, "prompt": plist[-1].record(affine), "dice": round(d, 4),
               "seconds": round(seconds, 2), "mask": os.path.basename(path),
               "mask_ml": round(float(mask.sum()) * voxel_ml, 2)}
        rounds.append(rec)
        log(json.dumps({"event": "round", **rec}))
        if d >= approve_dice:
            break
        nxt = pr.correction_click(mask, target)
        if nxt is None or r == max_rounds:
            break
        ijk, positive = nxt
        plist.append(pr.Prompt(round=r + 1, kind="point", ijk=ijk, positive=positive,
                               rule="largest error region"))
    kept = choose_kept_round(rounds, approve_dice)
    return {
        "model": model.name,
        "finder": "candidate regions reviewed in round 0" if proposal is not None else "none",
        "simulated_clinician": {"first_prompt": "centre of the largest lesion",
                                "finder_review": "keeps candidates with IoU >= 0.1 to an expert lesion",
                                "next_prompts": "most interior point of the largest error region",
                                "approves_at_dice": approve_dice, "max_rounds": limit,
                                "truth": "expert mask of the dataset"},
        "rounds": rounds,
        "approved": {"round": kept["round"], "mask": kept["mask"], "dice": kept["dice"],
                     "accepted": kept["dice"] >= approve_dice},
    }


def choose_kept_round(rounds: list[dict], approve_dice: float) -> dict:
    """The approved round (the loop stops there), else the round with the highest Dice."""
    if rounds[-1]["dice"] >= approve_dice:
        return rounds[-1]
    return max(rounds, key=lambda r: (r["dice"], -r["round"]))
