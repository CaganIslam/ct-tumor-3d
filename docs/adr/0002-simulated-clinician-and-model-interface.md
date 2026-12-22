# 2. Simulated clinician and the interface of promptable models

- Status: accepted

## Context
SC-2 asks for the whole loop on at least 10 cases with simulated clinician
prompts (FR-10) before the region finder is trained. NFR-6 asks that a
promptable model can be swapped without changing the rest. nnInteractive keeps
its interactions between calls, other models may not.

## Decision
- The simulated clinician works from the expert mask of the dataset. Its first
  prompt is a click at the centre of the largest lesion (centre of mass, moved
  to the nearest lesion voxel if needed). Every next prompt is a click at the
  most interior point of the largest error region: positive on missed tissue,
  negative on extra tissue. It accepts a mask at Dice 0.90 and stops after five
  rounds. If no round is accepted, it keeps the round with the highest Dice,
  marked as not accepted. The rules are deterministic.
- When the region finder has run, its candidate regions are round 0. The
  simulated clinician keeps a candidate that hits an expert lesion (IoU of at
  least 0.1, the rule of `froc.py`) and rejects the others. The kept regions
  are the starting mask of the promptable model, and the first prompt is then a
  correction. Kept regions that already reach Dice 0.90 are accepted without a
  prompt.
- A model adapter has three calls: `set_volume(volume)`,
  `set_initial_mask(mask)` and `segment(prompts)`, where `prompts` is the full
  list of the case so far. An adapter may keep
  state and must start over when the list is not a continuation of the last
  call. Arrays are in the voxel order of the NIfTI file; the adapter converts
  to the order of its model.
- Every case is a folder: `manifest.json`, `organs/` (organ masks),
  `rounds/round_<k>.nii.gz` (the mask after each round) and `models/` (STL per
  structure and `all.glb`). The batch runner resumes step by step from the
  manifest.

## Consequences
The simulated clinician sees the expert mask, which a real clinician does not
have, so the number of rounds is an estimate of the effort, not a measurement.
The acceptance threshold and the round limit change the numbers and are stored
in every manifest. Round 0 is tested with a toy model only: no region finder is
trained yet, so no batch run has used it. Clicks by hand on a few cases will
check the simulator.

Update, 22 December 2026: the finder is trained, and the loop has run from its
suggestions on 52 patients with `review_loop.py`, which accepts at Dice 0.85 by
default. The numbers are in [PROGRESS.md](../PROGRESS.md).
