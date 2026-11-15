# Progress log

> The project's memory: what has been done. Newest first.
> **Append an entry after every issue / PR / milestone.** One short bullet block each.

<!-- Template for an entry:

## YYYY-MM-DD - <short title>
- Issue: #N  ·  PR: #M  ·  Milestone: <name>
- What changed: <one or two plain lines>
- Notes for next time: <anything that will save future-you time>
-->

## 2026-11-15 - Repository created, prototype imported

- What changed: the feasibility prototype of 23 September 2026 and the two
  analysis scripts of 14 November were moved into this repository. Identifiers,
  messages and file names were translated into English
  (`mask_to_mesh.py`, `mesh_fidelity.py`, `organ_metrics.py`, `viewer/index.html`).
  Living docs created: BLUEPRINT, ARCHITECTURE, PROGRESS, STACK.
- Differences from the prototype:
  - the analysis scripts take their input files as arguments instead of a
    fixed folder layout;
  - the viewer takes the model from the `model` query parameter, shows the
    load progress from the real file size, has a generic title and carries the
    notice that it is not for clinical use;
  - in label-map mode the kidney is now named `kidney`, so it gets the kidney
    color in `all.glb`. The geometry is unchanged.
- Verification, on KiTS23 case_00023 and case_00003 (data kept locally):
  - the old and the new meshing script give byte-identical STL files for the
    expert label map of case_00023 (kidney, tumor) and for five organ masks of
    case_00003;
  - `mesh_fidelity.py check` gives -21.8% for the tumor mesh (2.78 mL against
    3.55 mL) and -0.1%, -0.4% and +0.3% for the kidney meshes;
  - `mesh_fidelity.py sweep` gives -25.6% (3.55 mL tumor) and -10.1%
    (11.37 mL tumor) at the smoothing width of 2.5 mm, before Taubin smoothing;
  - `organ_metrics.py` gives Dice 0.930 and 0.936 against the expert kidney
    label, and 99.1% and 93.7% of the tumor voxels labeled as kidney;
  - the viewer loads the exported `all.glb` in a browser.
- Notes for next time:
  - the exported meshes have inverted face winding (the meshing script prints
    negative volumes);
  - the scene with one semi-transparent kidney and its tumor was assembled by
    hand in the prototype and is not in the repository;
  - mesh coordinates ignore the orientation stored in the image header;
  - there are no automated tests yet.
