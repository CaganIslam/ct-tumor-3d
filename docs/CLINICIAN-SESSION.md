# Clinician session

A short session in which a clinician uses the review page on five cases and fills in a feedback form. It
answers the open question of #12: does the page make sense to someone who reads abdominal CT, how many clicks
and how much time does a case take, and what is missing.

## Before

- Mac with the repository, `out/adrenal_acc` and `out/finder_A` (finder output for every Adrenal-ACC case).
- No other job on the Mac GPU: the click model (nnInteractive) runs on MPS and shares its memory.
- Start and check the page once:

  ```sh
  scripts/review.sh --doctor --reviewer radiologist-1
  ```

  The header shows "1 of 5" and a Feedback button. Try one `Add` click and undo it: the outline must change. NiiVue comes from `viewer/vendor/`, so
  no internet is needed. Use a label, not the clinician's name.
- Start from an empty `out/review_doctor` (move an earlier session away) so that only this session is logged.

## Cases

`viewer/doctor_worklist.txt` sets the order. All five are from Adrenal-ACC (CC BY 4.0), the only data set
the project may show.

| # | Case | What it shows | Finder alone (Dice vs expert mask) |
|---|---|---|---|
| 1 | Patient 041 | Warm-up: one suggestion, already close to the expert mask; learn the page and confirm | 0.94 |
| 2 | Patient 002 | One suggestion ticked, two small spots left out; one add or remove click helps | 0.89 |
| 3 | Patient 015 | False alarm: two suggestions are ticked, the one near the spleen is wrong; untick it | 0.35 with both, 0.90 without the wrong one |
| 4 | Patient 045 | Miss: the page says that no tumor was found; the clinician finds it and adds it with clicks | 0 (about 0.84 after five simulated clicks) |
| 5 | Patient 050 | Large tumour (about 1.6 L), finder alone is good; look at the 3D model (enlarge) | 0.95 |

The Dice values come from the expert mask and stay off the page in the session; they are only in the logs.

## During

1. One sentence on the aim: the page suggests tumors around the adrenal glands and the spleen, the
   clinician unticks what is wrong, corrects the outline with clicks and confirms.
2. Show case 1 yourself, then let the clinician do cases 2 to 5 without help where possible.
3. Note out loud remarks; the timer and the clicks are logged by the page.
4. At the end: Feedback button, six statements (1 to 5) and three open questions. No names are stored.

Questions worth asking in conversation:

- Would you trust a proposal enough to start from it, or would you rather start from an empty slice?
- Which measurements do you report for an adrenal mass (long axis, volume, attenuation in HU)?
- Who would use the 3D model: surgeons for planning, or for talking to the patient?
- Which other organs or lesion types would make this useful in your work?

## After

```sh
.venv/bin/python src/review_summary.py out/review_doctor --json out/review_doctor/summary.json
```

prints, per confirmed case, the clicks (add/remove), seconds, volume, long axis and the Dice against the
expert mask, and the feedback answers. The logs stay local (`out/` is not in git); the report uses the
numbers and quotes, not the files.
