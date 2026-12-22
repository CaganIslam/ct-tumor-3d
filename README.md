# ct-tumor-3d

Doctor-in-the-loop 3D tumor models from CT.

A model trained in this project looks through a CT scan and suggests where a tumor may be. A doctor checks the
suggestion on a web page, corrects the outline with a click where needed, and confirms it. The result is a 3D model of
the tumor among the organs, with its longest diameter and volume.

![The review page: one CT slice with the suggested outline, the 3D model, the size and the Confirm button](docs/images/review-page.jpg)

**[Watch the video (4 minutes)](https://youtu.be/6cxx_wi7lcg)**

This is my senior project (CMPE 491) at the Department of Computer Engineering, Boğaziçi University, fall 2026.
Advisor: Prof. Lale Akarun.

> Research and education only. Not a medical device and not for clinical use. The system gives no diagnosis.

## How it works

1. **Find the organs.** TotalSegmentator outlines the adrenal glands, kidneys, liver and spleen.
2. **Suggest a tumor.** The region finder, an nnU-Net trained in this project, marks possible tumors around the adrenal
   glands and the spleen.
3. **Correct it.** The doctor unticks what is not tumor and adds or removes an area with a click. nnInteractive redraws
   the outline in a second or two.
4. **Get the 3D model.** The confirmed outline becomes a closed surface that keeps the volume of the outline.

## Try it

You need Python 3.11 and about 10 GB of free disk space. It was built and tested on a Mac with Apple silicon (24 GB
memory); an NVIDIA GPU is picked up automatically but has not been tested for the page.

**1. Install**

```sh
git clone https://github.com/CaganIslam/ct-tumor-3d
cd ct-tumor-3d
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**2. Get two public patients** (Adrenal-ACC-Ki67-Seg, CC BY 4.0; leave out `--limit 2` for all 53, about 5 GB)

```sh
.venv/bin/python scripts/download_adrenal_acc.py --limit 2
.venv/bin/python scripts/convert_adrenal_acc.py
```

**3. Prepare them** (organ masks and 3D organs; the model weights download on first use)

```sh
.venv/bin/python src/run_pipeline.py --data data/adrenal_acc/nifti --out out/adrenal_acc
```

**4. Get the suggestions.** The trained finder is not published, because one of its training data sets does not allow
sharing derived work. Its suggestions for the 52 usable patients of this data set are in the release:

```sh
curl -L -o suggestions.zip https://github.com/CaganIslam/ct-tumor-3d/releases/download/v1.1/suggestions_adrenal_acc.zip
unzip -q suggestions.zip -d out
```

**5. Open the page**

```sh
scripts/review.sh
```

The browser opens at http://127.0.0.1:8732. Scroll through the scan, untick what is not tumor, press `Add` or `Remove`
and click to correct the outline, then `Confirm`. Results go to `out/review/<patient>/`: the mask (`accepted.nii.gz`), the
3D model (`lesion.stl`) and a log of every click.

### Your own scan

```sh
.venv/bin/python src/new_case.py my_scan.nii.gz
scripts/review.sh
```

The scan appears in the patient list without a suggestion: choose `Add` and click on the tumor. With a trained finder
(`--model-dir`, see [Train the finder](docs/REPRODUCE.md#train-the-finder)) it also gets suggestions. Scans stay on your
computer.

## Results

All clicks below are simulated: the simulated doctor knows the expert's outline and clicks on the largest error, at most
five times. An outline is *ready* when its Dice against the expert's outline is at least 0.85. A tumor that is still not
ready after five clicks counts as six.

| Test | Tumors | Ready with no correction click | Ready within five clicks | Average clicks, with suggestion / from an empty scan |
|---|---|---|---|---|
| Adrenal-ACC-Ki67-Seg (another hospital, large tumors) | 52 | 36 | 49 | 0.65 / 1.52 |
| CancerVerse patients kept out of the training, 5 mL or more | 51 | 14 | 41 | 2.45 / 3.02 |
| CancerVerse patients kept out of the training, under 5 mL | 102 | 1 | 12 | 5.62 / 5.68 |

- Of the 36, 29 were ready as the page opened and 7 after a wrong suggestion was unticked. If every untick counts as a
  click, the average is 1.19 instead of 0.65.
- One click takes a median of 1.4 s on the laptop.
- Every tumor model is within 0.51% of the volume of its outline. In the Adrenal-ACC test every patient went the whole
  way, from the suggestion over the clicks to the 3D model.
- The ready outlines are too large: 32 of the 36 are larger than the expert's, and the volume differs by 13% (median).
- The finder found 46 of the 52 Adrenal-ACC tumors; the same network trained only on adrenal and spleen scans found 36.

**Limits.** Small tumors are still hard. No study with doctors has been done yet. A doctor who saw the page
found it simple and useful, but that was an informal look, not a study.

How each number was measured is in [docs/PROGRESS.md](docs/PROGRESS.md); how to run the measurements again is in
[docs/REPRODUCE.md](docs/REPRODUCE.md).

## What is in the repository

| Folder | Content |
|---|---|
| `src/` | the pipeline: organ masks, finder, clicks, 3D models, the server of the review page, the measurements |
| `viewer/` | the review page and a simple 3D viewer |
| `scripts/` | download and conversion of the public data, start of the page, batch run |
| `hpc/` | training and testing of the finder on a GPU server |
| `tests/` | `.venv/bin/python -m pytest tests` |
| `docs/` | how to reproduce the numbers, architecture, progress log, data survey |

Built in this project: the trained finder, the review page and its server, the simulated-click tests and the 3D step that
keeps the volume. Existing tools it uses: [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) (organs),
[nnU-Net](https://github.com/MIC-DKFZ/nnUNet) (training), [nnInteractive](https://github.com/MIC-DKFZ/nnInteractive)
(clicks) and [NiiVue](https://github.com/niivue/niivue) (image viewer).

## Data and licenses

The code is under the MIT License, see [LICENSE](LICENSE). No scans, masks or trained weights are in the repository.

- The screenshot and the released suggestions come from Adrenal-ACC-Ki67-Seg (A. W. Moawad et al., The Cancer Imaging
  Archive, 2023, https://doi.org/10.7937/1FPG-VM46, CC BY 4.0).
- The finder was trained on KiTS23, MSWAL, CancerVerse and the liver task of the Medical Segmentation Decathlon. Several of
  these allow only non-commercial use, and CancerVerse does not allow derived works to be shared.
- The nnInteractive weights are CC BY-NC-SA 4.0.
