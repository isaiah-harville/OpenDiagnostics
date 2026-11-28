# Model card: lidc-malignancy-r3d18

## Summary
torchvision's R3D-18, pretrained on Kinetics-400 video and fine-tuned to say whether a lung
nodule on chest CT is benign or malignant, from a 64 mm cube around the nodule at 1 mm
voxels. Labels are the LIDC-IDRI readers' malignancy ratings, not pathology. It replaces the
NoduleMNIST3D model in the demo with full-resolution crops and a patient-level split. No run
is published yet, so there are no results to report.

## Intended use
Research only. Not a medical device. Do not use it to diagnose, rule out, or follow up a
nodule in anyone. It does not find nodules; someone has to give it the nodule's center.

## Input
One `.npy` array (or a NIfTI file with the same voxels), `uint8`, shaped `(64, 64, 64)`:

- a 64 mm cube centered on the nodule, at 1 mm voxels in all three directions;
- axes in the order (z, y, x) of the patient's LPS frame: the first index runs foot to head,
  the second front to back, the third the patient's right to left;
- intensities in Hounsfield units windowed from -1000 to 400 and scaled to 0 to 255, so
  -1000 HU and below is 0 and 400 HU and above is 255. Outside the scan is 0.

The demo divides a `uint8` volume by 255, as in training. Any other type is stretched from
its minimum to its maximum, which does not match training, so upload `uint8`. To make a
crop from your own CT (any format SimpleITK reads) and a nodule center in world LPS mm:

```bash
uv run scripts/datasets/lidc_malignancy.py crop scan.nii.gz --center X Y Z --out nodule.npy
```

## Data
- LIDC-IDRI (Armato et al., Medical Physics 38(2), 2011, doi:10.1118/1.3528204; data
  doi:10.7937/K9/TCIA.2015.LO9QL9SX), CC BY 3.0, open on TCIA without an account. Weights,
  predictions and example crops may be published with attribution.
- Scans: the 888 LUNA16 scans (LIDC-IDRI scans with slices of 2.5 mm or less), as
  `scripts/datasets/luna16.py` writes them.
- Readers' marks and ratings: the database bundled with pylidc 0.2.3, built from LIDC-IDRI's
  XML. pylidc clusters the four readers' marks of nodules of 3 mm or more into nodules.
- Labels: the protocol of Al-Shabi et al. (arXiv 2012.14117). A nodule marked by fewer than
  three readers is dropped. The median of its readers' ratings (1 to 5) below 3 is benign,
  above 3 malignant, and exactly 3 is dropped.
- Counts, estimated from pylidc's database before any scan was read: 751 nodules (388
  benign, 363 malignant) from 463 patients on the scans with slices of 2.5 mm or less, and
  879 (449, 430) from 535 patients on all of LIDC-IDRI. The build prints the real count.
- Split: random by patient, 70/15/15, stratified on label. `setup()` checks that no patient
  is in two splits.
- `scripts/datasets/lidc_malignancy.py build` checks every nodule center against LUNA16's
  `annotations.csv` and stops if fewer than 80% lie on a LUNA16 nodule.

## Training
Config: `config.yaml`, the `synapsemnist3d-r3d18` recipe: the one-channel cube is repeated to
three channels and normalized with Kinetics-400 statistics, depth playing time. Random
affine (rotation up to 10 degrees, scale 10%, shift 4 voxels) and flips on all three axes;
AdamW at 1e-3, cosine schedule, bf16, EMA weights, batch 16, 100 epochs; the checkpoint
with the best validation AUROC is kept. Test-time augmentation averages each cube with its
left-right flip. Commit, hardware, and
training time: from the run's `run.json`.

## Results
None yet. Test split, best-validation checkpoint, 95% patient-level bootstrap intervals
from the run's `metrics.json` go here once a run is published. Published results under
other protocols are in `baselines.yaml`; none is directly comparable.

| Metric | Value | 95% CI |
|---|---|---|

## Limitations and biases
Malignancy ratings are readers' judgements without pathology, and readers saw each other's
marks in the second read. Dropping median-3 nodules removes the hardest cases, so the task
is easier than practice. The test split holds about 110 nodules, so the interval is wide.
All scans are from LIDC-IDRI's seven academic sites; the model has not seen other scanners
or populations. The crop window assumes the center is right; an off-center or wrongly
oriented upload gets a meaningless answer.

## Reproduce
```bash
uv run scripts/datasets/luna16.py
uv run scripts/datasets/lidc_malignancy.py build
uv run opendiagnostics fit -c models/lidc-malignancy-r3d18/config.yaml
```
