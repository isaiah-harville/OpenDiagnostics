# Serving every task

How the demo serves each kind of model the pipeline trains, what people may upload to it,
and what comes back. The HTTP contract is [api.md](api.md); data handling is in
[README.md](README.md#data-handling). Uploads are processed in memory for one request and
never written to disk, stored, or logged (invariant 9 in `AGENTS.md`). Nothing in this
design changes that.

## One rule for preprocessing

The server rebuilds each published run from its own `config.yaml`: the data module, its
`eval_transforms`, and the Lightning module, the same way `opendiagnostics fit` does. An
upload is turned into the sample that data module would have served, then passed through
the run's transforms and the module's own inference method. There is no second copy of any
preprocessing step in `opendiagnostics.serve`; where the training path reads a file, the
server calls the same MONAI reader on bytes in memory.

To make that possible without the dataset on the server, data modules no longer read their
manifests in `__init__`. They read them when the data is first used. `fit` records the
dataset's `DatasetInfo` (classes, channels, dimensions) in `run.json`, and the demo bundle
carries `run.json`, so the server knows the classes of a 3D detector whose manifest it has
never seen. Runs published before this change have no recorded info; for those the server
asks the data module, which works for every classifier published so far.

## Upload formats

The server reads the format from the file's first bytes, never from its name, and refuses
anything not on this list.

| Format | Detected by | Read with | Gives |
|---|---|---|---|
| PNG, JPEG, TIFF | magic bytes | Pillow, through MONAI's `PILReader` | a 2D image |
| One DICOM file | `DICM` at byte 128 | pydicom from `BytesIO`, through MONAI's `PydicomReader` | a 2D image, or a 3D volume for a multi-frame file |
| A DICOM series, zipped | a zip of DICOM files | pydicom per member, stacked by MONAI's `PydicomReader` | a 3D volume with its affine |
| NIfTI-1 or NIfTI-2, `.nii` or `.nii.gz` | header size 348 or 540 | nibabel `from_bytes`, through MONAI's `NibabelReader` | a 3D volume with its affine |
| MetaImage, a `.mhd` and its `.raw` zipped | a zip holding one `.mhd` | our header parser (below); NumPy for the voxels | a 3D volume with its affine |
| NumPy `.npy`, optionally gzipped | `\x93NUMPY` | `numpy.load(allow_pickle=False)` | a 3D array with no geometry |

**MetaImage is parsed by hand.** SimpleITK and ITK read only from file paths, and writing
the upload to a temporary file would break invariant 9. A MetaImage header is a short list
of `key = value` lines; the parser reads `NDims`, `DimSize`, `ElementType`,
`ElementSpacing`, `Offset`, `TransformMatrix`, `ElementByteOrderMSB`, `CompressedData`,
and `ElementDataFile`, refuses anything else it would need to act on (`ElementDataFile =
LIST`, more than one channel, an unknown element type), and builds the same RAS affine
SimpleITK writes to NIfTI in the dataset scripts.

**No new dependency.** pydicom, nibabel, Pillow and MONAI are already dependencies. DICOM
files with a compressed transfer syntax (JPEG 2000, JPEG-LS) need a pixel-data plugin we do
not ship; they get a 422 that says so. Adding `pylibjpeg` would fix that; it is left out
until someone needs it.

**DICOM intensities.** The training pipeline reads DICOM through MONAI's `PydicomReader`,
which applies `RescaleSlope` and `RescaleIntercept` and nothing else: no VOI LUT, no window
from the header, no MONOCHROME1 inversion. The server reads uploads the same way, so a model
sees an uploaded DICOM as it saw its training data. Header tags other than geometry
(orientation, position, spacing) are dropped as the file is read, never returned, and never
appear in error messages.

**`.npy` has no geometry.** It is accepted for the 3D classifiers, which resize every
volume to a cube. Models that resample to millimetres (3D detection, segmentation) refuse a
`.npy` with a 422 that asks for NIfTI, DICOM or MetaImage.

### Limits

Every upload is hostile until parsed. These caps apply before any large allocation:

| Limit | Value | Why |
|---|---|---|
| Request body | 95 MB | Cloudflare refuses bodies over 100 MB; a zipped DICOM series or a `.nii.gz` of a CT is usually 30 to 90 MB |
| 2D image | 8192 px a side and 64 megapixels | mammograms reach about 5000 x 3000; a slide region of 8192 x 8192 is 1024 tiles of 256 px |
| Volume | 1024 voxels a side and 512 x 512 x 768 voxels in all | a CT of 768 slices; about 800 MB as float32 |
| Volume after the run's resampling | the same voxel count | resampling a 5 mm MRI to 1 mm can grow it five times |
| Gzip and zip | inflated with a running count, stopped at the voxel cap or 512 MB | a zip bomb stops after reading what the cap allows |
| Zip members | at most 2048, no absolute paths, no `..`, no symlinks, no encryption | a DICOM series of 2048 slices covers any CT we serve |

Members are read from memory with `zipfile` and a byte budget, and nothing is extracted,
so a hostile member name can never reach the file system.

### Transport

The frontend sends `multipart/form-data` with the model id and one file. A 90 MB CT is
sent as 90 MB, not as 120 MB of base64. LitServe parses the form with Starlette, whose
file parts roll over to a temporary file past `spool_max_size` (1 MB by default); the
server raises that to the body cap so a file part always stays in memory, and a test fails
if any upload is spooled to disk.

## Per task

Times are the CPU budget on the demo pod (4 CPUs). Cloudflare drops any request after
100 s, so no budget can exceed 90 s; the LitServe timeout and the frontend wait are both
90 s. The budgets are checked here with tiny test models only; the published models' real
times must be measured on the pod after deploy.

### ImageClassifier, 2D

- **Accepts** PNG, JPEG, TIFF, one DICOM file.
- **Preprocessing.** For datasets read from files (`CSVImageDataModule`), the upload goes
  through `read_image`'s scaling: MONAI's reader, then min-max to `[0, 1]`, in the config's
  `image_mode`, or the model's channel count when the config names none. For datasets
  stored as fixed-size arrays (MedMNIST, PCam, the smoke data), the upload is converted to
  the model's channels and resized to the dataset's size, as today. Then the run's
  `eval_transforms`.
- **Output.** Class probabilities, the predicted class at the run's validation threshold,
  and an Integrated Gradients map of the top class as a transparent overlay.
- **Budget** 30 s.

### ImageClassifier, 3D

- **Accepts** NIfTI, a DICOM series zip, MetaImage zip, `.npy`.
- **Preprocessing.** Unchanged: slices along the first stored axis, `uint8` divided by
  255, anything else stretched from minimum to maximum, resized to the model's cube. This
  is how the MedMNIST 3D volumes are stored.
- **Output.** Probabilities, and every slice with its attribution overlay.
- **Budget** 30 s.

### ObjectDetector (2D Faster R-CNN: RSNA pneumonia, CBIS-DDSM)

- **Accepts** PNG, JPEG, TIFF, one DICOM file.
- **Preprocessing.** `BoxManifestDataModule` reads files with `read_image`, so the upload
  gets the same MONAI reader and min-max scaling, then the run's `eval_transforms` (`RGB`).
  The detector resizes internally, as in training.
- **Output.** Every box the detector returns, with its class and score, in the pixels of
  the returned image. The page shows boxes scoring 0.5 or more, with a control to show the
  rest.
- **Budget** 30 s.

### VolumeDetector (3D RetinaNet: LUNA16, LIDC-IDRI, Duke breast MRI)

- **Accepts** NIfTI, a DICOM series zip, MetaImage zip. Not `.npy`.
- **Preprocessing.** The data module's own evaluation transform,
  `VolumeDetectionDataModule.transform(train=False)`: reorient to RAS, resample to the
  configured `spacing`, then the configured HU window or the percentile scaling. Then the
  module's own forward pass, sliding window included.
- **Output.** Boxes with scores, in voxels of the resampled grid and in world LPS
  millimetres, plus axial slices for the slice scrubber. A volume of more than 160 slices
  is shown at every n-th slice so the response stays small; boxes are mapped to the shown
  slices.
- **Budget** 90 s. A CT through a sliding window of a ResNet-50 RetinaNet is the slowest
  thing the demo runs, and a whole chest CT may not finish in 90 s on 4 CPUs; it then
  fails with a 504 that says so. A smaller field of view (a cropped NIfTI) finishes sooner.
  Running longer jobs would need an asynchronous submit-and-poll API, which holds each
  result in memory until it is fetched. That changes how long results are kept, so it
  needs the owner's approval under invariant 9 and is not part of this design.

### SegmentationModule (DynUNet on NIfTI: ACDC, MSD, KiTS23, TotalSegmentator, PI-CAI)

- **Accepts** NIfTI, a DICOM series zip, MetaImage zip. Not `.npy`. A multi-channel model
  (MSD brain tumour: four MRI sequences) needs a 4D NIfTI with that many channels.
- **Preprocessing.** The run's `eval_transforms`, with the `label` key allowed to be
  missing (there is no reference), then `SegmentationModule.segment`: MONAI's
  sliding-window inferer with the run's patch size and overlap.
- **Output.** Axial slices of the resampled image with a transparent overlay of the
  predicted classes, a legend, and each class's voxel count and volume in millilitres.
- **Budget** 90 s, with the same limit as 3D detection.

### SlideClassifier (CAMELYON16 and CAMELYON17, attention MIL)

A whole slide is tens of GB and cannot be uploaded. What the demo can do honestly:

- **Accepts** a region of a slide as PNG, JPEG or TIFF, up to 8192 x 8192 pixels, scanned
  at the magnification of the run's tiles (`patch_level` 1 of CAMELYON's 40x scans, about
  0.5 micrometres a pixel). The server cannot check the magnification of a PNG; the page
  says what to upload.
- **Preprocessing.** The run's own extraction: the Otsu tissue mask
  (`ForegroundMask`), `tile_grid` with the run's `patch_size` and `min_tissue`, the run's
  frozen encoder and `encoder_transform`, `pool`, then the MIL head. The encoder's weights
  are published with the run as `encoder.ckpt`, and the server checks their SHA-256
  against the digest the run recorded when it extracted its training features.
- **Output.** The head's probabilities for the region and a heat map of each tile's
  attention weight. Every result says, in the response and on the page: *region-level
  score from a model trained on whole slides; it has not been validated on regions, and a
  negative region says nothing about the rest of the slide.*
- **Budget** 60 s for 1024 tiles of a ResNet-50.

Slide runs have no published example regions yet: their slides are deleted after feature
extraction. Until a run publishes example regions, a slide model's page has uploads only.

## Demo examples

Each published run's `examples/` is what its page offers as demo images.

- **2D models** (classifiers and detectors) rerun on the example's input PNG, as today.
- **3D classifiers** rerun on the example's `.npy` volume, as today.
- **3D detectors and segmentation** publish a figure of one slice, not the volume, which
  would be tens of MB per example. Their demo images return the published figure as the
  result, marked `precomputed` in the response and on the page.

## Memory

One LitServe worker holds every model and handles one request at a time. The largest
request is a 95 MB upload that unpacks to the voxel cap: the upload, its float32 volume
(up to 800 MB), the
resampled volume (up to 800 MB), and the network's activations. The pod's memory limit
covers the models plus about 4 GB for that request; see `k8s/serve.yaml`. A long 3D
request delays requests queued behind it.

- **Measured before 3D tasks:** 12 models use about 3 GB in the worker, a 2D prediction peaks
  near 4.4 GB, and the API process adds about 0.6 GB.
- **Estimated for 3D:** the largest upload is 0.8 GB as float32, each MONAI transform keeps a
  copy of up to that size, and a DynUNet window of 128³ needs 2 to 3 GB of activations, so a
  request adds up to about 6 GB.
- **The memory request stays at 4 GiB.** The Deployment recreates its pod, so a request that
  no node can fit would take the demo down.
- **`MALLOC_ARENA_MAX=2`** keeps freed memory from staying resident in one arena per thread.
- **`OMP_NUM_THREADS`** matches the CPU limit. `ATTRIBUTION_STEPS=8` keeps a 2D prediction
  well under the 90 s limit.
