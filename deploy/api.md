# Demo API

The contract between the demo frontend (`web/`) and the inference service
(`opendiagnostics.serve`, built on LitServe). All responses are JSON unless stated. The
service runs on CPU and holds no state: uploads are processed in memory and never stored or
logged, and every response carries `Cache-Control: no-store`. How each task is served, and
why, is in [serving.md](serving.md).

## `GET /health`

LitServe's health check: `200 ok` once its worker has loaded every model, `503` before.

## `GET /models`

One entry per servable model, in display order:

```json
[
  {
    "id": "kermany-cxr-convnext",
    "task": "classification",
    "scan_type": "Pediatric chest X-ray",
    "modality": "X-ray",
    "category": "X-ray and mammography",
    "question": "Pneumonia or normal?",
    "label_mode": "binary",
    "classes": ["normal", "pneumonia"],
    "input": {"channels": 1, "size": 448, "dims": 2},
    "accepts": {"formats": ["PNG", "JPEG", "TIFF", "DICOM"], "max_bytes": 99614720, "note": null},
    "dataset": "CSVImageDataModule",
    "license": "CC BY 4.0",
    "citation": "Kermany DS, Goldbaum M, Cai W, et al. ...",
    "run_id": "20261127-031500-abcd1234",
    "test_auroc": {"value": 0.97, "lower": 0.96, "upper": 0.98},
    "test_metric": {"name": "auroc", "value": 0.97, "lower": 0.96, "upper": 0.98},
    "test_metrics": {
      "auroc": {"value": 0.97, "lower": 0.96, "upper": 0.98},
      "accuracy": {"value": 0.92, "lower": 0.90, "upper": 0.94}
    },
    "demo_count": 8,
    "weights": {"url": "https://diagnostics.harville.dev/opendiagnostics-weights/...", "bytes": 200123456, "sha256": "9f2c..."}
  }
]
```

- `task` is `classification`, `detection`, `segmentation` or `slide`.
- `label_mode` is the dataset's: `binary`, `multiclass` or `multilabel` for classifiers and
  slides, `detection` or `segmentation` otherwise. `classes` lists the classes in output
  order; for segmentation the first is the background.
- `accepts` names the upload formats the model reads, the size cap, and a note when the
  upload needs something the format cannot show (a slide region's magnification, a
  multi-channel MRI).
- `test_metric` is the run's headline test metric with its bootstrap interval: AUROC for
  classifiers, `map_50` for 2D detectors, `cpm` for 3D detectors, `dice` for segmentation.
  `test_auroc` is the same for classifiers and `null` otherwise. Either is `null` when the
  run has no test metrics.
- `test_metrics` holds every whole-test-set metric in the run's `metrics.json` with a finite
  bootstrap interval, by its name there (`auroc`, `accuracy`, `balanced_accuracy`, `dice`, and
  so on). Per-class metrics are left out. The site's Papers page compares these with
  published results.
- Models come sorted by `category`, the group of imaging types the site lists them under.
- `weights` is the public download of the served checkpoint.

## `GET /models/{id}/demo`

Curated test images from the open dataset, with ground truth:

```json
[{"sample_id": "01", "truth": "pneumonia", "image_url": "/models/kermany-cxr-convnext/demo/01.png", "precomputed": false}]
```

`precomputed` is true for 3D detection and segmentation, whose demos return the published
figure instead of rerunning the model.

## `GET /models/{id}/demo/{sample_id}.png`

The demo image as `image/png`.

## `POST /predict`

Runs a model on one demo sample or one upload.

- **A demo sample:** a JSON body, `{"model": "kermany-cxr-convnext", "sample_id": "01"}`.
- **An upload:** `multipart/form-data` with a `model` field and one `file` part holding the
  file's bytes. The file name is ignored; the format is read from the file's first bytes.

Formats: PNG, JPEG, TIFF, one DICOM file, a DICOM series as a `.zip`, NIfTI-1 or NIfTI-2
(`.nii`, `.nii.gz`), a MetaImage `.mhd` with its `.raw` as a `.zip`, and `.npy` (optionally
gzipped). Each model takes the subset in its `accepts.formats`.

Limits: the file is at most 95 MB (the form adds up to 64 KB), because Cloudflare refuses
bodies over 100 MB. 2D images are at most 8192
pixels a side and 64 megapixels. Volumes are at most 1024 voxels a side and 201,326,592
voxels (512 x 512 x 768), before and after the model's resampling. Gzip and zip contents
may unpack to at most 512 MB, and a zip holds at most 2048 files, none with an absolute
path, `..`, a symbolic link, or encryption. A slide region may hold at most 1024 tissue
tiles.

Errors:

| Status | When |
|---|---|
| 404 | unknown model id or sample id |
| 413 | a body, file, image, volume, zip or region over its limit |
| 415 | not one of the formats above |
| 422 | missing, extra or unknown fields; a file the model does not read (a volume for a 2D model, a `.npy` for a model that resamples to millimetres, the wrong channel count); a file that could not be decoded. The detail says which. |
| 504 | the request waited or ran longer than 90 s |

## `Prediction`

```json
{
  "model": "kermany-cxr-convnext",
  "task": "classification",
  "image": {"input_png": "data:image/png;base64,...", "overlay_png": "data:image/png;base64,...", "width": 448, "height": 448},
  "slices": null,
  "classification": {
    "label_mode": "binary",
    "probabilities": [{"class": "pneumonia", "probability": 0.92}, {"class": "normal", "probability": 0.08}],
    "predicted": ["pneumonia"],
    "threshold": 0.41
  },
  "boxes": null,
  "segments": null,
  "precomputed": false,
  "notes": [],
  "truth": "pneumonia",
  "disclaimer": "Research model, not a medical device. ...",
  "latency_ms": 840
}
```

- `image` is the input as the model saw it, `width` x `height` pixels, and `overlay_png` a
  transparent layer of the same size drawn on top: the Integrated Gradients map of the top
  class for classifiers, the predicted classes for segmentation, tile attention for slides,
  and `null` for detection (the page draws the boxes). For a volume it is the slice shown
  first.
- `slices` is `null` for 2D inputs. For a volume it holds `input`, one PNG per shown slice,
  and `overlay`, one layer per slice or `null`; segmentation adds `start`, the slice with
  the most predicted voxels. 3D classifiers show every slice along the first stored axis;
  3D detection and segmentation show axial slices, anterior up, at most 160 of them, at
  most 256 pixels a side.
- `classification` is set for classifiers and slides. `probabilities` lists every class,
  highest first. `predicted` is the class at or above `threshold` (binary, fitted on
  validation data), the top class (multiclass), or every label at or above 0.5
  (multilabel).
- `boxes` is set for detection: up to 100 boxes, highest score first, each with `label`,
  `score`, and `x1, y1, x2, y2` in the pixels of `image`. 3D boxes add `first_slice` and
  `last_slice` (indices into `slices.input`) and `world_mm`, the box in world LPS
  millimetres as `x1, y1, z1, x2, y2, z2`.
- `segments` is set for segmentation: each predicted class with its `color` in the
  overlay, `voxels` and `volume_ml` on the resampled grid.
- `precomputed` is true when a demo returned its published figure, and `notes` holds what
  the page must show beside the result, such as a slide's region-level caveat.
- `truth` is set for demo samples and `null` for uploads.
