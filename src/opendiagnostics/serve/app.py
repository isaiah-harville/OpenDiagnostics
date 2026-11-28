"""The inference API, served by LitServe. The contract is deploy/api.md.

One ``LitAPI`` at ``POST /predict`` runs every model, in a LitServe worker process that loads
them once. The API process answers the model listing and demo images from each run's files.

An upload arrives as ``multipart/form-data``. LitServe's size limit refuses a body over the
cap while it streams in, and Starlette keeps file parts in memory up to ``spool_max_size``,
which is raised to the cap so no part rolls over to a temporary file. The worker reads the
upload from memory (``uploads.read_upload``), and nothing writes, stores or logs it. Every
response carries ``Cache-Control: no-store``.
"""

# No `from __future__ import annotations` here: LitServe builds the /predict endpoint from
# decode_request's type hint at runtime, and FastAPI cannot resolve a string annotation.
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import litserve as ls
import numpy as np
from fastapi import HTTPException, Request
from fastapi.responses import FileResponse
from PIL import Image
from starlette.formparsers import MultiPartParser

from opendiagnostics.serve.catalog import rank
from opendiagnostics.serve.models import (
    DemoImage,
    Listing,
    NotServableError,
    ServedModel,
    load_listing,
    load_models,
)
from opendiagnostics.serve.predict import predict
from opendiagnostics.serve.uploads import MAX_UPLOAD_BYTES, Raster, Upload, UploadError, read_upload

log = logging.getLogger("opendiagnostics.serve")

# The multipart boundary and the model field add a few hundred bytes to the file.
MAX_BODY_BYTES = MAX_UPLOAD_BYTES + 64 * 1024
# The slowest request, a CT through a 3D detector or segmenter, is budgeted at 240 s.
TIMEOUT_SECONDS = 300
MultiPartParser.spool_max_size = MAX_BODY_BYTES

Input = Upload | np.ndarray | DemoImage


def describe(folders: list[Path]) -> dict[str, Listing]:
    """Each model's listing, from its run files. The API process loads no weights: only the
    worker keeps models in memory."""
    listings = []
    for folder in folders:
        try:
            listings.append(load_listing(folder))
        except NotServableError as reason:
            log.info("not serving %s: %s", folder.parent.name, reason)
        except Exception:
            log.exception("could not list %s/%s", folder.parent.name, folder.name)
    ids = sorted((listing.description["id"] for listing in listings), key=rank)
    by_id = {listing.description["id"]: listing for listing in listings}
    return {model_id: by_id[model_id] for model_id in ids}


def _bytes(file: Any) -> bytes:
    if isinstance(file, str) or not hasattr(file, "file"):
        raise HTTPException(422, "file must be an uploaded file")
    return file.file.read(MAX_UPLOAD_BYTES + 1)


def _demo(model: ServedModel, sample_id: str) -> tuple[Input, str]:
    demo = model.demos.get(sample_id)
    if demo is None:
        raise HTTPException(404, f"no demo image {sample_id!r} for {model.id}")
    if demo.figure is not None:
        return demo, demo.truth
    if demo.volume is not None:
        return np.load(demo.volume, allow_pickle=False)[0], demo.truth
    with Image.open(demo.path) as image:
        image.load()
        return Raster(image.copy()), demo.truth


class InferenceAPI(ls.LitAPI):
    """Every published model behind one endpoint; the request names the model."""

    def __init__(self, folders: list[Path], cache: Path, attribution_steps: int) -> None:
        super().__init__(api_path="/predict")
        self.folders, self.cache, self.attribution_steps = folders, cache, attribution_steps
        self.models: dict[str, ServedModel] = {}

    def setup(self, device: str) -> None:
        self.models = load_models(self.folders, self.cache)

    def decode_request(
        self, request: Request, **kwargs: Any
    ) -> tuple[ServedModel, Input, str | None]:
        fields: Mapping[str, Any] = request
        unknown = set(fields) - {"model", "sample_id", "file"}
        if unknown:
            raise HTTPException(422, f"unknown fields {sorted(unknown)}")
        model_id, sample_id, file = (fields.get(k) for k in ("model", "sample_id", "file"))
        if not isinstance(model_id, str):
            raise HTTPException(422, "name the model in the model field")
        if (sample_id is None) == (file is None):
            raise HTTPException(422, "send exactly one of sample_id (a demo image) or file")
        model = self.models.get(model_id)
        if model is None:
            raise HTTPException(404, f"no model {model_id!r}")
        if sample_id is not None:
            return (model, *_demo(model, str(sample_id)))
        try:
            return model, read_upload(_bytes(file)), None
        except UploadError as error:
            raise HTTPException(error.status, str(error)) from None

    def predict(self, x: tuple[ServedModel, Input, str | None], **kwargs: Any) -> dict[str, Any]:
        model, upload, truth = x
        try:
            return predict(model, upload, truth, self.attribution_steps)
        except UploadError as error:
            raise HTTPException(error.status, str(error)) from None

    def encode_response(self, output: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        return output


def create_server(
    listings: Mapping[str, Listing], api: InferenceAPI, workers: int = 1
) -> ls.LitServer:
    server = ls.LitServer(
        api,
        accelerator="cpu",
        workers_per_device=workers,
        timeout=TIMEOUT_SECONDS,
        max_payload_size=MAX_BODY_BYTES,
        disable_openapi_url=True,
    )
    app = server.app

    def listing_for(model_id: str) -> Listing:
        listing = listings.get(model_id)
        if listing is None:
            raise HTTPException(404, f"no model {model_id!r}")
        return listing

    def demo_for(model_id: str, sample_id: str) -> DemoImage:
        demo = listing_for(model_id).demos.get(sample_id)
        if demo is None:
            raise HTTPException(404, f"no demo image {sample_id!r} for {model_id}")
        return demo

    @app.get("/models")
    def list_models() -> list[dict[str, Any]]:
        return [listing.description for listing in listings.values()]

    @app.get("/models/{model_id}/demo")
    def demos(model_id: str) -> list[dict[str, Any]]:
        return [
            {
                "sample_id": d.sample_id,
                "truth": d.truth,
                "image_url": f"/models/{model_id}/demo/{d.sample_id}.png",
                "precomputed": d.figure is not None,
            }
            for d in listing_for(model_id).demos.values()
        ]

    @app.get("/models/{model_id}/demo/{sample_id}.png")
    def demo_image(model_id: str, sample_id: str) -> FileResponse:
        return FileResponse(demo_for(model_id, sample_id).path, media_type="image/png")

    @app.middleware("http")
    async def no_store(request: Request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    return server
