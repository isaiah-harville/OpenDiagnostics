"""The demo inference service: ``opendiagnostics-serve``, built on LitServe.

It serves whatever ``catalog.json`` in the weights bucket names. At startup it downloads the
cataloged runs into ``WEIGHTS_CACHE`` and starts a LitServe server with one worker that
holds every model. Every ``REFRESH_SECONDS`` it checks the catalog again; when it changes,
it downloads the new runs and exits so its supervisor (Kubernetes) restarts it on the new
set. It starts and answers with no models when nothing is published yet. Its settings are in
``serve.settings``.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
from pathlib import Path

from opendiagnostics.serve.settings import Settings, load_settings
from opendiagnostics.serve.weights import Catalog, CatalogError, http_open, read_catalog

log = logging.getLogger("opendiagnostics.serve")


def _synced(cache: Path, base_url: str) -> list[Path] | None:
    from opendiagnostics.serve.weights import sync

    try:
        return sync(cache, base_url)
    except CatalogError:
        log.exception("reading the weights bucket failed")
        return None


def watch(settings: Settings, served: Catalog, stop: threading.Event) -> None:
    """Exit the process once the catalog changes, after downloading what it names."""
    cache, base_url = settings.weights_cache, str(settings.weights_base_url)
    while not stop.wait(settings.refresh_seconds):
        try:
            catalog = read_catalog(base_url.rstrip("/"), http_open)
            ready = catalog != served and _synced(cache, base_url) is not None
        except Exception:
            log.exception("checking the weights bucket failed")
            continue
        if ready:
            log.info("the catalog changed; restarting to serve %d models", len(catalog.models))
            os.kill(os.getpid(), signal.SIGTERM)
            return


def main() -> None:
    from opendiagnostics.serve.app import InferenceAPI, create_server, describe
    from opendiagnostics.serve.weights import prune

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    settings = load_settings()
    cache, base_url = settings.weights_cache, str(settings.weights_base_url)
    try:
        served = read_catalog(base_url.rstrip("/"), http_open)
    except CatalogError:
        log.exception("reading the weights bucket failed")
        served = Catalog(models={})
    folders = _synced(cache, base_url) or []
    prune(cache, folders)
    listings = describe(folders)
    log.info("serving %d models", len(listings))
    api = InferenceAPI(folders, cache, settings.attribution_steps)
    server = create_server(listings, api, settings.workers)
    stop = threading.Event()
    if settings.refresh_seconds:
        threading.Thread(target=watch, args=(settings, served, stop), daemon=True).start()
    host, port = settings.host_port
    server.run(host=host, port=port, generate_client_file=False, access_log=False)
    stop.set()
