"""Download selected Hugging Face models into the persistent vLLM cache."""
from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path

from huggingface_hub import get_token
from huggingface_hub.utils import validate_repo_id

from . import backend_setup, docker_backend
from .i18n import _

HF_CACHE_MOUNT = "/root/.cache/huggingface"
MODEL_DOWNLOAD_TIMEOUT_SECONDS = 6 * 60 * 60
LogFn = Callable[[str], None]

_DOWNLOAD_SCRIPT = """
import sys
from huggingface_hub import snapshot_download
try:
    snapshot_download(repo_id=sys.argv[1])
except Exception as exc:
    print('Hugging Face download: ' + type(exc).__name__, file=sys.stderr, flush=True)
    raise SystemExit(1)
"""


def huggingface_environment() -> dict[str, str]:
    """Reuse an existing HF_TOKEN or host login without saving it in config."""
    token = get_token()
    return {"HF_TOKEN": token} if token else {}


def pull_selected_models(
    root: Path | str,
    references: list[str],
    *,
    image: str | None = None,
    backend_name: str = "vllm",
    log: LogFn | None = None,
) -> list[str]:
    root = Path(root).resolve()
    log = log or (lambda _message: None)
    models: list[str] = []
    for reference in references:
        reference = str(reference).strip()
        if not reference:
            continue
        path = Path(reference).expanduser()
        resolved = path if path.is_absolute() else root / path
        if resolved.exists():
            continue
        validate_repo_id(reference)
        if reference not in models:
            models.append(reference)
    if not models:
        return []

    state = backend_setup.ensure_backend(backend_name, root, image, log=log)
    selected_image = str(state.get("image") or image or backend_setup.default_image(backend_name))
    volume = str(state.get("volume") or backend_setup.volume_name(backend_name))
    name = f"llmbench-{backend_name}-download-{uuid.uuid4().hex[:12]}"
    failed: list[str] = []
    try:
        docker_backend.run_container(
            name, selected_image, ["-u", "-c", "import time; time.sleep(86400)"],
            gpu=False, volumes={volume: HF_CACHE_MOUNT},
            env={"HF_HOME": HF_CACHE_MOUNT, "HF_HUB_CACHE": HF_CACHE_MOUNT + "/hub"},
            forward_env=huggingface_environment(), extra_args=["--entrypoint", "python3"],
        )
        for index, model in enumerate(models, start=1):
            log(_("Hugging-Face-Modell {index}/{total} herunterladen: {model}").format(
                index=index, total=len(models), model=model,
            ))
            try:
                docker_backend.exec_container_live(
                    name, ["python3", "-u", "-c", _DOWNLOAD_SCRIPT, model],
                    timeout=MODEL_DOWNLOAD_TIMEOUT_SECONDS,
                )
            except RuntimeError:
                failed.append(model)
                log(_("Modell-Download fehlgeschlagen: {model}").format(model=model))
            else:
                log(_("Hugging-Face-Modell im Backend-Cache bereit: {model}").format(model=model))
    finally:
        docker_backend.stop_container(name)
    if failed:
        raise RuntimeError(_(
            "Download fehlgeschlagen fuer: {models}. Pruefe Speicherplatz, Netzwerk und Repository-Zugriff. "
            "Bei geschuetzten Modellen zuerst die Lizenz auf Hugging Face akzeptieren und "
            "HF_TOKEN setzen oder 'hf auth login' ausfuehren."
        ).format(models=", ".join(failed)))
    return models
