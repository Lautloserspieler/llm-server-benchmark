"""Installation und restlose Deinstallation der Container-Backends.

Duenne Orchestrierungsschicht ueber ``docker_backend.py`` - im Geiste analog zu
``llama_cpp_setup.py``, nur dass die "Installation" hier aus einem Image-Pull
besteht statt aus Download/Build von Binaries.

Neue Backends brauchen nur einen weiteren Eintrag in ``BACKEND_IMAGES``/
``BACKEND_CONTAINERS``/``BACKEND_VOLUMES``, keine Aenderung an der Logik.
Backends in der Vorschau (``PREVIEW_*``, aktuell SGLang) lassen sich bereits
installieren und entfernen, sind aber noch nicht waehlbar: ``SUPPORTED_BACKENDS``
(CLI-Auswahl, interaktive Auswahl, ``doctor``) enthaelt sie bewusst nicht.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import docker_backend
from .i18n import _
from .utils import write_text_atomic

LogFn = Callable[[str], None]

DEFAULT_VLLM_IMAGE = "vllm/vllm-openai:v0.32.0@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34"
DEFAULT_OLLAMA_IMAGE = "ollama/ollama:0.40.13@sha256:b2f0122c476bc9fe7ce679d8bb4bd555351e25e2554eefb156f61cb0a89cf429"
# Manifest-Liste (linux/amd64 + linux/arm64) von lmsysorg/sglang v1.0.0, Stand 2026-12-01.
DEFAULT_SGLANG_IMAGE = "lmsysorg/sglang:v1.0.0@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97"

# Standard-Image je Backend. Ueber ToolsConfig bzw. --image uebersteuerbar.
BACKEND_IMAGES: dict[str, str] = {
    "vllm": DEFAULT_VLLM_IMAGE,
    "ollama": DEFAULT_OLLAMA_IMAGE,
}

# Container-Name je Backend. Fest vergeben, damit `uninstall-backend` auch nach
# einem Absturz von llmbench noch aufraeumen kann.
BACKEND_CONTAINERS: dict[str, str] = {
    "vllm": "llmbench-vllm",
    "ollama": "llmbench-ollama",
}

# Benanntes Volume fuer heruntergeladene Modell-Gewichte / HF-Cache.
# Wird nur bei --purge-models entfernt: ein unangekuendigtes Loeschen mehrerer
# Gigabyte waere gegen die sonstige Praxis dieses Projekts.
BACKEND_VOLUMES: dict[str, str] = {
    "vllm": "llmbench-vllm-cache",
    "ollama": "llmbench-ollama-cache",
}

SUPPORTED_BACKENDS = tuple(sorted(BACKEND_IMAGES))

# Vorschau-Backends: Installieren/Entfernen funktioniert, Auswahl noch nicht.
# Beim Beta-Release wandern die Eintraege in die Tabellen oben.
PREVIEW_BACKEND_IMAGES: dict[str, str] = {"sglang": DEFAULT_SGLANG_IMAGE}
PREVIEW_BACKEND_CONTAINERS: dict[str, str] = {"sglang": "llmbench-sglang"}
PREVIEW_BACKEND_VOLUMES: dict[str, str] = {"sglang": "llmbench-sglang-cache"}

_ALL_IMAGES = {**BACKEND_IMAGES, **PREVIEW_BACKEND_IMAGES}
_ALL_CONTAINERS = {**BACKEND_CONTAINERS, **PREVIEW_BACKEND_CONTAINERS}
_ALL_VOLUMES = {**BACKEND_VOLUMES, **PREVIEW_BACKEND_VOLUMES}


def _noop(_msg: str) -> None:
    return None


def _check_name(name: str) -> str:
    if name not in _ALL_IMAGES:
        raise ValueError(
            _("Unbekanntes Backend: {name}. Erlaubt: {allowed}").format(
                name=repr(name), allowed=", ".join(SUPPORTED_BACKENDS)
            )
        )
    return name


def default_image(name: str) -> str:
    return _ALL_IMAGES[_check_name(name)]


def image_tag(image: str) -> str:
    """Tag aus einer Image-Referenz, auch wenn ein Digest angehaengt ist."""
    reference = image.split("@", 1)[0]
    last = reference.rsplit("/", 1)[-1]
    return last.rsplit(":", 1)[-1] if ":" in last else "latest"


def container_name(name: str) -> str:
    return _ALL_CONTAINERS[_check_name(name)]


def volume_name(name: str) -> str:
    return _ALL_VOLUMES[_check_name(name)]


def state_dir(name: str, root: Path | str) -> Path:
    return Path(root) / ".runtime" / _check_name(name)


def state_file(name: str, root: Path | str) -> Path:
    return state_dir(name, root) / ".install-state.json"


def read_state(name: str, root: Path | str) -> dict[str, Any] | None:
    """Installationszustand, oder None wenn das Backend nicht installiert ist."""
    path = state_file(name, root)
    if not path.exists():
        return None
    try:
        # utf-8-sig, gleiche Begruendung wie bei .llama-build.json.
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def is_installed(name: str, root: Path | str) -> bool:
    return read_state(name, root) is not None


def ensure_backend(
    name: str,
    root: Path | str,
    image: str | None = None,
    log: LogFn | None = None,
) -> dict[str, Any]:
    """Sorgt dafuer, dass das Image des Backends lokal bereitliegt.

    Schreibt denselben Zustandsdatei-Stil wie ``llama_cpp_setup.py``
    (`.llama-build.json`), nur unter `.runtime/<backend>/.install-state.json`.
    """
    log = log or _noop
    _check_name(name)
    root = Path(root)
    image = image or default_image(name)

    existing = read_state(name, root)
    if existing and existing.get("image") == image and docker_backend.image_exists(image):
        log(_("Backend '{name}' ist bereits installiert: {image}").format(name=name, image=image))
        return existing

    if not docker_backend.docker_available():
        raise RuntimeError(
            _(
                "Backend '{name}' braucht einen erreichbaren Docker-Daemon. "
                "Pruefe, ob Docker laeuft (Linux: `systemctl status docker`, "
                "Windows/macOS: Docker Desktop starten)."
            ).format(name=name)
        )

    docker_backend.pull_image(image, log=log)

    state: dict[str, Any] = {
        "backend": name,
        "image": image,
        "tag": image_tag(image),
        "digest": docker_backend.image_digest(image),
        "container": container_name(name),
        "volume": volume_name(name),
        "installed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    # Atomic: an interrupted setup must never leave a half-written state file
    # that would hide (or fake) an installed backend on the next start.
    write_text_atomic(state_file(name, root), json.dumps(state, indent=2, ensure_ascii=False))
    log(_("Backend '{name}' wurde installiert: {image}").format(name=name, image=image))
    return state


def describe_backend_removal(
    name: str,
    root: Path | str,
    purge_models: bool = False,
) -> dict[str, Any]:
    """Was `remove_backend` loeschen wuerde - fuer die Rueckfrage vor dem Loeschen."""
    _check_name(name)
    root = Path(root)
    state = read_state(name, root)
    image = (state or {}).get("image") or default_image(name)
    return {
        "backend": name,
        "installed": state is not None,
        "image": image,
        "container": container_name(name),
        "volume": volume_name(name) if purge_models else None,
        "volume_kept": None if purge_models else volume_name(name),
        "state_file": str(state_file(name, root)),
        "purge_models": bool(purge_models),
    }


def remove_backend(
    name: str,
    root: Path | str,
    purge_models: bool = False,
    log: LogFn | None = None,
) -> None:
    """Entfernt Container, Image, (optional) Volume und die Zustandsdatei.

    Muss auch dann sauber durchlaufen, wenn nichts installiert ist oder gar kein
    Docker verfuegbar ist - `uninstall` darf nie der Schritt sein, der scheitert.
    """
    log = log or _noop
    _check_name(name)
    root = Path(root)
    state = read_state(name, root)
    image = (state or {}).get("image") or default_image(name)
    container = (state or {}).get("container") or container_name(name)
    volume = (state or {}).get("volume") or volume_name(name)

    if docker_backend.docker_available():
        docker_backend.stop_container(container, log=log)
        docker_backend.remove_image(image, log=log)
        if purge_models:
            docker_backend.remove_volume(volume, log=log)
        else:
            log(
                _(
                    "Volume '{volume}' bleibt erhalten (heruntergeladene Modell-Gewichte). "
                    "Mit --purge-models wird es ebenfalls entfernt."
                ).format(volume=volume)
            )
    else:
        log(
            _(
                "Docker ist nicht erreichbar - Container, Image und Volume koennen nicht "
                "entfernt werden. Es wird nur die lokale Zustandsdatei bereinigt."
            )
        )

    path = state_file(name, root)
    if path.exists():
        path.unlink()
        log(_("Zustandsdatei entfernt: {path}").format(path=path))

    directory = state_dir(name, root)
    if directory.is_dir() and not any(directory.iterdir()):
        directory.rmdir()

    if state is None:
        log(_("Backend '{name}' war nicht installiert - es gab nichts zu entfernen.").format(name=name))
    else:
        log(_("Backend '{name}' wurde vollstaendig entfernt.").format(name=name))
