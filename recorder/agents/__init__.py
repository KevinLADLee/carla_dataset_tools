"""Load the CARLA 1.0 navigation package without shadowing the installed carla wheel."""

import json
import os
import sys
from importlib import import_module, metadata
from pathlib import Path
from urllib.parse import unquote, urlsplit


def _python_api():
    default = Path(__file__).resolve().parents[3] / "CARLA_1.0/Carla-1.0-Linux-Shipping"
    api = Path(os.getenv("CARLA_ROOT", default)) / "PythonAPI/carla"
    if (api / "agents/__init__.py").is_file():
        return api
    # The local release wheel stores its original path in direct_url.json.
    try:
        url = urlsplit(
            json.loads(
                metadata.distribution("carla").read_text("direct_url.json") or "{}"
            ).get("url", "")
        )
    except (metadata.PackageNotFoundError, ValueError):
        return None
    if url.scheme == "file" and not url.netloc and url.path.endswith(".whl"):
        api = Path(unquote(url.path)).parent.parent
        if api.name == "carla" and (api / "agents/__init__.py").is_file():
            return api


_api = _python_api()
if _api:
    sys.path.insert(0, str(_api))
try:
    import_module("agents.navigation")
except ModuleNotFoundError as exc:
    raise ImportError(
        "For route planning set CARLA_ROOT or add CARLA 1.0 PythonAPI/carla to PYTHONPATH"
    ) from exc
finally:
    if _api:
        sys.path.remove(str(_api))
