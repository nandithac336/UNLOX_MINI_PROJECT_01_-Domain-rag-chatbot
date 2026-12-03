"""Import this FIRST (before langchain). Makes the project start even when Windows blocks `uuid_utils`.

If the real compiled `uuid_utils` loads fine, nothing changes. If it is blocked by an Application Control
policy, we fall back to the pure-Python copy in ./fallbacks (only uuid7 is needed by LangChain).
"""

import logging
import sys
from pathlib import Path

log = logging.getLogger(__name__)


def ensure_uuid_utils() -> str:
    try:
        import uuid_utils.compat  # noqa: F401

        return "native"
    except (ImportError, OSError) as exc:
        for name in [
            module_name
            for module_name in sys.modules
            if module_name == "uuid_utils" or module_name.startswith("uuid_utils.")
        ]:
            del sys.modules[name]
        sys.path.insert(0, str(Path(__file__).resolve().parent / "fallbacks"))
        import importlib

        importlib.invalidate_caches()
        import uuid_utils.compat  # noqa: F401

        log.warning(
            "Native uuid_utils blocked (%s). Using pure-Python fallback.",
            str(exc)[:120],
        )
        return "fallback"


MODE = ensure_uuid_utils()
