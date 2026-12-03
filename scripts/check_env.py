"""Diagnose which compiled libraries your Windows/Python setup can load. Run: python scripts/check_env.py."""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import env_bootstrap  # noqa: E402

print(f"Python {sys.version.split()[0]}  |  uuid_utils mode: {env_bootstrap.MODE}\n")
MODULES = [
    "numpy",
    "pydantic_core",
    "orjson",
    "xxhash",
    "zstandard",
    "pypdf",
    "faiss",
    "torch",
    "sentence_transformers",
    "langchain_core",
    "langchain_text_splitters",
    "langchain_community.vectorstores",
    "langchain_huggingface",
    "streamlit",
]
bad = []
for module_name in MODULES:
    try:
        importlib.import_module(module_name)
        print(f"  OK       {module_name}")
    except ModuleNotFoundError:
        bad.append(module_name)
        print(f"  MISSING  {module_name}  ->  run: pip install -r requirements.txt")
    except Exception as exc:
        bad.append(module_name)
        print(f"  BLOCKED  {module_name}  ->  {type(exc).__name__}: {str(exc)[:110]}")

print(
    "\nAll good - run: streamlit run app.py"
    if not bad
    else f"\n{len(bad)} package(s) failed. MISSING = pip install -r requirements.txt. "
    "BLOCKED with 'Application Control policy' = use Codespaces/Colab "
    "(see README troubleshooting) or ask IT / Windows Security to allow it."
)
