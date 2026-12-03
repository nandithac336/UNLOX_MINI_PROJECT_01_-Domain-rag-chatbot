"""Pure-Python fallback for the compiled `uuid_utils` package.

Used ONLY when the real package cannot be loaded (e.g. Windows Smart App Control / Application Control
blocks its DLL: "DLL load failed while importing _uuid_utils"). LangChain/LangSmith only need uuid7().
"""

from .compat import uuid7  # noqa: F401
