"""Optional learned-backend dependency and fallback behaviour."""
import builtins

import pytest

from src.sfm import IncrementalSfM


def test_disk_backend_has_actionable_optional_dependency_error(monkeypatch):
    real_import = builtins.__import__

    def blocked_optional_import(name, *args, **kwargs):
        if name in {"torch", "lightglue"}:
            raise ImportError("blocked in core test environment")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_optional_import)
    sfm = IncrementalSfM(detector="disk")

    with pytest.raises(RuntimeError, match="requirements-learned.txt"):
        sfm._init_disk()
