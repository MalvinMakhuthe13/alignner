"""The versions of the libraries Alignner runs on, in one line.

The same photos can line up differently with another OpenCV (its matching and
RANSAC change between releases), so the app shows this line and every Alignment
log starts with it."""
import platform


def library_versions() -> str:
    parts = []
    try:
        import cv2
        parts.append(f"OpenCV {cv2.__version__}")
    except Exception:                    # noqa: BLE001 - a missing library is shown, not raised
        parts.append("OpenCV missing")
    for name, label in (("numpy", "NumPy"), ("scipy", "SciPy")):
        try:
            parts.append(f"{label} {__import__(name).__version__}")
        except Exception:                # noqa: BLE001
            parts.append(f"{label} missing")
    parts.append(f"Python {platform.python_version()}")
    return " · ".join(parts)
