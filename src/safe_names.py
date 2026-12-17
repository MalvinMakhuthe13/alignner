"""
Short, safe file names for what Alignner writes and hands back.

Videos saved from the web often have names of 150 characters or more
("YTSave.to_YouTube_Media_<id>_Let-s-drive-across-Namibia-in-the-2026-...").
Alignner used to build every clip, frame and folder name from the whole name, so a
section clip ended up near 300 characters deep inside its zip. Windows' built-in zip
opener stops at 260 characters for the whole path, so it called the zip "invalid"
even though the clip inside played fine.

short_stem() keeps the start of the name (so you still know which video it was),
drops characters Windows or a zip can trip on, and adds a short code made from the
whole name so two long names that start the same still come out different.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

STEM_LIMIT = 40          # characters, the most a name built from a video name may take
WINDOWS_PATH_LIMIT = 260

# a download site's name at the front, e.g. "YTSave.to_", "y2mate.com - ", "SaveFrom.net-"
_SITE = re.compile(r"^[A-Za-z0-9-]+\.(?:to|com|net|org|io|app|cc|is|me|co)(?:[\s_\-]+)", re.IGNORECASE)


def short_stem(name: str, limit: int = STEM_LIMIT) -> str:
    """A file name's stem (no folder, no extension), made short and safe.

    A short, plain stem comes back unchanged, and the result is never longer than
    ``limit``, so a file saved under the result plus its extension gives the same
    stem again."""
    stem = Path(str(name)).stem
    s = re.sub(r"[^\w.\-]+", "_", stem, flags=re.UNICODE)
    s = re.sub(r"_{2,}", "_", s).strip("._- ")
    if len(s) > limit:
        rest = _SITE.sub("", s)
        if rest:
            s = rest
    if not s:
        return "video"
    if len(s) <= limit:
        return s
    code = hashlib.sha1(stem.encode("utf-8")).hexdigest()[:6]
    keep = limit - len(code) - 1
    cut = s[:keep]
    edge = max(cut.rfind("_"), cut.rfind("-"), cut.rfind("."))
    if edge >= keep // 2:                         # end on a word break when one is near
        cut = cut[:edge]
    return f"{cut.rstrip('._- ')}_{code}"
