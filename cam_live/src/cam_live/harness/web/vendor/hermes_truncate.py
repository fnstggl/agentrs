# Vendored from Hermes Agent (https://github.com/NousResearch/hermes-agent),
# commit 68a579f098e57b22e4b7d768735af81cd8246059, files tools/web_tools_truncate.py (content budget, base64
# images, binary payloads) and tools/file_operations.py (``_MAGIC_SIGNATURES``).
# Copyright (c) 2025 Nous Research. MIT License: see LICENSE.hermes-agent in this directory.
#
# Modifications for CAM Live (2026-12-01):
# * the head+tail window with a read_file footer is not used: CAM stores the whole document and pages through it by
#   character offset (cam_live.harness.web.store); the char-budget constants, the clamp, the base64-image
#   placeholder rewrite and the binary-payload sniffing are kept;
# * the magic-signature table is inlined (from tools/file_operations.py) instead of imported.
"""Content budget helpers for extracted web pages (from Hermes Agent's web_extract)."""

import re
from typing import Any

# Per-page char budget sent to the model by Hermes (CAM's default page size is its own, see web/executor.py).
DEFAULT_EXTRACT_CHAR_LIMIT = 15000
# Ceiling on the stored full text so a multi-MB page can't write unbounded bytes on every extract.
MAX_STORED_TEXT_CHARS = 2_000_000

_CHAR_LIMIT_FLOOR, _CHAR_LIMIT_CEILING = 2000, 500_000


def clamp_char_limit(value: Any, floor: int = _CHAR_LIMIT_FLOOR, ceiling: int = _CHAR_LIMIT_CEILING) -> int:
    """Clamp to [floor, ceiling]; raises TypeError/ValueError for non-numeric input."""
    return max(floor, min(int(value), ceiling))


def convert_base64_images_to_links(text: str) -> str:
    """Replace inline base64 image blobs (token bombs) with ``[IMAGE: alt]`` placeholders: markdown images
    (alt kept), parenthesised blobs, and bare ``data:image/...;base64,`` payloads. Real http(s) markdown
    image links are left untouched."""
    def _md_repl(m: "re.Match[str]") -> str:
        return f"[IMAGE: {alt}]" if (alt := (m.group("alt") or "").strip()) else "[IMAGE]"

    out = re.sub(r"!\[(?P<alt>[^\]]*)\]\(\s*data:image/[^;]+;base64,[A-Za-z0-9+/=\s]+\)", _md_repl, text)
    out = re.sub(r"\(\s*data:image/[^;]+;base64,[A-Za-z0-9+/=\s]+\)", "[IMAGE]", out)
    return re.sub(r"data:image/[^;]+;base64,[A-Za-z0-9+/=]+", "[IMAGE]", out)


_MAGIC_SIGNATURES: tuple = (
    # (prefix bytes, human name) — ordered, first match wins. Longest
    # prefixes for a shared first byte come first.
    (b"\x89PNG\r\n\x1a\n", "PNG image data"),
    (b"\xff\xd8\xff", "JPEG image data"),
    (b"GIF87a", "GIF image data"),
    (b"GIF89a", "GIF image data"),
    (b"RIFF", "RIFF container (WAV/AVI/WebP family)"),
    (b"%PDF-", "PDF document"),
    (b"PK\x03\x04", "ZIP archive (also docx/xlsx/jar/apk)"),
    (b"PK\x05\x06", "ZIP archive (empty)"),
    (b"\x1f\x8b", "gzip compressed data"),
    (b"BZh", "bzip2 compressed data"),
    (b"\xfd7zXZ\x00", "xz compressed data"),
    (b"7z\xbc\xaf\x27\x1c", "7-Zip archive"),
    (b"\x7fELF", "ELF executable"),
    (b"MZ", "Windows PE executable"),
    (b"\xcf\xfa\xed\xfe", "Mach-O executable (64-bit)"),
    (b"\xca\xfe\xba\xbe", "Mach-O universal binary / Java class"),
    (b"SQLite format 3\x00", "SQLite database"),
    (b"OggS", "Ogg container"),
    (b"fLaC", "FLAC audio"),
    (b"ID3", "MP3 audio (ID3 tag)"),
    (b"\x00\x00\x00", "ISO media container (MP4/MOV family)"),  # ftyp at +4
    (b"BM", "BMP image data"),
    (b"II*\x00", "TIFF image data (little-endian)"),
    (b"MM\x00*", "TIFF image data (big-endian)"),
)

_UNAMBIGUOUS_BINARY_KINDS = ("SQLite", "ZIP", "gzip", "bzip2", "xz", "7-Zip", "ELF", "Mach-O", "PNG", "JPEG", "GIF",
                             "TIFF", "FLAC", "Ogg")


def binary_payload_kind(text: str) -> str:
    """Magic-byte type name when a fetched body is a raw binary file, else ``""``. Backends return
    the body as text with NUL bytes dropped, so signatures are compared NUL-stripped on both sides.
    HTML/markdown/JSON never start with one."""
    head = text[:32].encode("latin-1", "ignore").replace(b"\x00", b"")
    for prefix, name in _MAGIC_SIGNATURES:
        sig = prefix.replace(b"\x00", b"")
        if sig and name.startswith(_UNAMBIGUOUS_BINARY_KINDS) and head.startswith(sig):
            return name
    return ""


def identify_binary_bytes(sample: bytes) -> str:
    """Type name of a binary sample (``"unknown binary"`` when no signature matches)."""
    for prefix, name in _MAGIC_SIGNATURES:
        if sample.startswith(prefix):
            if name.startswith("ISO media") and sample[4:8] != b"ftyp":
                continue
            return name
    return "unknown binary"
