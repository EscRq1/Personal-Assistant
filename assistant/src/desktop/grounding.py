"""Optional local label extraction. Keep all geometry in native screen pixels."""

import io
import json
import os
import shutil
import subprocess
from pathlib import Path

# Module policy and limits (preserve defaults unless intentionally tuning).
OCR_TIMEOUT_SECONDS = 1.8
OCR_MIN_CONFIDENCE = 65
ACCESSIBILITY_TIMEOUT_SECONDS = 0.75
MIN_TARGET_SIZE = 3
TARGET_DUPLICATE_OVERLAP = 0.8
MAX_GROUNDING_TARGETS = 500


def clean(value):
    return " ".join(value.split())[:80]


def ocr(image, lang):
    # Sparse text mode, one target per word. Never write screen contents to disk.
    data = io.BytesIO()
    image.convert("L").save(data, "PPM")
    out = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", lang, "--psm", "11", "tsv"],
        input=data.getvalue(),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "OMP_THREAD_LIMIT": "2"},
        timeout=OCR_TIMEOUT_SECONDS,
        check=True,
    )
    rows = []
    for line in out.stdout.decode("utf8", "replace").splitlines()[1:]:
        fields = line.split("\t", 11)
        if len(fields) != 12 or fields[0] != "5" or float(fields[10]) < OCR_MIN_CONFIDENCE:
            continue
        word = clean(fields[11])
        if word and any(c.isalnum() for c in word):
            rows.append([*map(int, fields[6:10]), "word", word, []])
    return rows


def atspi(window):
    result = subprocess.run(
        ["/usr/bin/python3", "-I", str(Path(__file__).with_name("atspi_probe.py"))],
        input=json.dumps([window.pid, window.title]).encode(),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=ACCESSIBILITY_TIMEOUT_SECONDS,
        check=True,
    )
    return json.loads(result.stdout)


def visible(rows, box):
    left, top, right, bottom = box
    result = []
    for x, y, w, h, role, name, states in rows:
        if w < MIN_TARGET_SIZE or h < MIN_TARGET_SIZE or not (left <= x + w // 2 < right and top <= y + h // 2 < bottom):
            continue
        result.append((x + w // 2, y + h // 2, role, clean(name), states, (x, y, x + w, y + h)))
    return result


def discover(settings, image, box, window, is_crop):
    """Return native hit points. OCR on crops is derived from the original pixels."""
    mode = settings.grounding
    notes = []
    targets = []
    if mode in ("auto", "atspi"):
        targets = visible(window.controls, box)
        notes.append(window.source)
    if mode == "ocr" or (mode == "auto" and (not targets or is_crop)):
        if not shutil.which("tesseract"):
            notes.append("ocr missing")
        else:
            try:
                words = ocr(image, settings.ocr_lang)
                notes.append("ocr")
                for x, y, role, name, states, bounds in visible(words, (0, 0, *image.size)):
                    targets.append(
                        (
                            x + box[0],
                            y + box[1],
                            role,
                            name,
                            states,
                            tuple(v + box[i % 2] for i, v in enumerate(bounds)),
                        )
                    )
            except (OSError, ValueError, subprocess.SubprocessError):
                notes.append("ocr unavailable or timed out")
    targets.sort(key=lambda t: ("focused" not in t[4], t[2] == "word", t[1], t[0]))
    unique = []
    from .state import overlap

    for candidate in targets:
        if not any(
            overlap(candidate[-1], prev[-1]) > TARGET_DUPLICATE_OVERLAP
            and (candidate[3] == prev[3] or candidate[2] == "word")
            for prev in unique
        ):
            unique.append(candidate)
        if len(unique) >= MAX_GROUNDING_TARGETS:
            break
    targets = unique
    return targets, notes


def shortlist(targets, notes, limit, query=None, role=None):
    notes = list(notes)
    if query:
        targets = sorted(
            targets,
            key=lambda item: (
                not ((role is None or role == item[2]) and query.casefold() in item[3].casefold())
            ),
        )
    if len(targets) > limit:
        notes.append("partial list, zoom for more")
        # Spread OCR across the display instead of returning only toolbar text.
        if not query and targets[0][2] == "word":
            targets = [targets[i * len(targets) // limit] for i in range(limit)]
    return targets[:limit], ", ".join(notes) or "off"
