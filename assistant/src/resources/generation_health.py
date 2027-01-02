"""Bounded, conservative stream health checks; no tokenizer or model required."""
from collections import Counter
import unicodedata

HEALTH_WINDOW_CHARS = 1024
HEALTH_CHECK_INTERVAL = 128
REPEAT_MIN_CHARS = 384
REPEAT_MAX_PERIOD = 96
REPEAT_MIN_COPIES = 8
MIXED_MIN_SCRIPTS = 5
MIXED_MIN_SWITCHES = 65
MIXED_MIN_NOISE_FRACTION = 0.20
MIXED_CONFIRM_WINDOWS = 3
SCRIPT_PREFIXES = ("LATIN", "CYRILLIC", "ARABIC", "GREEK", "HEBREW",
                   "HANGUL", "HIRAGANA", "KATAKANA", "CJK", "DEVANAGARI",
                   "TELUGU", "THAI", "BENGALI", "ARMENIAN", "GEORGIAN")


class GenerationDegraded(RuntimeError):
    """A physical stream was stopped before its incomplete calls can execute."""


class StreamHealth:
    def __init__(self):
        self.tail = ""
        self.pending = 0
        self.mixed_streak = 0

    def feed(self, text):
        if not isinstance(text, str) or not text:
            return None
        # Process large buffered deltas in bounded increments, not just their suffix.
        for offset in range(0, len(text), HEALTH_CHECK_INTERVAL):
            part = text[offset:offset + HEALTH_CHECK_INTERVAL]
            self.tail = (self.tail + part)[-HEALTH_WINDOW_CHARS:]
            self.pending += len(part)
            if self.pending < HEALTH_CHECK_INTERVAL:
                continue
            self.pending = 0
            reason = self._check()
            if reason:
                return reason
        return None

    def _check(self):
        tail = self.tail
        for period in range(1, min(REPEAT_MAX_PERIOD, len(tail)//REPEAT_MIN_COPIES)+1):
            unit = tail[-period:]
            copies = max(REPEAT_MIN_COPIES, (REPEAT_MIN_CHARS+period-1)//period)
            size = copies * period
            if len(tail) >= size and unit.strip() and tail[-size:] == unit * copies:
                return "sustained_repeated_text"
        if len(tail) < HEALTH_WINDOW_CHARS:
            return None
        counts = Counter()
        switches = 0
        prev = None
        noise = 0
        for ch in tail:
            if ch.isalpha():
                name = unicodedata.name(ch, "")
                script = next((s for s in SCRIPT_PREFIXES if name.startswith(s+" ")), None)
                if script:
                    counts[script] += 1
                    if prev and prev != script:
                        switches += 1
                    prev = script
            elif ch.isdigit() or (not ch.isspace() and not ch.isalpha()):
                noise += 1
        # Multiple languages alone are NOT evidence of degradation.
        abnormal = (sum(n >= 8 for n in counts.values()) >= MIXED_MIN_SCRIPTS
                    and switches >= MIXED_MIN_SWITCHES
                    and noise / len(tail) >= MIXED_MIN_NOISE_FRACTION)
        self.mixed_streak = self.mixed_streak+1 if abnormal else 0
        return "sustained_mixed_script_noise" if self.mixed_streak >= MIXED_CONFIRM_WINDOWS else None
