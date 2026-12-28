"""Japanese translations of the reviews, for the screen only (utils/translate_reviews.py makes them).

They are kept in a file beside the graph, so the graph and what is measured on it stay as they are. Without the file
the reviews are shown as they were written.
"""
import json
import threading
from pathlib import Path

from utils.translate_reviews import FOLDER, key_of


class ReviewTranslations:
    """The file, read again when it has changed: translations show up while they are still being made."""

    def __init__(self, path: Path = FOLDER / "ja.jsonl") -> None:
        self.path = path
        self.texts: dict[str, str] = {}
        self.seen: tuple[int, int] | None = None  # the file's time and size when it was read
        self.lock = threading.Lock()

    def _update(self) -> None:
        with self.lock:
            try:
                stat = self.path.stat()
                if (stat.st_mtime_ns, stat.st_size) == self.seen:
                    return
                data = self.path.read_bytes()
            except OSError:  # no file: the reviews as they were written
                self.texts, self.seen = {}, None
                return
            texts = {}
            for line in data.split(b"\n"):  # not splitlines: a text may hold other line marks
                try:
                    row = json.loads(line)
                    texts[row["key"]] = row["ja"]
                except (ValueError, KeyError, TypeError):  # still being written
                    continue
            self.texts, self.seen = texts, (stat.st_mtime_ns, stat.st_size)

    def of(self, text: str) -> str | None:
        self._update()
        return self.texts.get(key_of(text))
