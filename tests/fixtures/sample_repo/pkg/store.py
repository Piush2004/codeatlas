"""A tiny key-value store used as a test fixture."""

import json

from pkg.util import normalize_key

DEFAULT_TTL = 60


class Store:
    """Keeps values in memory and can persist them to disk."""

    def __init__(self, path):
        self.path = path
        self.data = {}

    def put(self, key, value):
        """Save a value under a normalized key."""
        k = normalize_key(key)
        self.data[k] = value
        self._touch(k)

    def _touch(self, key):
        self.data.setdefault("_log", []).append(key)

    def save(self):
        """Write every stored value to the file as JSON."""
        with open(self.path, "w") as f:
            json.dump(self.data, f)


def open_store(path):
    """Create a store bound to a file path."""
    return Store(path)
