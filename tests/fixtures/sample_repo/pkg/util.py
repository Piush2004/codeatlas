import re


def normalize_key(key):
    """Lowercase a key and squash whitespace into underscores."""
    return re.sub(r"\s+", "_", key.strip().lower())


@staticmethod
def decorated(x):
    return x
