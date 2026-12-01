"""Fetches PhotoPrism's own label rules into rules.PP_RULES (D38): internal/ai/classify/rules.yml at the build the
vocabulary was tuned for (TAG), from GitHub over TLS checked by truststore. It is written only if its SHA-256 is SHA256,
so every setup maps labels the same way. The file is PhotoPrism's, under its AGPL-3.0, and isn't part of this repo.

  python -m classifier.fetch_rules
"""
import hashlib, os, urllib.request
from . import rules
from .ppapi import TLS

TAG = "261007-65faaae5d"
URL = f"https://raw.githubusercontent.com/photoprism/photoprism/{TAG}/internal/ai/classify/rules.yml"
SHA256 = "304d305d29830b027a31f67f323906a2daba6fc797ad6172139edc294cffdf63"   # another file changes rules.version()


def fetch(path=None, timeout=60):
    """Writes the rules to path (default rules.PP_RULES): "fetched", or "already there" when that file matches.
    SystemExit, with nothing written, if a different file is there or the download's SHA-256 isn't SHA256; URLError
    and OSError as the download raises them."""
    path = path or rules.PP_RULES
    try:
        with open(path, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() == SHA256:
                return "already there"
        raise SystemExit(f"{path} is there but isn't PhotoPrism {TAG}'s file: move it away to fetch that one")
    except FileNotFoundError:
        pass
    with urllib.request.urlopen(URL, context=TLS, timeout=timeout) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit(f"{URL} isn't the file the vocabulary was tuned for (its SHA-256 differs): nothing written")
    with open(path + ".part", "wb") as f:   # a cut-off download never sits at path
        f.write(data)
    os.replace(path + ".part", path)
    return "fetched"


if __name__ == "__main__":
    print(f"{rules.PP_RULES}: {fetch()}")
