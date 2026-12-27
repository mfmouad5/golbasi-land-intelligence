"""Provision a trusted, allowlisted GIS pack once before hosted startup."""
import json
import os
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from zipfile import ZipFile

import requests

from .assets import CONTRACT, digest, verify_assets

LIMIT = 800 * 1024**2


def extract(archive, root):
    expected = set(json.loads(CONTRACT.read_text())["required_files"]) | {"assets.json"}
    with ZipFile(archive) as bundle:
        entries = bundle.infolist()
        if len(entries) != len(expected) or {item.filename for item in entries} != expected:
            raise ValueError("Archive does not match the runtime allowlist.")
        if sum(item.file_size for item in entries) > LIMIT:
            raise ValueError("Runtime pack exceeds size limit.")
        for item in entries:
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Runtime pack contains a symbolic link.")
            out = root / item.filename
            out.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(item) as source, out.open("xb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)


def main():
    root = Path(os.environ["GOLBASI_ASSETS"])
    pin = os.environ["GOLBASI_ASSET_MANIFEST_SHA256"]
    if root.exists():
        verify_assets(root, pin)
        return
    url = os.environ["GOLBASI_ASSET_URL"]
    if urlsplit(url).scheme != "https":
        raise ValueError("Asset provisioning requires HTTPS.")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".asset-", dir=root.parent) as temp:
        directory = Path(temp)
        archive = directory / "runtime.zip"
        with requests.get(url, timeout=(15, 90), allow_redirects=False, stream=True) as response:
            if response.status_code != 200:
                raise ValueError(f"Artifact store returned HTTP {response.status_code}.")
            size = 0
            with archive.open("xb") as output:
                for block in response.iter_content(1024 * 1024):
                    size += len(block)
                    if size > LIMIT:
                        raise ValueError("Artifact download exceeds size limit.")
                    output.write(block)
        if digest(archive) != os.environ["GOLBASI_ASSET_ARCHIVE_SHA256"]:
            raise ValueError("Artifact archive fingerprint failed.")
        bundle = directory / "assets"
        bundle.mkdir(mode=0o700)
        extract(archive, bundle)
        verify_assets(bundle, pin)
        bundle.rename(root)


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, OSError, ValueError, KeyError) as error:
        # Request exceptions may include a private artifact URL.
        print(f"Asset provisioning failed ({type(error).__name__}). Check asset settings and hashes.", file=sys.stderr)
        sys.exit(1)
