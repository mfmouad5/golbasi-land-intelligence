"""Download only the pinned runtime pack through a private GitHub release."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import requests
import streamlit as st

from .assets import digest, verify_assets
from .bootstrap import LIMIT, extract

ARCHIVE_SHA256 = "04afa0383a1c8e5e8f5c0a572a3f020195d13a6aeade75e7244f70157774f71c"
MANIFEST_SHA256 = "a4048ef6318a27a44231800f3a2bb383e43bea7c65089faff156baae88b0222f"
CDN_HOSTS = {"release-assets.githubusercontent.com", "objects.githubusercontent.com"}


@contextmanager
def github_binary(repository, asset_id, token):
    owner, name = repository.split("/", 1)
    if not (all(re.fullmatch(r"[A-Za-z0-9_.-]+", part) and part not in {".", ".."} for part in (owner, name))
            and type(asset_id) is int and asset_id > 0 and token):
        raise ValueError("Invalid release asset settings.")
    with requests.Session() as client:
        # Ignore ambient netrc and proxies. CDN requests carry no API authorization.
        client.trust_env = False
        api = f"https://api.github.com/repos/{owner}/{name}/releases/assets/{asset_id}"
        with client.get(api, headers={"Accept": "application/octet-stream",
                                     "Authorization": f"Bearer {token}"},
                        timeout=(15, 90), allow_redirects=False, stream=True) as response:
            if response.status_code == 200:
                yield response
                return
            if response.status_code != 302:
                raise ValueError("Release download failed.")
            url = response.headers["Location"]
            parsed = urlsplit(url)
            if (parsed.scheme != "https" or parsed.hostname not in CDN_HOSTS or
                    parsed.username or parsed.password or parsed.port not in (None, 443)):
                raise ValueError("Unexpected asset download host.")
        client.cookies.clear()
        with client.get(url, timeout=(15, 90), allow_redirects=False, stream=True) as response:
            if response.status_code != 200:
                raise ValueError("Release binary download failed.")
            yield response


def download(target):
    cfg = st.secrets["runtime_asset"]
    with github_binary(cfg["repository"], cfg["asset_id"], cfg["token"]) as response, target.open("xb") as file:
        count = 0
        for block in response.iter_content(1024 * 1024):
            count += len(block)
            if count > LIMIT:
                raise ValueError("Runtime archive exceeds size limit.")
            file.write(block)


def provision(root, *, local_archive=None, existing_only=False):
    root = root.resolve()
    if existing_only:
        verify_assets(root, MANIFEST_SHA256)
        return root
    root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.parent.stat().st_uid != os.getuid() or root.parent.stat().st_mode & 0o077:
        raise ValueError("Runtime cache requires an owner-only directory.")
    with (root.parent / ".provision.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if root.is_dir():
            verify_assets(root, MANIFEST_SHA256)
            return root
        with TemporaryDirectory(dir=root.parent, prefix="provision-") as scratch:
            archive = Path(local_archive).expanduser() if local_archive else Path(scratch) / "runtime.zip"
            if not local_archive:
                download(archive)
            if digest(archive) != ARCHIVE_SHA256:
                raise ValueError("Runtime ZIP checksum mismatch.")
            extracted = Path(scratch) / "assets"
            extracted.mkdir(mode=0o700)
            extract(archive, extracted)
            verify_assets(extracted, MANIFEST_SHA256)
            extracted.rename(root)
    return root
