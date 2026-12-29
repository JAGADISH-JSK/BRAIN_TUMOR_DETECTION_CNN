"""Download and check Cheng's Figshare v8 archives. Retain only local source files."""
import hashlib
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("prepared/regions")
OUT = Path("results/regions")
WEIGHTS = Path("weights/regions")
ARCHIVES = {
    "3381290": "74b949ad33f042e6e103523091cd1428",
    "3381296": "7e8a875500d2c8a346f270538e29890e",
    "3381293": "8227bf6080cb71f15a88be8d25c79ae7",
    "3381302": "b378a80d6174e5317d59eb28430c6652",
}


def verify(key, path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != ARCHIVES[key]:
            raise ValueError(f"Figshare checksum mismatch: {key}")


def fetch(key):
    dest = ROOT / f"{key}.zip"
    if dest.exists():
        verify(key, dest)
        return
    tmp = dest.with_suffix(".part")
    for host in ("ndownloader.figshare.com", "figshare.com/ndownloader"):
        try:
            with urllib.request.urlopen(f"https://{host}/files/{key}", timeout=120) as r:
                with tmp.open("wb") as f:
                    shutil.copyfileobj(r, f)
            verify(key, tmp)
            tmp.rename(dest)
            print(key, dest.stat().st_size, "verified", flush=True)
            return
        except (OSError, ValueError) as exc:
            print(key, exc, flush=True)
    raise RuntimeError(f"Failed to download {key}")


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, ARCHIVES))
