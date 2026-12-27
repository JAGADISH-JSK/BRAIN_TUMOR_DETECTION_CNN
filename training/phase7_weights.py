"""Fetch the authors' RadImageNet release and select only the DenseNet weights."""
import hashlib
import shutil
import urllib.request
import zipfile

from training.phase7_data import WEIGHTS
from training.prepare import file_digest

URL = ("https://drive.usercontent.google.com/download"
       "?id=1UgYviv2K6QPM1SCexqqab5-yTgwoAFEc&export=download&confirm=t")
ARCHIVE_HASH = "0bc67289d85713b8982b5505ba37f146102a92a8f591bf41dcb07dd05650bc43"
MEMBER = "RadImageNet_models/RadImageNet-DenseNet121_notop.h5"
SHA = "5266539752a33d3345b1e4690ddd7bef80a2f0e2b534a4ece4ff75625abdb976"


def checkpoint():
    path = WEIGHTS / "RadImageNet-DenseNet121_notop.h5"
    if not path.is_file() or file_digest(path) != SHA:
        raise ValueError("Run python -m training.phase7_weights to prepare verified weights")
    return path


def prepare():
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    archive = WEIGHTS / "rad.zip"
    if not archive.exists():
        temp = archive.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=120) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if file_digest(temp) != ARCHIVE_HASH:
            raise ValueError("Unexpected archive download")
        temp.rename(archive)
    if file_digest(archive) != ARCHIVE_HASH:
        raise ValueError("Unexpected RadImageNet release")
    with zipfile.ZipFile(archive) as z:
        raw = z.read(MEMBER)
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected weights")
    (WEIGHTS / "RadImageNet-DenseNet121_notop.h5").write_bytes(raw)
    print(checkpoint(), SHA)


if __name__ == "__main__":
    prepare()
