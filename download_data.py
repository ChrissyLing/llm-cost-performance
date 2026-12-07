"""Download the exact public source version; verify the file before replacing it."""
from pathlib import Path
import hashlib
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
REVISION = "5e04088c7c89ed5b3f82786a67802255835c6b60"
EXPECTED = "c15379476d6e1934f21c887128561bbcbc37380388a1c20f0c99c04df6f9cd9d"
BASE = f"https://huggingface.co/datasets/anonymous-noname/econ_eval/resolve/{REVISION}"


def download():
    target = ROOT / "data"
    target.mkdir(exist_ok=True)
    with urlopen(BASE + "/combined_benchmark_price_data.csv", timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != EXPECTED:
        raise ValueError("Source checksum mismatch; original file was not replaced")
    (target / "combined_benchmark_price_data.csv").write_bytes(data)
    with urlopen(BASE + "/README.md", timeout=60) as response:
        (target / "DATASET_CARD.md").write_bytes(response.read())
    print("Pinned dataset downloaded and SHA-256 verified.")


if __name__ == "__main__":
    download()
