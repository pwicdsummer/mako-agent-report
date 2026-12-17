"""Fetch public MossFormer2 sources and a pinned checkpoint into this directory.

Install einops==0.8.1 rotary-embedding-torch==0.8.9 torchinfo==1.8.0 separately
in the Python environment or in ./vendor. No ClearVoice installation required.
"""
from pathlib import Path
import hashlib
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
GIT = "6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61"
REV = "407cb030cd66340918ebb6c8cc63b18f8592cdbe"
SOURCES = {
    "__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "conv_module.py": "b413aa0cb0df34742460a1f1af2e2cd1d2005900af8ac17e8de8675b8f80de86",
    "fsmn.py": "62c376b2708ac1c59853c13cbe9acb7ea011082c39f1a42e1af0f8213a00bb76",
    "layer_norm.py": "d28fea41b3c5a2dd8bb7a1a8c1c97492fcc7eb88cc7b46283fc21e4dbf19f062",
    "mossformer2.py": "66f14af8efc0758d8c79bd7d1054851558081c5f6f1150cdf133ae4b6ca9c442",
    "mossformer2_block.py": "2760c18c1eb68f8ba2f1160e9a46dc6adfbcb397a693dad27ae6e43e8a02faf0",
}
CHECKSUM = "00a3a48bda492db1e829b85dd443f8f43a43039a3e90f1a24962ea9caf14a11a"


def verify(path, expected):
    with path.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != expected:
            raise ValueError(f"Wrong SHA-256 for {path}")


def obtain(url, path, expected):
    if path.exists():
        verify(path, expected)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            subprocess.run(["curl", "-fL", "--retry", "3", "-o", staged, url], check=True)
            verify(staged, expected)
            staged.rename(path)
    print("Verified", path.name)


def prepare():
    prefix = "clearvoice/models/mossformer2_ss"
    url = f"https://raw.githubusercontent.com/modelscope/ClearerVoice-Studio/{GIT}/clearvoice/{prefix}"
    for name, expected in SOURCES.items():
        obtain(f"{url}/{name}", HERE / prefix / name, expected)
    name = "last_best_checkpoint.pt"
    obtain(f"https://huggingface.co/alibabasglab/MossFormer2_SS_16K/resolve/{REV}/{name}",
           HERE / name, CHECKSUM)


if __name__ == "__main__":
    prepare()
