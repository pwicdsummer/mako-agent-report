"""Download the two published Mandarin TS-ASR checkpoints and the matching code.
Python 3.11+, git, curl. Files already matching the SHA-256 list are reused.
Keep this script next to target_asr.py. Public models only, no input audio.
"""
from pathlib import Path
import hashlib
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
REPO = "YuCeong-May/Unified-TS-ASR"
CODE = "098e8dff09c87f73b971f55584b09b3534ad096e"
WEIGHTS = "060aed0fea0c2e6d5ff1931bd3ba71ce17b5cb0b"
FILES = {
    "config/seg_dict_ext": "f4047854875ed830f5960f1cd5645676165787fb362017b51a9a3a4d31cb45e2",
    "config/tokens_kws8408.json": "120321eb9b30b5f7f3b8d94fed1748f1eb9da634d123397cd8bdca7ddeb69d24",
    "speaker-cue-ts-asr-embedding/config.yaml": "dc23a95aee8f2dbeb737cca7de314914b39882ed913e0aa89a8050494feb14fa",
    "speaker-cue-ts-asr-embedding/model.pt": "2225819f77aa2853866cc6aeb65c78ede611d97a090299259ce837981a475736",
    "speaker-cue-ts-asr-embedding-free/config.yaml": "bb56592b748f5c004064fa61b29ea7ff544d57777d1b77887a793cd14729899d",
    "speaker-cue-ts-asr-embedding-free/model.pt": "79b4a1f109cbd24a4b8cb305a79c4102f013faf04fa1ba4d274f8b8a9702514e",
}


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch: {path}")


def prepare():
    source = ROOT / "Unified-TS-ASR"
    if not source.exists():
        with TemporaryDirectory(dir=ROOT) as tmp:
            cloned = Path(tmp) / source.name
            subprocess.run(["git", "clone", "--no-checkout", f"https://github.com/{REPO}.git", cloned], check=True)
            subprocess.run(["git", "checkout", "--detach", CODE], cwd=cloned, check=True)
            cloned.rename(source)
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source).decode().strip() != CODE:
        raise ValueError("Unexpected code revision")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "funasr/models/tsasr"], cwd=source, check=True)
    for name, sha in FILES.items():
        dest = ROOT / "ckpt" / name
        if dest.exists():
            verify(dest, sha)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{REPO}/resolve/{WEIGHTS}/ckpt/{name}"
            with TemporaryDirectory(dir=dest.parent) as tmp:
                output = Path(tmp) / dest.name
                subprocess.run(["curl", "-fL", "--retry", "3", "-o", output, url], check=True)
                verify(output, sha)
                output.rename(dest)
        print("Verified", name)


if __name__ == "__main__":
    prepare()
