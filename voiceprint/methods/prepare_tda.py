"""Download public TDANet model and source, then check SHA-256. Run before tda_sep.py."""
from hashlib import file_digest
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent / "tda"
GIT = "565af18692e18bf695e5bb0ca54ba466c4a86a2a"
REV = "4fc54289a441d51bbd7ec9d64ae008a0cf7e1946"
SOURCE = f"https://raw.githubusercontent.com/JusperLee/TDANet/{GIT}/look2hear/models"
WEIGHTS = f"https://huggingface.co/JusperLee/TDANetBest-2ms-LRS2/resolve/{REV}"
FILES = [
    (SOURCE, "TDANet_best.py", "6e2b09f89d3776d5a111b033bdb44ac43883427e496ef803f88495523c728569"),
    (SOURCE, "base_model.py", "a9feb9c164cd34aaf27ac525de1eedcf719be2adb9bcf6caf2a5b7893ade559c"),
    (WEIGHTS, "pytorch_model.bin", "04341d6f2a44de665876a94844ac08cfc2cc9c207181e548c9027dc467d6bf32"),
]


def prepare():
    HERE.mkdir(exist_ok=True)
    for prefix, name, expected in FILES:
        with TemporaryDirectory(dir=HERE) as tmp:
            target = HERE / name
            path = target if target.is_file() else Path(tmp)/name
            if path != target:
                run(["curl", "-fL", "--retry", "3", "-o", path, f"{prefix}/{name}"], check=True)
            with path.open("rb") as data:
                if file_digest(data, "sha256").hexdigest() != expected:
                    raise ValueError(f"Bad checksum for {name}")
            if path != target:
                path.rename(target)
        print("Verified", name)


if __name__ == "__main__":
    prepare()
