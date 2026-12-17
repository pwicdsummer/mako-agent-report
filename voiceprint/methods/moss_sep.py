"""Two-source separation for short, mono, 16 kHz waveforms.

Run prepare_separator.py once. See https://huggingface.co/alibabasglab/MossFormer2_SS_16K
and https://github.com/modelscope/ClearerVoice-Studio. The model runs on the whole
utterance to avoid speaker permutations across independently decoded windows.
"""
from contextlib import nullcontext
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CHECKSUM = "00a3a48bda492db1e829b85dd443f8f43a43039a3e90f1a24962ea9caf14a11a"


class MossSeparator:
    def __init__(self, device="cpu", root=HERE, bf16=False):
        root = Path(root).resolve()
        params = root / "last_best_checkpoint.pt"
        with params.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKSUM:
                raise ValueError("MossFormer2 checkpoint SHA-256 mismatch")
        self.device = torch.device(device)
        self.bf16 = bool(bf16)
        if self.bf16 and self.device.type != "cuda":
            raise ValueError("BF16 mode is for CUDA only.")
        for path in (root / "vendor", root / "clearvoice/models"):
            if path.is_dir() and str(path) not in sys.path:
                sys.path.insert(0, str(path))
        from mossformer2_ss.mossformer2 import MossFormer
        self.model = MossFormer(in_channels=512, out_channels=512, num_blocks=24,
                                kernel_size=16, norm="ln", num_spks=2)
        state = torch.load(params, map_location="cpu", weights_only=True, mmap=True)["model"]
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False).to(self.device)

    @torch.inference_mode()
    def separate(self, audio) -> tuple[np.ndarray, np.ndarray]:
        """Return two float32 arrays in arbitrary order, both as long as the input."""
        x = np.ascontiguousarray(audio, dtype=np.float32)
        if x.ndim != 1 or len(x) < 1600 or not np.isfinite(x).all():
            raise ValueError("Expected finite mono 16 kHz audio, at least 0.1 s long")
        rms = np.sqrt(np.mean(x*x))
        if rms <= 1e-8:
            return np.zeros_like(x), np.zeros_like(x)
        wav = torch.from_numpy(x)[None].to(self.device)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if self.bf16 else nullcontext()
        with ctx:
            outputs = self.model(wav)
        y = torch.stack(outputs, dim=0)[:, 0].float().cpu().numpy()
        if y.shape != (2, len(x)) or not np.isfinite(y).all():
            raise ValueError("Separation failed")
        # Match the per-track RMS normalization in ClearerVoice-Studio's decoder.
        y *= rms / np.maximum(np.sqrt(np.mean(y*y, axis=1, keepdims=True)), 1e-8)
        return y[0], y[1]
