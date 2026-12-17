"""Lightweight two-source TDANetBest, trained on LRS2-2Mix.
https://github.com/JusperLee/TDANet
https://huggingface.co/JusperLee/TDANetBest-2ms-LRS2
"""
from pathlib import Path
import hashlib
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SHA = "04341d6f2a44de665876a94844ac08cfc2cc9c207181e548c9027dc467d6bf32"


class TDASeparator:
    def __init__(self, device="cpu", root=HERE, bf16=False):
        root = Path(root).resolve()
        path = root / "tda" / "pytorch_model.bin"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=SHA:
                raise ValueError("TDANet checkpoint SHA-256 mismatch")
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint = torch.load(path,weights_only=True,map_location="cpu")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from tda.TDANet_best import TDANetBest
        self.device = torch.device(device)
        if bf16 and self.device.type != "cuda":
            raise ValueError("BF16 mode is for CUDA only.")
        self.bf16 = bf16
        self.model = TDANetBest(**checkpoint["model_args"])
        self.model.load_state_dict(checkpoint["state_dict"],strict=True)
        self.model.eval().requires_grad_(False).to(self.device)

    @torch.inference_mode()
    def separate(self, audio):
        x=np.ascontiguousarray(audio,dtype=np.float32)
        if x.ndim!=1 or len(x)<1600 or not np.isfinite(x).all():
            raise ValueError("Expected mono 16 kHz audio, at least 0.1 seconds")
        rms=np.sqrt(np.mean(x*x))
        if rms<=1e-8:
            return np.zeros_like(x),np.zeros_like(x)
        wav=torch.from_numpy(x)[None].to(self.device)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.bf16):
            y=self.model(wav)[0].float().cpu().numpy()
        if y.shape != (2,len(x)) or not np.isfinite(y).all():
            raise ValueError("Invalid TDANet output")
        y *= rms / np.maximum(np.sqrt(np.mean(y*y,axis=1,keepdims=True)),1e-8)
        return y[0],y[1]
