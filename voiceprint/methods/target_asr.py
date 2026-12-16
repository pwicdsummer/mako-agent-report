"""In-memory adapters for Mandarin Unified-TS-ASR E1 and E2.

Clone https://github.com/YuCeong-May/Unified-TS-ASR (098e8dff09c87f73b971f55584b09b3534ad096e)
beside this file. Fetch ckpt/config, ckpt/speaker-cue-ts-asr-embedding and
ckpt/speaker-cue-ts-asr-embedding-free from https://huggingface.co/YuCeong-May/Unified-TS-ASR
(060aed0fea0c2e6d5ff1931bd3ba71ce17b5cb0b). Inputs are 16 kHz mono float32 waveforms.
"""
import hashlib
from pathlib import Path
import torch
import torchaudio.compliance.kaldi as kaldi
import yaml

HERE = Path(__file__).resolve().parent


def _audio(samples):
    signal = torch.as_tensor(samples, dtype=torch.float32, device="cpu")
    if signal.ndim != 1 or len(signal) < 1600:
        raise ValueError("Expected 16 kHz mono, 0.1 seconds or longer.")
    return signal.contiguous().unsqueeze(0)


class TargetASR:
    """E2, with frame-level enrollment cross-attention."""
    name = "speaker-cue-ts-asr-embedding-free"
    sha256 = "79b4a1f109cbd24a4b8cb305a79c4102f013faf04fa1ba4d274f8b8a9702514e"

    def __init__(self, device="cpu", root=HERE):
        root = Path(root)
        # Keep the installed FunASR package for the baseline. Only add the
        # research checkout's new model definitions to its search path.
        import funasr.models
        extra = str(root / "Unified-TS-ASR/funasr/models")
        if extra not in funasr.models.__path__:
            funasr.models.__path__.append(extra)
        from funasr.tokenizer.char_tokenizer import CharTokenizer
        ckpt = root / "ckpt" / self.name
        params = ckpt / "model.pt"
        with params.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != self.sha256:
                raise ValueError("Wrong checkpoint SHA-256")
        cfg = yaml.safe_load((ckpt / "config.yaml").read_text())
        for item in ("token_list", "seg_dict"):
            cfg["tokenizer_conf"][item] = str((ckpt / cfg["tokenizer_conf"][item]).resolve())
        self.tokenizer = CharTokenizer(**cfg["tokenizer_conf"])
        conf = cfg.pop("model_conf")
        self.device = device
        raw = torch.load(params, map_location="cpu", weights_only=True)
        state = raw.get("module", raw.get("state_dict", raw))
        self.model = self._build(state, vocab_size=len(self.tokenizer.token_list), **conf, **cfg)
        self.model.eval().to(device)

    def _build(self, state, **opts):
        from funasr.models.tsasr.speaker_conformer_ctc import SpeakerConformerCTCEmbeddingFree
        model = SpeakerConformerCTCEmbeddingFree(**opts)
        model.load_state_dict(state, strict=True)
        return model

    @torch.inference_mode()
    def enroll(self, audio):
        # See unified_ts_asr/runtime.py::_speaker_enrollment.
        x = kaldi.fbank(_audio(audio[:80000]), num_mel_bins=80)
        x = x - x.mean(dim=0, keepdim=True)
        return x[None], torch.tensor([[len(x)]], dtype=torch.int32)

    @staticmethod
    def _condition(ref):
        return dict(ref_speech=ref[0], ref_speech_lengths=ref[1])

    @torch.inference_mode()
    def transcribe(self, audio, ref):
        # Both checkpoints use the same WavFrontend, with no 2**15 scaling.
        feats = kaldi.fbank(_audio(audio), num_mel_bins=80, frame_length=25,
                            frame_shift=10, dither=0, energy_floor=0,
                            window_type="povey", sample_frequency=16000, snip_edges=True)
        results, _ = self.model.inference(
            data_in=feats[None], data_lengths=torch.tensor([len(feats)], dtype=torch.int32),
            data_type="fbank", key=["sample"], device=self.device, tokenizer=self.tokenizer,
            **self._condition(ref))
        return results[0]["text"]


class FilmASR(TargetASR):
    """E1, with cached 192-dimensional CAM++ embeddings for FiLM conditioning."""
    name = "speaker-cue-ts-asr-embedding"
    sha256 = "2225819f77aa2853866cc6aeb65c78ede611d97a090299259ce837981a475736"

    def _build(self, state, **opts):
        from funasr.models.tsasr.speaker_conformer_ctc import SpeakerConformerCTCOnlineEnroll
        from funasr.models.campplus.model import CAMPPlus
        # Use the official model's offline spk_emb interface, with the frozen
        # CAM++ weights in the checkpoint. No extra weights or temp files.
        model = SpeakerConformerCTCOnlineEnroll(skip_spk_encoder=True, **opts)
        self.speaker = CAMPPlus(feat_dim=80, embedding_size=192)
        prefix = "spk_encoder.campplus."
        weights = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
        self.speaker.load_state_dict(weights, strict=True)
        self.speaker.eval().to(self.device)
        model.load_state_dict({k: v for k, v in state.items() if not k.startswith(prefix)}, strict=True)
        return model

    @torch.inference_mode()
    def enroll(self, audio):
        feats, _ = super().enroll(audio)
        return self.speaker(feats.to(self.device)).reshape(1, 192)

    @staticmethod
    def _condition(ref):
        # The research model applies L2-normalization in encode().
        return dict(spk_emb=ref)
