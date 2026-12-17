"""Read features from one frozen FiLM TS-ASR pass and preserve its exact transcript.

Use one instance per worker, as with the upstream model. Inputs follow FilmASR
(16 kHz mono float32). No test-side speaker embedding or second ASR pass is used.
"""
import numpy as np
import torch

from target_asr import FilmASR, HERE


CTC_NAMES = (
    "peak_mean", "peak_std", "peak_max", "peak_p90", "peak_p95", "peak_p99",
    "peak_ge_0.1", "peak_ge_0.5", "peak_ge_0.9", "nonblank_winner_rate",
    "nonblank_mass_mean", "nonblank_mass_std", "peak_log_odds_vs_blank_mean",
    "peak_log_odds_vs_blank_std", "peak_log_odds_vs_blank_max", "peak_top3_mean",
)
FEATURE_NAMES = (
    *(f"hidden_mean_{i:03d}" for i in range(256)),
    *(f"hidden_std_{i:03d}" for i in range(256)),
    *CTC_NAMES,
)


def _pool(hidden, logits):
    """Pool valid frames only. All standard deviations use population variance.

    Peak is the largest single nonblank posterior per CTC frame. Nonblank mass
    sums all nonblank posteriors. The three log-odds features use the difference
    of the strongest nonblank logit and the blank logit to avoid log(0).
    """
    x = hidden.float()
    z = logits.float()
    best = z[:, 1:].amax(dim=1)
    odds = best - z[:, 0]
    probs = z.softmax(dim=1)
    peak = probs[:, 1:].amax(dim=1)
    mass = 1.0 - probs[:, 0]
    p90, p95, p99 = torch.quantile(peak, peak.new_tensor([0.90, 0.95, 0.99])).unbind()
    stats = torch.stack((
        peak.mean(), peak.std(unbiased=False), peak.max(), p90, p95, p99,
        (peak >= 0.1).float().mean(), (peak >= 0.5).float().mean(),
        (peak >= 0.9).float().mean(), (odds > 0).float().mean(),
        mass.mean(), mass.std(unbiased=False), odds.mean(), odds.std(unbiased=False),
        odds.max(), peak.topk(min(3, len(peak))).values.mean(),
    ))
    return torch.cat((x.mean(dim=0), x.std(dim=0, unbiased=False), stats)).cpu().numpy()


class PresenceASR(FilmASR):
    """Frozen E1 with 256 temporal means, 256 temporal stds and 16 CTC features."""
    feature_names = FEATURE_NAMES

    def __init__(self, device="cpu", root=HERE):
        super().__init__(device=device, root=root)
        if self.model.blank_id != 0 or self.model.ctc.ctc_lo.in_features != 256:
            raise ValueError("Expected E1 with blank ID 0 and 256 encoder channels.")
        self.model.requires_grad_(False)
        self.speaker.requires_grad_(False)

    @torch.inference_mode()
    def transcribe_with_features(self, audio, ref) -> tuple[str, np.ndarray]:
        """Return the normal greedy transcript and a flat float32 feature vector."""
        enc, ctc = [], []
        # Temporary hooks observe the tensors used by the original decoder.
        # Their context managers remove the hooks even if inference fails.
        with self.model.encoder.register_forward_hook(lambda m, a, out: enc.append(out)), \
             self.model.ctc.ctc_lo.register_forward_hook(lambda m, a, out: ctc.append(out)):
            text = super().transcribe(audio, ref)
        if len(enc) != 1 or len(ctc) != 1:
            raise RuntimeError("Expected one encoder and one CTC projection per utterance.")
        hidden, lengths, _ = enc[0]
        n = int(lengths[0])
        if not 0 < n <= min(hidden.size(1), ctc[0].size(1)):
            raise ValueError("Invalid number of ASR frames")
        features = _pool(hidden[0, :n], ctc[0][0, :n])
        if features.shape != (len(FEATURE_NAMES),) or not np.isfinite(features).all():
            raise ValueError("Invalid pooled ASR features")
        return text, features
