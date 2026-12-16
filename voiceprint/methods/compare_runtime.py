"""Compare these two adapters to the upstream TS-ASR runtime on released CAM++ examples.

Run with a directory containing speaker1_a_cn_16k.wav, speaker1_b_cn_16k.wav and
speaker2_a_cn_16k.wav from the public ModelScope CAM++ v1.0.0 examples.
Use the matching campplus_cn_common.bin alongside the directory, e.g.
python compare_runtime.py /path/to/snapshots/v1.0.0/examples
"""
from pathlib import Path
import argparse, json, os, subprocess, sys
import tempfile
import numpy as np
import torch
import soundfile as sf

ROOT = Path(__file__).resolve().parent


def compare(examples, cls, compare_modelscope=False):
    model = cls("cpu")
    cases = [examples / f"speaker{k}_cn_16k.wav" for k in ("1_a", "1_b", "2_a")]
    (reference, a, b) = [sf.read(path, dtype="float32")[0] for path in cases]
    ref = model.enroll(reference)
    n = min(len(a), len(b))
    def rms(x):
        return x[:n] / np.sqrt(np.mean(x[:n]**2))
    mix = (rms(a)+rms(b))*0.04
    with tempfile.TemporaryDirectory() as tmp:
        mixture = Path(tmp) / "mix.wav"
        sf.write(mixture, mix, 16000, subtype="FLOAT")
        result = Path(tmp) / "upstream.json"
        env = dict(os.environ, TORCH_FORCE_WEIGHTS_ONLY_LOAD="1", OMP_NUM_THREADS="2")
        subprocess.run([sys.executable, __file__, "--upstream", model.name, str(examples),
                        str(mixture), str(result)], check=True,env=env)
        official = json.loads(result.read_text())
        local = [model.transcribe(x, ref) for x in (a,b,mix)]
        if official != local:
            raise AssertionError((official,local))
        print(model.name, "same transcripts as upstream", len(local))
    if hasattr(model, "speaker"):
        state = torch.load(examples.parent/"campplus_cn_common.bin", map_location="cpu",weights_only=True)
        embedded = model.speaker.state_dict()
        if state.keys() != embedded.keys():
            raise AssertionError("CAM++ keys differ")
        same = sum(torch.equal(t, embedded[k]) for k,t in state.items())
        print("Identical CAM++ state tensors", same, "/", len(state))
        if same != len(state):
            raise AssertionError("Different CAM++ parameters")
        if compare_modelscope:
            from modelscope.models.audio.sv.DTDNN import SpeakerVerificationCAMPPlus
            base = SpeakerVerificationCAMPPlus(
                str(examples.parent),
                model_config={"sample_rate": 16000, "fbank_dim": 80, "emb_size": 192},
                pretrained_model="campplus_cn_common.bin", device="cpu")
            with torch.inference_mode():
                for wav in (reference, a, b):
                    x = base(wav[:80000]).view(-1)
                    y = model.enroll(wav).view(-1)
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
            print("Identical CAM++ embeddings to ModelScope on all 3 examples")


def upstream(name, examples, mixture, result):
    sys.path.insert(0, str(ROOT/"Unified-TS-ASR"))
    from unified_ts_asr import ModelBundle
    model = ModelBundle(str(ROOT/"ckpt"/name),device="cpu")
    clips = [examples / f"speaker{k}_cn_16k.wav" for k in ("1_b", "2_a")]
    texts = [model.transcribe(str(f), enrollment_audio=str(examples/"speaker1_a_cn_16k.wav"))["text"]
             for f in clips+[mixture]]
    result.write_text(json.dumps(texts))


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelscope", action="store_true",
                        help="Also run a bit-exact ModelScope CPU embedding check")
    parser.add_argument("--upstream")
    parser.add_argument("examples",type=Path)
    parser.add_argument("mixture",type=Path,nargs="?")
    parser.add_argument("result",type=Path,nargs="?")
    opts=parser.parse_args()
    if opts.upstream:
        upstream(opts.upstream, opts.examples, opts.mixture, opts.result)
    else:
        from target_asr import FilmASR, TargetASR
        compare(opts.examples, TargetASR)
        compare(opts.examples, FilmASR, opts.modelscope)
