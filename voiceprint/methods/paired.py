"""按注册人配对复算三个主要终点。只需 Python 3.11 标准库。

用法  python paired.py heldout.csv > paired.json
      python paired.py confirm.csv --candidate f > paired_f.json

主估计为所选方案（默认 D）减对照 A 或 G，单位是百分点，负数表示改善。
每次运行对所选方案的六个比较做 Holm 校正。字错率按参考总字数
加权，缺席时的非空率按任务总数加权。另给出每位注册人等权的差值。
区间和检验都以注册人为单位，保留同一人全部任务和三种方案的配对。
仅有十位注册人，且可能共享干扰说话人。结果仅供探索性分析。
"""
import argparse
import csv
import itertools
import json
import random
import statistics
from collections import defaultdict


SCENES = ("equal", "absent", "double")
CANDIDATES = ("d", "e", "f")
PEOPLE, TRIALS = 10, 20
SEED, REPS = 20261217, 20_000


def read_groups(path, candidate="d"):
    # Each block stores [trials, denominator, A errors, G errors, candidate errors].
    if candidate not in CANDIDATES:
        raise ValueError(f"Unknown candidate {candidate!r}")
    models = ("a", "g", candidate)
    groups = {s: defaultdict(lambda: [0] * 5) for s in SCENES}
    required = {"target", "scene", "chars"}
    required.update(f"{k}_{field}" for k in models for field in ("edits", "length"))
    with open(path, newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        names = reader.fieldnames or []
        if len(set(names)) != len(names):
            raise ValueError("Duplicate CSV columns")
        if missing := required.difference(names):
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        for row in reader:
            scene = row["scene"]
            if scene not in groups:
                continue
            target = (row["target"] or "").strip()
            chars = int(row["chars"])
            present = scene == "equal"
            if not target or chars < 0 or (chars > 0) != present:
                raise ValueError(f"Invalid target or reference at line {reader.line_num}")
            block = groups[scene][target]
            block[0] += 1
            block[1] += chars if present else 1
            for i, k in enumerate(models, start=2):
                length, edits = int(row[k + "_length"]), int(row[k + "_edits"])
                if length < 0 or not abs(length - chars) <= edits <= max(length, chars):
                    raise ValueError(f"Inconsistent lengths/edits at line {reader.line_num} for {k}")
                block[i] += edits if present else int(length > 0)
    people = sorted(groups["equal"])
    for scene, blocks in groups.items():
        if (len(people) != PEOPLE or sorted(blocks) != people
                or any(b[0] != TRIALS for b in blocks.values())):
            raise ValueError(f"Expected the same {PEOPLE} targets × {TRIALS} trials in {scene}")
    return {s: [groups[s][p] for p in people] for s in SCENES}


def paired(differences, denominators, draws):
    total = sum(differences)
    # Resample whole target blocks with replacement. In each draw, recompute
    # the pooled ratio with its own denominator, including repeated blocks.
    boot = [100 * sum(differences[i] for i in draw) / sum(denominators[i] for i in draw)
            for draw in draws]
    quantiles = statistics.quantiles(boot, n=40, method="inclusive")
    # Two-sided exact paired permutation under within-target exchangeability.
    # Swapping predictions does not change the denominator, so use integer sums.
    n = len(differences)
    extreme = sum(abs(sum(sign * d for sign, d in zip(signs, differences))) >= abs(total)
                  for signs in itertools.product((-1, 1), repeat=n))
    return dict(delta_pp=100 * total / sum(denominators),
                ci95_pp=[quantiles[0], quantiles[-1]],
                macro_delta_pp=statistics.fmean(100 * d / w for d, w in zip(differences, denominators)),
                improved=sum(d < 0 for d in differences),
                tied=differences.count(0),
                worse=sum(d > 0 for d in differences),
                p_exact=extreme / (2 ** n))


def analyze(path, candidate="d"):
    groups = read_groups(path, candidate)
    rng = random.Random(SEED)
    draws = [rng.choices(range(PEOPLE), k=PEOPLE) for _ in range(REPS)]
    endpoints, tests = {}, []
    for scene, blocks in groups.items():
        denominators = [b[1] for b in blocks]
        denominator = sum(denominators)
        counts = {k: sum(b[i] for b in blocks) for i, k in enumerate(("a", "g", candidate), start=2)}
        endpoint = endpoints[scene] = dict(
            n=sum(b[0] for b in blocks), speakers=len(blocks), denominator=denominator,
            metric="cer" if scene == "equal" else "nonempty",
            counts=counts, rates_pct={k: 100 * c / denominator for k, c in counts.items()})
        for i, key in enumerate(("vs_a", "vs_g"), start=2):
            differences = [b[4] - b[i] for b in blocks]
            test = endpoint[key] = paired(differences, denominators, draws)
            tests.append(test)
    # Holm adjustment spans both controls and all three endpoints together.
    adjusted = 0.0
    for i, test in enumerate(sorted(tests, key=lambda t: t["p_exact"])):
        adjusted = min(1.0, max(adjusted, (len(tests) - i) * test["p_exact"]))
        test["p_holm"] = adjusted
    return dict(method=dict(
        delta=f"{candidate.upper()} minus control, percentage points. Negative means lower error.",
        cluster="target", bootstrap_draws=REPS, seed=SEED,
        interval="Paired percentile bootstrap, pointwise 95%, no multiplicity adjustment",
        test="Exact two-sided swap of model labels within each target block",
        permutations=2 ** PEOPLE, holm_family=len(tests)), endpoints=endpoints)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--candidate", choices=CANDIDATES, default="d",
                        help="Candidate compared with A and G (default D)")
    args = parser.parse_args()
    print(json.dumps(analyze(args.csv, args.candidate), indent=2, allow_nan=False))
