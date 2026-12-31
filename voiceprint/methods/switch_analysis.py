"""Compare two enrollment choices on each AISHELL mixture, using only the stdlib.

python switch_analysis.py public-decodes.json trials.csv --prefix switch
python switch_analysis.py repeat-decodes.json repeat.csv --prefix switch-repeat

Use evaluate.py --debug and its CSV from the *same run*. Inputs already contain
normalized text. Each output row represents one waveform and two decodes. No
speech, transcript, recording ID, or speaker template is exported.

first/second follow the lexical order of the two test IDs within a pair.
For equal, L/R are first/second. At a 6 dB gap, L always denotes the louder
source, R the quieter. E.g. film_r_to_l is the raw character edit distance of
the FiLM decode when R is enrolled, compared to L's reference. Closeness is
descriptive and does not require correct transcription. Only zero edits to
the designated reference count as an exact match.
"""
import argparse
import csv
import json
from pathlib import Path

SCENES = ("clean", "equal", "plus6", "minus6", "absent")
METHODS = ("sense", "film", "gate_sense")
DECODE_KEYS = ("sense", "film", "attn", "noitn")
THRESHOLD = 0.30


def require(ok, why):
    if not ok:
        raise ValueError(why)


def edits(x, y):
    """Levenshtein distance, one unit per insertion, deletion or substitution."""
    prev = list(range(len(y) + 1))
    for i, a in enumerate(x, 1):
        cur = [i]
        for j, b in enumerate(y, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j-1] + (a != b)))
        prev = cur
    return prev[-1]


def load_checked(debug, trials):
    rows = json.loads(debug.read_text(encoding="utf-8"))
    require(isinstance(rows, list) and len(rows) == 1000, "Expected 1000 public decodes")
    by_key = {}
    for r in rows:
        key = (r["pair"], r["target"], r["scene"])
        require(key not in by_key and r["scene"] in SCENES, "Duplicate or non-public trial")
        require(type(r["pair"]) is int and 1 <= r["pair"] <= 100, "Unexpected pair index")
        require(r["target"][6:11] == r["enrollment"][6:11] != r["other"][6:11],
                "Invalid target, enrollment or interference identity")
        require(len(r["ref"]) == r["chars"] and (not r["ref"]) == (r["scene"] == "absent"),
                "Unexpected reference length")
        for key_name in DECODE_KEYS:
            require(len(r[key_name]) == r[key_name + "_length"] and
                    edits(r[key_name], r["ref"]) == r[key_name + "_edits"],
                    "Transcript length or edit count differs from the log")
        by_key[key] = r

    # Optional playback trials have no debug text. Never add them to these pairs.
    seen = set()
    excluded = 0
    with trials.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["scene"] == "playback":
                excluded += 1
                continue
            key = (int(row["pair"]), row["target"], row["scene"])
            require(key in by_key and key not in seen, "Unmatched or duplicate CSV row")
            seen.add(key)
            r = by_key[key]
            require(set(row) == set(r) - {"ref", *DECODE_KEYS} and
                    all(str(r[k]) == v for k, v in row.items()),
                    "CSV and debug fields differ. Use files from the same run.")
    require(seen == by_key.keys() and excluded in (0, 200), "Incomplete CSV coverage")
    return by_key, excluded


def pair_rows(data):
    targets, templates = set(), {}
    result = []
    for i in range(1, 101):
        ids = sorted(t for p, t, sc in data if p == i and sc == "equal")
        require(len(ids) == 2 and targets.isdisjoint(ids), "Expected two unique test IDs per pair")
        targets.update(ids)
        a, b = ids
        for t, other in ((a, b), (b, a)):
            base = data[i, t, "equal"]
            speaker = t[6:11]
            template = templates.setdefault(speaker, base["enrollment"])
            for scene in SCENES:
                r = data[i, t, scene]
                require(r["other"] == other and r["enrollment"] == template,
                        "Broken reciprocal pairing or inconsistent enrollment")
                if scene != "absent":
                    require(r["ref"] == base["ref"], "Different references for one test ID")

        # evaluate.trials() reuses equal for both and swaps plus6/minus6.
        # The logs have lengths, not sample hashes. Verify lengths and ID swaps.
        for case, left, right in (
            ("equal", data[i, a, "equal"], data[i, b, "equal"]),
            ("first_louder", data[i, a, "plus6"], data[i, b, "minus6"]),
            ("second_louder", data[i, b, "plus6"], data[i, a, "minus6"]),
        ):
            require(left["seconds"] == right["seconds"] == data[i, a, "equal"]["seconds"],
                    "Unequal waveform lengths within a paired mixture")
            row = dict(pair=i, case=case, gap_db=0 if case == "equal" else 6,
                       l_chars=left["chars"], r_chars=right["chars"],
                       l_open=int(left["cosine"] >= THRESHOLD),
                       r_open=int(right["cosine"] >= THRESHOLD))
            for method in METHODS:
                def decode(r):
                    if method == "gate_sense":
                        return r["sense"] if r["cosine"] >= THRESHOLD else ""
                    return r[method]
                x, y = decode(left), decode(right)
                row[method + "_same"] = int(x == y)
                for side, hyp in (("l", x), ("r", y)):
                    col = method + "_" + side
                    row[col + "_length"] = len(hyp)
                    row[col + "_to_l"] = edits(hyp, left["ref"])
                    row[col + "_to_r"] = edits(hyp, right["ref"])
            result.append(row)
    require(len(templates) == 20 and targets.isdisjoint(templates.values()),
            "Unexpected speaker count or reused enrollment")
    return result


def summarize(group, key):
    n = len(group)
    exact = [int(r[key + "_l_to_l"] == 0) + int(r[key + "_r_to_r"] == 0) for r in group]
    same = sum(r[key + "_same"] for r in group)
    stats = dict(same=same, changed=n-same, both_exact=exact.count(2),
                 one_exact=exact.count(1), neither_exact=exact.count(0))
    for side in ("l", "r"):
        col = key + "_" + side
        # Empty output means there is no transcript to attribute. Comparing it
        # to both references would always favor the shorter reference.
        d = [r[col + "_to_l"] - r[col + "_to_r"] for r in group if r[col + "_length"]]
        stats["enroll_" + side] = dict(
            closer_l=sum(v < 0 for v in d), closer_r=sum(v > 0 for v in d),
            tie=d.count(0), exact=sum(r[col + "_to_" + side] == 0 for r in group),
            empty=sum(r[col + "_length"] == 0 for r in group))
    return stats


def summary(rows, excluded):
    report = dict(checked_public_trials=1000, excluded_playback=excluded,
                  gate_threshold=THRESHOLD,
                  distance="Raw character Levenshtein distance, no length normalization",
                  comparison="Strictly closer to L, strictly closer to R, tie or empty output. Not accuracy.",
                  exact="Zero edits to the designated reference after evaluate.text normalization",
                  sense="Ungated SenseVoice, evaluated even for rejected signals",
                  gate_sense="SenseVoice when the gate opens, empty output otherwise",
                  film="Enrollment-conditioned E1 without an external acceptance threshold")
    for gap, name, roles in ((0, "equal", "L=first, R=second by test ID"),
                             (6, "six_db", "L=louder, R=quieter")):
        group = [r for r in rows if r["gap_db"] == gap]
        opened = [r["l_open"] + r["r_open"] for r in group]
        report[name] = dict(
            roles=roles, waveforms=len(group), both_open=opened.count(2),
            one_open=opened.count(1), neither_open=opened.count(0),
            **{m: summarize(group, m) for m in METHODS})
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("debug", type=Path)
    p.add_argument("trials", type=Path)
    p.add_argument("--prefix", default="switch", help="Output prefix, optionally with directory")
    args = p.parse_args()
    data, excluded = load_checked(args.debug, args.trials)
    rows = pair_rows(data)
    results = summary(rows, excluded)
    table = Path(args.prefix + "-pairs.csv")
    totals = Path(args.prefix + "-summary.json")
    for path in (table, totals):
        require(path.resolve() not in {args.debug.resolve(), args.trials.resolve()},
                "Output path would overwrite input")
    table.parent.mkdir(exist_ok=True, parents=True)
    with table.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    totals.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"{table}: {len(rows)} pairs of decodes. Summary saved to {totals}")


if __name__ == "__main__":
    main()
