"""Paired Wilcoxon (sep_Z) and exact McNemar (two-way correctness) tests of each checkpoint vs a reference.
Usage: python -m paper.paired_significance [per_example.jsonl]  (eval.sep_z --per_example_jsonl dump)
"""
import json
import os
import sys

from scipy.stats import binomtest, wilcoxon

# reference checkpoint; defaults to the dump's first row
REF = os.environ.get("PAIRED_REF")


def main(path):
    rows = {}
    for line in open(path):
        d = json.loads(line)
        rows[d["ckpt"]] = d
    if not rows:
        raise SystemExit(f"no rows in {path}")
    ref_name = REF or next(iter(rows))
    assert ref_name in rows, f"{ref_name} missing from {path}"
    ref = rows[ref_name]
    print(f"reference: {ref_name}"
          f"{'' if REF else '  (first row; set PAIRED_REF to choose)'}")

    print(f"{'comparison':46s} {'dsep':>7s} {'W p':>9s} {'b/c':>9s} {'McN p':>9s}")
    for ckpt, d in rows.items():
        if ckpt == ref_name:
            continue
        assert d["idxs"] == ref["idxs"], f"index mismatch: {ckpt}"
        dsep = [a - b for a, b in zip(ref["sep"], d["sep"])]
        _, p_w = wilcoxon(dsep)

        # McNemar: b = ref right / other wrong, c = ref wrong / other right.
        b = sum(1 for x, y in zip(ref["correct"], d["correct"]) if x and not y)
        c = sum(1 for x, y in zip(ref["correct"], d["correct"]) if y and not x)
        p_m = binomtest(b, b + c, 0.5).pvalue if b + c else float("nan")

        mean_dsep = sum(dsep) / len(dsep)
        print(f"ref vs {ckpt:40s} {mean_dsep:+7.3f} {p_w:9.2e} "
              f"{b:4d}/{c:<4d} {p_m:9.2e}")

    print(f"\nn = {len(ref['idxs'])} paired examples; "
          "Wilcoxon on sep_Z, exact McNemar on two-way correctness.")


if __name__ == "__main__":
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        raise SystemExit(0)
    dump = (sys.argv[1] if len(sys.argv) > 1
            else "logs/regen/sigtest/per_example_spavl.jsonl")
    if not os.path.exists(dump):
        raise SystemExit(
            f"no per-example dump at {dump}. It is an eval output, not a shipped "
            "file; produce one first with\n"
            "  python -u -m eval.sep_z --ckpts <ckpt>.pt "
            f"--dataset spavl --per_example_jsonl {dump}")
    main(dump)
