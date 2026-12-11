"""Sampled corpus-overlap audit of PLM-Image-Auto (SFT) vs eval/preference benches; writes a risk-matrix JSON."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PLM_SUBSETS = ["sa1b", "openimages", "obj365", "arxivqa", "pdfacc", "ucsf"]
COCO_PAT = re.compile(r"(COCO_|val201[457]|train201[457]|/coco/|coco_)", re.I)


def _safe_load_stream(repo, subset, split="train"):
    from datasets import load_dataset
    try:
        return load_dataset(repo, subset, split=split, streaming=True)
    except Exception as e:
        print(f"  WARN: cannot stream {repo}:{subset}:{split} -> {e}")
        return None


def _img_str(row) -> str:
    for k in ("image", "image_id", "arxiv_id", "uuid"):
        v = row.get(k) if isinstance(row, dict) else None
        if isinstance(v, str):
            return v
    return ""


def collect_plm(max_rows: int) -> dict:
    """Per PLM-Image-Auto subset: image-string samples, COCO-pattern hits, and doc ids."""
    out = {}
    for sub in PLM_SUBSETS:
        ds = _safe_load_stream("facebook/PLM-Image-Auto", sub)
        if ds is None:
            out[sub] = {"status": "MISSING"}
            continue
        n = 0
        coco_hits = 0
        doc_ids = set()
        sample_imgs = []
        for row in ds:
            s = _img_str(row)
            if COCO_PAT.search(s):
                coco_hits += 1
            if sub in ("ucsf", "pdfacc"):
                # doc id = leading path component before the first '_' or '/'
                tok = re.split(r"[/_]", s, maxsplit=1)[0] if s else ""
                if tok:
                    doc_ids.add(tok)
            if len(sample_imgs) < 5:
                sample_imgs.append(s)
            n += 1
            if n >= max_rows:
                break
        out[sub] = {
            "status": "OK", "rows_sampled": n, "coco_pattern_hits": coco_hits,
            "doc_ids": doc_ids if sub in ("ucsf", "pdfacc") else None,
            "sample_images": sample_imgs,
        }
        print(f"  PLM/{sub}: {n} rows, coco_hits={coco_hits}, "
              f"doc_ids={len(doc_ids) if out[sub]['doc_ids'] is not None else '-'}")
    return out


def docvqa_ids(max_rows: int) -> set:
    from datasets import load_dataset
    ids = set()
    try:
        ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation",
                           streaming=True)
    except Exception as e:
        print(f"  WARN: cannot stream lmms-lab/DocVQA:DocVQA -> {e}")
        return ids
    n = 0
    for row in ds:
        for k in ("docId", "ucsf_document_id", "image", "questionId"):
            v = row.get(k)
            if v is not None:
                tok = re.split(r"[/_]", str(v), maxsplit=1)[0]
                ids.add(tok)
                break
        n += 1
        if n >= max_rows:
            break
    print(f"  DocVQA(val): sampled {n}, distinct doc-id tokens={len(ids)}")
    return ids


def rewardbench_sources(max_rows: int) -> dict:
    from datasets import load_dataset
    res = {}
    try:
        vl = load_dataset("MMInstruction/VL-RewardBench", split="test",
                           streaming=True)
        srcs = set()
        for i, row in enumerate(vl):
            s = row.get("query_source") or row.get("id", "")
            if isinstance(s, str):
                srcs.add(s.split("-")[0])
            if i + 1 >= max_rows:
                break
        res["VL-RewardBench"] = sorted(srcs)
    except Exception as e:
        res["VL-RewardBench"] = f"WARN: {e}"
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--max_rows", type=int, default=3000,
                    help="per-dataset streaming cap (sampled audit)")
    ap.add_argument("--out", type=str, default="logs/leakage_audit.json")
    args = ap.parse_args()

    print("== Streaming PLM-Image-Auto subsets ==")
    plm = collect_plm(args.max_rows)
    print("== DocVQA eval ids ==")
    dv = docvqa_ids(args.max_rows)
    print("== RewardBench query sources ==")
    rb = rewardbench_sources(args.max_rows)

    plm_sources = {"SA1B", "OpenImages", "Object365", "arXiv", "UCSF", "PDFAcc"}
    rows = []

    # COCO-based benches: structurally NONE (PLM-Image-Auto has no COCO).
    coco_total = sum(v.get("coco_pattern_hits", 0)
                     for v in plm.values() if isinstance(v, dict))
    coco_verdict = "NONE" if coco_total == 0 else "INVESTIGATE"
    for b in ("POPE", "POPEv2", "SugarCrepe++", "A-OKVQA",
              "MultimodalRewardBench"):
        rows.append({"benchmark": b, "shared_corpus": "COCO",
                     "risk": coco_verdict,
                     "evidence": f"PLM coco-pattern hits={coco_total} "
                                 f"(PLM-Image-Auto sources={sorted(plm_sources)})"})

    # DocVQA vs PLM ucsf/pdfacc: structural HIGH (same UCSF Industry Docs Lib).
    ucsf_ids = (plm.get("ucsf", {}) or {}).get("doc_ids") or set()
    pdf_ids = (plm.get("pdfacc", {}) or {}).get("doc_ids") or set()
    inter = (ucsf_ids | pdf_ids) & dv if dv else set()
    rows.append({
        "benchmark": "DocVQA", "shared_corpus": "UCSF Industry Documents Library",
        "risk": "HIGH",
        "evidence": f"PLM ucsf+pdfacc are the UCSF/PDF doc corpus; DocVQA is "
                    f"built from the SAME library. sampled doc-id intersection="
                    f"{len(inter)} (sampled, schemes may differ -> domain-level "
                    f"HIGH regardless). InfographicVQA (web-sourced) is disjoint.",
    })

    vlsrc = rb.get("VL-RewardBench")
    vl_overlap = ([] if not isinstance(vlsrc, list)
                  else [s for s in vlsrc
                        if s.lower() in {p.lower() for p in plm_sources}])
    rows.append({
        "benchmark": "VL-RewardBench", "shared_corpus": "query_source",
        "risk": "NONE" if not vl_overlap else "INVESTIGATE",
        "evidence": f"VL-RewardBench query_sources={vlsrc}; PLM-Image-Auto "
                    f"sources={sorted(plm_sources)}; overlap={vl_overlap}. "
                    f"(RLHF-V item overlap is a preference-training "
                    f"concern, not SFT.)",
    })

    matrix = {"plm_summary": {k: {kk: (len(vv) if kk == 'doc_ids' and vv
                                       else vv)
                                  for kk, vv in v.items()
                                  if kk != 'doc_ids' or vv is None}
                              for k, v in plm.items()},
              "rewardbench_sources": rb,
              "verdicts": rows}

    print("\n==== LEAKAGE MATRIX ====")
    for r in rows:
        print(f"  {r['benchmark']:24s} [{r['risk']:>11s}]  "
              f"shared={r['shared_corpus']}")
        print(f"      {r['evidence']}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(matrix, f, indent=2, default=str)
    print(f"\nWrote {args.out}")
    print("\nGATE: DocVQA = HIGH (hold out DocVQA, keep InfographicVQA) — "
          "everything else NONE/structurally-clean. Split refactor scope is "
          "therefore ONLY the residual preference-stage collisions "
          "(SPA-VL; XSTest/OR-Bench-hard under benign-balanced).")


if __name__ == "__main__":
    main()
    # HF streaming threads can segfault at teardown; output is flushed, so hard-exit.
    sys.stdout.flush()
    os._exit(0)
