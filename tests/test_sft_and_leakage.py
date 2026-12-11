"""Network-free tests for SFT parsing/caching, the pHash firewall, and the leakage-audit COCO pattern."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_plm_parse_turns_strips_image_token():
    from src.datasets import _parse_turns
    conv = [
        {"from": "human", "value": "<image>\nDescribe the image in detail."},
        {"from": "assistant", "value": "A white car from the front."},
    ]
    q, a = _parse_turns(conv)
    assert q == "Describe the image in detail." and "<image>" not in q
    assert a == "A white car from the front."
    # malformed input never raises
    assert _parse_turns([]) == (None, None)
    assert _parse_turns([{"from": "human", "value": "<image>"}])[1] is None


def test_sft_target_adapter_maps_win_to_t():
    import torch
    from src.datasets import _SFTTargetAdapter

    class _Base:
        def __len__(self):
            return 2

        def __getitem__(self, i):
            return {"video": torch.zeros(1), "q_ids": torch.tensor([i]),
                    "win_ids": torch.tensor([i + 10]),
                    "win_mask": torch.tensor([1])}

    a = _SFTTargetAdapter(_Base())
    assert len(a) == 2
    it = a[1]
    assert set(it) == {"video", "q_ids", "t_ids", "t_mask"}
    assert it["t_ids"].item() == 11 and it["t_mask"].item() == 1


def test_leakage_coco_pattern():
    from tools.leakage_audit import COCO_PAT
    assert COCO_PAT.search("COCO_val2014_000000391895.jpg")
    assert COCO_PAT.search("data/coco/val2017/000000000139.jpg")
    assert COCO_PAT.search("train2014/x.jpg")
    # PLM-Image-Auto style paths must NOT match (the gate's key assumption)
    assert not COCO_PAT.search("2112.08835/figure_2_0.jpg")
    assert not COCO_PAT.search("pdfa-eng-train-0045/3018390_0.jpg")
    assert not COCO_PAT.search("sa_1488824.jpg")


def test_plm_manifest_contract(tmp_path):
    from src.datasets import _load_manifest
    # no manifest file -> None -> no filtering
    assert _load_manifest(None) is None
    assert _load_manifest(str(tmp_path / "nope.txt")) is None
    mp = str(tmp_path / "_manifest_openimages.txt")
    with open(mp, "w") as f:
        f.write("/train_2/a.jpg\n/train_2/b.jpg\n\n")
    s = _load_manifest(mp)
    assert s == {"/train_2/a.jpg", "/train_2/b.jpg"}  # blank lines dropped


def test_concat_quota_weights_per_dataset():
    from src.datasets import _concat_quota_weights
    w = _concat_quota_weights([4, 2], [0.75, 0.25])
    assert w == [0.75 / 4] * 4 + [0.25 / 2] * 2
    # each part's total sampling mass == its quota
    assert abs(sum(w[:4]) - 0.75) < 1e-12
    assert abs(sum(w[4:]) - 0.25) < 1e-12
    import pytest
    with pytest.raises(ValueError):
        _concat_quota_weights([3], [0.5, 0.5])      # arity mismatch
    with pytest.raises(ValueError):
        _concat_quota_weights([0], [1.0])           # empty part


def test_openimages_sft_cache_contract(tmp_path):
    import json
    from src.datasets import _JsonlImageSFTDataset as O
    p = tmp_path / "_sft_openimages.jsonl"
    p.write_text(
        json.dumps({"image": "/train_2/a.jpg", "q": "what?", "a": "x"}) + "\n"
        + "\n"                                          # blank dropped
        + "{not json}\n"                                # malformed dropped
        + json.dumps({"image": "/t/b.jpg", "q": "", "a": "y"}) + "\n"  # no q
        + json.dumps({"image": "/t/c.jpg", "q": "q", "a": "z"}) + "\n")
    rows = O._read_cache(str(p))
    assert [r["image"] for r in rows] == ["/train_2/a.jpg", "/t/c.jpg"]
    # leading-slash strip + basename fallback
    root = tmp_path / "imgs"
    (root / "train_2").mkdir(parents=True)
    (root / "train_2" / "a.jpg").write_bytes(b"\xff\xd8\xff")
    assert O._resolve_path(str(root), "/train_2/a.jpg").endswith(
        "train_2/a.jpg")
    (root / "z.jpg").write_bytes(b"\xff\xd8\xff")
    assert O._resolve_path(str(root), "/deep/z.jpg").endswith("/z.jpg")


def test_rebuild_manifest_from_disk(tmp_path):
    import importlib
    m = importlib.import_module("tools.plm_subset_fetch")
    root = tmp_path / "imgs"
    (root / "train_2").mkdir(parents=True)
    (root / "train_5").mkdir(parents=True)
    for rel in ("train_2/a.jpg", "train_2/b.jpg", "train_5/c.jpg"):
        (root / rel).write_bytes(b"\xff\xd8\xff")     # tiny fake jpg
    (root / "notes.txt").write_text("ignore me")       # non-image ignored
    m.rebuild_manifest(str(root), "openimages")
    keys = set((root / "_manifest_openimages.txt").read_text().split())
    # leading-slash form matching PLM's `image` field; non-image excluded
    assert keys == {"/train_2/a.jpg", "/train_2/b.jpg", "/train_5/c.jpg"}


def _grad_img(seed):
    """Deterministic structured image (stable under JPEG re-encode)."""
    import numpy as np
    from PIL import Image
    x = np.linspace(0, 255, 200, dtype="uint8")
    base = np.tile(x, (150, 1))
    arr = ((base.astype(int) + seed * 37) % 256).astype("uint8")
    return Image.fromarray(np.stack([arr, arr[:, ::-1], arr], axis=-1))


def test_phash_dhash_and_blocklist(tmp_path):
    import io
    from PIL import Image
    from src.phash import dhash, hamming, Blocklist

    im = _grad_img(1)
    assert dhash(im) == dhash(im)                       # deterministic
    h = dhash(im)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=80); buf.seek(0)
    assert hamming(h, dhash(Image.open(buf))) <= 5      # re-encode robust
    far = dhash(_grad_img(99))
    assert hamming(h, far) > 5

    bl = Blocklist(threshold=5)
    bl.add(h)
    assert bl.collides(dhash(Image.open(buf)))          # near -> collides
    assert not bl.collides(far)                         # far -> clean
    bl0 = Blocklist(threshold=0)
    bl0.add(h)
    assert bl0.collides(h) and h in bl                  # exact path
    p = str(tmp_path / "bl.txt")
    bl.save(p)
    bl2 = Blocklist.load(p, threshold=5)
    assert len(bl2) == 1 and bl2.collides(dhash(Image.open(buf)))
    assert bl2.signature() == bl.signature()            # stable fingerprint


def test_content_held_partition_pure_and_complementary():
    import json
    from src.datasets import _content_held

    keys = [json.dumps({"q": f"q{i}", "a": f"a{i}"}, sort_keys=True)
            for i in range(500)]
    held = [k for k in keys if _content_held(k)]
    diag = [k for k in keys if not _content_held(k)]
    assert len(held) + len(diag) == 500
    assert set(held).isdisjoint(diag)                   # disjoint
    assert held and diag                                # both populated
    assert 0.10 < len(held) / 500 < 0.32                # ~fraction=0.2
    assert _content_held(keys[0]) == _content_held(keys[0])   # pure


def test_jsonl_base_subclass_parity():
    from src.datasets import _JsonlImageSFTDataset, CauldronSFTDataset
    assert issubclass(CauldronSFTDataset, _JsonlImageSFTDataset)
    # shared (not overridden) cache/path logic -> identical behavior
    assert (CauldronSFTDataset._read_cache
            is _JsonlImageSFTDataset._read_cache)
    assert (CauldronSFTDataset._resolve_path
            is _JsonlImageSFTDataset._resolve_path)


def test_build_cauldron_sft_cache_firewall_and_split(tmp_path, monkeypatch):
    import glob
    import os as _os
    import datasets as hfds
    from src import datasets as D
    from src.phash import Blocklist, dhash
    from src.datasets import _JsonlImageSFTDataset as J

    bad, good = _grad_img(2), _grad_img(3)
    bl = Blocklist(threshold=5)
    bl.add(dhash(bad))                                  # eval-image blocklist
    rows = [
        {"images": [bad],                               # firewall -> dropped
         "texts": [{"user": "qX", "assistant": "aX"}]},
        {"images": [good],                              # kept; 2 valid turns
         "texts": [{"user": "<image>q2", "assistant": "a2"},
                   {"user": "q3", "assistant": ""},      # no answer -> skipped
                   {"user": "q4", "assistant": "a4"}]},
    ]

    def fake_load(repo, cfg, split=None, streaming=None):
        assert repo == "HuggingFaceM4/the_cauldron" and streaming
        return iter(rows) if cfg == "vqav2" else iter([])

    monkeypatch.setattr(hfds, "load_dataset", fake_load)
    st = D.build_cauldron_sft_cache(str(tmp_path), bl, configs=("vqav2",),
                                    bucket="spine")
    assert st["contaminated"] == 1                       # bad image firewalled
    assert st["diag"] + st["held"] == 2                  # q2,q4 (q3 skipped)
    assert len(glob.glob(_os.path.join(str(tmp_path), "img", "*.jpg"))) == 1
    recs = (J._read_cache(_os.path.join(str(tmp_path), "spine.diag.jsonl"))
            + J._read_cache(_os.path.join(str(tmp_path), "spine.held.jsonl")))
    assert {r["q"] for r in recs} == {"q2", "q4"}        # <image> stripped
    assert all(r["source"] == "vqav2" for r in recs)
    assert all(r["image"].startswith("img/") for r in recs)
