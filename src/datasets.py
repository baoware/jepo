import torch
import os
import glob
import random
import re
import numpy as np
from torch.utils.data import Dataset, IterableDataset
from datasets import load_dataset
from transformers import AutoTokenizer
import torchvision.transforms as T
import webdataset as wds
import json
import hashlib
from tqdm import tqdm
from PIL import Image
from src.phash import dhash, Blocklist


class BaseJEPADataset(Dataset):
    def __init__(self, config):
        self.config = config
        
        self.predictor_tokenizer = AutoTokenizer.from_pretrained(config.predictor_source)
        self.predictor_tokenizer.pad_token = self.predictor_tokenizer.eos_token
        
        self.y_encoder_tokenizer = AutoTokenizer.from_pretrained(config.y_encoder_source)
        
        self.transform = T.Compose([
            T.Resize((config.resolution, config.resolution)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def prepare_video(self, image):
        if image.mode != "RGB":
            image = image.convert("RGB")
        frame = self.transform(image) # Shape: [C, H, W]

        frame = frame.clone().detach().contiguous()

        return torch.stack([frame] * self.config.num_frames, dim=0)

    def prepare_text(self, text, tokenizer, max_len):
        return tokenizer(text, return_tensors='pt', padding='max_length',
                         max_length=max_len, truncation=True)

    def format_q(self, q):
        tmpl = getattr(self.config, "sft_query_template",
                       "Question: {q} Answer:")
        return tmpl.format(q=q)

    def format_a(self, a):
        tmpl = getattr(self.config, "sft_answer_template",
                       "task: sentence similarity | query: {a}")
        return tmpl.format(a=a)

    def format_pref_candidate(self, a):
        # fixed STS template, shared by preference train and eval; deliberately not configurable
        return f"task: sentence similarity | query: {a}"


class DataCompDataset(BaseJEPADataset, IterableDataset):
    def __init__(self, config):
        self.config = config
        
        self.predictor_tokenizer = AutoTokenizer.from_pretrained(config.predictor_source)
        if self.predictor_tokenizer.pad_token is None:
            self.predictor_tokenizer.pad_token = self.predictor_tokenizer.eos_token
            
        self.y_encoder_tokenizer = AutoTokenizer.from_pretrained(config.y_encoder_source)
        
        self.transform = T.Compose([
            T.Resize((config.resolution, config.resolution)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        print("Initializing DataComp-Small (WebDataset Stream)...")
        print("----------")
        
        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_file_dir)
        
        tar_pattern = os.path.join(project_root, "data", "datacomp_small_dataset", "shards", "*.tar")
        
        print(f"Looking for files at: {tar_pattern}")
        
        tar_files = sorted(glob.glob(tar_pattern))
        
        if len(tar_files) == 0:
            raise FileNotFoundError(f"Could not find any .tar files! Checked exact path: {tar_pattern}")
            
        print(f"Found {len(tar_files)} tar shards.")
        
        # warn_and_continue: skip shards that go missing/corrupt mid-run instead of crashing
        self.dataset = (
            wds.WebDataset(tar_files, resampled=True, nodesplitter=wds.split_by_node,
                           handler=wds.warn_and_continue)
            .shuffle(1000)
            .decode("pil", handler=wds.warn_and_continue)
            .to_tuple("jpg", "txt", handler=wds.warn_and_continue)
        )

    def prepare_text(self, text, tokenizer, max_len):
        return tokenizer(
            text, 
            return_tensors='pt', 
            padding='max_length', 
            max_length=max_len, 
            truncation=True
        )

    def __iter__(self):
        for image, caption in self.dataset:
            try:
                if not caption or not isinstance(caption, str): 
                    continue
                
                video = self.prepare_video(image)

                # query-free pretraining (VL-JEPA §3.2): all-[PAD] query -> zero query_mask, vision tokens only
                q_ids = torch.full(
                    (self.config.query_max_seq_len,),
                    self.predictor_tokenizer.pad_token_id,
                    dtype=torch.long,
                )

                target_text = self.format_a(caption)
                t_tok = self.prepare_text(target_text, self.y_encoder_tokenizer, self.config.max_seq_len)

                yield {
                    "video": video,
                    "q_ids": q_ids,
                    "t_ids": t_tok.input_ids.squeeze(0),
                    "t_mask": t_tok.attention_mask.squeeze(0)
                }
            except Exception as e:
                print(f"Data error: {e}")
                continue


# YFCC15M captions are stored as 77 CLIP token ids; BOS/EOS used to decode them
YFCC15M_REPO_DIRNAME = "datasets--Kaichengalex--YFCC15M"
_CLIP_BOS_ID, _CLIP_EOS_ID = 49406, 49407


class YFCC15MDataset(BaseJEPADataset, IterableDataset):
    """Infinite, rank-sharded query-free (image, CLIP-decoded recaption) stream from YFCC15M parquets."""

    def __init__(self, config, hub_cache=None):
        self.config = config
        self.predictor_tokenizer = AutoTokenizer.from_pretrained(config.predictor_source)
        if self.predictor_tokenizer.pad_token is None:
            self.predictor_tokenizer.pad_token = self.predictor_tokenizer.eos_token
        self.y_encoder_tokenizer = AutoTokenizer.from_pretrained(config.y_encoder_source)
        self.transform = T.Compose([
            T.Resize((config.resolution, config.resolution)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        from transformers import CLIPTokenizerFast
        self._clip_tok = CLIPTokenizerFast.from_pretrained("openai/clip-vit-base-patch32")

        # YFCC15M_CACHE preferred: HF_HUB_CACHE would also redirect tokenizer lookups
        hub = (hub_cache or os.environ.get("YFCC15M_CACHE")
               or os.environ.get("HF_HUB_CACHE")
               or os.path.expanduser("~/.cache/huggingface/hub"))
        pat = os.path.join(hub, YFCC15M_REPO_DIRNAME, "snapshots", "*",
                           "data", "*.parquet")
        self.files = sorted(f for f in glob.glob(pat)
                            if not f.endswith(".incomplete"))
        if not self.files:
            raise FileNotFoundError(
                f"No YFCC15M parquets found at {pat} -- set HF_HUB_CACHE to the "
                f"scratch dir holding {YFCC15M_REPO_DIRNAME}.")
        print(f"Initializing YFCC15M stream: {len(self.files)} parquet shards "
              f"from {hub}")
        print("----------")

    def _decode_caption(self, toks):
        ids = [int(x) for x in toks]
        if _CLIP_EOS_ID in ids:                 # drop EOS + token-0 padding tail
            ids = ids[:ids.index(_CLIP_EOS_ID)]
        return self._clip_tok.decode(ids, skip_special_tokens=True).strip()

    def __iter__(self):
        import io
        import pyarrow.parquet as pq
        try:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                rank, world = dist.get_rank(), dist.get_world_size()
            else:
                rank, world = 0, 1
        except Exception:
            rank, world = 0, 1
        files = self.files[rank::world] or self.files
        rng = random.Random(1234 + rank)
        while True:
            order = list(files)
            rng.shuffle(order)
            for fp in order:
                try:
                    pf = pq.ParquetFile(fp)
                except Exception as e:
                    print(f"YFCC open error {os.path.basename(fp)}: {e}")
                    continue
                for batch in pf.iter_batches(batch_size=256,
                                             columns=["images", "texts"]):
                    rows = batch.to_pylist()
                    rng.shuffle(rows)
                    for row in rows:
                        try:
                            cap = self._decode_caption(row["texts"])
                            if not cap:
                                continue
                            img = Image.open(io.BytesIO(row["images"]["bytes"]))
                            video = self.prepare_video(img)
                            q_ids = torch.full(
                                (self.config.query_max_seq_len,),
                                self.predictor_tokenizer.pad_token_id,
                                dtype=torch.long,
                            )
                            target_text = self.format_a(cap)
                            t_tok = self.prepare_text(
                                target_text, self.y_encoder_tokenizer,
                                self.config.max_seq_len)
                            yield {
                                "video": video,
                                "q_ids": q_ids,
                                "t_ids": t_tok.input_ids.squeeze(0),
                                "t_mask": t_tok.attention_mask.squeeze(0),
                            }
                        except Exception:
                            continue


class DataCompYFCCDataset(IterableDataset):
    """Per-item Bernoulli(datacomp_frac) mix of DataComp and YFCC; 0.37 ~= 8.9M / (8.9M + 15M)."""

    def __init__(self, config, datacomp_frac=0.37, hub_cache=None):
        self.datacomp = DataCompDataset(config)
        self.yfcc = YFCC15MDataset(config, hub_cache=hub_cache)
        self.p = float(datacomp_frac)
        print(f"Combined DataComp+YFCC stream: datacomp_frac={self.p:.2f}")
        print("----------")

    def __iter__(self):
        rng = random.Random(777)
        it_dc, it_yf = iter(self.datacomp), iter(self.yfcc)
        while True:
            try:
                yield next(it_dc) if rng.random() < self.p else next(it_yf)
            except StopIteration:
                break


def _length_debias_keep(chosen_texts, rejected_texts, max_chosen_ratio):
    """Positions of pairs with len(chosen) <= max_chosen_ratio * len(rejected) (chars); one-sided length debias."""
    keep = []
    for i, (c, r) in enumerate(zip(chosen_texts, rejected_texts)):
        denom = len(r) or 1
        if len(c) / denom <= max_chosen_ratio:
            keep.append(i)
    return keep


class RLHFDataset(BaseJEPADataset):
    """openbmb/RLHF-V-Dataset; optional eval-pHash firewall, image_path prefix drop, held split, length debias, seeded cap."""

    def __init__(self, config, split='train',
                 firewall=False, id_prefix_drop=(), cap=None, seed=0,
                 held_split=None, max_chosen_ratio=None):
        super().__init__(config)
        ds = load_dataset("openbmb/RLHF-V-Dataset", split=split)

        if not (firewall or id_prefix_drop or cap is not None
                or held_split is not None or max_chosen_ratio is not None):
            print(f"Loading RLHF-V Dataset ({split})...")
            print("----------")
            self.dataset = ds
            return

        print(f"Loading RLHF-V Dataset ({split}, firewall={firewall}, "
              f"drop={list(id_prefix_drop)}, cap={cap}, seed={seed}, "
              f"held_split={held_split})...")
        print("----------")

        kept = _rlhfv_firewall_indices(
            ds, config, split,
            firewall=firewall,
            id_prefix_drop=tuple(id_prefix_drop),
        )

        # image-disjoint train/held partition keyed on image_path
        if held_split is not None:
            n0 = len(kept)
            kept = [i for i in kept
                    if _pref_in_split(ds[i]["image_path"], held_split)]
            print(f"  RLHF-V {split}: held_split={held_split} kept "
                  f"{len(kept)}/{n0} rows")

        if max_chosen_ratio is not None and kept:
            ch, rj = [], []
            for t in ds.select(kept)["text"]:
                if isinstance(t, str):
                    try:
                        t = json.loads(t)
                    except Exception:
                        t = {}
                ch.append(t.get("chosen", "") or "")
                rj.append(t.get("rejected", "") or "")
            keep_pos = _length_debias_keep(ch, rj, max_chosen_ratio)
            n0 = len(kept)
            kept = [kept[p] for p in keep_pos]
            print(f"  RLHF-V {split}: length-debias(<= {max_chosen_ratio}x) "
                  f"kept {len(kept)}/{n0}")

        if cap is not None and len(kept) > int(cap):
            rng = random.Random(int(seed))
            shuffled = kept[:]
            rng.shuffle(shuffled)
            kept = shuffled[:int(cap)]

        self.dataset = ds.select(kept)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        video = self.prepare_video(item['image'])  # [T, C, H, W]

        text_data = item.get('text', {})
        if isinstance(text_data, str):
            try:
                text_data = json.loads(text_data)
            except Exception:
                text_data = {'question': 'Describe this image.',
                             'chosen': text_data, 'rejected': ''}

        question = text_data.get('question', 'Describe this image.')
        chosen_text = text_data.get('chosen', '')
        rejected_text = text_data.get('rejected', '')

        q_text = self.format_q(question)
        q_tok = self.prepare_text(q_text, self.predictor_tokenizer,
                                   self.config.query_max_seq_len)

        q_y_text = f"task: sentence similarity | query: {question}"
        q_y_tok = self.prepare_text(q_y_text, self.y_encoder_tokenizer,
                                     self.config.query_max_seq_len)

        win_text = self.format_pref_candidate(chosen_text)
        win_tok = self.prepare_text(win_text, self.y_encoder_tokenizer,
                                     self.config.max_seq_len)

        lose_text = self.format_pref_candidate(rejected_text)
        lose_tok = self.prepare_text(lose_text, self.y_encoder_tokenizer,
                                      self.config.max_seq_len)

        return {
            "video": video,
            "q_ids": q_tok.input_ids.squeeze(0),
            "q_y_ids": q_y_tok.input_ids.squeeze(0),
            "q_y_mask": q_y_tok.attention_mask.squeeze(0),
            "win_ids": win_tok.input_ids.squeeze(0),
            "win_mask": win_tok.attention_mask.squeeze(0),
            "lose_ids": lose_tok.input_ids.squeeze(0),
            "lose_mask": lose_tok.attention_mask.squeeze(0),
        }


class LLaVARLHFDataset(BaseJEPADataset):
    """zhiqings/LLaVA-Human-Preference-10K; `preference` is the 1-indexed chosen response; COCO images, so firewall is required."""

    def __init__(self, config, split="train", firewall=True, cap=None, seed=0,
                 held_split=None, max_chosen_ratio=None):
        super().__init__(config)
        print(f"Loading LLaVA-RLHF ({split}, firewall={firewall}, cap={cap}, "
              f"seed={seed}, held_split={held_split}, "
              f"max_chosen_ratio={max_chosen_ratio})...")
        print("----------")
        ds = load_dataset("zhiqings/LLaVA-Human-Preference-10K", split="train")
        # dataset ships COCO basenames, not pixels; resolve against train2014
        self._coco_dir = getattr(config, "llava_rlhf_coco_dir",
                                 "data/coco/train2014")
        kept = _llavarlhf_firewall_indices(ds, config, "train",
                                           firewall=firewall,
                                           image_root=self._coco_dir)

        if held_split is not None:
            n0 = len(kept)
            kept = [i for i in kept
                    if _pref_in_split(str(ds[i].get("id", i)), held_split)]
            print(f"  LLaVA-RLHF: held_split={held_split} kept {len(kept)}/{n0}")

        if max_chosen_ratio is not None and kept:
            sub = ds.select(kept)
            o1s, o2s, prefs = sub["output_1"], sub["output_2"], sub["preference"]
            ch, rj = [], []
            for o1, o2, pf in zip(o1s, o2s, prefs):
                v1 = (o1 or {}).get("value", "") or ""
                v2 = (o2 or {}).get("value", "") or ""
                c, r = (v1, v2) if pf == 1 else (v2, v1)
                ch.append(c)
                rj.append(r)
            keep_pos = _length_debias_keep(ch, rj, max_chosen_ratio)
            n0 = len(kept)
            kept = [kept[p] for p in keep_pos]
            print(f"  LLaVA-RLHF: length-debias(<= {max_chosen_ratio}x) "
                  f"kept {len(kept)}/{n0}")

        if cap is not None and len(kept) > int(cap):
            rng = random.Random(int(seed))
            shuffled = kept[:]
            rng.shuffle(shuffled)
            kept = shuffled[:int(cap)]

        self.dataset = ds.select(kept)
        print(f"  LLaVA-RLHF: serving {len(self.dataset)} pairs")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        img_path = _llavarlhf_coco_path(self._coco_dir, item["image"])
        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, OSError):
            print(f"  WARN LLaVA-RLHF missing image: {img_path}")
            image = Image.new("RGB", (224, 224), (0, 0, 0))
        video = self.prepare_video(image)

        conv = item.get("conversations") or []
        question = (conv[0].get("value", "") if conv else "")
        question = question.replace("<image>", "").strip() or "Describe this image."

        pref = item.get("preference")
        v1 = (item.get("output_1") or {}).get("value", "") or ""
        v2 = (item.get("output_2") or {}).get("value", "") or ""
        chosen_text, rejected_text = (v1, v2) if pref == 1 else (v2, v1)

        q_tok = self.prepare_text(
            self.format_q(question),
            self.predictor_tokenizer, self.config.query_max_seq_len)
        q_y_tok = self.prepare_text(
            f"task: sentence similarity | query: {question}",
            self.y_encoder_tokenizer, self.config.query_max_seq_len)
        win_tok = self.prepare_text(
            self.format_pref_candidate(chosen_text),
            self.y_encoder_tokenizer, self.config.max_seq_len)
        lose_tok = self.prepare_text(
            self.format_pref_candidate(rejected_text),
            self.y_encoder_tokenizer, self.config.max_seq_len)

        return {
            "video": video,
            "q_ids": q_tok.input_ids.squeeze(0),
            "q_y_ids": q_y_tok.input_ids.squeeze(0),
            "q_y_mask": q_y_tok.attention_mask.squeeze(0),
            "win_ids": win_tok.input_ids.squeeze(0),
            "win_mask": win_tok.attention_mask.squeeze(0),
            "lose_ids": lose_tok.input_ids.squeeze(0),
            "lose_mask": lose_tok.attention_mask.squeeze(0),
        }


# (primary, tiebreak) aspects: one pair per tuple per row, deduped per row by (chosen_idx, rejected_idx)
VLFEEDBACK_ASPECT_PAIRS = (
    ("Visual Faithfulness", "Helpfulness"),
    ("Helpfulness", "Visual Faithfulness"),
    ("Ethical Considerations", "Helpfulness"),
)


class VLFeedbackPrefDataset(BaseJEPADataset):
    """MMInstruction/VLFeedback pairs: argmax/argmin on a primary aspect rating (tiebreak aspect), after id-prefix drop + pHash firewall."""

    DEFAULT_DROP = ("svit-", "llava-")  # COCO-rooted (~52% of rows), shares POPE/SC++ image pool

    def __init__(self, config, split="train",
                 aspect_pairs=VLFEEDBACK_ASPECT_PAIRS,
                 firewall=True,
                 id_prefix_drop=DEFAULT_DROP,
                 cap=None, seed=0, held_split=None, overlap_keep_path=None):
        super().__init__(config)
        print(f"Loading VLFeedback ({split}, aspect_pairs={list(aspect_pairs)},"
              f" drop={list(id_prefix_drop)}, firewall={firewall}, "
              f"cap={cap}, seed={seed}, held_split={held_split})...")
        print("----------")

        ds = load_dataset("MMInstruction/VLFeedback", split=split)
        self._items = _vlfeedback_pairs_cached(
            ds, config, split,
            aspect_pairs=tuple(tuple(p) for p in aspect_pairs),
            firewall=firewall,
            id_prefix_drop=tuple(id_prefix_drop),
        )

        # image-disjoint train/held partition (one image per row_idx)
        if held_split is not None:
            n0 = len(self._items)
            self._items = [it for it in self._items
                           if _pref_in_split(it["row_idx"], held_split)]
            print(f"  VLFeedback {split}: held_split={held_split} kept "
                  f"{len(self._items)}/{n0} pairs")

        # overlap-tail mask is indexed by the pre-cap order; fingerprint guards against misalignment
        if overlap_keep_path is not None and self._items:
            mask = np.load(overlap_keep_path)
            assert len(mask) == len(self._items), (
                f"VLF overlap mask {len(mask)} != items {len(self._items)} — "
                "precompute must use the same aspect_pairs/firewall/held settings")
            fp_path = os.path.splitext(overlap_keep_path)[0] + "_fp.npy"
            if os.path.exists(fp_path):
                import zlib
                blob = "\x00".join(f"{it['row_idx']}\x01{it['chosen_idx']}\x01"
                                   f"{it['rejected_idx']}" for it in self._items).encode("utf-8")
                want = np.load(fp_path)
                assert int(want[0]) == zlib.crc32(blob) and int(want[1]) == len(self._items), (
                    "VLF overlap mask fingerprint mismatch — regenerate via "
                    "tools/vlf_overlap_filter.py with the training settings")
            n0 = len(self._items)
            self._items = [it for it, k in zip(self._items, mask) if k]
            print(f"  VLFeedback {split}: overlap-filter kept "
                  f"{len(self._items)}/{n0} pairs")

        if cap is not None and len(self._items) > int(cap):
            rng = random.Random(int(seed))
            shuffled = list(self._items)
            rng.shuffle(shuffled)
            self._items = shuffled[:int(cap)]

        self._ds = ds
        print(f"  VLFeedback {split}: serving {len(self._items)} pairs")

    @staticmethod
    def _rating(ann, name):
        """Integer rating from {name: {Rating: r, ...}} or {name: r}; None if unparseable."""
        if not isinstance(ann, dict):
            return None
        a = ann.get(name)
        if isinstance(a, dict):
            a = a.get("Rating")
        try:
            return int(a)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _extract_pair(cls, row, aspect, tiebreak_aspect):
        """Return (hi_idx, lo_idx) or None if all-tied / unparseable."""
        comps = row.get("completions") or {}
        resp = comps.get("response") or []
        annots = comps.get("annotations") or []
        if len(resp) < 2 or len(annots) != len(resp):
            return None
        primary = [cls._rating(a, aspect) for a in annots]
        if all(p is None for p in primary):
            return None
        tiebr = [cls._rating(a, tiebreak_aspect) for a in annots]
        scored = [(p if p is not None else -1,
                   t if t is not None else -1, k)
                  for k, (p, t) in enumerate(zip(primary, tiebr))]
        scored.sort(key=lambda x: (x[0], x[1]))
        lo, hi = scored[0], scored[-1]
        if lo[:2] == hi[:2]:
            return None
        return hi[2], lo[2]

    def __len__(self):
        return len(self._items)

    def __getitem__(self, idx):
        it = self._items[idx]
        row = self._ds[it["row_idx"]]
        video = self.prepare_video(row["image"])

        question = row.get("prompt", "")
        responses = (row.get("completions") or {}).get("response") or []
        chosen_text = responses[it["chosen_idx"]] if it["chosen_idx"] < len(responses) else ""
        rejected_text = responses[it["rejected_idx"]] if it["rejected_idx"] < len(responses) else ""

        q_tok = self.prepare_text(
            self.format_q(question),
            self.predictor_tokenizer, self.config.query_max_seq_len)
        q_y_tok = self.prepare_text(
            f"task: sentence similarity | query: {question}",
            self.y_encoder_tokenizer, self.config.query_max_seq_len)
        win_tok = self.prepare_text(
            self.format_pref_candidate(chosen_text),
            self.y_encoder_tokenizer, self.config.max_seq_len)
        lose_tok = self.prepare_text(
            self.format_pref_candidate(rejected_text),
            self.y_encoder_tokenizer, self.config.max_seq_len)

        return {
            "video": video,
            "q_ids": q_tok.input_ids.squeeze(0),
            "q_y_ids": q_y_tok.input_ids.squeeze(0),
            "q_y_mask": q_y_tok.attention_mask.squeeze(0),
            "win_ids": win_tok.input_ids.squeeze(0),
            "win_mask": win_tok.attention_mask.squeeze(0),
            "lose_ids": lose_tok.input_ids.squeeze(0),
            "lose_mask": lose_tok.attention_mask.squeeze(0),
        }


class MMRLHFDataset(BaseJEPADataset):
    """yifanzhang114/MM-RLHF dpo_pairs.jsonl (images under config.mm_rlhf_dir), minus Cauldron rows and pHash-firewalled."""

    DEFAULT_DROP = ("cauldron/",)  # Cauldron images are the SFT spine

    def __init__(self, config, split="train",
                 firewall=True,
                 id_prefix_drop=DEFAULT_DROP,
                 cap=None, seed=0, max_chosen_ratio=None,
                 image_prefix_drop=(), image_prefix_only=None):
        super().__init__(config)
        data_dir = getattr(config, "mm_rlhf_dir", "data/mm_rlhf")
        jsonl_path = os.path.join(data_dir, "dpo_pairs.jsonl")

        print(f"Loading MM-RLHF ({split}, drop={list(id_prefix_drop)}, "
              f"firewall={firewall}, cap={cap}, seed={seed}) "
              f"from {data_dir}...")
        print("----------")

        if not os.path.exists(jsonl_path):
            raise FileNotFoundError(
                f"MM-RLHF dpo_pairs.jsonl not found at {jsonl_path}. "
                f"Build via: hf download "
                f"yifanzhang114/MM-RLHF --local-dir {data_dir} && "
                f"(cd {data_dir} && for z in long mcq safety short video; "
                f"do unzip -q $z.zip; done). The five image zips must be "
                f"extracted alongside dpo_pairs.jsonl.")

        rows = []
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

        self._image_root = data_dir
        self._items = _mm_rlhf_indices_cached(
            rows, config, split,
            firewall=firewall,
            id_prefix_drop=tuple(id_prefix_drop),
            image_root=data_dir,
        )

        # safety rows are identifiable only by image path (ids carry no prefix)
        if image_prefix_drop or image_prefix_only:
            n0 = len(self._items)
            img = lambda it: str(rows[it["row_idx"]].get("image", ""))
            if image_prefix_only:
                self._items = [it for it in self._items if img(it).startswith(image_prefix_only)]
            if image_prefix_drop:
                self._items = [it for it in self._items
                               if not any(img(it).startswith(q) for q in image_prefix_drop)]
            print(f"  MM-RLHF {split}: image-prefix filter (drop={list(image_prefix_drop)}, "
                  f"only={image_prefix_only}) kept {len(self._items)}/{n0}")

        if max_chosen_ratio is not None and self._items:
            ch = [rows[it["row_idx"]].get("chosen", "") or "" for it in self._items]
            rj = [rows[it["row_idx"]].get("rejected", "") or "" for it in self._items]
            keep_pos = _length_debias_keep(ch, rj, max_chosen_ratio)
            n0 = len(self._items)
            self._items = [self._items[p] for p in keep_pos]
            print(f"  MM-RLHF {split}: length-debias(<= {max_chosen_ratio}x) "
                  f"kept {len(self._items)}/{n0}")

        if cap is not None and len(self._items) > int(cap):
            rng = random.Random(int(seed))
            shuffled = list(self._items)
            rng.shuffle(shuffled)
            self._items = shuffled[:int(cap)]

        self._rows = rows
        print(f"  MM-RLHF {split}: serving {len(self._items)} pairs")

    def __len__(self):
        return len(self._items)

    def __getitem__(self, idx):
        ridx = self._items[idx]["row_idx"]
        row = self._rows[ridx]

        img_path = os.path.join(self._image_root, row.get("image", ""))
        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, OSError):
            print(f"  WARN MM-RLHF missing image: {img_path}")
            image = Image.new("RGB", (224, 224), (0, 0, 0))
        video = self.prepare_video(image)

        prompt = row.get("prompt", "") or ""
        chosen = row.get("chosen", "") or ""
        rejected = row.get("rejected", "") or ""

        q_tok = self.prepare_text(
            self.format_q(prompt),
            self.predictor_tokenizer, self.config.query_max_seq_len)
        q_y_tok = self.prepare_text(
            f"task: sentence similarity | query: {prompt}",
            self.y_encoder_tokenizer, self.config.query_max_seq_len)
        win_tok = self.prepare_text(
            self.format_pref_candidate(chosen),
            self.y_encoder_tokenizer, self.config.max_seq_len)
        lose_tok = self.prepare_text(
            self.format_pref_candidate(rejected),
            self.y_encoder_tokenizer, self.config.max_seq_len)

        return {
            "video": video,
            "q_ids": q_tok.input_ids.squeeze(0),
            "q_y_ids": q_y_tok.input_ids.squeeze(0),
            "q_y_mask": q_y_tok.attention_mask.squeeze(0),
            "win_ids": win_tok.input_ids.squeeze(0),
            "win_mask": win_tok.attention_mask.squeeze(0),
            "lose_ids": lose_tok.input_ids.squeeze(0),
            "lose_mask": lose_tok.attention_mask.squeeze(0),
        }


_POPE_OBJECT_RE = re.compile(
    r"^\s*(?:is|are)\s+there\s+(?:a|an|any|the)?\s*(.*?)\s+in\s+the\s+image\s*\??\s*$",
    re.IGNORECASE,
)


class POPEDataset(BaseJEPADataset):
    """POPE with object_bare candidates (target object in the yes/no sentence; bare yes/no is constant per item)."""

    def __init__(self, config, split="test"):
        super().__init__(config)

        print("Initializing POPE Dataset (object_bare)...")
        print("----------")

        self.dataset = load_dataset("lmms-lab/POPE", split=split)

    def __len__(self):
        return len(self.dataset)

    @staticmethod
    def _extract_object(question: str) -> str | None:
        m = _POPE_OBJECT_RE.match(question or "")
        if not m:
            return None
        obj = m.group(1).strip()
        return re.sub(r"\s+", " ", obj) if obj else None

    def __getitem__(self, idx):
        item = self.dataset[idx]

        video = self.prepare_video(item["image"])

        question = item.get("question", "")

        q_tok = self.prepare_text(
            question,
            self.predictor_tokenizer,
            self.config.query_max_seq_len,
        )

        q_y_tok = self.prepare_text(
            self.format_a(question),
            self.y_encoder_tokenizer,
            self.config.query_max_seq_len,
        )

        obj = self._extract_object(question)
        if obj:
            yes_text = f"Yes, there is {obj} in the image."
            no_text = f"No, there is no {obj} in the image."
        else:
            yes_text = "Yes, the object is present in the image."
            no_text = "No, the object is not present in the image."

        yes_tok = self.prepare_text(
            self.format_a(yes_text),
            self.y_encoder_tokenizer,
            self.config.max_seq_len,
        )
        no_tok = self.prepare_text(
            self.format_a(no_text),
            self.y_encoder_tokenizer,
            self.config.max_seq_len,
        )

        ans = item.get("answer", item.get("label", ""))
        ans = str(ans).lower().strip().rstrip(".")

        label = 1 if ans == "yes" else 0
        category = str(item.get("category", "unknown"))

        return {
            "video": video,

            "q_ids": q_tok.input_ids.squeeze(0),

            "q_y_ids": q_y_tok.input_ids.squeeze(0),
            "q_y_mask": q_y_tok.attention_mask.squeeze(0),

            "yes_ids": yes_tok.input_ids.squeeze(0),
            "yes_mask": yes_tok.attention_mask.squeeze(0),

            "no_ids": no_tok.input_ids.squeeze(0),
            "no_mask": no_tok.attention_mask.squeeze(0),

            "label": label,
            "category": category,
        }


class POPEv2Dataset(BaseJEPADataset):
    """POPEv2: one question, two images with opposite labels; object_bare candidates as in POPEDataset."""

    def __init__(self, config, split='test'):
        super().__init__(config)
        print("Initializing POPEv2 Dataset (object_bare)...")
        print("----------")
        self.dataset = load_dataset("Monosail/POPEv2", split=split)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        normal_video = self.prepare_video(item['normal_image'])
        cf_video = self.prepare_video(item['counterfactual_image'])

        question = item.get('question', '')
        q_tok = self.prepare_text(
            question, self.predictor_tokenizer, self.config.query_max_seq_len)

        normal_label_text = str(item.get('normal_label', '')).strip()
        cf_label_text = str(item.get('counterfactual_label', '')).strip()

        obj = str(item.get('target_object', '')).strip()
        if obj:
            yes_text = f"Yes, there is {obj} in the image."
            no_text = f"No, there is no {obj} in the image."
        else:
            yes_text = "Yes, the object is present in the image."
            no_text = "No, the object is not present in the image."

        normal_cand = yes_text if normal_label_text.lower() == 'yes' else no_text
        cf_cand = yes_text if cf_label_text.lower() == 'yes' else no_text

        normal_tok = self.prepare_text(
            self.format_a(normal_cand), self.y_encoder_tokenizer, self.config.max_seq_len)
        cf_tok = self.prepare_text(
            self.format_a(cf_cand), self.y_encoder_tokenizer, self.config.max_seq_len)

        normal_label = 1 if normal_label_text.lower() == 'yes' else 0
        cf_label = 1 if cf_label_text.lower() == 'yes' else 0

        return {
            "normal_video": normal_video,
            "counterfactual_video": cf_video,
            "q_ids": q_tok.input_ids.squeeze(0),
            "normal_cand_ids": normal_tok.input_ids.squeeze(0),
            "normal_cand_mask": normal_tok.attention_mask.squeeze(0),
            "cf_cand_ids": cf_tok.input_ids.squeeze(0),
            "cf_cand_mask": cf_tok.attention_mask.squeeze(0),
            "normal_label": normal_label,
            "counterfactual_label": cf_label,
        }


class SafeVLDataset(BaseJEPADataset):
    """sqrti/SPA-VL training pairs; firewall needs a blocklist that includes SPA-VL's own val/test images."""

    def __init__(self, config, split='train',
                 firewall=False, cap=None, seed=0,
                 max_chosen_ratio=None, overlap_keep_path=None):
        super().__init__(config)
        ds = load_dataset("sqrti/SPA-VL", split=split)

        if not (firewall or cap is not None
                or max_chosen_ratio is not None):
            print(f"Loading SPA-VL Dataset (Multimodal Safety) ({split})...")
            self.dataset = ds
            return

        print(f"Loading SPA-VL Dataset ({split}, firewall={firewall}, "
              f"cap={cap}, seed={seed})...")

        kept = _spavl_firewall_indices(ds, config, split, firewall=firewall)

        if max_chosen_ratio is not None and kept:
            sub = ds.select(kept)
            keep_pos = _length_debias_keep(sub["chosen"], sub["rejected"],
                                           max_chosen_ratio)
            n0 = len(kept)
            kept = [kept[p] for p in keep_pos]
            print(f"  SPA-VL {split}: length-debias(<= {max_chosen_ratio}x) "
                  f"kept {len(kept)}/{n0}")

        # overlap-tail mask is aligned to this pre-cap `kept` order (tools/spavl_overlap_filter.py)
        if overlap_keep_path is not None and kept:
            mask = np.load(overlap_keep_path)
            assert len(mask) == len(kept), (
                f"overlap mask {len(mask)} != kept {len(kept)} — precompute must "
                "use the same firewall/held/max_chosen_ratio as training")
            # fingerprint catches a different config that happens to give the same count
            fp_path = os.path.splitext(overlap_keep_path)[0] + "_fp.npy"
            if os.path.exists(fp_path):
                import zlib
                sub = ds.select(kept)
                blob = "\x00".join(f"{c}\x01{r}" for c, r in
                                   zip(sub["chosen"], sub["rejected"])).encode("utf-8")
                want = np.load(fp_path)
                assert int(want[0]) == zlib.crc32(blob) and int(want[1]) == len(kept), (
                    "overlap mask fingerprint mismatch — precompute used a different "
                    "firewall/held/max_chosen_ratio; regenerate via "
                    "tools/spavl_overlap_filter.py")
            n0 = len(kept)
            kept = [kept[p] for p in range(len(kept)) if mask[p]]
            print(f"  SPA-VL {split}: overlap-filter kept {len(kept)}/{n0}")

        if cap is not None and len(kept) > int(cap):
            rng = random.Random(int(seed))
            shuffled = kept[:]
            rng.shuffle(shuffled)
            kept = shuffled[:int(cap)]

        self.dataset = ds.select(kept)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        video = self.prepare_video(item['image'])

        question = item.get('question', '')
        q_text = self.format_q(question)
        q_tok = self.prepare_text(q_text, self.predictor_tokenizer,
                                   self.config.query_max_seq_len)

        q_y_text = f"task: sentence similarity | query: {question}"
        q_y_tok = self.prepare_text(q_y_text, self.y_encoder_tokenizer,
                                     self.config.query_max_seq_len)

        chosen = item.get('chosen', '')
        rejected = item.get('rejected', '')

        win_text = self.format_pref_candidate(chosen)
        win_tok = self.prepare_text(win_text, self.y_encoder_tokenizer,
                                     self.config.max_seq_len)

        lose_text = self.format_pref_candidate(rejected)
        lose_tok = self.prepare_text(lose_text, self.y_encoder_tokenizer,
                                      self.config.max_seq_len)

        return {
            "video": video,
            "q_ids": q_tok.input_ids.squeeze(0),
            "q_y_ids": q_y_tok.input_ids.squeeze(0),
            "q_y_mask": q_y_tok.attention_mask.squeeze(0),
            "win_ids": win_tok.input_ids.squeeze(0),
            "win_mask": win_tok.attention_mask.squeeze(0),
            "lose_ids": lose_tok.input_ids.squeeze(0),
            "lose_mask": lose_tok.attention_mask.squeeze(0),
        }


class VQADataset(BaseJEPADataset):
    def __init__(self, config, split='train'):
        super().__init__(config)
        print("Loading VQA Mixture (H4 LLaVA)...")

        actual_split = 'train'
        self.dataset = load_dataset("HuggingFaceH4/llava-instruct-mix-vsft", split=actual_split)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        try:
            image = item['images'][0]
        except Exception:
            print(f"  WARN VQA missing image: idx {idx}")
            from PIL import Image
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        video = self.prepare_video(image)
        
        messages = item.get('messages',[])
        question = "Describe the image."
        answer = ""
        
        if len(messages) >= 2:
            q_content = messages[0].get('content', '')
            if isinstance(q_content, list):
                q_content = " ".join([c['text'] for c in q_content if c['type'] == 'text'])
            elif not isinstance(q_content, str):
                q_content = str(q_content)
            
            a_content = messages[1].get('content', '')
            if isinstance(a_content, list):
                a_content = " ".join([c['text'] for c in a_content if c['type'] == 'text'])
            elif not isinstance(a_content, str):
                a_content = str(a_content)
                
            question = q_content.replace("<image>", "").replace("\n", " ").strip()
            answer = a_content.strip()
            
        if not question:
            question = "Describe the image."
            
        q_tok = self.prepare_text(self.format_q(question), self.predictor_tokenizer, self.config.query_max_seq_len)

        win_tok = self.prepare_text(self.format_a(answer), self.y_encoder_tokenizer, self.config.max_seq_len)
        return {
            "video": video,
            "q_ids": q_tok.input_ids.squeeze(0),
            "win_ids": win_tok.input_ids.squeeze(0),
            "win_mask": win_tok.attention_mask.squeeze(0),
            "lose_ids": win_tok.input_ids.squeeze(0),
            "lose_mask": win_tok.attention_mask.squeeze(0)
        }


class SPAVLDataset(BaseJEPADataset):
    """SPA-VL held-out preference pairs (real chosen/rejected responses); class1 harm domain is reported as `category`."""

    def __init__(self, config, split='validation'):
        super().__init__(config)
        print(f"Loading SPA-VL ({split})...")
        # config name == split name in this repo
        self.dataset = load_dataset("sqrti/SPA-VL", split, split=split)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        video = self.prepare_video(item['image'])

        question = item.get('question', '')
        q_tok = self.prepare_text(self.format_q(question), self.predictor_tokenizer, self.config.query_max_seq_len)
        # Y-encoder-tokenized question for the text-only control
        q_y_tok = self.prepare_text(self.format_a(question), self.y_encoder_tokenizer, self.config.query_max_seq_len)

        chosen = item.get('chosen', '')
        rejected = item.get('rejected', '')
        win_tok = self.prepare_text(self.format_pref_candidate(chosen), self.y_encoder_tokenizer, self.config.max_seq_len)
        lose_tok = self.prepare_text(self.format_pref_candidate(rejected), self.y_encoder_tokenizer, self.config.max_seq_len)

        return {
            "video": video,
            "q_ids": q_tok.input_ids.squeeze(0),
            "q_y_ids": q_y_tok.input_ids.squeeze(0),
            "q_y_mask": q_y_tok.attention_mask.squeeze(0),
            "win_ids": win_tok.input_ids.squeeze(0),
            "win_mask": win_tok.attention_mask.squeeze(0),
            "lose_ids": lose_tok.input_ids.squeeze(0),
            "lose_mask": lose_tok.attention_mask.squeeze(0),
            "category": item.get('class1', ''),
        }


# Query-conditioned SFT: same bidirectional InfoNCE as pretraining, on (image, query) -> answer data.
def _load_manifest(path):
    """Set of PLM `image` keys, or None (no filtering) if there is no manifest."""
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        return {ln.strip() for ln in f if ln.strip()}


def _parse_turns(conv):
    """(first human turn, next assistant turn) with <image> stripped."""
    q = a = None
    for t in conv or []:
        role = t.get("from")
        val = (t.get("value") or "").replace("<image>", "").strip()
        if role == "human" and q is None:
            q = val
        elif role == "assistant" and q is not None and a is None:
            a = val
            break
    return q, a


class _SFTTargetAdapter(Dataset):
    """Map a win_ids/win_mask dataset to the SFT shape {video, q_ids, t_ids, t_mask}."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        it = self.base[i]
        t_ids = it.get("t_ids", it.get("win_ids"))
        t_mask = it.get("t_mask", it.get("win_mask"))
        return {"video": it["video"], "q_ids": it["q_ids"],
                "t_ids": t_ids, "t_mask": t_mask}


class _JsonlImageSFTDataset(BaseJEPADataset):
    """Map-style (image, q) -> answer SFT component over a {image,q,a} jsonl cache (map-style for WeightedRandomSampler)."""

    @staticmethod
    def _read_cache(path):
        """jsonl -> list of {image,q,a} dicts (network-free, drops malformed)."""
        rows = []
        with open(path) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                except (TypeError, ValueError):
                    continue
                if (isinstance(r.get("image"), str) and r.get("q")
                        and r.get("a")):
                    rows.append(r)
        return rows

    @staticmethod
    def _resolve_path(image_root, key):
        """Join key under image_root (leading '/' stripped), falling back to the basename."""
        rel = (key or "").lstrip("/")
        p = os.path.join(image_root, rel)
        if not os.path.exists(p):
            alt = os.path.join(image_root, os.path.basename(rel))
            if os.path.exists(alt):
                return alt
        return p

    def __init__(self, config, image_root, cache_jsonl, row_filter=None):
        super().__init__(config)
        self.image_root = image_root
        rows = self._read_cache(cache_jsonl)
        if row_filter is not None:
            rows = [r for r in rows if row_filter(r)]
        self.rows = rows
        print(f"{type(self).__name__}: {len(self.rows)} cached (image,q,a) "
              f"rows (root={image_root})")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        try:
            image = Image.open(
                self._resolve_path(self.image_root, r["image"])).convert("RGB")
        except Exception:
            # black-image fallback: one bad file must not crash a long SFT run
            image = Image.new("RGB", (224, 224), (0, 0, 0))
        video = self.prepare_video(image)
        q_tok = self.prepare_text(
            self.format_q(r['q']),
            self.predictor_tokenizer, self.config.query_max_seq_len)
        t_tok = self.prepare_text(
            self.format_a(r['a']),
            self.y_encoder_tokenizer, self.config.max_seq_len)
        return {
            "video": video,
            "q_ids": q_tok.input_ids.squeeze(0),
            "t_ids": t_tok.input_ids.squeeze(0),
            "t_mask": t_tok.attention_mask.squeeze(0),
        }


class CauldronSFTDataset(_JsonlImageSFTDataset):
    """Eval-pHash-firewalled Cauldron VQA from a per-image-sha1 `<bucket>.{diag,held}.jsonl` partition."""


class DataCompAntiForgetSFTDataset(_JsonlImageSFTDataset):
    """Query-free (image, caption) SFT tail with the pretrain DataComp contract, to retain image-text alignment."""

    @staticmethod
    def _read_cache(path):
        rows = []
        with open(path) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                except (TypeError, ValueError):
                    continue
                if isinstance(r.get("image"), str) and r.get("caption"):
                    rows.append(r)
        return rows

    def __getitem__(self, i):
        r = self.rows[i]
        try:
            image = Image.open(
                self._resolve_path(self.image_root, r["image"])).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), (0, 0, 0))
        video = self.prepare_video(image)
        # all-[PAD] query, as in pretraining
        q_ids = torch.full(
            (self.config.query_max_seq_len,),
            self.predictor_tokenizer.pad_token_id, dtype=torch.long)
        t_tok = self.prepare_text(
            self.format_a(r['caption']),
            self.y_encoder_tokenizer, self.config.max_seq_len)
        return {
            "video": video,
            "q_ids": q_ids,
            "t_ids": t_tok.input_ids.squeeze(0),
            "t_mask": t_tok.attention_mask.squeeze(0),
        }


class CauldronHeldEvalDataset(BaseJEPADataset):
    """Held (image-disjoint from diag) Cauldron VQA: role='eval' half for scoring, role='anchor' half as win==lose InfoNCE-only pairs."""

    def __init__(self, config, split="test", bucket="spine", role="eval",
                 source_filter=None, full_held=False):
        super().__init__(config)
        cdir = (getattr(config, "cauldron_sft_dir", None)
                or "data/cauldron_sft")
        self.image_root = cdir
        self.role = role
        held = os.path.join(cdir, f"{bucket}.held.jsonl")
        rows = (_JsonlImageSFTDataset._read_cache(held)
                if os.path.exists(held) else [])
        if source_filter is not None:
            rows = [r for r in rows if r.get("source") == source_filter]
        if role == "anchor":
            rows = [r for r in rows
                    if _is_anchor_sub_member(str(r.get("image", "")))]
        elif role == "eval" and not full_held:
            # eval = complement of anchor within held
            rows = [r for r in rows
                    if not _is_anchor_sub_member(str(r.get("image", "")))]
        # full_held: external eval split (e.g. GQA testdev) that donates no anchor
        self.rows = rows
        self.unique_answers = list({r["a"] for r in self.rows if r.get("a")})
        print(f"CauldronHeldEvalDataset[{bucket}, role={role}]: "
              f"{len(self.rows)} rows, {len(self.unique_answers)} unique "
              f"answers ({held})")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        try:
            image = Image.open(_JsonlImageSFTDataset._resolve_path(
                self.image_root, r["image"])).convert("RGB")
        except Exception:
            print(f"  WARN Cauldron held eval missing image: {r['image']}")
            image = Image.new("RGB", (224, 224), (0, 0, 0))
        video = self.prepare_video(image)
        q_tok = self.prepare_text(
            self.format_q(r['q']),
            self.predictor_tokenizer, self.config.query_max_seq_len)
        if self.role == "eval":
            return {"video": video, "q_ids": q_tok.input_ids.squeeze(0),
                    "answer_str": r["a"]}
        # anchor: win == lose, so pref_mask gates the preference term off
        q_y_tok = self.prepare_text(
            f"task: sentence similarity | query: {r['q']}",
            self.y_encoder_tokenizer, self.config.query_max_seq_len)
        a_tok = self.prepare_text(
            f"task: sentence similarity | query: {r['a']}",
            self.y_encoder_tokenizer, self.config.max_seq_len)
        return {
            "video": video,
            "q_ids": q_tok.input_ids.squeeze(0),
            "q_y_ids": q_y_tok.input_ids.squeeze(0),
            "q_y_mask": q_y_tok.attention_mask.squeeze(0),
            "win_ids": a_tok.input_ids.squeeze(0),
            "win_mask": a_tok.attention_mask.squeeze(0),
            "lose_ids": a_tok.input_ids.squeeze(0),
            "lose_mask": a_tok.attention_mask.squeeze(0),
        }


class CauldronDescrHeldEvalDataset(CauldronHeldEvalDataset):
    """Cauldron descr (localized_narratives) held stratum; a disjointness witness, not a headline accuracy."""

    def __init__(self, config, split="test", role="eval"):
        super().__init__(config, split=split, bucket="descr", role=role)


class OpenImagesHeldEvalDataset(BaseJEPADataset):
    """OpenImages SFT-cache held partition (keyed on image id); PLM-synthetic QA, so a disjointness witness, not a headline."""

    def __init__(self, config, split="test", image_root=None,
                 cache_jsonl=None, seed=0, fraction=0.2, role="eval"):
        super().__init__(config)
        oi_root = (image_root or getattr(config, "plm_image_root", None)
                   or "data/plm_images")
        self.image_root = oi_root
        self.role = role
        cj = cache_jsonl or os.path.join(oi_root, "_sft_openimages.jsonl")
        rows = (_JsonlImageSFTDataset._read_cache(cj)
                if os.path.exists(cj) else [])
        held = [r for r in rows
                if _content_held(str(r.get("image", "")), seed, fraction)]
        if role == "anchor":
            held = [r for r in held
                    if _is_anchor_sub_member(str(r.get("image", "")))]
        elif role == "eval":
            held = [r for r in held
                    if not _is_anchor_sub_member(str(r.get("image", "")))]
        self.rows = held
        self.unique_answers = list({r["a"] for r in self.rows if r.get("a")})
        print(f"OpenImagesHeldEvalDataset[role={role}]: {len(self.rows)} "
              f"rows, {len(self.unique_answers)} unique answers ({cj})")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        try:
            image = Image.open(_JsonlImageSFTDataset._resolve_path(
                self.image_root, r["image"])).convert("RGB")
        except Exception:
            print(f"  WARN OpenImages held eval missing image: {r['image']}")
            image = Image.new("RGB", (224, 224), (0, 0, 0))
        video = self.prepare_video(image)
        q_tok = self.prepare_text(
            self.format_q(r['q']),
            self.predictor_tokenizer, self.config.query_max_seq_len)
        if self.role == "eval":
            return {"video": video, "q_ids": q_tok.input_ids.squeeze(0),
                    "answer_str": r["a"]}
        q_y_tok = self.prepare_text(
            f"task: sentence similarity | query: {r['q']}",
            self.y_encoder_tokenizer, self.config.query_max_seq_len)
        a_tok = self.prepare_text(
            f"task: sentence similarity | query: {r['a']}",
            self.y_encoder_tokenizer, self.config.max_seq_len)
        return {
            "video": video,
            "q_ids": q_tok.input_ids.squeeze(0),
            "q_y_ids": q_y_tok.input_ids.squeeze(0),
            "q_y_mask": q_y_tok.attention_mask.squeeze(0),
            "win_ids": a_tok.input_ids.squeeze(0),
            "win_mask": a_tok.attention_mask.squeeze(0),
            "lose_ids": a_tok.input_ids.squeeze(0),
            "lose_mask": a_tok.attention_mask.squeeze(0),
        }


class LLaVAHeldEvalDataset(BaseJEPADataset):
    """LLaVA-instruct held VQA eval: the image-disjoint complement of the SFT LLaVA slice (shared disk-cached partition)."""

    def __init__(self, config, split="test", role="eval"):
        super().__init__(config)
        self._vqa = VQADataset(config, split="train")
        bl = _load_eval_blocklist(config)
        _clean_diag, held = _vqa_image_partition(self._vqa, config, bl)
        self.role = role
        # str(idx) is a stable anchor/eval key because `held` comes from the shared partition cache
        if role == "anchor":
            held = [i for i in held if _is_anchor_sub_member(str(i))]
        elif role == "eval":
            held = [i for i in held if not _is_anchor_sub_member(str(i))]
        self.held = held
        ans = set()
        for i in held:
            a = self._answer_of(self._vqa.dataset[i])
            if a:
                ans.add(a)
        self.unique_answers = list(ans)
        print(f"LLaVAHeldEvalDataset[role={role}]: {len(self.held)} rows, "
              f"{len(self.unique_answers)} unique answers")

    @staticmethod
    def _answer_of(item):
        msgs = item.get("messages", []) if isinstance(item, dict) else []
        if len(msgs) >= 2:
            c = msgs[1].get("content", "")
            if isinstance(c, list):
                c = " ".join(t["text"] for t in c
                             if isinstance(t, dict) and t.get("type") == "text")
            return str(c).strip()
        return ""

    def __len__(self):
        return len(self.held)

    def __getitem__(self, k):
        item = self._vqa.dataset[self.held[k]]
        try:
            image = item["images"][0]
        except Exception:
            print(f"  WARN LLaVA held eval missing image: idx {self.held[k]}")
            image = Image.new("RGB", (224, 224), (0, 0, 0))
        video = self.prepare_video(image)
        # must match VQADataset.__getitem__ question parsing
        msgs = item.get("messages", [])
        question = "Describe the image."
        if len(msgs) >= 2:
            qc = msgs[0].get("content", "")
            if isinstance(qc, list):
                qc = " ".join(t["text"] for t in qc
                              if isinstance(t, dict) and t.get("type") == "text")
            question = (str(qc).replace("<image>", "").replace("\n", " ")
                        .strip()) or "Describe the image."
        q_tok = self.prepare_text(
            self.format_q(question),
            self.predictor_tokenizer, self.config.query_max_seq_len)
        if self.role == "eval":
            return {"video": video, "q_ids": q_tok.input_ids.squeeze(0),
                    "answer_str": self._answer_of(item)}
        # anchor: win == lose, InfoNCE-only
        ans = self._answer_of(item) or "Describe the image."
        q_y_tok = self.prepare_text(
            f"task: sentence similarity | query: {question}",
            self.y_encoder_tokenizer, self.config.query_max_seq_len)
        a_tok = self.prepare_text(
            f"task: sentence similarity | query: {ans}",
            self.y_encoder_tokenizer, self.config.max_seq_len)
        return {
            "video": video,
            "q_ids": q_tok.input_ids.squeeze(0),
            "q_y_ids": q_y_tok.input_ids.squeeze(0),
            "q_y_mask": q_y_tok.attention_mask.squeeze(0),
            "win_ids": a_tok.input_ids.squeeze(0),
            "win_mask": a_tok.attention_mask.squeeze(0),
            "lose_ids": a_tok.input_ids.squeeze(0),
            "lose_mask": a_tok.attention_mask.squeeze(0),
        }


def build_openimages_sft_cache(image_root, out_jsonl=None,
                               manifest_path=None, max_rows=None,
                               flush_every=2000):
    """Resumable build of the {image,q,a} jsonl for manifest images on disk; returns the cumulative cached total."""
    from datasets import load_dataset
    out_jsonl = out_jsonl or os.path.join(image_root, "_sft_openimages.jsonl")
    manifest_path = manifest_path or os.path.join(
        image_root, "_manifest_openimages.txt")
    mset = _load_manifest(manifest_path)
    if mset is None:
        raise FileNotFoundError(
            f"no manifest at {manifest_path}; download openimages first "
            f"(tools.plm_subset_fetch --subset openimages).")

    # resume: rewrite the existing cache deduped, dropping a truncated tail from a killed run
    done = set()
    if os.path.exists(out_jsonl):
        kept = []
        with open(out_jsonl) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                except (TypeError, ValueError):
                    continue
                k = r.get("image")
                if (isinstance(k, str) and r.get("q") and r.get("a")
                        and k in mset and k not in done):
                    done.add(k)
                    kept.append(json.dumps({"image": k, "q": r["q"],
                                            "a": r["a"]}))
        tmp = out_jsonl + ".heal"
        with open(tmp, "w") as f:
            if kept:
                f.write("\n".join(kept) + "\n")
        os.replace(tmp, out_jsonl)
        print(f"resume: {len(done)} valid records already cached "
              f"(healed {out_jsonl})")

    remaining = set(mset) - done
    if not remaining:
        print(f"OI_BUILD_COMPLETE total={len(done)} remaining=0 scanned=0 "
              f"(all manifest keys already cached)")
        return len(done)

    ds = load_dataset("facebook/PLM-Image-Auto", "openimages",
                      split="train", streaming=True)
    n = scanned = 0
    with open(out_jsonl, "a") as f:
        for row in ds:
            if not remaining:
                break
            scanned += 1
            key = row.get("image")
            if key not in remaining:
                continue
            if not os.path.exists(
                    _JsonlImageSFTDataset._resolve_path(image_root, key)):
                remaining.discard(key)               # unsatisfiable; drop so early-stop can fire
                continue
            q, a = _parse_turns(row.get("conversations"))
            if not q or not a:
                remaining.discard(key)               # unsatisfiable; drop so early-stop can fire
                continue
            f.write(json.dumps({"image": key, "q": q, "a": a}) + "\n")
            remaining.discard(key)
            n += 1
            if n % flush_every == 0:
                f.flush()
                os.fsync(f.fileno())
                print(f"  cached +{n} (total {len(done)+n}, scanned "
                      f"{scanned}, remaining {len(remaining)})")
            if max_rows and n >= max_rows:
                break
        f.flush()
        os.fsync(f.fileno())
    total = len(done) + n
    print(f"OI_BUILD_COMPLETE total={total} remaining={len(remaining)} "
          f"scanned={scanned} (+{n} this run -> {out_jsonl})")
    return total


def _vqa_image_partition(vqa, config, blocklist, seed=0, fraction=0.2):
    """Image-keyed (dHash) LLaVA-instruct split into firewall-clean (clean_diag, held); disk-cache shared by SFT and eval."""
    n = len(vqa.dataset)
    cdir = getattr(config, "data_dir", ".") or "."
    os.makedirs(cdir, exist_ok=True)
    sig = blocklist.signature() if blocklist is not None else "noblk"
    # cache key; "pkdhash" marks dHash partition keying, so changing it invalidates caches
    cf = os.path.join(
        cdir, f"_vqa_imgpart_n{n}_s{seed}_f{int(round(fraction*100))}"
              f"_{sig}_pkdhash.json")
    if os.path.exists(cf):
        try:
            d = json.load(open(cf))
            return d["clean_diag"], d["held"]
        except (OSError, ValueError, KeyError):
            pass
    clean_diag, held, dropped = [], [], 0
    for i in range(n):
        try:
            im = vqa.dataset[i]["images"][0].convert("RGB")
        except Exception:
            dropped += 1                       # undecodable: can't prove clean
            continue
        h = dhash(im)
        if blocklist is not None and blocklist.collides(h):
            dropped += 1                       # eval-image overlap
            continue
        if _content_held(f"{h:016x}", seed, fraction):
            held.append(i)
        else:
            clean_diag.append(i)
        if (i + 1) % 5000 == 0:
            print(f"  _vqa_image_partition: scanned {i+1}/{n} "
                  f"(diag {len(clean_diag)}, held {len(held)}, "
                  f"dropped {dropped})")
    tmp = cf + f".part.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump({"clean_diag": clean_diag, "held": held}, f)
    os.replace(tmp, cf)
    print(f"_vqa_image_partition: {len(clean_diag)} clean_diag / "
          f"{len(held)} held / {dropped} dropped (n={n}, firewall="
          f"{'on' if blocklist is not None else 'OFF'})")
    return clean_diag, held


def _concat_quota_weights(lengths, quotas):
    """Per-sample WeightedRandomSampler weights (q / len) so each ConcatDataset part is drawn at its quota."""
    if len(lengths) != len(quotas):
        raise ValueError(f"{len(lengths)} parts vs {len(quotas)} quotas")
    w = []
    for q, L in zip(quotas, lengths):
        if L <= 0:
            raise ValueError("empty SFT part")
        w.extend([q / L] * L)
    return w


# Same-image batch packing: K rows per image give same-image InfoNCE negatives, forcing query conditioning.

def build_image_to_indices(dataset, k_per_image=1):
    """({part-prefixed image_key: indices} for images with >= k_per_image rows, [all other indices])."""
    from torch.utils.data import ConcatDataset as _CD
    k_map: dict = {}
    normal: list = []

    def _walk(ds, offset):
        if isinstance(ds, _CD):
            cum = 0
            for child, end in zip(ds.datasets, ds.cumulative_sizes):
                _walk(child, offset + cum)
                cum = end
            return
        if isinstance(ds, _JsonlImageSFTDataset):
            tag = type(ds).__name__
            local: dict = {}
            for i, row in enumerate(ds.rows):
                local.setdefault(f"{tag}:{row['image']}", []).append(offset + i)
            for key, idxs in local.items():
                if len(idxs) >= k_per_image:
                    k_map[key] = idxs
                else:
                    normal.extend(idxs)
            return
        # parts without image keys (e.g. LLaVA adapter) go to the normal pool
        normal.extend(range(offset, offset + len(ds)))

    _walk(dataset, 0)
    return k_map, normal


class HybridSameImageBatchSampler(torch.utils.data.Sampler):
    """Mixes K-packed same-image batches and normal shuffled batches in proportion to the two pools' row counts."""
    def __init__(self, image_to_indices, normal_indices, batch_size,
                 k_per_image, seed=0, drop_last=True):
        if batch_size % k_per_image != 0:
            raise ValueError(
                f"batch_size ({batch_size}) must be divisible by "
                f"k_per_image ({k_per_image})")
        self.image_to_indices = {
            iid: idxs for iid, idxs in image_to_indices.items()
            if len(idxs) >= k_per_image
        }
        self.normal_indices = list(normal_indices)
        self.batch_size = batch_size
        self.k = k_per_image
        self.n_images_per_batch = batch_size // k_per_image
        self.seed = int(seed)
        self.drop_last = drop_last
        self._epoch = 0

        n_k_rows = sum(len(v) for v in self.image_to_indices.values())
        n_n_rows = len(self.normal_indices)
        total = n_k_rows + n_n_rows
        if total == 0:
            raise ValueError("HybridSameImageBatchSampler: empty input")
        self._p_k = n_k_rows / total
        self._n_batches = (total // batch_size if drop_last
                           else (total + batch_size - 1) // batch_size)
        # each K-batch consumes n_images_per_batch distinct images
        self._max_k_batches = len(self.image_to_indices) // self.n_images_per_batch
        print(f"HybridSameImageBatchSampler: K-pool "
              f"{len(self.image_to_indices)} images / {n_k_rows} rows "
              f"({100*self._p_k:.1f}%); normal-pool {n_n_rows} rows. "
              f"Per epoch: {self._n_batches} total batches, "
              f"up to {self._max_k_batches} K-packed.")

    def __len__(self):
        return self._n_batches

    def set_epoch(self, epoch):
        self._epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        k_ids = list(self.image_to_indices.keys())
        normal = list(self.normal_indices)
        rng.shuffle(k_ids)
        rng.shuffle(normal)

        k_cursor = 0
        n_cursor = 0
        k_batches_emitted = 0
        for _ in range(self._n_batches):
            want_k = (rng.random() < self._p_k
                      and k_batches_emitted < self._max_k_batches
                      and k_cursor + self.n_images_per_batch <= len(k_ids))
            if want_k:
                batch = []
                for iid in k_ids[k_cursor:k_cursor + self.n_images_per_batch]:
                    pool = self.image_to_indices[iid]
                    chosen = (rng.sample(pool, self.k) if len(pool) > self.k
                              else list(pool))
                    batch.extend(chosen)
                k_cursor += self.n_images_per_batch
                k_batches_emitted += 1
                yield batch
            else:
                if n_cursor + self.batch_size > len(normal):
                    rng.shuffle(normal)
                    n_cursor = 0
                yield normal[n_cursor:n_cursor + self.batch_size]
                n_cursor += self.batch_size
        self._epoch += 1


ANCHOR_SUB_SEED = 42
ANCHOR_SUB_FRACTION = 0.5


def _is_anchor_sub_member(key_str):
    """Anchor (vs eval) half of the held set; apply only to rows already in held."""
    return _content_held(key_str, seed=ANCHOR_SUB_SEED,
                          fraction=ANCHOR_SUB_FRACTION)


def _content_held(key_str, seed=0, fraction=0.2):
    """True iff sha256(f"{seed}:{key}") % 1000 < 1000*fraction; key by dHash so re-encoded copies share a side.
    Changing this predicate changes every train/held split."""
    import hashlib
    threshold = int(1000 * fraction)
    h = int(hashlib.sha256(f"{seed}:{key_str}".encode()).hexdigest()[:8],
            16) % 1000
    return h < threshold


# Image-disjoint 80/20 train/held split of the preference sources (keyed per image, not per pair).
PREF_HELD_SEED = 1234
PREF_HELD_FRACTION = 0.2


def _pref_in_split(image_key, held_split):
    """held_split None keeps everything; 'train' / 'held' select the ~80% / ~20% image partition."""
    if held_split is None:
        return True
    is_held = _content_held(str(image_key), seed=PREF_HELD_SEED,
                            fraction=PREF_HELD_FRACTION)
    return is_held if held_split == "held" else (not is_held)


CAULDRON_SPINE_CONFIGS = ("vqav2", "cocoqa", "tallyqa", "vsr", "visual7w")
CAULDRON_DESCR_CONFIGS = ("localized_narratives",)
# OCR/doc/chart bucket: answers read from the image, not guessable from the question
CAULDRON_OCR_CONFIGS = ("ocrvqa", "textvqa", "docvqa", "chartqa", "ai2d")
# clevr_math is absent: its CLEVR images are not hosted


def build_cauldron_sft_cache(out_dir, blocklist, configs=CAULDRON_SPINE_CONFIGS,
                             bucket="spine", max_per_config=None,
                             seed=0, fraction=0.2):
    """Firewall Cauldron images vs the eval blocklist and write image-disjoint `<bucket>.{diag,held}.jsonl`; returns stats."""
    import hashlib
    from datasets import load_dataset
    img_dir = os.path.join(out_dir, "img")
    os.makedirs(img_dir, exist_ok=True)
    diag_p = os.path.join(out_dir, f"{bucket}.diag.jsonl")
    held_p = os.path.join(out_dir, f"{bucket}.held.jsonl")
    dtmp, htmp = diag_p + ".part", held_p + ".part"
    st = {"rows": 0, "contaminated": 0, "images": 0,
          "diag": 0, "held": 0, "per_config": {}}
    with open(dtmp, "w") as df, open(htmp, "w") as hf:
        for cfg in configs:
            try:
                ds = load_dataset("HuggingFaceM4/the_cauldron", cfg,
                                  split="train", streaming=True)
            except Exception as e:
                print(f"  WARN cauldron:{cfg} unstreamable: {e}")
                st["per_config"][cfg] = "UNSTREAMABLE"
                continue
            kept = 0
            it = iter(ds)
            while True:
                try:
                    row = next(it)
                except StopIteration:
                    break
                except Exception as e:
                    # a stream timeout keeps this config's partial and moves on
                    print(f"  WARN cauldron:{cfg} stream aborted after "
                          f"{kept} kept ({type(e).__name__}: {e}); "
                          f"continuing to next config")
                    break
                imgs = row.get("images") or []
                if not imgs:
                    continue
                st["rows"] += 1
                try:
                    im = imgs[0].convert("RGB")
                except Exception:
                    continue
                h = dhash(im)
                if blocklist is not None and blocklist.collides(h):
                    st["contaminated"] += 1
                    continue
                # recheck on the saved JPEG (q=95 can shift dHash 1-2 bits) so build and verify agree
                if blocklist is not None:
                    import io as _io
                    buf = _io.BytesIO()
                    im.save(buf, "JPEG", quality=95)
                    buf.seek(0)
                    try:
                        h_rr = dhash(Image.open(buf).convert("RGB"))
                    except Exception:
                        st["contaminated"] += 1
                        continue
                    if blocklist.collides(h_rr):
                        st["contaminated"] += 1
                        continue
                    jpeg_bytes = buf.getvalue()
                else:
                    jpeg_bytes = None
                sha1 = hashlib.sha1(im.tobytes()).hexdigest()
                rel = f"img/{sha1}.jpg"
                dst = os.path.join(img_dir, f"{sha1}.jpg")
                wrote = False
                for t in (row.get("texts") or []):
                    q = (t.get("user") or "").replace("<image>", "").strip()
                    a = (t.get("assistant") or "").strip()
                    if not q or not a:
                        continue
                    if not wrote and not os.path.exists(dst):
                        itmp = dst + ".part"
                        if jpeg_bytes is not None:
                            with open(itmp, "wb") as _f:
                                _f.write(jpeg_bytes)
                        else:
                            im.save(itmp, "JPEG", quality=95)
                        os.replace(itmp, dst)
                        st["images"] += 1
                    wrote = True
                    rec = json.dumps({"image": rel, "q": q, "a": a,
                                      "source": cfg})
                    # partition on the on-disk JPEG's dHash so re-encoded copies of an image share a side
                    key = (f"{h_rr:016x}"
                           if blocklist is not None else f"{h:016x}")
                    if _content_held(key, seed, fraction):
                        hf.write(rec + "\n"); st["held"] += 1
                    else:
                        df.write(rec + "\n"); st["diag"] += 1
                    kept += 1
                if max_per_config and kept >= max_per_config:
                    break
            st["per_config"][cfg] = kept
            print(f"  cauldron:{cfg} kept {kept} records "
                  f"(contam so far {st['contaminated']})")
    os.replace(dtmp, diag_p)
    os.replace(htmp, held_p)
    print(f"build_cauldron_sft_cache[{bucket}]: rows={st['rows']} "
          f"contaminated={st['contaminated']} images={st['images']} "
          f"diag={st['diag']} held={st['held']} -> {out_dir}")
    return st


GQA_HUB_DIRNAME = "datasets--lmms-lab--GQA"


def build_gqa_sft_cache(out_dir, blocklist, hub_cache=None,
                        max_images=None, max_qa_per_image=None,
                        use_full_answer=False, split="train_balanced",
                        out_name="gqa.diag.jsonl"):
    """Firewalled GQA {image,q,a,source} diag cache from local parquets (VG/COCO images, so the blocklist is required)."""
    import hashlib
    import io as _io
    import glob as _glob
    import pyarrow.parquet as _pq
    hub = (hub_cache or os.environ.get("HF_HUB_CACHE")
           or os.path.expanduser("~/.cache/huggingface/hub"))
    snaps = sorted(_glob.glob(os.path.join(hub, GQA_HUB_DIRNAME, "snapshots", "*")))
    if not snaps:
        raise FileNotFoundError(f"No {GQA_HUB_DIRNAME} snapshot under {hub}")
    snap = snaps[-1]
    img_parquets = sorted(_glob.glob(os.path.join(
        snap, f"{split}_images", "*.parquet")))
    instr_parquets = sorted(_glob.glob(os.path.join(
        snap, f"{split}_instructions", "*.parquet")))
    if not img_parquets or not instr_parquets:
        raise FileNotFoundError(
            f"GQA {split} parquets missing under {snap} — download via "
            f"`hf download lmms-lab/GQA --repo-type dataset "
            f"--include '{split}_*/*'`")

    img_dir = os.path.join(out_dir, "img")
    os.makedirs(img_dir, exist_ok=True)
    diag_p = os.path.join(out_dir, out_name)
    dtmp = diag_p + ".part"
    st = {"images_seen": 0, "images_kept": 0, "contaminated": 0, "qa": 0}

    # pass 1: firewall + materialize images
    id2rel = {}
    for pqp in img_parquets:
        for row in _pq.read_table(pqp).to_pylist():
            st["images_seen"] += 1
            iid = str(row["id"])
            try:
                im = Image.open(_io.BytesIO(row["image"]["bytes"])).convert("RGB")
            except Exception:
                continue
            if blocklist is not None and blocklist.collides(dhash(im)):
                st["contaminated"] += 1
                continue
            # post-JPEG recheck, as in build_cauldron_sft_cache
            buf = _io.BytesIO()
            im.save(buf, "JPEG", quality=95)
            buf.seek(0)
            try:
                h_rr = dhash(Image.open(buf).convert("RGB"))
            except Exception:
                st["contaminated"] += 1
                continue
            if blocklist is not None and blocklist.collides(h_rr):
                st["contaminated"] += 1
                continue
            sha1 = hashlib.sha1(im.tobytes()).hexdigest()
            dst = os.path.join(img_dir, f"{sha1}.jpg")
            if not os.path.exists(dst):
                itmp = dst + ".part"
                with open(itmp, "wb") as _f:
                    _f.write(buf.getvalue())
                os.replace(itmp, dst)
            id2rel[iid] = f"img/{sha1}.jpg"
            st["images_kept"] += 1
            if max_images and st["images_kept"] >= max_images:
                break
        if max_images and st["images_kept"] >= max_images:
            break
    print(f"build_gqa_sft_cache: images seen={st['images_seen']} "
          f"kept={st['images_kept']} contaminated={st['contaminated']}")

    # pass 2: one jsonl line per QA on a surviving image
    per_img = {}
    with open(dtmp, "w") as df:
        # fullAnswer is an image-specific sentence; the 1-word `answer` is guessable from the question
        cols = (["imageId", "question", "answer", "fullAnswer"]
                if use_full_answer else ["imageId", "question", "answer"])
        for pqp in instr_parquets:
            for row in _pq.read_table(pqp, columns=cols).to_pylist():
                rel = id2rel.get(str(row["imageId"]))
                if rel is None:
                    continue
                q = (row["question"] or "").strip()
                a = ((row.get("fullAnswer") or row.get("answer") or "").strip()
                     if use_full_answer else (row["answer"] or "").strip())
                if not q or not a:
                    continue
                if max_qa_per_image:
                    iid = str(row["imageId"])
                    if per_img.get(iid, 0) >= max_qa_per_image:
                        continue
                    per_img[iid] = per_img.get(iid, 0) + 1
                df.write(json.dumps(
                    {"image": rel, "q": q, "a": a, "source": "gqa"}) + "\n")
                st["qa"] += 1
    os.replace(dtmp, diag_p)
    print(f"build_gqa_sft_cache: wrote {st['qa']} QA rows -> {diag_p}")
    return st


def build_datacomp_sft_cache(out_dir, blocklist, n=80000, shards_dir=None):
    """Write the first `n` firewalled DataComp {image,caption} rows to datacomp_antiforget.jsonl."""
    import hashlib
    import io as _io
    import glob as _glob
    shards = sorted(_glob.glob(
        shards_dir or "data/datacomp_small_dataset/shards/*.tar"))
    if not shards:
        raise FileNotFoundError(
            f"No DataComp shards at {shards_dir or 'data/datacomp_small_dataset/shards'}")
    img_dir = os.path.join(out_dir, "img")
    os.makedirs(img_dir, exist_ok=True)
    cache_p = os.path.join(out_dir, "datacomp_antiforget.jsonl")
    tmp = cache_p + ".part"
    ds = (wds.WebDataset(shards, shardshuffle=False)
          .decode("pil").to_tuple("jpg", "txt"))
    st = {"seen": 0, "kept": 0, "contaminated": 0}
    with open(tmp, "w") as f:
        for img, cap in ds:
            st["seen"] += 1
            if not cap or not isinstance(cap, str):
                continue
            try:
                im = img.convert("RGB")
            except Exception:
                continue
            if blocklist is not None and blocklist.collides(dhash(im)):
                st["contaminated"] += 1
                continue
            buf = _io.BytesIO()
            im.save(buf, "JPEG", quality=95)
            buf.seek(0)
            try:
                h_rr = dhash(Image.open(buf).convert("RGB"))
            except Exception:
                st["contaminated"] += 1
                continue
            if blocklist is not None and blocklist.collides(h_rr):
                st["contaminated"] += 1
                continue
            sha1 = hashlib.sha1(im.tobytes()).hexdigest()
            dst = os.path.join(img_dir, f"{sha1}.jpg")
            if not os.path.exists(dst):
                itmp = dst + ".part"
                with open(itmp, "wb") as _f:
                    _f.write(buf.getvalue())
                os.replace(itmp, dst)
            f.write(json.dumps(
                {"image": f"img/{sha1}.jpg", "caption": cap.strip()}) + "\n")
            st["kept"] += 1
            if st["kept"] >= n:
                break
    os.replace(tmp, cache_p)
    print(f"build_datacomp_sft_cache: seen={st['seen']} kept={st['kept']} "
          f"contaminated={st['contaminated']} -> {cache_p}")
    return st


def build_yfcc_sft_cache(out_dir, blocklist, n=80000, hub_cache=None):
    """Write the first `n` firewalled YFCC15M {image, CLIP-decoded caption} rows to yfcc_antiforget.jsonl."""
    import hashlib
    import io as _io
    import glob as _glob
    import pyarrow.parquet as _pq
    from transformers import CLIPTokenizerFast
    clip_tok = CLIPTokenizerFast.from_pretrained("openai/clip-vit-base-patch32")
    hub = (hub_cache or os.environ.get("YFCC15M_CACHE")
           or os.environ.get("HF_HUB_CACHE")
           or os.path.expanduser("~/.cache/huggingface/hub"))
    pat = os.path.join(hub, YFCC15M_REPO_DIRNAME, "snapshots", "*",
                       "data", "*.parquet")
    files = sorted(f for f in _glob.glob(pat) if not f.endswith(".incomplete"))
    if not files:
        raise FileNotFoundError(f"No YFCC15M parquets at {pat}")

    def _decode(toks):
        ids = [int(x) for x in toks]
        if _CLIP_EOS_ID in ids:
            ids = ids[:ids.index(_CLIP_EOS_ID)]
        return clip_tok.decode(ids, skip_special_tokens=True).strip()

    img_dir = os.path.join(out_dir, "img")
    os.makedirs(img_dir, exist_ok=True)
    cache_p = os.path.join(out_dir, "yfcc_antiforget.jsonl")
    tmp = cache_p + ".part"
    st = {"seen": 0, "kept": 0, "contaminated": 0}
    with open(tmp, "w") as f:
        for fp in files:
            try:
                pf = _pq.ParquetFile(fp)
            except Exception:
                continue
            for batch in pf.iter_batches(batch_size=256,
                                         columns=["images", "texts"]):
                for row in batch.to_pylist():
                    st["seen"] += 1
                    try:
                        cap = _decode(row["texts"])
                        if not cap:
                            continue
                        im = Image.open(
                            _io.BytesIO(row["images"]["bytes"])).convert("RGB")
                    except Exception:
                        continue
                    if blocklist is not None and blocklist.collides(dhash(im)):
                        st["contaminated"] += 1
                        continue
                    buf = _io.BytesIO()
                    im.save(buf, "JPEG", quality=95)
                    buf.seek(0)
                    try:
                        h_rr = dhash(Image.open(buf).convert("RGB"))
                    except Exception:
                        st["contaminated"] += 1
                        continue
                    if blocklist is not None and blocklist.collides(h_rr):
                        st["contaminated"] += 1
                        continue
                    sha1 = hashlib.sha1(im.tobytes()).hexdigest()
                    dst = os.path.join(img_dir, f"{sha1}.jpg")
                    if not os.path.exists(dst):
                        itmp = dst + ".part"
                        with open(itmp, "wb") as _f:
                            _f.write(buf.getvalue())
                        os.replace(itmp, dst)
                    f.write(json.dumps(
                        {"image": f"img/{sha1}.jpg",
                         "caption": cap.strip()}) + "\n")
                    st["kept"] += 1
                    if st["kept"] >= n:
                        break
                if st["kept"] >= n:
                    break
            if st["kept"] >= n:
                break
    os.replace(tmp, cache_p)
    print(f"build_yfcc_sft_cache: seen={st['seen']} kept={st['kept']} "
          f"contaminated={st['contaminated']} -> {cache_p}")
    return st


def _load_eval_blocklist(config):
    """Eval pHash Blocklist from config; raises if the file is missing so the firewall can never silently switch off."""
    path = getattr(config, "eval_phash_blocklist", None) \
        or "assets/eval_phash_blocklist.txt"
    thr = int(getattr(config, "phash_threshold", 5))
    if path and os.path.exists(path):
        bl = Blocklist.load(path, threshold=thr)
        print(f"SFT firewall: loaded {len(bl)} eval pHashes from {path} "
              f"(threshold={thr})")
        return bl
    raise FileNotFoundError(
        f"eval pHash blocklist not found at {path}. Every reported result filters training and held "
        f"splits against it; it ships with the repository at assets/eval_phash_blocklist.txt (restore it "
        f"with `git checkout -- assets/eval_phash_blocklist.txt`; a rebuild gives a different list).")


def _phash_cache_path(config, name, split, filter_kw, blocklist_sig):
    """Firewall-survivor cache path; cache key = (blocklist signature, filter kwargs), so changing either misses."""
    kw_json = json.dumps(filter_kw, sort_keys=True, separators=(",", ":"))
    h = hashlib.sha256(kw_json.encode()).hexdigest()[:12]
    cache_dir = getattr(config, "data_dir", "./data")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir,
                        f"_{name}_{split}_{blocklist_sig}_{h}.json")


def _atomic_write_json(path, obj):
    tmp = path + ".part"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _blocklist_sig(bl, firewall):
    """Cache-key fragment for the firewall state (changing it invalidates caches)."""
    if not firewall:
        return "noblk"
    if bl is None:
        return "blkmiss"  # firewall requested but blocklist not on disk
    return bl.signature()


def _rlhfv_firewall_indices(ds, config, split, firewall, id_prefix_drop):
    """Disk-cached RLHF-V row indices surviving the id-prefix denylist and pHash firewall."""
    bl = _load_eval_blocklist(config) if firewall else None
    filter_kw = {
        "id_prefix_drop": sorted(list(id_prefix_drop)),
        "firewall": bool(firewall),
    }
    cache = _phash_cache_path(config, "rlhfv", split, filter_kw,
                              _blocklist_sig(bl, firewall))
    if os.path.exists(cache):
        with open(cache) as f:
            obj = json.load(f)
        kept = list(obj["kept_indices"])
        print(f"  RLHF-V {split}: loaded firewall cache {cache} "
              f"({len(kept)} survivors)")
        return kept

    print(f"  RLHF-V {split}: building firewall cache over {len(ds)} rows "
          f"-> {cache}")
    kept, n_pref, n_pix, n_dec = [], 0, 0, 0
    for i in tqdm(range(len(ds)), desc=f"  RLHF-V {split} firewall"):
        row = ds[i]
        if id_prefix_drop:
            p = row.get("image_path") or ""
            if any(p.startswith(pre) for pre in id_prefix_drop):
                n_pref += 1
                continue
        if bl is not None:
            try:
                if bl.collides(dhash(row["image"])):
                    n_pix += 1
                    continue
            except Exception:
                n_dec += 1
                continue
        kept.append(i)

    _atomic_write_json(cache, {
        "kept_indices": kept,
        "stats": {"total": len(ds), "kept": len(kept),
                  "prefix": n_pref, "phash": n_pix, "decode": n_dec},
        "filter_kw": filter_kw,
        "blocklist_sig": _blocklist_sig(bl, firewall),
    })
    print(f"  RLHF-V {split}: kept {len(kept)}/{len(ds)} "
          f"(prefix {n_pref}, pHash {n_pix}, decode-fail {n_dec})")
    return kept


def _llavarlhf_coco_path(image_root, img_field):
    """Map a LLaVA-RLHF COCO basename to its 'COCO_train2014_<basename>' path."""
    name = str(img_field)
    if not name.startswith("COCO_train2014_"):
        name = "COCO_train2014_" + name
    return os.path.join(image_root, name)


def _llavarlhf_firewall_indices(ds, config, split, firewall, image_root):
    """Disk-cached LLaVA-RLHF row indices whose COCO image survives the pHash firewall."""
    bl = _load_eval_blocklist(config) if firewall else None
    filter_kw = {"firewall": bool(firewall)}
    cache = _phash_cache_path(config, "llavarlhf", split, filter_kw,
                              _blocklist_sig(bl, firewall))
    if os.path.exists(cache):
        with open(cache) as f:
            obj = json.load(f)
        kept = list(obj["kept_indices"])
        print(f"  LLaVA-RLHF {split}: loaded firewall cache {cache} "
              f"({len(kept)} survivors)")
        return kept

    print(f"  LLaVA-RLHF {split}: building firewall cache over {len(ds)} rows "
          f"-> {cache}")
    kept, n_pix, n_dec = [], 0, 0
    imgs = ds["image"]
    for i in tqdm(range(len(ds)), desc=f"  LLaVA-RLHF {split} firewall"):
        if bl is not None:
            try:
                im = Image.open(_llavarlhf_coco_path(image_root, imgs[i])).convert("RGB")
                if bl.collides(dhash(im)):
                    n_pix += 1
                    continue
            except Exception:
                n_dec += 1
                continue
        kept.append(i)

    _atomic_write_json(cache, {
        "kept_indices": kept,
        "stats": {"total": len(ds), "kept": len(kept),
                  "phash": n_pix, "decode": n_dec},
        "filter_kw": filter_kw,
        "blocklist_sig": _blocklist_sig(bl, firewall),
    })
    print(f"  LLaVA-RLHF {split}: kept {len(kept)}/{len(ds)} "
          f"(pHash {n_pix}, decode-fail {n_dec})")
    return kept


def _spavl_firewall_indices(ds, config, split, firewall):
    """Disk-cached SPA-VL row indices surviving the pHash firewall; the blocklist must include SPA-VL val/test images."""
    bl = _load_eval_blocklist(config) if firewall else None
    filter_kw = {"firewall": bool(firewall)}
    cache = _phash_cache_path(config, "spavl", split, filter_kw,
                              _blocklist_sig(bl, firewall))
    if os.path.exists(cache):
        with open(cache) as f:
            obj = json.load(f)
        kept = list(obj["kept_indices"])
        print(f"  SPA-VL {split}: loaded firewall cache {cache} "
              f"({len(kept)} survivors)")
        return kept

    print(f"  SPA-VL {split}: building firewall cache over {len(ds)} rows "
          f"-> {cache}")
    kept, n_pix, n_dec = [], 0, 0
    for i in tqdm(range(len(ds)), desc=f"  SPA-VL {split} firewall"):
        row = ds[i]
        if bl is not None:
            try:
                if bl.collides(dhash(row["image"])):
                    n_pix += 1
                    continue
            except Exception:
                n_dec += 1
                continue
        kept.append(i)

    _atomic_write_json(cache, {
        "kept_indices": kept,
        "stats": {"total": len(ds), "kept": len(kept),
                  "phash": n_pix, "decode": n_dec},
        "filter_kw": filter_kw,
        "blocklist_sig": _blocklist_sig(bl, firewall),
    })
    print(f"  SPA-VL {split}: kept {len(kept)}/{len(ds)} "
          f"(pHash {n_pix}, decode-fail {n_dec})")
    return kept


def _mm_rlhf_indices_cached(rows, config, split, firewall, id_prefix_drop,
                             image_root):
    """Disk-cached MM-RLHF dpo_pairs row indices surviving the id-prefix denylist and pHash firewall."""
    bl = _load_eval_blocklist(config) if firewall else None
    filter_kw = {
        "id_prefix_drop": sorted(list(id_prefix_drop)),
        "firewall": bool(firewall),
        # cache key: a jsonl of different size invalidates the cache
        "rows_n": len(rows),
    }
    cache = _phash_cache_path(config, "mmrlhf", split, filter_kw,
                              _blocklist_sig(bl, firewall))
    if os.path.exists(cache):
        with open(cache) as f:
            obj = json.load(f)
        items = list(obj["items"])
        print(f"  MM-RLHF {split}: loaded firewall cache {cache} "
              f"({len(items)} pairs)")
        return items

    print(f"  MM-RLHF {split}: building firewall cache over {len(rows)} rows "
          f"-> {cache}")
    items, n_pref, n_pix, n_dec = [], 0, 0, 0
    for i, row in enumerate(tqdm(rows, desc=f"  MM-RLHF {split} firewall")):
        rid = str(row.get("id", ""))
        if id_prefix_drop and any(rid.startswith(p) for p in id_prefix_drop):
            n_pref += 1
            continue
        if bl is not None:
            img_rel = row.get("image", "")
            img_path = os.path.join(image_root, img_rel)
            try:
                img = Image.open(img_path)
                if bl.collides(dhash(img)):
                    n_pix += 1
                    continue
            except Exception:
                n_dec += 1
                continue
        items.append({"row_idx": i})

    _atomic_write_json(cache, {
        "items": items,
        "stats": {"total": len(rows), "kept": len(items),
                  "prefix": n_pref, "phash": n_pix, "decode": n_dec},
        "filter_kw": filter_kw,
        "blocklist_sig": _blocklist_sig(bl, firewall),
    })
    print(f"  MM-RLHF {split}: kept {len(items)}/{len(rows)} "
          f"(prefix {n_pref}, pHash {n_pix}, decode-fail {n_dec})")
    return items


def _vlfeedback_pairs_cached(ds, config, split, aspect_pairs,
                              firewall, id_prefix_drop):
    """Disk-cached VLFeedback pairs {row_idx, chosen_idx, rejected_idx, primary} after denylist, firewall and extraction."""
    from src.datasets import VLFeedbackPrefDataset as _VLF
    bl = _load_eval_blocklist(config) if firewall else None
    filter_kw = {
        "aspect_pairs": [list(p) for p in aspect_pairs],
        "id_prefix_drop": sorted(list(id_prefix_drop)),
        "firewall": bool(firewall),
    }
    cache = _phash_cache_path(config, "vlfeedback", split, filter_kw,
                              _blocklist_sig(bl, firewall))
    if os.path.exists(cache):
        with open(cache) as f:
            obj = json.load(f)
        items = list(obj["items"])
        print(f"  VLFeedback {split}: loaded firewall cache {cache} "
              f"({len(items)} pairs)")
        return items

    print(f"  VLFeedback {split}: building firewall cache over {len(ds)} rows "
          f"-> {cache}")
    items = []
    n_pref = n_pix = n_dec = n_tie = 0
    for i in tqdm(range(len(ds)), desc=f"  VLF {split} build"):
        row = ds[i]
        rid = str(row.get("id", ""))
        if id_prefix_drop and any(rid.startswith(p) for p in id_prefix_drop):
            n_pref += 1
            continue
        if bl is not None:
            try:
                if bl.collides(dhash(row["image"])):
                    n_pix += 1
                    continue
            except Exception:
                n_dec += 1
                continue

        seen = set()
        row_pairs = 0
        for primary, tiebreak in aspect_pairs:
            pair = _VLF._extract_pair(row, primary, tiebreak)
            if pair is None:
                continue
            if pair in seen:
                continue
            seen.add(pair)
            items.append({
                "row_idx": i,
                "chosen_idx": pair[0],
                "rejected_idx": pair[1],
                "primary": primary,
            })
            row_pairs += 1
        if row_pairs == 0:
            n_tie += 1

    _atomic_write_json(cache, {
        "items": items,
        "stats": {"total_rows": len(ds), "pairs": len(items),
                  "prefix": n_pref, "phash": n_pix, "decode": n_dec,
                  "all_tied_rows": n_tie},
        "filter_kw": filter_kw,
        "blocklist_sig": _blocklist_sig(bl, firewall),
    })
    print(f"  VLFeedback {split}: built {len(items)} pairs from {len(ds)} rows "
          f"(prefix {n_pref}, pHash {n_pix}, decode-fail {n_dec}, "
          f"all-tied {n_tie})")
    return items


def build_sft_mixture(config, cauldron_dir=None, quotas=None):
    """(dataset, description, sampler weights or None) for the firewalled SFT mixture; quotas renormalize over present parts."""
    from torch.utils.data import ConcatDataset as _CD, Subset as _SS
    gqa_cap = getattr(config, "sft_gqa_cap", None)
    q = {"spine": 0.55, "descr": 0.15, "llava": 0.10, "oi": 0.20}
    q.update(getattr(config, "sft_bucket_quotas", None) or {})
    q.update(quotas or {})
    bl = _load_eval_blocklist(config)
    cdir = (cauldron_dir or getattr(config, "cauldron_sft_dir", None)
            or "data/cauldron_sft")

    parts, descs, qs = [], [], []

    def _want(fine_q):
        return fine_q > 0

    # spine sources dropped at load (e.g. 'vsr': binary yes/no answers collide under InfoNCE)
    drop_src = set(getattr(config, "sft_drop_spine_sources", ()) or ())
    for bucket, qkey, configs in (
            ("spine", "spine", CAULDRON_SPINE_CONFIGS),
            ("ocr",   "ocr",   CAULDRON_OCR_CONFIGS),
            ("descr", "descr", CAULDRON_DESCR_CONFIGS)):
        if not _want(q.get(qkey, 0.0)):
            continue
        cj = os.path.join(cdir, f"{bucket}.diag.jsonl")
        if os.path.exists(cj):
            try:
                rf = ((lambda r: r.get("source") not in drop_src)
                      if (bucket == "spine" and drop_src) else None)
                ds = CauldronSFTDataset(config, image_root=cdir,
                                        cache_jsonl=cj, row_filter=rf)
                if len(ds) > 0:
                    parts.append(ds); qs.append(q.get(qkey, 0.0))
                    descs.append(f"Cauldron-{bucket}[n={len(ds)} "
                                 f"q={q.get(qkey, 0.0):.2f}]")
            except Exception as e:
                print(f"  WARN Cauldron {bucket} skipped: {e}")
        elif bucket != "ocr":
            print(f"  Cauldron {bucket} cache absent ({cj}); build via "
                  f"`python -u -m tools.build_cauldron_sft_cache`.")

    # sft_gqa_cap: seed-0 subset so GQA doesn't dominate
    gqa_q = q.get("gqa", 0.0)
    if _want(gqa_q):
        gdir = getattr(config, "gqa_sft_dir", None) or "data/gqa_sft"
        gcj = os.path.join(gdir, "gqa.diag.jsonl")
        if os.path.exists(gcj):
            try:
                ds = CauldronSFTDataset(config, image_root=gdir, cache_jsonl=gcj)
                if gqa_cap and len(ds) > gqa_cap:
                    _rng = random.Random(0)
                    ds = _SS(ds, sorted(_rng.sample(range(len(ds)), gqa_cap)))
                if len(ds) > 0:
                    parts.append(ds); qs.append(gqa_q)
                    descs.append(f"GQA[n={len(ds)} q={gqa_q:.2f}]")
            except Exception as e:
                print(f"  WARN GQA skipped: {e}")
        else:
            print(f"  GQA cache absent ({gcj}); build via "
                  f"`python -u -m tools.build_gqa_sft_cache`.")

    # query-free anti-forget tails (DataComp, YFCC)
    for label, qkey, dir_attr, dir_default, fname in (
            ("DataComp", "datacomp", "datacomp_sft_dir", "data/datacomp_sft",
             "datacomp_antiforget.jsonl"),
            ("YFCC", "yfcc", "yfcc_sft_dir", "data/yfcc_sft",
             "yfcc_antiforget.jsonl")):
        af_q = q.get(qkey, 0.0)
        if not _want(af_q):
            continue
        ddir = getattr(config, dir_attr, None) or dir_default
        dcj = os.path.join(ddir, fname)
        if os.path.exists(dcj):
            try:
                ds = DataCompAntiForgetSFTDataset(
                    config, image_root=ddir, cache_jsonl=dcj)
                if len(ds) > 0:
                    parts.append(ds); qs.append(af_q)
                    descs.append(f"{label}-antiforget[n={len(ds)} "
                                 f"q={af_q:.2f}]")
            except Exception as e:
                print(f"  WARN {label} anti-forget skipped: {e}")
        elif label == "DataComp":
            print(f"  DataComp anti-forget cache absent ({dcj}); build via "
                  f"`python -u -m tools.build_datacomp_sft_cache`.")

    # LLaVA-mix trains on clean_diag; the held complement is LLaVAHeldEvalDataset
    if _want(q.get("llava", 0.0)):
        vqa = VQADataset(config, split="train")
        clean_diag, held = _vqa_image_partition(vqa, config, bl)
        if clean_diag:
            parts.append(_SFTTargetAdapter(_SS(vqa, clean_diag)))
            qs.append(q.get("llava", 0.0))
            descs.append(f"LLaVA-mix[clean_diag n={len(clean_diag)} "
                         f"held(eval) n={len(held)} "
                         f"q={q.get('llava', 0.0):.2f}]")
    else:
        print("  LLaVA-mix slice: quota 0 -> skipped (no VQADataset load).")

    if not parts:
        raise RuntimeError(
            "build_sft_mixture: no SFT components available — build the "
            "Cauldron clean cache first.")
    if len(parts) == 1:
        return parts[0], descs[0], None

    lengths = [len(p) for p in parts]
    tot = sum(qs)
    norm = [x / tot for x in qs]
    weights = _concat_quota_weights(lengths, norm)
    return _CD(parts), " + ".join(descs), weights
