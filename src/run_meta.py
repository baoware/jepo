"""Eval provenance: ranking metrics shift ~0.2 points with batch size and GPU, so record both."""
import os
import socket

import torch


def provenance(batch_size=None, ckpt=None, **extra):
    """batch_size must be the value actually used after any cfg fallback, not the raw CLI flag."""
    meta = {
        "batch_size": batch_size,
        "gpu": (torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else "cpu"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "host": socket.gethostname(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    if ckpt:
        # size + mtime detect replacement without hashing a 3.4GB checkpoint
        path = ckpt if os.path.isabs(ckpt) else os.path.join("checkpoints", ckpt)
        if os.path.exists(path):
            st = os.stat(path)
            meta["ckpt_bytes"] = st.st_size
            meta["ckpt_mtime"] = int(st.st_mtime)
    meta.update(extra)
    return meta


def banner(meta):
    """One-line form for plain .log files."""
    keys = ("batch_size", "gpu", "torch", "cuda", "slurm_job", "host")
    return "PROVENANCE " + " | ".join(
        f"{k}={meta[k]}" for k in keys if meta.get(k) is not None)
