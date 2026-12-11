from dataclasses import dataclass
import torch


@dataclass
class Config:
    output_dir: str = "./checkpoints"
    data_dir: str = "./data"

    x_encoder_source: str = "facebook/vjepa2-vitl-fpc64-256"
    predictor_source: str = "meta-llama/Llama-3.2-1B"
    y_encoder_source: str = "google/embeddinggemma-300m"

    # Bidirectional Y-encoder mask, needed for decoder-only embedders (Qwen3-Embedding).
    y_encoder_bidirectional: bool = False

    x_encoder_dim: int = 1024      # ViT-L output dim
    predictor_dim: int = 2048      # Llama-3.2-1B hidden dim
    target_dim: int = 1536         # shared embedding space

    num_predictor_layers: int = 8  # last 8 transformer layers

    # Pretraining mixture: "datacomp_yfcc" (paper's mixed stage) or "datacomp".
    data_mixture: str = "datacomp_yfcc"

    # Active values, set by apply_*_profile()
    active_profile: str = "base"
    batch_size: int = 512
    epochs: int = 1

    lr_predictor: float = 1e-4
    lr_y_encoder: float = 5e-6

    query_max_seq_len: int = 512
    max_seq_len: int = 512

    num_frames: int = 2
    resolution: int = 256

    # Pretraining profile
    batch_size_base: int = 16
    epochs_base: int = 1
    query_max_seq_len_base: int = 512
    max_seq_len_base: int = 512

    # Y-encoder LR = Y_LR_MULTIPLIER x predictor LR in every stage (VL-JEPA rule).
    Y_LR_MULTIPLIER: float = 0.05
    lr_predictor_base: float = 5e-5      # pretrain
    lr_predictor_sft: float = 1e-4       # SFT

    temperature: float = 0.07

    # Alignment profile; 512 avoids truncating long candidates (VL-RB responses run 48-136 words).
    batch_size_alignment: int = 32
    epochs_alignment: int = 3
    query_max_seq_len_alignment: int = 512
    max_seq_len_alignment: int = 512

    # Y-encoder LR = 0.05 x predictor LR.
    lr_predictor_alignment: float = 5e-6
    lr_y_encoder_alignment: float = 2.5e-7

    # Eval profile; 512 matches training, shorter truncation confounds the win/lose ranking.
    batch_size_eval: int = 32
    query_max_seq_len_eval: int = 512
    max_seq_len_eval: int = 512

    # Headline JEPO defaults (paper Eq. 4 and Eq. 6); ablations override on CLI.
    beta: float = 5.0              # margin scale in L_pref
    gamma: float = 1.0             # target margin; effective margin is gamma/beta
    lambda_reg: float = 0.5        # InfoNCE anchor weight

    pref_weight: float = 0.75
    max_grad_norm: float = 1.0

    # Ablation freeze flags (X-encoder is always frozen)
    freeze_predictor: bool = False
    freeze_y_encoder: bool = False

    # Defaults reproduce the released SFT checkpoints; "{q}" / "{a}" gives the no-wrapper form.
    sft_query_template: str = "Question: {q} Answer:"
    sft_answer_template: str = "task: sentence similarity | query: {a}"

    # Preference candidates always use the EmbeddingGemma STS prefix (BaseJEPADataset.format_pref_candidate).

    # OpenImages (PLM) images for the preference-stage PLM anchor.
    plm_image_root: str = None

    # Cauldron SFT blend and the eval pHash firewall (also used by firewall=True preference loaders).
    cauldron_sft_dir: str = "data/cauldron_sft"
    eval_phash_blocklist: str = "assets/eval_phash_blocklist.txt"
    phash_threshold: int = 5                  # dHash Hamming firewall radius
    sft_bucket_quotas: dict = None

    mm_rlhf_dir: str = "data/mm_rlhf"

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 10

    def __post_init__(self):
        # Env overrides select the Qwen3 second base everywhere; logged since a silent flip corrupts embeddings.
        import os, sys
        for env, attr in (("Y_ENCODER_SOURCE", "y_encoder_source"),):
            val = os.environ.get(env)
            if val is not None and val != getattr(self, attr):
                print(f"[Config] {env}={val!r} overrides {attr} default "
                      f"{getattr(self, attr)!r}", file=sys.stderr, flush=True)
                setattr(self, attr, val)
        bidir_env = os.environ.get("Y_ENCODER_BIDIRECTIONAL")
        if bidir_env is not None:
            bidir_val = bidir_env.strip().lower() in ("1", "true", "yes", "on")
            if bidir_val != self.y_encoder_bidirectional:
                print(f"[Config] Y_ENCODER_BIDIRECTIONAL={bidir_env!r} overrides "
                      f"y_encoder_bidirectional default {self.y_encoder_bidirectional}",
                      file=sys.stderr, flush=True)
                self.y_encoder_bidirectional = bidir_val

    def apply_base_profile(self):
        self.active_profile = "base"
        self.batch_size = self.batch_size_base
        self.epochs = self.epochs_base

        self.lr_predictor = self.lr_predictor_base
        self.lr_y_encoder = self.Y_LR_MULTIPLIER * self.lr_predictor

        self.query_max_seq_len = self.query_max_seq_len_base
        self.max_seq_len = self.max_seq_len_base
        return self

    def apply_alignment_profile(self):
        self.active_profile = "alignment"
        self.batch_size = self.batch_size_alignment
        self.epochs = self.epochs_alignment

        self.lr_predictor = self.lr_predictor_alignment
        self.lr_y_encoder = self.lr_y_encoder_alignment

        self.query_max_seq_len = self.query_max_seq_len_alignment
        self.max_seq_len = self.max_seq_len_alignment
        return self

    def apply_eval_profile(self):
        self.active_profile = "eval"
        self.batch_size = self.batch_size_eval
        self.query_max_seq_len = self.query_max_seq_len_eval
        self.max_seq_len = self.max_seq_len_eval
        return self

    def apply_sft_profile(self):
        """Query-conditioned SFT: pretrain's bidirectional InfoNCE, X frozen, Predictor + Y trained."""
        self.active_profile = "sft"
        self.batch_size = self.batch_size_base
        self.epochs = 1
        self.lr_predictor = self.lr_predictor_sft
        self.lr_y_encoder = self.Y_LR_MULTIPLIER * self.lr_predictor
        self.query_max_seq_len = self.query_max_seq_len_base
        self.max_seq_len = self.max_seq_len_base
        self.freeze_predictor = False
        self.freeze_y_encoder = False
        return self

    def summary(self):
        return (
            f"profile={self.active_profile} | "
            f"batch_size={self.batch_size} | "
            f"epochs={self.epochs} | "
            f"lr_predictor={self.lr_predictor} | "
            f"lr_y_encoder={self.lr_y_encoder} | "
            f"query_max_seq_len={self.query_max_seq_len} | "
            f"max_seq_len={self.max_seq_len} | "
            f"freeze_predictor={self.freeze_predictor} | "
            f"freeze_y_encoder={self.freeze_y_encoder}"
        )