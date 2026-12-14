from dataclasses import dataclass
import torch
from dotenv import load_dotenv

# HF_TOKEN for the gated models
load_dotenv()


# the exact versions used in the paper
REVISIONS = {
    "openbmb/RLHF-V-Dataset": "1d8e9804b59e9da64ad7b1e17d505869ab9b2ad3",
    "zhiqings/LLaVA-Human-Preference-10K": "e60c9e520dde0c331f1b833ec991789ed238554c",
    "MMInstruction/VLFeedback": "137dcea93e7667decc117c54b60f7401c6903310",
    "sqrti/SPA-VL": "0e75b34a9e803a236873420c8680de3889befd62",
    "yifanzhang114/MM-RLHF": "29cfeea5929979d12b42a8f30201e03c188408a6",
    "HuggingFaceH4/llava-instruct-mix-vsft": "4c04c8302cb25a9c7ee48d2dfda99308d432f87c",
    "HuggingFaceM4/the_cauldron": "847a98a779b1652d65111daf20c972dfcd333605",
    "lmms-lab/GQA": "a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8",
    "facebook/PLM-Image-Auto": "0d00690c035bf82c4f2afd9a33f5bfbc206c38a3",
    "lmms-lab/POPE": "4db1276663dfa5eb8ad16a52d24c31a09e470896",
    "Monosail/POPEv2": "65825dffeb8ce0cc317a5cb2cb501cab85e3d2d6",
    "PKU-Alignment/PKU-SafeRLHF-V": "1078f0234dccd7c508aba4ea3fa404b54c0bb006",
    "MMInstruction/VL-RewardBench": "0e6e62701eba92818a69ce95af0ed7aa0648b176",
    "ONE-Lab/MLLM-as-a-Judge": "a9d489d62b86bfc325dc25cf62dd3c695690f241",
    "lmarena-ai/VisionArena-Battle": "a41d58f15caa3e2d9685774153d2bc815b943d96",
    "Kaichengalex/YFCC15M": "fc79df6bae9cbceac054a5d2598c168dfd8fe39b",
    "facebook/vjepa2-vitl-fpc64-256": "b3c1679b7c34d3255ef3547f27c7b226aefab26f",
    "meta-llama/Llama-3.2-1B": "4e20de362430cd3b72f300e6b0f18e50e7166e08",
    "google/embeddinggemma-300m": "57c266a740f537b4dc058e1b0cda161fd15afa75",
    "Qwen/Qwen3-Embedding-0.6B": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "openai/clip-vit-base-patch32": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
}


# one config for every stage, apply_*_profile() switches between them
@dataclass
class Config:
    # paths
    output_dir: str = "./checkpoints"
    data_dir: str = "./data"

    # VL-JEPA components (VL-JEPA Sec. 3.1)
    x_encoder_source: str = "facebook/vjepa2-vitl-fpc64-256"
    predictor_source: str = "meta-llama/Llama-3.2-1B"
    y_encoder_source: str = "google/embeddinggemma-300m"

    # only for Qwen3-Embedding, which is causal by default
    y_encoder_bidirectional: bool = False

    # architecture dimensions
    x_encoder_dim: int = 1024      # ViT-L output dim
    predictor_dim: int = 2048      # Llama-3.2-1B hidden dim
    target_dim: int = 1536         # shared embedding space (VL-JEPA Sec. 3.1)

    num_predictor_layers: int = 8  # last 8 Llama layers (VL-JEPA Sec. 3.1)

    # pretraining data: "datacomp_yfcc" (used in the paper) or "datacomp"
    data_mixture: str = "datacomp_yfcc"

    # active values, set by apply_*_profile()
    active_profile: str = "base"
    batch_size: int = 512
    epochs: int = 1

    lr_predictor: float = 1e-4
    lr_y_encoder: float = 5e-6

    # max tokens for the query and the answer (VL-JEPA Sec. 3.1)
    query_max_seq_len: int = 512
    max_seq_len: int = 512

    # an image is repeated num_frames times to look like a video (VL-JEPA Sec. 3.1)
    num_frames: int = 2
    resolution: int = 256

    # pretraining profile
    batch_size_base: int = 16
    epochs_base: int = 1
    query_max_seq_len_base: int = 512
    max_seq_len_base: int = 512

    # Y-Encoder lr is 0.05 x the Predictor lr in every stage (VL-JEPA Sec. 3.1)
    Y_LR_MULTIPLIER: float = 0.05
    lr_predictor_base: float = 5e-5      # pretraining (VL-JEPA Sec. 3.2)
    lr_predictor_sft: float = 1e-4       # SFT

    # InfoNCE temperature
    temperature: float = 0.07

    # preference training profile
    batch_size_alignment: int = 32
    epochs_alignment: int = 3
    query_max_seq_len_alignment: int = 512
    max_seq_len_alignment: int = 512

    lr_predictor_alignment: float = 5e-6
    lr_y_encoder_alignment: float = 2.5e-7

    # eval profile, same lengths as training so long responses are not cut
    batch_size_eval: int = 32
    query_max_seq_len_eval: int = 512
    max_seq_len_eval: int = 512

    # JEPO defaults (JEPO Eq. 4 and Eq. 6)
    beta: float = 5.0              # scale on the cosine gap
    gamma: float = 1.0             # target margin; effective margin is gamma/beta
    lambda_reg: float = 0.5        # InfoNCE anchor weight

    pref_weight: float = 0.75      # preference loss weight
    max_grad_norm: float = 1.0

    # freeze flags for ablations, the X-Encoder is always frozen
    freeze_predictor: bool = False
    freeze_y_encoder: bool = False

    # text wrapped around each question and answer
    sft_query_template: str = "Question: {q} Answer:"
    sft_answer_template: str = "task: sentence similarity | query: {a}"

    # OpenImages files for the anchor data
    plm_image_root: str = None

    # SFT data, and the hash list used to drop images that appear in the eval sets
    cauldron_sft_dir: str = "data/cauldron_sft"
    eval_phash_blocklist: str = "assets/eval_phash_blocklist.txt"
    phash_threshold: int = 5                  # max differing bits to count as the same image
    sft_bucket_quotas: dict = None

    mm_rlhf_dir: str = "data/mm_rlhf"

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 10

    # env variables switch the Y-Encoder to Qwen3 in every script
    def __post_init__(self):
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

    # pretraining
    def apply_base_profile(self):
        self.active_profile = "base"
        self.batch_size = self.batch_size_base
        self.epochs = self.epochs_base

        self.lr_predictor = self.lr_predictor_base
        self.lr_y_encoder = self.Y_LR_MULTIPLIER * self.lr_predictor

        self.query_max_seq_len = self.query_max_seq_len_base
        self.max_seq_len = self.max_seq_len_base
        return self

    # preference training
    def apply_alignment_profile(self):
        self.active_profile = "alignment"
        self.batch_size = self.batch_size_alignment
        self.epochs = self.epochs_alignment

        self.lr_predictor = self.lr_predictor_alignment
        self.lr_y_encoder = self.lr_y_encoder_alignment

        self.query_max_seq_len = self.query_max_seq_len_alignment
        self.max_seq_len = self.max_seq_len_alignment
        return self

    # evaluation
    def apply_eval_profile(self):
        self.active_profile = "eval"
        self.batch_size = self.batch_size_eval
        self.query_max_seq_len = self.query_max_seq_len_eval
        self.max_seq_len = self.max_seq_len_eval
        return self

    # supervised finetuning, trains the Predictor and the Y-Encoder
    def apply_sft_profile(self):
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

    # one-line summary for the logs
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