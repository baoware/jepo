import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
import transformers
from src.config import REVISIONS
transformers.logging.set_verbosity_error()

# small-scale reimplementation of VL-JEPA (arXiv 2512.10942), sections cited below
# maps (image, query) to a predicted embedding and scores it against encoded text
class VL_JEPA(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # X-Encoder: V-JEPA 2 ViT-L (VL-JEPA Sec. 3.1)
        print(f"Initializing X-Encoder from {config.x_encoder_source}...")
        print("----------")
        self.x_encoder = AutoModel.from_pretrained(
            config.x_encoder_source,
            revision=REVISIONS.get(config.x_encoder_source),
            torch_dtype=torch.float32
        )

        # frozen in every stage
        self.x_encoder.eval()
        for p in self.x_encoder.parameters():
            p.requires_grad = False

        # project vision tokens to the Predictor dim
        self.x_proj = nn.Linear(config.x_encoder_dim, config.predictor_dim)

        # Predictor: last 8 layers of Llama-3.2-1B (VL-JEPA Sec. 3.1)
        print(f"Initializing Predictor from {config.predictor_source}...")
        print("----------")
        
        self.predictor_model = AutoModel.from_pretrained(
            config.predictor_source,
            revision=REVISIONS.get(config.predictor_source),
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        )

        self.predictor_model.gradient_checkpointing_enable()
        self.predictor_model.config.use_cache = False
        
        # freeze the full model first
        self.predictor_model.eval()
        for param in self.predictor_model.parameters():
            param.requires_grad = False

        # keep only the last num_predictor_layers layers
        if hasattr(self.predictor_model, "layers"):
            layer_list = self.predictor_model.layers
            self.predictor_model.layers = nn.ModuleList(layer_list[-config.num_predictor_layers:])
        elif hasattr(self.predictor_model, "model") and hasattr(self.predictor_model.model, "layers"):
            layer_list = self.predictor_model.model.layers
            self.predictor_model.model.layers = nn.ModuleList(layer_list[-config.num_predictor_layers:])
        else:
            raise AttributeError("Could not find layers to truncate.")
        
        # unfreeze what is left
        for param in self.predictor_model.parameters():
            param.requires_grad = True

        # Llama token embedding, used to embed the query
        self.predictor_embed = self.predictor_model.get_input_embeddings()

        # frozen in pretraining, trained in SFT and preference training
        for p in self.predictor_embed.parameters():
            p.requires_grad = False

        # queries are padded with eos, so eos marks the [PAD] tokens
        _pred_tok = AutoTokenizer.from_pretrained(
            config.predictor_source, revision=REVISIONS.get(config.predictor_source))
        self._pred_pad_id = _pred_tok.eos_token_id

        # project predictions to the shared 1536-d space (VL-JEPA Sec. 3.1)
        self.predictor_head = nn.Linear(config.predictor_dim, config.target_dim)

        # Y-Encoder: EmbeddingGemma-300M (VL-JEPA Sec. 3.1)
        print(f"Initializing Y-Encoder from {config.y_encoder_source}...")
        print("----------")

        self.y_encoder = AutoModel.from_pretrained(
            config.y_encoder_source,
            revision=REVISIONS.get(config.y_encoder_source),
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )

        # checkpointing to save memory, non-reentrant since inputs are token ids
        if hasattr(self.y_encoder, "gradient_checkpointing_enable"):
            try:
                self.y_encoder.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.y_encoder.gradient_checkpointing_enable()
        if hasattr(self.y_encoder, "config"):
            self.y_encoder.config.use_cache = False

        # project targets to the same shared space
        y_dim = getattr(self.y_encoder.config, "hidden_size", 0)
        if y_dim == 0: y_dim = getattr(self.y_encoder.config, "d_model", 768)
        self.y_proj = nn.Linear(y_dim, config.target_dim)

    # (image, query) -> predicted target embedding
    def forward_predictor(self, video_pixel_values, query_ids):
        # encode frames: [B, T, C, H, W] -> [B, N_vis, Dim]
        with torch.no_grad():
            x_features = self.x_encoder.get_vision_features(video_pixel_values)

        # embed vision and query tokens
        x_embeds = self.x_proj(x_features)
        query_embeds = self.predictor_embed(query_ids)

        if x_embeds.dtype != query_embeds.dtype:
            x_embeds = x_embeds.to(query_embeds.dtype)

        # concatenate: [B, N_vis + L_query, Dim]
        inputs_embeds = torch.cat([x_embeds, query_embeds], dim=1)

        # mask out [PAD] query tokens, keep all vision tokens
        query_mask = (query_ids != self._pred_pad_id).long()
        query_mask = query_mask.to(device=inputs_embeds.device)
        batch_size, n_vis = x_embeds.shape[0], x_embeds.shape[1]
        vis_mask = torch.ones(
            batch_size, n_vis, dtype=query_mask.dtype, device=inputs_embeds.device
        )
        attn_mask = torch.cat([vis_mask, query_mask], dim=1)

        # no causal mask, so vision and query tokens attend to each other (VL-JEPA Sec. 3.1)
        # needs an explicit 4D mask, since Llama turns a 2D one back into a causal mask
        seq_len = inputs_embeds.shape[1]
        min_val = torch.finfo(inputs_embeds.dtype).min
        key_keep = attn_mask.to(torch.bool)[:, None, None, :]  # [B,1,1,S]
        allow = key_keep.expand(batch_size, 1, seq_len, seq_len).clone()
        # let every token see itself, otherwise [PAD] rows give NaN
        diag = torch.eye(seq_len, dtype=torch.bool, device=inputs_embeds.device)
        allow |= diag[None, None]
        bidir_mask = torch.zeros(
            batch_size, 1, seq_len, seq_len,
            dtype=inputs_embeds.dtype, device=inputs_embeds.device,
        )
        bidir_mask.masked_fill_(~allow, min_val)

        # forward pass through the Llama layers
        outputs = self.predictor_model(
            inputs_embeds=inputs_embeds,
            attention_mask=bidir_mask,
        )

        hidden_states = outputs.last_hidden_state

        # average pool over non-[PAD] tokens (VL-JEPA Sec. 3.1)
        mask_exp = attn_mask.unsqueeze(-1).to(hidden_states.dtype)
        summed = (hidden_states * mask_exp).sum(dim=1)
        counts = mask_exp.sum(dim=1).clamp(min=1e-9)
        pooled = (summed / counts).to(dtype=torch.float32)

        if pooled.dtype != self.predictor_head.weight.dtype:
             pooled = pooled.to(self.predictor_head.weight.dtype)

        # project and normalize to unit length
        pred_emb = self.predictor_head(pooled)

        return F.normalize(pred_emb.float(), p=2, dim=-1)

    # text -> target embedding
    def forward_y_encoder(self, input_ids, attention_mask):
        if getattr(self.config, "y_encoder_bidirectional", False):
            # Qwen3 is causal by default, so build the same 4D mask as the Predictor
            bsz, seq_len = input_ids.shape
            param_dtype = next(self.y_encoder.parameters()).dtype
            min_val = torch.finfo(param_dtype).min
            key_keep = attention_mask.to(torch.bool)[:, None, None, :]  # [B,1,1,S]
            allow = key_keep.expand(bsz, 1, seq_len, seq_len).clone()
            diag = torch.eye(seq_len, dtype=torch.bool, device=input_ids.device)
            allow |= diag[None, None]
            bidir_mask = torch.zeros(
                bsz, 1, seq_len, seq_len, dtype=param_dtype, device=input_ids.device)
            bidir_mask.masked_fill_(~allow, min_val)
            outputs = self.y_encoder(input_ids=input_ids, attention_mask=bidir_mask)
        else:
            outputs = self.y_encoder(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(outputs, 'last_hidden_state'):
            last_hidden = outputs.last_hidden_state
        else:
            last_hidden = outputs[0]
        
        # average pool over non-[PAD] tokens
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
        sum_embeddings = torch.sum(last_hidden * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        pooled = sum_embeddings / sum_mask

        if pooled.dtype != self.y_proj.weight.dtype:
            pooled = pooled.to(self.y_proj.weight.dtype)
            
        # project and normalize to unit length
        target_emb = self.y_proj(pooled)
        
        return F.normalize(target_emb.float(), p=2, dim=-1)