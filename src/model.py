import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
import transformers
transformers.logging.set_verbosity_error()

class VL_JEPA(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        print(f"Initializing X-Encoder from {config.x_encoder_source}...")
        print("----------")
        self.x_encoder = AutoModel.from_pretrained(
            config.x_encoder_source,
            torch_dtype=torch.float32
        )

        # The X-encoder is frozen in every stage.
        self.x_encoder.eval()
        for p in self.x_encoder.parameters():
            p.requires_grad = False

        self.x_proj = nn.Linear(config.x_encoder_dim, config.predictor_dim)

        print(f"Initializing Predictor from {config.predictor_source}...")
        print("----------")
        
        self.predictor_model = AutoModel.from_pretrained(
            config.predictor_source,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        )

        self.predictor_model.gradient_checkpointing_enable()
        self.predictor_model.config.use_cache = False
        
        # Keep only the last num_predictor_layers layers (paper §3.1), all trainable.
        self.predictor_model.eval()
        for param in self.predictor_model.parameters():
            param.requires_grad = False

        if hasattr(self.predictor_model, "layers"):
            layer_list = self.predictor_model.layers
            self.predictor_model.layers = nn.ModuleList(layer_list[-config.num_predictor_layers:])
        elif hasattr(self.predictor_model, "model") and hasattr(self.predictor_model.model, "layers"):
            layer_list = self.predictor_model.model.layers
            self.predictor_model.model.layers = nn.ModuleList(layer_list[-config.num_predictor_layers:])
        else:
            raise AttributeError("Could not find layers to truncate.")
        
        for param in self.predictor_model.parameters():
            param.requires_grad = True

        self.predictor_embed = self.predictor_model.get_input_embeddings()

        # Frozen in pretraining; SFT/preference training unfreeze it (see --freeze_predictor_embed).
        for p in self.predictor_embed.parameters():
            p.requires_grad = False

        # Queries are right-padded with eos and Llama-3.2 add_eos=False, so `!= eos_id` is an exact pad mask.
        _pred_tok = AutoTokenizer.from_pretrained(config.predictor_source)
        self._pred_pad_id = _pred_tok.eos_token_id

        self.predictor_head = nn.Linear(config.predictor_dim, config.target_dim)

        print(f"Initializing Y-Encoder from {config.y_encoder_source}...")
        print("----------")

        self.y_encoder = AutoModel.from_pretrained(
            config.y_encoder_source,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )

        # use_reentrant=False: inputs are int token ids, which reentrant checkpointing can't handle.
        if hasattr(self.y_encoder, "gradient_checkpointing_enable"):
            try:
                self.y_encoder.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.y_encoder.gradient_checkpointing_enable()
        if hasattr(self.y_encoder, "config"):
            self.y_encoder.config.use_cache = False

        y_dim = getattr(self.y_encoder.config, "hidden_size", 0)
        if y_dim == 0: y_dim = getattr(self.y_encoder.config, "d_model", 768)
        self.y_proj = nn.Linear(y_dim, config.target_dim)

    def forward_predictor(self, video_pixel_values, query_ids):
        # [B, T, C, H, W] -> [B, N_vis, Dim]; full visual-token sequence, uncapped (256 tokens per 2 frames).
        with torch.no_grad():
            x_features = self.x_encoder.get_vision_features(video_pixel_values)

        x_embeds = self.x_proj(x_features)
        query_embeds = self.predictor_embed(query_ids)

        if x_embeds.dtype != query_embeds.dtype:
            x_embeds = x_embeds.to(query_embeds.dtype)

        # [B, N_vis + L_query, Dim]
        inputs_embeds = torch.cat([x_embeds, query_embeds], dim=1)

        # Exclude eos query padding from attention and pooling; pooling over padding collapses margins to ~0.
        query_mask = (query_ids != self._pred_pad_id).long()
        query_mask = query_mask.to(device=inputs_embeds.device)
        batch_size, n_vis = x_embeds.shape[0], x_embeds.shape[1]
        vis_mask = torch.ones(
            batch_size, n_vis, dtype=query_mask.dtype, device=inputs_embeds.device
        )
        attn_mask = torch.cat([vis_mask, query_mask], dim=1)

        # Paper §3.1 disables causal masks. Llama rebuilds a causal mask from any 2D/None mask,
        # so pass an explicit bidirectional padding-aware 4D additive mask (used as-is by transformers>=5).
        seq_len = inputs_embeds.shape[1]
        min_val = torch.finfo(inputs_embeds.dtype).min
        key_keep = attn_mask.to(torch.bool)[:, None, None, :]  # [B,1,1,S]
        allow = key_keep.expand(batch_size, 1, seq_len, seq_len).clone()
        # Open diagonal so pad rows (dropped in pooling) never softmax over all -inf.
        diag = torch.eye(seq_len, dtype=torch.bool, device=inputs_embeds.device)
        allow |= diag[None, None]
        bidir_mask = torch.zeros(
            batch_size, 1, seq_len, seq_len,
            dtype=inputs_embeds.dtype, device=inputs_embeds.device,
        )
        bidir_mask.masked_fill_(~allow, min_val)

        outputs = self.predictor_model(
            inputs_embeds=inputs_embeds,
            attention_mask=bidir_mask,
        )

        hidden_states = outputs.last_hidden_state

        # Masked mean pool over non-PAD positions (vision + query).
        mask_exp = attn_mask.unsqueeze(-1).to(hidden_states.dtype)
        summed = (hidden_states * mask_exp).sum(dim=1)
        counts = mask_exp.sum(dim=1).clamp(min=1e-9)
        pooled = (summed / counts).to(dtype=torch.float32)

        if pooled.dtype != self.predictor_head.weight.dtype:
             pooled = pooled.to(self.predictor_head.weight.dtype)

        pred_emb = self.predictor_head(pooled)

        return F.normalize(pred_emb.float(), p=2, dim=-1)

    def forward_y_encoder(self, input_ids, attention_mask):
        if getattr(self.config, "y_encoder_bidirectional", False):
            # Decoder-only embedders (Qwen3): same bidirectional 4D mask as the Predictor; 2D mask still pools.
            bsz, seq_len = input_ids.shape
            param_dtype = next(self.y_encoder.parameters()).dtype
            min_val = torch.finfo(param_dtype).min
            key_keep = attention_mask.to(torch.bool)[:, None, None, :]  # [B,1,1,S]
            allow = key_keep.expand(bsz, 1, seq_len, seq_len).clone()
            diag = torch.eye(seq_len, dtype=torch.bool, device=input_ids.device)
            allow |= diag[None, None]  # keep diagonal open -> no all-masked NaN row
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
        
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
        sum_embeddings = torch.sum(last_hidden * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        pooled = sum_embeddings / sum_mask

        if pooled.dtype != self.y_proj.weight.dtype:
            pooled = pooled.to(self.y_proj.weight.dtype)
            
        target_emb = self.y_proj(pooled)
        
        return F.normalize(target_emb.float(), p=2, dim=-1)