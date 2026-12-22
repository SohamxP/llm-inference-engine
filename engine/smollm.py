"""SmolLM2 dense inference using pretrained Llama projections and MLPs."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


def load_smollm(device=None):
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=torch.float32)
    return SmolLMDecoder(model.to(device).eval()), tokenizer


def rotate(tensor, cosine, sine):
    first, second = tensor.chunk(2, dim=-1)
    return tensor * cosine + torch.cat((-second, first), dim=-1) * sine


def grouped_attention(query, key, value, allowed, groups):
    if query.size(2) == 1:
        # At a single position, all query heads in a KV group share the same mask.
        batch, _, _, width = query.shape
        grouped = query.reshape(batch, key.size(1), groups, width)
        context = torch.nn.functional.scaled_dot_product_attention(grouped, key, value, attn_mask=allowed)
        return context.reshape_as(query)
    return torch.nn.functional.scaled_dot_product_attention(
        query, key.repeat_interleave(groups, dim=1),
        value.repeat_interleave(groups, dim=1), attn_mask=allowed)


class SmolLMDecoder:
    def __init__(self, model):
        self.weights = model
        self.config = config = model.config
        self.device = model.device
        self.dtype = model.dtype
        if config.model_type != "llama" or config.rope_parameters["rope_type"] != "default":
            raise ValueError("Expected a Llama checkpoint with default RoPE")
        self.head_dim = config.head_dim
        channels = torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=self.device)
        self.frequency = 1 / config.rope_parameters["rope_theta"] ** (channels / self.head_dim)

    def parameters(self):
        return self.weights.parameters()

    @torch.inference_mode()
    def __call__(self, input_ids, *, attention_mask=None, position_ids=None, cache=None,
                 use_cache=True, logits_to_keep=0):
        batch, width = input_ids.shape
        offset = cache.get_seq_length() if cache is not None else 0
        length = offset + width
        if width < 1 or length > self.config.max_position_embeddings:
            raise ValueError("Invalid context length")
        if cache is not None and not use_cache:
            raise ValueError("Incremental state requires caching")
        if attention_mask is None:
            attention_mask = input_ids.new_ones((batch, length))
        if attention_mask.shape != (batch, length):
            raise ValueError("Mask must cover cached and current tokens")
        if position_ids is None:
            position_ids = (attention_mask.cumsum(-1) - 1).clamp_min(0)[:, -width:]
        columns = torch.arange(length, device=self.device)
        causal = columns[None, :] <= columns[-width:, None]
        allowed = causal & attention_mask[:, None, None, :].bool()
        angles = position_ids[..., None].float() * self.frequency
        angles = torch.cat((angles, angles), dim=-1)[:, None]
        backbone = self.weights.model
        hidden = backbone.embed_tokens(input_ids)
        cosine, sine = angles.cos().to(hidden.dtype), angles.sin().to(hidden.dtype)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        groups = self.config.num_attention_heads // self.config.num_key_value_heads
        for index, layer in enumerate(backbone.layers):
            attn = layer.self_attn
            x = layer.input_layernorm(hidden)
            shape = (batch, width, -1, self.head_dim)
            query = rotate(attn.q_proj(x).reshape(shape).transpose(1, 2), cosine, sine)
            key = rotate(attn.k_proj(x).reshape(shape).transpose(1, 2), cosine, sine)
            value = attn.v_proj(x).reshape(shape).transpose(1, 2)
            if cache is not None:
                key, value = cache.update(key, value, index)
            context = grouped_attention(query, key, value, allowed, groups)
            hidden = hidden + attn.o_proj(context.transpose(1, 2).reshape(batch, width, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        logits = self.weights.lm_head(backbone.norm(hidden[:, -logits_to_keep:]))
        return CausalLMOutputWithPast(logits=logits, cache=cache)
