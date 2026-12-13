"""
Attention Is All You Need: Build the Transformer From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_token_to_id_vocab
def build_token_to_id_vocab(sentences, specials=('<pad>', '<bos>', '<eos>', '<unk>')):
    token_to_id = {token: idx for idx, token in enumerate(specials)}

    for sentence in sentences:
        for token in sentence.split():
            if token not in token_to_id:
                token_to_id[token] = len(token_to_id)

    return token_to_id

# Step 2 - build_id_to_token_vocab
def build_id_to_token_vocab(token_to_id):
    return {token_id: token for token, token_id in token_to_id.items()}

# Step 3 - encode_sentence_to_ids
def encode_sentence_to_ids(sentence, token_to_id, unk_token='<unk>'):
    unk_id = token_to_id[unk_token]
    return [token_to_id.get(token, unk_id) for token in sentence.split()]

# Step 4 - decode_ids_to_tokens
def decode_ids_to_tokens(ids, id_to_token):
    return [id_to_token[token_id] for token_id in ids]

# Step 5 - pad_id_sequence
def pad_id_sequence(ids, max_len, pad_id):
    return ids[:max_len] + [pad_id] * max(0, max_len - len(ids))

# Step 6 - stack_padded_sequences_to_batch
import torch

def stack_padded_sequences_to_batch(padded_sequences):
    """Stack a list of equal-length padded id sequences into a 2D LongTensor batch."""
    return torch.tensor(padded_sequences, dtype=torch.long)

# Step 7 - scale_embeddings_by_sqrt_d_model
import math
import torch

def scale_embeddings_by_sqrt_d_model(embeddings, d_model):
    """Scale a token embedding tensor by sqrt(d_model)."""
    return embeddings * math.sqrt(d_model)

# Step 8 - compute_positional_div_term
import torch

def compute_positional_div_term(d_model):
    return torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-torch.log(torch.tensor(10000.0)) / d_model)
    )

# Step 9 - build_position_index_column
import torch

def build_position_index_column(max_len):
    """Return a (max_len, 1) float tensor of [0, 1, ..., max_len-1]."""
    return torch.arange(max_len, dtype=torch.float32).unsqueeze(1)

# Step 10 - fill_even_indices_with_sin
import torch

def fill_even_indices_with_sin(pe, position, div_term):
    """Fill even feature indices of pe with sin(position * div_term)."""
    pe[:, 0::2] = torch.sin(position * div_term)
    return pe

# Step 11 - fill_odd_indices_with_cos
import torch

def fill_odd_indices_with_cos(pe, position, div_term):
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe

# Step 12 - build_sinusoidal_positional_encoding
import torch

def build_sinusoidal_positional_encoding(max_len, d_model):
    """Assemble the (max_len, d_model) sinusoidal positional encoding matrix."""
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)

    div_term = compute_positional_div_term(d_model)
    position = build_position_index_column(max_len)

    pe = fill_even_indices_with_sin(pe, position, div_term)
    pe = fill_odd_indices_with_cos(pe, position, div_term)

    return pe

# Step 13 - add_positional_encoding_to_embeddings
import torch

def add_positional_encoding_to_embeddings(embedded_batch, positional_encoding):
    # Get the sequence length L
    L = embedded_batch.shape[1]

    # Select the first L positional encodings
    position_encoding = positional_encoding[:L, :]

    # Add positional encodings, broadcasting across the batch dimension
    return embedded_batch + position_encoding.unsqueeze(0)

# Step 14 - build_padding_mask
import torch

def build_padding_mask(token_ids, pad_id):
    """Return a (B, 1, 1, L) bool mask: True where token_ids != pad_id."""
    mask = token_ids != pad_id
    return mask.unsqueeze(1).unsqueeze(2)

# Step 15 - build_causal_mask
import torch

def build_causal_mask(seq_len):
    """Return a (1, 1, seq_len, seq_len) bool mask, True on and below diagonal."""
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))
    return mask.unsqueeze(0).unsqueeze(0)

# Step 16 - combine_padding_and_causal_masks
import torch

def combine_padding_and_causal_masks(padding_mask, causal_mask):
    # Broadcasting: (B, 1, 1, L) & (1, 1, L, L)
    # Result: (B, 1, L, L)
    return padding_mask & causal_mask

# Step 17 - compute_raw_attention_scores
import torch

def compute_raw_attention_scores(query, key):
    """Compute raw attention scores Q @ K^T over the last two dimensions."""
    return torch.matmul(query, key.transpose(-2, -1))

# Step 18 - scale_attention_scores
import torch
import math

def scale_attention_scores(scores, d_k):
    return scores / math.sqrt(d_k)

# Step 19 - mask_attention_scores_with_neg_inf
import torch

def mask_attention_scores_with_neg_inf(scores, mask):
    """Set entries of scores where mask is False to -inf."""
    return scores.masked_fill(~mask, float('-inf'))

# Step 20 - softmax_attention_weights
import torch

def softmax_attention_weights(masked_scores):
    all_masked = torch.isneginf(masked_scores).all(dim=-1, keepdim=True)

    weights = torch.softmax(masked_scores, dim=-1)

    weights = torch.where(all_masked, torch.zeros_like(weights), weights)

    return weights

# Step 21 - apply_attention_weights_to_values
import torch

def apply_attention_weights_to_values(attention_weights, value):
    """Multiply attention weights by the value matrix to produce context vectors."""
    return torch.matmul(attention_weights, value)

# Step 22 - scaled_dot_product_attention
import torch

def scaled_dot_product_attention(query, key, value, mask=None):
    """Run scaled dot-product attention; return (context, attention_weights)."""

    # Step 1: Compute raw attention scores
    scores = compute_raw_attention_scores(query, key)

    # Step 2: Scale scores by sqrt(d_k)
    d_k = query.shape[-1]
    scores = scale_attention_scores(scores, d_k)

    # Step 3: Apply optional mask
    if mask is not None:
        scores = mask_attention_scores_with_neg_inf(scores, mask)

    # Step 4: Apply softmax
    attention_weights = softmax_attention_weights(scores)

    # Step 5: Mix attention weights with values
    context = apply_attention_weights_to_values(attention_weights, value)

    return context, attention_weights

# Step 23 - split_last_dim_into_heads
import torch

def split_last_dim_into_heads(tensor, num_heads):
    B, L, d_model = tensor.shape
    d_k = d_model // num_heads

    return tensor.reshape(B, L, num_heads, d_k)

# Step 24 - transpose_heads_before_sequence
import torch

def transpose_heads_before_sequence(split_tensor):
    return split_tensor.permute(0, 2, 1, 3)

# Step 25 - merge_heads_back_to_model_dim
import torch

def merge_heads_back_to_model_dim(multi_head_tensor):
    B, num_heads, L, d_k = multi_head_tensor.shape

    output = multi_head_tensor.transpose(1, 2).contiguous()

    output = output.view(B, L, num_heads * d_k)

    return output

# Step 26 - apply_linear_projection
import torch

def apply_linear_projection(x, weight, bias):
    output = torch.matmul(x, weight.T)

    if bias is not None:
        output = output + bias

    return output

# Step 27 - project_to_query_key_value
def project_to_query_key_value(x, w_q, b_q, w_k, b_k, w_v, b_v):
    q = apply_linear_projection(x, w_q, b_q)
    k = apply_linear_projection(x, w_k, b_k)
    v = apply_linear_projection(x, w_v, b_v)

    return q, k, v

# Step 28 - split_qkv_into_heads
import torch

def split_qkv_into_heads(q, k, v, num_heads):
    q_h = transpose_heads_before_sequence(
        split_last_dim_into_heads(q, num_heads)
    )
    k_h = transpose_heads_before_sequence(
        split_last_dim_into_heads(k, num_heads)
    )
    v_h = transpose_heads_before_sequence(
        split_last_dim_into_heads(v, num_heads)
    )

    return q_h, k_h, v_h

# Step 29 - multi_head_scaled_dot_product_attention
def multi_head_scaled_dot_product_attention(q_h, k_h, v_h, mask=None):
    context, attention_weights = scaled_dot_product_attention(
        q_h, k_h, v_h, mask
    )

    return context, attention_weights

# Step 30 - merge_heads_and_project_output
import torch

def merge_heads_and_project_output(context, w_o, b_o):
    merged = merge_heads_back_to_model_dim(context)
    output = apply_linear_projection(merged, w_o, b_o)

    return output

# Step 31 - assemble_multi_head_attention_forward
def assemble_multi_head_attention_forward(query, key, value, w_q, w_k, w_v, w_o, num_heads, mask=None):
    # 1. Project Q, K, V
    q = apply_linear_projection(query, w_q, None)
    k = apply_linear_projection(key, w_k, None)
    v = apply_linear_projection(value, w_v, None)

    # 2. Split into multiple heads
    q_h, k_h, v_h = split_qkv_into_heads(q, k, v, num_heads)

    # 3. Scaled dot-product attention
    context, attention_weights = scaled_dot_product_attention(
        q_h, k_h, v_h, mask
    )

    # 4. Merge heads and apply output projection
    output = merge_heads_and_project_output(context, w_o, None)

    # Return only the output tensor
    return output

# Step 32 - apply_ffn_first_linear_and_relu
import torch
import torch.nn.functional as F

def apply_ffn_first_linear_and_relu(x, w1, b1):
    return F.relu(torch.matmul(x, w1) + b1)

# Step 33 - apply_ffn_second_linear
import torch

def apply_ffn_second_linear(hidden, w2, b2):
    return torch.matmul(hidden, w2) + b2

# Step 34 - position_wise_feed_forward_network
def position_wise_feed_forward_network(x, w1, b1, w2, b2):
    hidden = apply_ffn_first_linear_and_relu(x, w1, b1)
    output = apply_ffn_second_linear(hidden, w2, b2)
    return output

# Step 35 - compute_layer_norm_mean_and_variance
import torch

def compute_layer_norm_mean_and_variance(x):
    mean = x.mean(dim=-1, keepdim=True)
    variance = x.var(dim=-1, keepdim=True, unbiased=False)
    return mean, variance

# Step 36 - normalize_and_scale_with_gamma_beta
import torch

def normalize_and_scale_with_gamma_beta(x, gamma, beta, eps=1e-5):
    mean, variance = compute_layer_norm_mean_and_variance(x)

    x_normalized = (x - mean) / torch.sqrt(variance + eps)

    return gamma * x_normalized + beta

# Step 37 - apply_residual_add_and_norm
import torch

def apply_residual_add_and_norm(residual_input, sublayer_output, gamma, beta, eps=1e-5):
    combined = residual_input + sublayer_output
    return normalize_and_scale_with_gamma_beta(combined, gamma, beta, eps)

# Step 38 - apply_dropout_with_keep_mask
def apply_dropout_with_keep_mask(x, keep_mask, keep_prob):
    return x * keep_mask / keep_prob

# Step 39 - encoder_layer_self_attention_sublayer
def encoder_layer_self_attention_sublayer(x, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    attention_output = assemble_multi_head_attention_forward(
        x, x, x,
        w_q, w_k, w_v, w_o,
        num_heads,
        mask=src_mask
    )

    return apply_residual_add_and_norm(
        x,
        attention_output,
        gamma,
        beta
    )

# Step 40 - encoder_layer_feed_forward_sublayer
def encoder_layer_feed_forward_sublayer(x, w1, b1, w2, b2, gamma, beta):
    ffn_output = position_wise_feed_forward_network(x, w1, b1, w2, b2)

    return apply_residual_add_and_norm(
        x,
        ffn_output,
        gamma,
        beta
    )

# Step 41 - assemble_encoder_layer
def assemble_encoder_layer(x, layer_params, num_heads, src_mask):
    attn_output = encoder_layer_self_attention_sublayer(
        x,
        layer_params["w_q"],
        layer_params["w_k"],
        layer_params["w_v"],
        layer_params["w_o"],
        layer_params["attn_gamma"],
        layer_params["attn_beta"],
        num_heads,
        src_mask
    )

    output = encoder_layer_feed_forward_sublayer(
        attn_output,
        layer_params["w1"],
        layer_params["b1"],
        layer_params["w2"],
        layer_params["b2"],
        layer_params["ffn_gamma"],
        layer_params["ffn_beta"]
    )

    return output

# Step 42 - stack_encoder_layers
def stack_encoder_layers(x, encoder_layer_params_list, num_heads, src_mask):
    for layer_params in encoder_layer_params_list:
        x = assemble_encoder_layer(x, layer_params, num_heads, src_mask)
    return x

# Step 43 - decoder_layer_masked_self_attention_sublayer
import torch

def decoder_layer_masked_self_attention_sublayer(y, w_q, w_k, w_v, w_o, gamma, beta, num_heads, tgt_mask):
    attention_output = assemble_multi_head_attention_forward(
        y, y, y,
        w_q, w_k, w_v, w_o,
        num_heads,
        mask=tgt_mask
    )

    return apply_residual_add_and_norm(
        y,
        attention_output,
        gamma,
        beta
    )

# Step 44 - decoder_layer_cross_attention_sublayer
import torch

def decoder_layer_cross_attention_sublayer(y, encoder_output, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    if src_mask is not None and src_mask.dim() == 2:
        src_mask = src_mask.unsqueeze(1).unsqueeze(1)

    attention_output = assemble_multi_head_attention_forward(
        y,
        encoder_output,
        encoder_output,
        w_q, w_k, w_v, w_o,
        num_heads,
        mask=src_mask
    )

    return apply_residual_add_and_norm(
        y,
        attention_output,
        gamma,
        beta
    )

# Step 45 - decoder_layer_feed_forward_sublayer
def decoder_layer_feed_forward_sublayer(y, w1, b1, w2, b2, gamma, beta):
    ffn_output = position_wise_feed_forward_network(y, w1, b1, w2, b2)
    output = apply_residual_add_and_norm(y, ffn_output, gamma, beta)
    return output

# Step 46 - assemble_decoder_layer
def assemble_decoder_layer(y, encoder_output, layer_params, num_heads, src_mask, tgt_mask):
    """Run a full decoder layer: masked self-attention, cross-attention, then FFN."""

    # 1. Masked self-attention
    y = decoder_layer_masked_self_attention_sublayer(
        y,
        layer_params["w_q_self"],
        layer_params["w_k_self"],
        layer_params["w_v_self"],
        layer_params["w_o_self"],
        layer_params["self_gamma"],
        layer_params["self_beta"],
        num_heads,
        tgt_mask
    )

    # 2. Cross-attention
    y = decoder_layer_cross_attention_sublayer(
        y,
        encoder_output,
        layer_params["w_q_cross"],
        layer_params["w_k_cross"],
        layer_params["w_v_cross"],
        layer_params["w_o_cross"],
        layer_params["cross_gamma"],
        layer_params["cross_beta"],
        num_heads,
        src_mask
    )

    # 3. Feed-forward network
    y = decoder_layer_feed_forward_sublayer(
        y,
        layer_params["w1"],
        layer_params["b1"],
        layer_params["w2"],
        layer_params["b2"],
        layer_params["ffn_gamma"],
        layer_params["ffn_beta"]
    )

    return y

# Step 47 - stack_decoder_layers
def stack_decoder_layers(y, encoder_output, decoder_layer_params_list, num_heads, src_mask, tgt_mask):
    for layer_params in decoder_layer_params_list:
        y = assemble_decoder_layer(
            y,
            encoder_output,
            layer_params,
            num_heads,
            src_mask,
            tgt_mask
        )

    return y

# Step 48 - apply_final_output_projection
def apply_final_output_projection(decoder_output, output_projection_weight, output_projection_bias=None):
    return apply_linear_projection(
        decoder_output,
        output_projection_weight,
        output_projection_bias
    )

# Step 49 - tie_output_projection_to_token_embeddings
import torch

def tie_output_projection_to_token_embeddings(token_embedding_weight):
    """Return an output projection weight that shares storage with token_embedding_weight.

    Input shape: (vocab_size, d_model). Output shape: (d_model, vocab_size).
    """
    return token_embedding_weight.T

# Step 50 - apply_log_softmax_over_vocab
def apply_log_softmax_over_vocab(logits):
    return torch.log_softmax(logits, dim=-1)

# Step 51 - run_transformer_forward
def run_transformer_forward(src_ids, tgt_ids, model_params, num_heads, pad_id):
    # Extract embedding weights
    src_embedding_weight = model_params['src_embedding']
    tgt_embedding_weight = model_params['tgt_embedding']

    # Determine model dimension
    d_model = src_embedding_weight.shape[1]

    # Embed source and target tokens
    src_embeddings = torch.nn.functional.embedding(src_ids, src_embedding_weight)
    tgt_embeddings = torch.nn.functional.embedding(tgt_ids, tgt_embedding_weight)

    # Scale embeddings
    src_embeddings = scale_embeddings_by_sqrt_d_model(src_embeddings, d_model)
    tgt_embeddings = scale_embeddings_by_sqrt_d_model(tgt_embeddings, d_model)

    # Build and add sinusoidal positional encodings
    src_pe = build_sinusoidal_positional_encoding(src_ids.shape[1], d_model)
    tgt_pe = build_sinusoidal_positional_encoding(tgt_ids.shape[1], d_model)

    src_embeddings = add_positional_encoding_to_embeddings(src_embeddings, src_pe)
    tgt_embeddings = add_positional_encoding_to_embeddings(tgt_embeddings, tgt_pe)

    # Build source padding mask
    src_mask = build_padding_mask(src_ids, pad_id)

    # Build target padding and causal masks
    tgt_padding_mask = build_padding_mask(tgt_ids, pad_id)
    tgt_causal_mask = build_causal_mask(tgt_ids.shape[1])
    tgt_mask = combine_padding_and_causal_masks(
        tgt_padding_mask,
        tgt_causal_mask
    )

    # Run encoder stack
    encoder_output = stack_encoder_layers(
        src_embeddings,
        model_params['encoder_layers'],
        num_heads,
        src_mask
    )

    # Run decoder stack
    decoder_output = stack_decoder_layers(
        tgt_embeddings,
        encoder_output,
        model_params['decoder_layers'],
        num_heads,
        src_mask,
        tgt_mask
    )

    # Project decoder output to vocabulary logits
    logits = apply_final_output_projection(
        decoder_output,
        model_params['output_projection']
    )

    # Convert logits to log probabilities
    log_probs = apply_log_softmax_over_vocab(logits)

    return log_probs

# Step 52 - init_encoder_layer_parameters
import torch
import math

def init_encoder_layer_parameters(d_model, num_heads, d_ff):
    """Return a dict of leaf tensors with requires_grad=True for one encoder layer."""

    params = {
        # Self-attention projections
        "w_q": torch.empty(d_model, d_model, dtype=torch.float32),
        "w_k": torch.empty(d_model, d_model, dtype=torch.float32),
        "w_v": torch.empty(d_model, d_model, dtype=torch.float32),
        "w_o": torch.empty(d_model, d_model, dtype=torch.float32),

        # Feed-forward network
        "w1": torch.empty(d_model, d_ff, dtype=torch.float32),
        "b1": torch.zeros(d_ff, dtype=torch.float32),
        "w2": torch.empty(d_ff, d_model, dtype=torch.float32),
        "b2": torch.zeros(d_model, dtype=torch.float32),

        # LayerNorm parameters
        "attn_gamma": torch.ones(d_model, dtype=torch.float32),
        "attn_beta": torch.zeros(d_model, dtype=torch.float32),
        "ffn_gamma": torch.ones(d_model, dtype=torch.float32),
        "ffn_beta": torch.zeros(d_model, dtype=torch.float32),
    }

    # Initialize all weight matrices
    with torch.no_grad():
        for name in ["w_q", "w_k", "w_v", "w_o", "w1", "w2"]:
            torch.nn.init.xavier_uniform_(params[name])

    # Make every tensor trainable
    for name in params:
        params[name].requires_grad_(True)

    return params

# Step 53 - init_decoder_layer_parameters
import torch

def init_decoder_layer_parameters(d_model, num_heads, d_ff):
    # Attention projections
    params = {
        "w_q_self": torch.empty(d_model, d_model, dtype=torch.float32),
        "w_k_self": torch.empty(d_model, d_model, dtype=torch.float32),
        "w_v_self": torch.empty(d_model, d_model, dtype=torch.float32),
        "w_o_self": torch.empty(d_model, d_model, dtype=torch.float32),

        # Cross-attention projections
        "w_q_cross": torch.empty(d_model, d_model, dtype=torch.float32),
        "w_k_cross": torch.empty(d_model, d_model, dtype=torch.float32),
        "w_v_cross": torch.empty(d_model, d_model, dtype=torch.float32),
        "w_o_cross": torch.empty(d_model, d_model, dtype=torch.float32),

        # Feed-forward network
        "w1": torch.empty(d_model, d_ff, dtype=torch.float32),
        "b1": torch.zeros(d_ff, dtype=torch.float32),
        "w2": torch.empty(d_ff, d_model, dtype=torch.float32),
        "b2": torch.zeros(d_model, dtype=torch.float32),

        # Self-attention LayerNorm
        "self_gamma": torch.ones(d_model, dtype=torch.float32),
        "self_beta": torch.zeros(d_model, dtype=torch.float32),

        # Cross-attention LayerNorm
        "cross_gamma": torch.ones(d_model, dtype=torch.float32),
        "cross_beta": torch.zeros(d_model, dtype=torch.float32),

        # Feed-forward LayerNorm
        "ffn_gamma": torch.ones(d_model, dtype=torch.float32),
        "ffn_beta": torch.zeros(d_model, dtype=torch.float32),
    }

    # Initialize weight matrices
    weight_keys = [
        "w_q_self", "w_k_self", "w_v_self", "w_o_self",
        "w_q_cross", "w_k_cross", "w_v_cross", "w_o_cross",
        "w1", "w2"
    ]

    with torch.no_grad():
        for key in weight_keys:
            torch.nn.init.xavier_uniform_(params[key])

    # Make every tensor trainable
    for tensor in params.values():
        tensor.requires_grad_(True)

    return params

# Step 54 - init_embedding_and_projection_parameters
import torch

def init_embedding_and_projection_parameters(vocab_size, d_model, tie_weights=True):
    """Allocate src/tgt embeddings and output projection (optionally tied)."""

    src_embedding = torch.empty(
        vocab_size, d_model, dtype=torch.float32, requires_grad=True
    )

    tgt_embedding = torch.empty(
        vocab_size, d_model, dtype=torch.float32, requires_grad=True
    )

    if tie_weights:
        output_projection = tgt_embedding
    else:
        output_projection = torch.empty(
            vocab_size, d_model, dtype=torch.float32, requires_grad=True
        )

    return {
        "src_embedding": src_embedding,
        "tgt_embedding": tgt_embedding,
        "output_projection": output_projection
    }

# Step 55 - collect_model_parameters_into_list
import torch

def collect_model_parameters_into_list(encoder_layer_params, decoder_layer_params, embedding_params):
    """Collect all unique trainable tensors in insertion order."""

    params = []
    seen = set()

    # Encoder layers first
    for layer in encoder_layer_params:
        for tensor in layer.values():
            if tensor.requires_grad and id(tensor) not in seen:
                params.append(tensor)
                seen.add(id(tensor))

    # Decoder layers next
    for layer in decoder_layer_params:
        for tensor in layer.values():
            if tensor.requires_grad and id(tensor) not in seen:
                params.append(tensor)
                seen.add(id(tensor))

    # Embedding and output projection parameters last
    for tensor in embedding_params.values():
        if tensor.requires_grad and id(tensor) not in seen:
            params.append(tensor)
            seen.add(id(tensor))

    return params

# Step 56 - shift_targets_right_with_start_token
import torch

def shift_targets_right_with_start_token(target_ids, start_token_id):
    start_tokens = torch.full(
        (target_ids.shape[0], 1),
        start_token_id,
        dtype=target_ids.dtype,
        device=target_ids.device
    )

    return torch.cat([start_tokens, target_ids[:, :-1]], dim=1)

# Step 57 - compute_noam_learning_rate
def compute_noam_learning_rate(step, d_model, warmup_steps):
    lr = (d_model ** -0.5) * min(
        step ** -0.5,
        step * (warmup_steps ** -1.5)
    )
    return float(lr)

# Step 58 - build_uniform_smoothing_distribution
import torch

def build_uniform_smoothing_distribution(shape, vocab_size, epsilon):
    return torch.full(
        shape,
        fill_value=epsilon / (vocab_size - 2),
        dtype=torch.float
    )

# Step 59 - set_confidence_on_gold_tokens
import torch

def set_confidence_on_gold_tokens(smoothed_distribution, gold_token_ids, confidence):
    """Place confidence mass at gold-token positions of a smoothed target distribution."""

    result = smoothed_distribution.clone()

    result.scatter_(
        dim=-1,
        index=gold_token_ids.unsqueeze(-1),
        value=confidence
    )

    return result

# Step 60 - zero_pad_column_and_pad_token_rows
import torch

def zero_pad_column_and_pad_token_rows(smoothed_distribution, gold_token_ids, pad_id):
    result = smoothed_distribution.clone()

    # Zero out the padding token column
    result[..., pad_id] = 0.0

    # Zero out entire rows where the gold token is padding
    pad_mask = (gold_token_ids == pad_id)
    result[pad_mask] = 0.0

    return result

# Step 61 - compute_label_smoothed_kl_loss
import torch

def compute_label_smoothed_kl_loss(log_probabilities, smoothed_distribution):
    """Return the summed loss over all (batch, time, vocab) entries."""

    loss = -smoothed_distribution * log_probabilities
    return loss.sum()

# Step 62 - average_loss_over_non_pad_tokens
import torch

def average_loss_over_non_pad_tokens(total_loss, gold_token_ids, pad_id):
    num_tokens = (gold_token_ids != pad_id).sum()

    if num_tokens == 0:
        return total_loss

    return total_loss / num_tokens

# Step 63 - compute_token_accuracy_ignoring_pad
import torch

def compute_token_accuracy_ignoring_pad(log_probabilities, gold_token_ids, pad_id):
    # Get predicted token IDs
    predictions = log_probabilities.argmax(dim=-1)

    # Identify non-padding positions
    mask = gold_token_ids != pad_id

    # Count correct predictions only at non-padding positions
    correct = (predictions == gold_token_ids) & mask

    # Count valid tokens
    num_tokens = mask.sum()

    # Avoid division by zero
    if num_tokens == 0:
        return torch.tensor(0.0, device=log_probabilities.device)

    return correct.sum().float() / num_tokens

# Step 64 - initialize_adam_optimizer_state
import torch

def initialize_adam_optimizer_state(parameter_list):
    """Allocate Adam m, v zero buffers and a step counter t=0."""
    m = [torch.zeros_like(param, requires_grad=False) for param in parameter_list]
    v = [torch.zeros_like(param, requires_grad=False) for param in parameter_list]

    return {
        'm': m,
        'v': v,
        't': 0
    }

# Step 65 - update_adam_first_moment
import torch

def update_adam_first_moment(m_prev, grad, beta1):
    """Return m_t = beta1 * m_prev + (1 - beta1) * grad."""
    m_t = beta1 * m_prev + (1 - beta1) * grad
    return m_t.detach()

# Step 66 - update_adam_second_moment
import torch

def update_adam_second_moment(v_prev, grad, beta2):
    """Return v_t = beta2 * v_prev + (1 - beta2) * grad ** 2."""
    v_t = beta2 * v_prev + (1 - beta2) * grad ** 2
    return v_t.detach()

# Step 67 - apply_adam_bias_correction
import torch

def apply_adam_bias_correction(m_t, v_t, beta1, beta2, step):
    """Return bias-corrected (m_hat, v_hat) for Adam at the given step."""

    m_hat = m_t / (1 - beta1 ** step)
    v_hat = v_t / (1 - beta2 ** step)

    return m_hat, v_hat

# Step 68 - compute_adam_parameter_update
import torch

def compute_adam_parameter_update(m_hat, v_hat, learning_rate, epsilon):
    """Return delta = learning_rate * m_hat / (sqrt(v_hat) + epsilon); the caller subtracts it."""

    with torch.no_grad():
        delta = learning_rate * m_hat / (torch.sqrt(v_hat) + epsilon)

    return delta

# Step 69 - apply_adam_step_to_all_parameters
import torch

def apply_adam_step_to_all_parameters(parameter_list, optimizer_state, learning_rate, beta1=0.9, beta2=0.98, epsilon=1e-9):

    optimizer_state["t"] += 1
    step = optimizer_state["t"]

    with torch.no_grad():
        for i, param in enumerate(parameter_list):

            if param.grad is None:
                continue

            grad = param.grad

            # Update first and second moments
            m_t = update_adam_first_moment(
                optimizer_state["m"][i], grad, beta1
            )

            v_t = update_adam_second_moment(
                optimizer_state["v"][i], grad, beta2
            )

            # Store updated moments
            optimizer_state["m"][i] = m_t
            optimizer_state["v"][i] = v_t

            # Apply bias correction
            m_hat, v_hat = apply_adam_bias_correction(
                m_t, v_t, beta1, beta2, step
            )

            # Calculate parameter update
            delta = compute_adam_parameter_update(
                m_hat, v_hat, learning_rate, epsilon
            )

            # Update parameter in place
            param.data.sub_(delta)

    return optimizer_state

# Step 70 - zero_all_parameter_gradients
import torch

def zero_all_parameter_gradients(parameter_list):
    """Clear the .grad of every parameter tensor before the next backward pass."""
    for param in parameter_list:
        param.grad = None

# Step 71 - compute_batch_training_loss
def compute_batch_training_loss(src_batch, tgt_batch, model_params, config):
    pad_id = config["pad_id"]
    start_id = config["start_id"]
    vocab_size = config["vocab_size"]
    smoothing = config["smoothing"]
    num_heads = config["num_heads"]

    # 1. Shift target sequence right
    decoder_input = shift_targets_right_with_start_token(
        tgt_batch, start_id
    )

    # 2. Run Transformer forward pass
    # This already returns log probabilities
    log_probs = run_transformer_forward(
        src_batch,
        decoder_input,
        model_params,
        num_heads,
        pad_id
    )

    # 3. Build uniform smoothing distribution
    smoothed = build_uniform_smoothing_distribution(
        log_probs.shape,
        vocab_size,
        smoothing
    )

    # 4. Assign confidence to gold tokens
    smoothed = set_confidence_on_gold_tokens(
        smoothed,
        tgt_batch,
        1.0 - smoothing
    )

    # 5. Remove padding token contributions
    smoothed = zero_pad_column_and_pad_token_rows(
        smoothed,
        tgt_batch,
        pad_id
    )

    # 6. Compute loss
    total_loss = compute_label_smoothed_kl_loss(
        log_probs,
        smoothed
    )

    # 7. Average over non-padding tokens
    loss = average_loss_over_non_pad_tokens(
        total_loss,
        tgt_batch,
        pad_id
    )

    return loss

# Step 72 - run_training_step_with_backprop
import torch

def run_training_step_with_backprop(
    src_batch, tgt_batch, parameter_list, model_params,
    optimizer_state, step_number, config
):
    """Run one complete training iteration and return loss as a Python float."""

    # 1. Clear accumulated gradients
    zero_all_parameter_gradients(parameter_list)

    # 2. Calculate training loss
    loss = compute_batch_training_loss(
        src_batch,
        tgt_batch,
        model_params,
        config
    )

    # 3. Backpropagation
    loss.backward()

    # 4. Calculate Noam learning rate
    learning_rate = compute_noam_learning_rate(
        step_number,
        config["d_model"],
        config["warmup_steps"]
    )

    # 5. Apply Adam update
    apply_adam_step_to_all_parameters(
        parameter_list,
        optimizer_state,
        learning_rate,
        beta1=config.get("beta1", 0.9),
        beta2=config.get("beta2", 0.98),
        epsilon=config.get("epsilon", 1e-9)
    )

    # 6. Return Python float
    return loss.item()

# Step 73 - run_training_loop_for_steps
def run_training_loop_for_steps(batches, parameter_list, model_params, optimizer_state, num_steps, config):
    """Run num_steps training iterations, cycling through batches, and return per-step losses."""

    losses = []

    for step in range(num_steps):
        src_batch, tgt_batch = batches[step % len(batches)]

        loss = run_training_step_with_backprop(
            src_batch,
            tgt_batch,
            parameter_list,
            model_params,
            optimizer_state,
            step + 1,
            config
        )

        losses.append(float(loss))

    return losses

# Step 74 - pick_next_token_by_argmax
import torch

def pick_next_token_by_argmax(final_step_logits):
    """Greedy: return argmax token id per batch row.

    final_step_logits: FloatTensor of shape (batch, vocab_size)
    returns: LongTensor of shape (batch,)
    """
    return torch.argmax(final_step_logits, dim=-1).to(torch.int64)

# Step 75 - compute_length_penalty
def compute_length_penalty(sequence_length, alpha):
    """Compute Google NMT length penalty."""
    return ((5 + sequence_length) / 6) ** alpha

# Step 76 - compute_candidate_scores
import torch

def compute_candidate_scores(beam_scores, next_token_log_probs):
    return beam_scores.unsqueeze(1) + next_token_log_probs

# Step 77 - select_top_k_candidates
import torch

def select_top_k_candidates(candidate_scores, k):
    num_beams, vocab_size = candidate_scores.shape

    # Flatten the candidate score matrix
    flattened_scores = candidate_scores.reshape(-1)

    # Select the k highest scores in descending order
    top_scores, top_indices = torch.topk(
        flattened_scores, k, largest=True, sorted=True
    )

    # Convert flattened indices back to beam indices and token IDs
    beam_indices = top_indices // vocab_size
    token_ids = top_indices % vocab_size

    return {
        "beam_indices": beam_indices.long(),
        "token_ids": token_ids.long(),
        "scores": top_scores
    }

# Step 78 - append_tokens_to_beam_sequences
import torch

def append_tokens_to_beam_sequences(beam_sequences, beam_indices, token_ids):
    # Gather parent beam sequences
    parent_sequences = beam_sequences[beam_indices]

    # Append new token IDs as the final column
    next_sequences = torch.cat(
        [parent_sequences, token_ids.unsqueeze(1)],
        dim=1
    )

    return next_sequences.long()

# Step 79 - mark_finished_beams
import torch

def mark_finished_beams(token_ids, finished_flags, end_token_id):
    return finished_flags | (token_ids == end_token_id)

# Step 80 - select_best_finished_beam
def select_best_finished_beam(finished_sequences, finished_scores, alpha):
    normalized_scores = []

    for sequence, score in zip(finished_sequences, finished_scores):
        length_penalty = compute_length_penalty(len(sequence), alpha)
        normalized_scores.append(score / length_penalty)

    best_idx = max(range(len(normalized_scores)), key=lambda i: normalized_scores[i])

    return {
        'sequence': finished_sequences[best_idx],
        'score': float(normalized_scores[best_idx])
    }

