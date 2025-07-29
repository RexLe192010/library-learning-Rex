import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
import optax
from typing import Dict, Tuple, List, Optional
import numpy as np
import time


class Embedder(eqx.Module):
    token_embedding: jnp.ndarray  # shape: (vocab_size, embed_dim)
    dropout: eqx.nn.Dropout
    vocab_size: int
    embed_dim: int
    base: float = 10000.0  # Base frequency for RoPE

    def __init__(self, vocab_size: int, embed_dim: int, dropout_rate: float, key: jr.PRNGKey):
        embed_key, dropout_key = jr.split(key)
        # Initialize token embedding matrix with small random values
        self.token_embedding = jr.normal(embed_key, (vocab_size, embed_dim)) * 0.02
        self.dropout = eqx.nn.Dropout(dropout_rate)
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

    def __call__(self, tokens: jnp.ndarray, enable_dropout: bool = False, key: Optional[jr.PRNGKey] = None) -> jnp.ndarray:
        """
        tokens: shape (seq_len,) -- a single sequence of token IDs
        """
        # Lookup token embeddings for a single sequence
        embeddings = self.token_embedding[tokens]  # shape: (seq_len, embed_dim)
        # Apply dropout if enabled
        embeddings = self.dropout(embeddings, inference=not enable_dropout, key=key)
        # Incorporate positional encoding using RoPE
        embeddings = self.apply_rope(embeddings)
        return embeddings

    def apply_rope(self, embeddings: jnp.ndarray) -> jnp.ndarray:
        """
        Apply Rotary Positional Embedding to token embeddings for a single sequence.
        embeddings: shape (seq_len, embed_dim)
        """
        seq_len, dim = embeddings.shape
        assert dim % 2 == 0, "Embedding dimension must be even for RoPE."
        half = dim // 2

        # Frequencies for each dimension pair
        dims = jnp.arange(half)
        freqs = 1.0 / (self.base ** (dims / half))  # shape: (half,)

        # Positional indices for each token in the sequence
        pos = jnp.arange(seq_len)  # shape: (seq_len,)

        # Compute angles for each position and dimension pair
        angles = pos[:, None] * freqs[None, :]  # shape: (seq_len, half)

        # Compute cosine and sine factors for these angles
        cos_vals = jnp.cos(angles)  # shape: (seq_len, half)
        sin_vals = jnp.sin(angles)  # shape: (seq_len, half)

        # Reshape embeddings to separate pairs: shape (seq_len, half, 2)
        x = embeddings.reshape(seq_len, half, 2)

        # Reshape cos and sin for broadcasting: shape (seq_len, half, 1)
        cos_vals = cos_vals[:, :, None]
        sin_vals = sin_vals[:, :, None]

        # Apply the rotary transformation on each pair
        x0 = x[..., 0:1]  # first element of each pair
        x1 = x[..., 1:2]  # second element of each pair
        new_x0 = x0 * cos_vals - x1 * sin_vals
        new_x1 = x0 * sin_vals + x1 * cos_vals

        # Concatenate rotated pairs and reshape back to original dimensions
        new_x = jnp.concatenate([new_x0, new_x1], axis=-1)  # shape: (seq_len, half, 2)
        new_x = new_x.reshape(seq_len, dim)  # shape: (seq_len, embed_dim)

        return new_x


class AttentionBlock(eqx.Module):
    attention: eqx.nn.MultiheadAttention
    layernorm: eqx.nn.LayerNorm
    dropout: eqx.nn.Dropout
    num_heads: int = eqx.field(static=True)

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout_rate: float,
        attention_dropout_rate: float,
        key: jr.PRNGKey,
    ):
        self.num_heads = num_heads
        self.attention = eqx.nn.MultiheadAttention(
            num_heads=num_heads,
            query_size=hidden_size,
            dropout_p=attention_dropout_rate,
            key=key,
        )
        self.layernorm = eqx.nn.LayerNorm(shape=hidden_size)
        self.dropout = eqx.nn.Dropout(dropout_rate)

    def __call__(
        self,
        inputs: jnp.ndarray,
        mask: Optional[jnp.ndarray],
        cache: Optional["LRUCache"] = None, # Add cache logic
        enable_dropout: bool = False,
        key: Optional[jr.PRNGKey] = None,
    ) -> Tuple[jnp.ndarray, Optional["LRUCache"]]:
        attn_key, dropout_key = (None, None) if key is None else jr.split(key)

        # Read from cache
        if cache is not None:
          # Sequentially apply cache to each q-v pair and accumulate updated cache
          def cache_step(cache, x):
            v_i, q_i = x
            nbrs, new_cache = cache(v=v_i, q=q_i)
            return new_cache, nbrs

          # Run scan over sequence
          all_new_cache, all_nbrs = jax.lax.scan(cache_step, cache, (inputs, inputs))
          new_cache = all_new_cache

          # Flatten retrieved neighbors
          seq_len, K, d = all_nbrs.shape
          nbrs = all_nbrs.reshape(seq_len * K, d)
          kv_inputs = jnp.concatenate([inputs, nbrs], axis=0)


          # This part is not in use (only considers 1-token)
          # Assume inference with 1-token inputs
          # q = inputs[-1] # Should be -1 instead of 0 to get the embedding of the last geenrated token
          # nbrs, new_cache = cache(v=q, q=q)

        else:
          kv_inputs = inputs
          new_cache = None

        # Construct mask
        if mask is not None:
          mask = self.make_self_attention_mask(mask)
        else:
          # Autoregressive causal attention mask
          query_len = inputs.shape[0]
          kv_len = kv_inputs.shape[0]
          cache_len = kv_len - query_len
          mask = self.causal_self_attention_mask(query_len, cache_len)

        # Debug shapes before calling attention
        # print(f"inputs shape: {inputs.shape}")
        # print(f"kv_inputs shape: {kv_inputs.shape}")
        # print(f"mask shape: {mask.shape}")

        attn_output = self.attention(
            query=inputs,
            key_=kv_inputs,
            value=kv_inputs,
            mask=mask,
            inference=not enable_dropout,
            key=attn_key,
        )

        result = attn_output + inputs
        result = self.dropout(result, inference=not enable_dropout, key=dropout_key)
        result = jax.vmap(self.layernorm)(result)

        return result, new_cache # Return new_cache

    def make_self_attention_mask(self, mask: jnp.ndarray) -> jnp.ndarray:
        mask = jnp.multiply(jnp.expand_dims(mask, axis=-1), jnp.expand_dims(mask, axis=-2))
        mask = jnp.expand_dims(mask, axis=-3)
        mask = jnp.repeat(mask, repeats=self.num_heads, axis=-3)
        return mask.astype(jnp.float32)

    def causal_self_attention_mask(self, seq_len: int, cache_len: int) -> jnp.ndarray:
        """
        Creates a causal attention mask for a sequence.
        Args:
            seq_len: Length of the sequence.

        Returns:
            Causal attention mask with shape (seq_len, total_len).
        """
        total_len = seq_len + cache_len
        mask = jnp.tril(jnp.ones((seq_len, total_len)))
        mask = jnp.expand_dims(mask, axis=0)
        mask = jnp.repeat(mask, self.num_heads, axis=0)
        # print(f"Causal self-attention mask shape: {mask.shape}")
        return mask.astype(jnp.float32)


        # Create a lower-triangular mask (causal mask)
        # mask = jnp.tril(jnp.ones((seq_len, seq_len)))
        # return mask.astype(jnp.float32)


class FeedForwardBlock(eqx.Module):
    mlp: eqx.nn.Linear
    output: eqx.nn.Linear
    layernorm: eqx.nn.LayerNorm
    dropout: eqx.nn.Dropout

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dropout_rate: float,
        key: jax.random.PRNGKey,
    ):
        mlp_key, output_key = jax.random.split(key)
        self.mlp = eqx.nn.Linear(in_features=hidden_size, out_features=intermediate_size, key=mlp_key)
        self.output = eqx.nn.Linear(in_features=intermediate_size, out_features=hidden_size, key=output_key)
        self.layernorm = eqx.nn.LayerNorm(shape=hidden_size)
        self.dropout = eqx.nn.Dropout(dropout_rate)

    def __call__(
        self,
        inputs: jnp.ndarray,
        enable_dropout: bool = True,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> jnp.ndarray:
        hidden = self.mlp(inputs)
        hidden = jax.nn.gelu(hidden)
        output = self.output(hidden)
        output = self.dropout(output, inference=not enable_dropout, key=key)
        output += inputs
        output = self.layernorm(output)
        return output


class TransformerLayer(eqx.Module):
    attention_block: AttentionBlock
    ff_block: FeedForwardBlock

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        dropout_rate: float,
        attention_dropout_rate: float,
        key: jax.random.PRNGKey,
    ):
        attention_key, ff_key = jax.random.split(key)
        self.attention_block = AttentionBlock(
            hidden_size=hidden_size,
            num_heads=num_heads,
            dropout_rate=dropout_rate,
            attention_dropout_rate=attention_dropout_rate,
            key=attention_key,
        )
        self.ff_block = FeedForwardBlock(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dropout_rate=dropout_rate,
            key=ff_key,
        )

    def __call__(
        self,
        inputs: jnp.ndarray,
        mask: Optional[jnp.ndarray] = None,
        cache: Optional["LRUCache"] = None, # Add cache as an optional
        *,
        enable_dropout: bool = False,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> Tuple[jnp.ndarray, Optional["LRUCache"]]: # Add optional cache
        attn_key, ff_key = (None, None) if key is None else jr.split(key)
        # Add new_cache as the output of attention block
        attention_output, new_cache = self.attention_block(inputs, mask, cache=cache, enable_dropout=enable_dropout, key=attn_key)
        seq_len = inputs.shape[0]
        ff_keys = None if ff_key is None else jr.split(ff_key, num=seq_len)
        output = jax.vmap(self.ff_block, in_axes=(0, None, 0))(attention_output, enable_dropout, ff_keys)
        return output, new_cache # Return new_cache


class LogitProjection(eqx.Module):
    linear: eqx.nn.Linear

    def __init__(self, hidden_size: int, vocab_size: int, key: jax.random.PRNGKey):
        self.linear = eqx.nn.Linear(in_features=hidden_size, out_features=vocab_size, key=key)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.linear(x)


class Transformer(eqx.Module):
    layers: List[TransformerLayer]
    logit_projection: LogitProjection

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_layers: int,
        num_heads: int,
        dropout_rate: float,
        attention_dropout_rate: float,
        vocab_size: int,  # should be int rather than float
        key: jax.random.PRNGKey,
    ):
        layer_keys = jax.random.split(key, num=num_layers + 1)
        # last one for the logit projection
        self.layers = [
            TransformerLayer(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
                attention_dropout_rate=attention_dropout_rate,
                key=layer_key,
            )
            for layer_key in layer_keys[:-1]
        ]

        agg_key, proj_key = jax.random.split(layer_keys[-1])
        self.logit_projection = LogitProjection(
            hidden_size=hidden_size, vocab_size=vocab_size, key=proj_key
        )

    def __call__(
        self,
        embeddings: jnp.ndarray,
        *,
        enable_dropout: bool = False,
        key: Optional[jax.random.PRNGKey] = None,
        cache: Optional[List["LRUCache"]] = None, # Here the "cache" should be a list of LRUCaches
    ) -> Tuple[jnp.ndarray, Optional[List["LRUCache"]]]:
        mask = jnp.ones(embeddings.shape[0]).astype(jnp.float32)  # no mask by default
        mask = None  # autoregressive if None (causal mask)
        x = embeddings
        new_caches = [] if cache is not None else None

        if key is not None:
            # We'll split once per layer so each layer gets a unique subkey.
            layer_subkeys = jax.random.split(key, num=len(self.layers))
        else:
            # No dropout if we pass None everywhere
            layer_subkeys = [None] * len(self.layers)

        # for layer, layer_key in zip(self.layers, layer_subkeys):
        #     x = layer(x, mask, enable_dropout=enable_dropout, key=layer_key)
        for i, (layer, layer_key) in enumerate(zip(self.layers, layer_subkeys)):
          layer_cache = cache[i] if cache is not None else None
          x, new_cache = layer(x, mask, cache=layer_cache, enable_dropout=enable_dropout, key=layer_key)
          if new_caches is not None:
            new_caches.append(new_cache)

        logits = jax.vmap(self.logit_projection)(x)
        return logits, new_caches

        # return jax.vmap(self.logit_projection)(x)


class TransformerModel(eqx.Module):
    embedder: Embedder
    transformer: Transformer

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        intermediate_size: int,
        num_layers: int,
        num_heads: int,
        dropout_rate: float,
        attention_dropout_rate: float,
        key: jax.random.PRNGKey,
    ):
        # Split keys for embedder and transformer
        embed_key, transformer_key = jr.split(key)
        self.embedder = Embedder(vocab_size=vocab_size, embed_dim=embed_dim, dropout_rate=dropout_rate, key=embed_key)
        self.transformer = Transformer(
            hidden_size=embed_dim,
            intermediate_size=intermediate_size,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout_rate=dropout_rate,
            attention_dropout_rate=attention_dropout_rate,
            vocab_size=vocab_size,
            key=transformer_key
        )

    def __call__(self,
           token_batch: jnp.ndarray,
           enable_dropout: bool = False,
           key: Optional[jax.random.PRNGKey] = None,
           cache: Optional[List["LRUCache"]] = None, # Add cache
        ) -> Tuple[jnp.ndarray, Optional[List["LRUCache"]]]:
        """
        token_batch: shape (batch_size, seq_len) of integer token IDs
        """
        # Split keys for embedder and transformer
        embed_key, trans_key = jr.split(key) if key is not None else (None, None)

        # Embed the token batch with positional encoding
        embeddings = self.embedder(token_batch, enable_dropout=enable_dropout, key=embed_key)

        # Pass embeddings through the transformer for each sample in the batch (add cache)
        outputs, new_cache = self.transformer(embeddings, enable_dropout=enable_dropout, key=trans_key, cache=cache)

        return outputs, new_cache # return new cache