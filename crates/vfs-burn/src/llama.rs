//! Burn engine, stage S2a: Llama-style and Qwen2-style decoder architecture.
//!
//! One configurable decoder covers both families:
//! - Llama: RMSNorm, rotary embeddings, grouped-query attention, SwiGLU MLP, no attention bias.
//! - Qwen2: the same blocks plus bias on the q/k/v projections, a larger rope theta, and
//!   (for the small sizes) the output head tied to the token embedding.
//!
//! This stage is architecture only: random-initialised weights, no Hugging Face loading,
//! no tokenizer. Weight loading is S2b. Keeping it separate lets the shapes, masking and
//! grouped-query logic be tested on tiny configs on CPU.

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig, RotaryEncoding, RotaryEncodingConfig};
use burn::tensor::activation::{silu, softmax};
use burn::tensor::{Device, Int, Tensor, TensorData};

#[derive(Clone, Debug, PartialEq)]
pub struct DecoderConfig {
    pub family: Family,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub ffn_dim: usize,
    pub max_seq: usize,
    pub rope_theta: f32,
    pub rms_eps: f64,
    pub qkv_bias: bool,
    pub tie_embeddings: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Llama,
    Qwen2,
}

impl Family {
    pub fn id(self) -> &'static str {
        match self {
            Family::Llama => "llama",
            Family::Qwen2 => "qwen2",
        }
    }
}

impl DecoderConfig {
    pub fn llama(vocab_size: usize, d_model: usize, n_layers: usize, n_heads: usize, n_kv_heads: usize, ffn_dim: usize, max_seq: usize) -> Self {
        Self { family: Family::Llama, vocab_size, d_model, n_layers, n_heads, n_kv_heads, ffn_dim, max_seq, rope_theta: 10_000.0, rms_eps: 1e-5, qkv_bias: false, tie_embeddings: false }
    }

    pub fn qwen2(vocab_size: usize, d_model: usize, n_layers: usize, n_heads: usize, n_kv_heads: usize, ffn_dim: usize, max_seq: usize) -> Self {
        Self { family: Family::Qwen2, vocab_size, d_model, n_layers, n_heads, n_kv_heads, ffn_dim, max_seq, rope_theta: 1_000_000.0, rms_eps: 1e-6, qkv_bias: true, tie_embeddings: true }
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_heads == 0 || self.n_kv_heads == 0 || self.d_model % self.n_heads != 0 {
            return Err("d_model must be divisible by n_heads".into());
        }
        if self.n_heads % self.n_kv_heads != 0 {
            return Err("n_heads must be a multiple of n_kv_heads".into());
        }
        if self.head_dim() % 2 != 0 {
            return Err("head_dim must be even for rotary embeddings".into());
        }
        Ok(())
    }

    pub fn init(&self, device: &Device) -> Decoder {
        self.validate().expect("invalid decoder config");
        let hd = self.head_dim();
        let lin = |i: usize, o: usize, bias: bool| LinearConfig::new(i, o).with_bias(bias).init(device);
        let layers = (0..self.n_layers)
            .map(|_| Layer {
                attn_norm: RmsNormConfig::new(self.d_model).with_epsilon(self.rms_eps).init(device),
                q: lin(self.d_model, self.n_heads * hd, self.qkv_bias),
                k: lin(self.d_model, self.n_kv_heads * hd, self.qkv_bias),
                v: lin(self.d_model, self.n_kv_heads * hd, self.qkv_bias),
                o: lin(self.n_heads * hd, self.d_model, false),
                mlp_norm: RmsNormConfig::new(self.d_model).with_epsilon(self.rms_eps).init(device),
                gate: lin(self.d_model, self.ffn_dim, false),
                up: lin(self.d_model, self.ffn_dim, false),
                down: lin(self.ffn_dim, self.d_model, false),
            })
            .collect();
        Decoder {
            embed: EmbeddingConfig::new(self.vocab_size, self.d_model).init(device),
            layers,
            norm: RmsNormConfig::new(self.d_model).with_epsilon(self.rms_eps).init(device),
            lm_head: if self.tie_embeddings { None } else { Some(lin(self.d_model, self.vocab_size, false)) },
            rope: RotaryEncodingConfig::new(self.max_seq, hd).with_theta(self.rope_theta).init(device),
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv_heads,
            head_dim: hd,
        }
    }
}

#[derive(Module, Debug)]
pub struct Layer {
    attn_norm: RmsNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    mlp_norm: RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

#[derive(Module, Debug)]
pub struct Decoder {
    embed: Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    lm_head: Option<Linear>,
    rope: RotaryEncoding,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
}

fn causal_mask(t: usize, device: &Device) -> Tensor<2> {
    let mut data = vec![0f32; t * t];
    for i in 0..t {
        for j in (i + 1)..t {
            data[i * t + j] = -1e9;
        }
    }
    Tensor::<2>::from_data(TensorData::new(data, [t, t]), device)
}

impl Decoder {
    fn attention(&self, layer: &Layer, x: Tensor<3>, mask: Tensor<2>) -> Tensor<3> {
        let [b, t, _] = x.dims();
        let (h, kv, hd) = (self.n_heads, self.n_kv_heads, self.head_dim);
        let q = layer.q.forward(x.clone()).reshape([b, t, h, hd]).swap_dims(1, 2); // [b, h, t, hd]
        let k = layer.k.forward(x.clone()).reshape([b, t, kv, hd]).swap_dims(1, 2); // [b, kv, t, hd]
        let v = layer.v.forward(x).reshape([b, t, kv, hd]).swap_dims(1, 2);
        let q = self.rope.forward(q);
        let k = self.rope.forward(k);
        // Grouped-query attention: each kv head serves h / kv query heads.
        let rep = h / kv;
        let expand = |z: Tensor<4>| -> Tensor<4> {
            if rep == 1 {
                z
            } else {
                z.unsqueeze_dim::<5>(2).repeat_dim(2, rep).reshape([b, h, t, hd])
            }
        };
        let (k, v) = (expand(k), expand(v));
        let scores = q.matmul(k.swap_dims(2, 3)) / (hd as f32).sqrt();
        let scores = scores + mask.unsqueeze_dim::<3>(0).unsqueeze_dim::<4>(0);
        let ctx = softmax(scores, 3).matmul(v); // [b, h, t, hd]
        let ctx = ctx.swap_dims(1, 2).reshape([b, t, h * hd]);
        layer.o.forward(ctx)
    }

    /// `ids`: [batch, seq] token ids. Returns logits [batch, seq, vocab].
    pub fn forward(&self, ids: Tensor<2, Int>, device: &Device) -> Tensor<3> {
        let [_, t] = ids.dims();
        let mask = causal_mask(t, device);
        let mut x = self.embed.forward(ids);
        for layer in &self.layers {
            let a = self.attention(layer, layer.attn_norm.forward(x.clone()), mask.clone());
            x = x + a;
            let n = layer.mlp_norm.forward(x.clone());
            let m = layer.down.forward(silu(layer.gate.forward(n.clone())) * layer.up.forward(n));
            x = x + m;
        }
        let x = self.norm.forward(x);
        match &self.lm_head {
            Some(head) => head.forward(x),
            None => {
                let w = self.embed.weight.val(); // [vocab, d]
                x.matmul(w.transpose().unsqueeze::<3>())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev() -> Device {
        Device::flex()
    }

    fn ids(rows: &[Vec<i64>], device: &Device) -> Tensor<2, Int> {
        let (b, t) = (rows.len(), rows[0].len());
        let flat: Vec<i64> = rows.iter().flatten().copied().collect();
        Tensor::<2, Int>::from_data(TensorData::new(flat, [b, t]), device)
    }

    fn logits_vec(t: Tensor<3>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().unwrap()
    }

    #[test]
    fn validate_rejects_bad_shapes() {
        assert!(DecoderConfig::llama(50, 30, 1, 4, 2, 64, 16).validate().is_err()); // 30 % 4
        assert!(DecoderConfig::llama(50, 32, 1, 4, 3, 64, 16).validate().is_err()); // 4 % 3
        assert!(DecoderConfig::llama(50, 12, 1, 4, 2, 64, 16).validate().is_err()); // head_dim 3 odd
        assert!(DecoderConfig::llama(50, 32, 1, 4, 2, 64, 16).validate().is_ok());
    }

    #[test]
    fn presets_differ_where_the_families_differ() {
        let l = DecoderConfig::llama(50, 32, 1, 4, 2, 64, 16);
        let q = DecoderConfig::qwen2(50, 32, 1, 4, 2, 64, 16);
        assert!(!l.qkv_bias && q.qkv_bias);
        assert!(!l.tie_embeddings && q.tie_embeddings);
        assert!(q.rope_theta > l.rope_theta);
        assert_eq!((l.family.id(), q.family.id()), ("llama", "qwen2"));
    }

    #[test]
    fn forward_shapes_llama_and_qwen_with_gqa() {
        let d = dev();
        for cfg in [DecoderConfig::llama(50, 32, 2, 4, 2, 64, 16), DecoderConfig::qwen2(50, 32, 2, 4, 1, 64, 16)] {
            let m = cfg.init(&d);
            let out = m.forward(ids(&[vec![1, 2, 3, 4, 5], vec![5, 4, 3, 2, 1]], &d), &d);
            assert_eq!(out.dims(), [2, 5, 50], "{}", cfg.family.id());
            assert!(logits_vec(out).iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn attention_is_causal() {
        // Changing a later token must not change earlier positions' logits.
        let d = dev();
        for cfg in [DecoderConfig::llama(50, 32, 2, 4, 2, 64, 16), DecoderConfig::qwen2(50, 32, 2, 2, 1, 64, 16)] {
            let m = cfg.init(&d);
            let a = logits_vec(m.forward(ids(&[vec![1, 2, 3, 4, 5, 6]], &d), &d));
            let b = logits_vec(m.forward(ids(&[vec![1, 2, 3, 4, 5, 9]], &d), &d));
            let v = 50;
            for pos in 0..5 {
                for j in 0..v {
                    let (x, y) = (a[pos * v + j], b[pos * v + j]);
                    assert!((x - y).abs() < 1e-4, "{} pos {pos} changed: {x} vs {y}", cfg.family.id());
                }
            }
            let last_diff: f32 = (0..v).map(|j| (a[5 * v + j] - b[5 * v + j]).abs()).sum();
            assert!(last_diff > 1e-4, "last position should depend on the last token");
        }
    }

    #[test]
    fn tied_head_uses_the_embedding_weights() {
        let d = dev();
        let cfg = DecoderConfig::qwen2(50, 32, 1, 4, 2, 64, 16);
        assert!(cfg.init(&d).lm_head.is_none());
        assert!(DecoderConfig::llama(50, 32, 1, 4, 2, 64, 16).init(&d).lm_head.is_some());
    }
}
