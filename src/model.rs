use crate::memory::AdaptiveMemory;
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::{embedding, linear_no_bias, Embedding, Linear, Module, VarBuilder};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
}

impl ModelConfig {
    pub fn from_preset(n: &str) -> Self {
        match n.to_lowercase().as_str() {
            "100b" => Self {
                vocab_size: 6144,
                max_seq_len: 2048,
                dim: 8192,
                n_layers: 120,
                n_heads: 64,
            },
            "70b" => Self {
                vocab_size: 6144,
                max_seq_len: 2048,
                dim: 8192,
                n_layers: 80,
                n_heads: 64,
            },
            "30b" => Self {
                vocab_size: 6144,
                max_seq_len: 2048,
                dim: 6144,
                n_layers: 64,
                n_heads: 48,
            },
            "15b" => Self {
                vocab_size: 6144,
                max_seq_len: 2048,
                dim: 5120,
                n_layers: 48,
                n_heads: 40,
            },
            "10b" => Self {
                vocab_size: 6144,
                max_seq_len: 2048,
                dim: 4096,
                n_layers: 48,
                n_heads: 32,
            },
            "7b" => Self {
                vocab_size: 6144,
                max_seq_len: 2048,
                dim: 4096,
                n_layers: 34,
                n_heads: 32,
            },
            "5b" => Self {
                vocab_size: 6144,
                max_seq_len: 2048,
                dim: 3584,
                n_layers: 32,
                n_heads: 28,
            },
            "3b" => Self {
                vocab_size: 6144,
                max_seq_len: 2048,
                dim: 3072,
                n_layers: 26,
                n_heads: 24,
            },
            "1b" => Self {
                vocab_size: 6144,
                max_seq_len: 2048,
                dim: 2048,
                n_layers: 20,
                n_heads: 16,
            },
            "100m" => Self {
                vocab_size: 6144,
                max_seq_len: 2048,
                dim: 768,
                n_layers: 14,
                n_heads: 12,
            },
            _ => Self {
                vocab_size: 6144,
                max_seq_len: 2048,
                dim: 256,
                n_layers: 4,
                n_heads: 4,
            },
        }
    }

    pub fn params_count(&self) -> usize {
        let hidden = ((self.dim * 8 / 3 + 63) / 64) * 64;
        let emb = self.vocab_size * self.dim * 2;
        let per_layer = 4 * self.dim * self.dim + 3 * self.dim * hidden + 2 * self.dim;
        emb + self.n_layers * per_layer + self.dim
    }
    pub fn save(&self, p: &str) -> Result<()> {
        std::fs::write(p, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
    pub fn load(p: &str) -> Result<Self> {
        Ok(serde_json::from_str(&std::fs::read_to_string(p)?)?)
    }
}

pub struct RmsNorm {
    pub weight: Tensor,
    pub eps: f64,
}
impl RmsNorm {
    pub fn new(dim: usize, eps: f64, vb: VarBuilder) -> candle_core::Result<Self> {
        Ok(Self {
            weight: vb.get_with_hints(dim, "weight", candle_nn::Init::Const(1.0))?,
            eps,
        })
    }
    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let dtype = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;
        let mean_sq = x_f32.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
        let normed = x_f32.broadcast_div(&(mean_sq + self.eps)?.sqrt()?)?;
        normed.to_dtype(dtype)?.broadcast_mul(&self.weight)
    }
}

fn apply_rope(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    offset: usize,
) -> candle_core::Result<Tensor> {
    let (b, h, s, d) = x.dims4()?;
    let half = d / 2;
    let x1 = x.narrow(3, 0, half)?;
    let x2 = x.narrow(3, half, half)?;
    let cos = cos.narrow(0, offset, s)?.reshape((1, 1, s, half))?;
    let sin = sin.narrow(0, offset, s)?.reshape((1, 1, s, half))?;
    let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
    let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
    Tensor::cat(&[&r1, &r2], 3)?.reshape((b, h, s, d))
}

pub struct LoraLinear {
    pub base: Linear,
    pub lora: Option<(Tensor, Tensor)>,
}

impl LoraLinear {
    pub fn new(in_d: usize, out_d: usize, vb: VarBuilder) -> candle_core::Result<Self> {
        let base = linear_no_bias(in_d, out_d, vb.clone())?;
        let lora = match (vb.get((64, in_d), "lora_a"), vb.get((out_d, 64), "lora_b")) {
            (Ok(a), Ok(b)) => Some((a, b)),
            _ => None,
        };
        Ok(Self { base, lora })
    }
    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = self.base.forward(x)?;
        if let Some((a, b)) = &self.lora {
            let h = x.broadcast_matmul(&a.t()?)?;
            let d = (h.broadcast_matmul(&b.t()?)? * 0.25)?;
            &y + &d
        } else {
            Ok(y)
        }
    }
}

pub struct LayerBlock {
    norm1: RmsNorm,
    q_proj: LoraLinear,
    k_proj: LoraLinear,
    v_proj: LoraLinear,
    o_proj: LoraLinear,
    norm2: RmsNorm,
    gate_proj: LoraLinear,
    up_proj: LoraLinear,
    down_proj: LoraLinear,
    n_heads: usize,
    head_dim: usize,
}

impl LayerBlock {
    pub fn new(c: &ModelConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        let d = c.dim;
        let hd = d / c.n_heads;
        let hidden = ((d * 8 / 3 + 63) / 64) * 64;
        Ok(Self {
            norm1: RmsNorm::new(d, 1e-5, vb.pp("norm1"))?,
            q_proj: LoraLinear::new(d, d, vb.pp("q_proj"))?,
            k_proj: LoraLinear::new(d, d, vb.pp("k_proj"))?,
            v_proj: LoraLinear::new(d, d, vb.pp("v_proj"))?,
            o_proj: LoraLinear::new(d, d, vb.pp("o_proj"))?,
            norm2: RmsNorm::new(d, 1e-5, vb.pp("norm2"))?,
            gate_proj: LoraLinear::new(d, hidden, vb.pp("gate_proj"))?,
            up_proj: LoraLinear::new(d, hidden, vb.pp("up_proj"))?,
            down_proj: LoraLinear::new(hidden, d, vb.pp("down_proj"))?,
            n_heads: c.n_heads,
            head_dim: hd,
        })
    }

    pub fn forward_kv(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        offset: usize,
        kv_cache: Option<&mut Option<(Tensor, Tensor)>>,
    ) -> candle_core::Result<Tensor> {
        let (b, s, d) = x.dims3()?;
        let h = self.norm1.forward(x)?;
        let q = self
            .q_proj
            .forward(&h)?
            .reshape((b, s, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(&h)?
            .reshape((b, s, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(&h)?
            .reshape((b, s, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = apply_rope(&q, cos, sin, offset)?;
        let k = apply_rope(&k, cos, sin, offset)?;

        let (k, v) = if let Some(cache_slot) = kv_cache {
            if let Some((prev_k, prev_v)) = cache_slot.take() {
                let k_cat = Tensor::cat(&[&prev_k, &k], 2)?.contiguous()?;
                let v_cat = Tensor::cat(&[&prev_v, &v], 2)?.contiguous()?;
                *cache_slot = Some((k_cat.clone(), v_cat.clone()));
                (k_cat, v_cat)
            } else {
                *cache_slot = Some((k.clone(), v.clone()));
                (k, v)
            }
        } else {
            (k, v)
        };

        let sc = 1.0 / (self.head_dim as f64).sqrt();
        let mut att_scores = (q.matmul(&k.t()?)? * sc)?;
        if let Some(m) = mask {
            att_scores = att_scores.broadcast_add(m)?;
        }
        let att = candle_nn::ops::softmax_last_dim(&att_scores)?;
        let ctx = att
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, d))?;
        let x = (x + self.o_proj.forward(&ctx)?)?;
        let h2 = self.norm2.forward(&x)?;
        let swiglu =
            (candle_nn::ops::silu(&self.gate_proj.forward(&h2)?)? * self.up_proj.forward(&h2)?)?;
        x + self.down_proj.forward(&swiglu)?
    }
}
pub struct SpectraModel {
    pub wte: Embedding,
    pub blocks: Vec<LayerBlock>,
    pub norm_f: RmsNorm,
    pub lm_head: Linear,
    pub cos: Tensor,
    pub sin: Tensor,
    pub max_seq_len: usize,
    pub cfg: ModelConfig,
    pub shard_dir: Option<String>,
}

impl SpectraModel {
    pub fn build_rope(
        c: &ModelConfig,
        dtype: DType,
        dev: &Device,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let hd = c.dim / c.n_heads;
        let half = hd / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / hd as f32))
            .collect();
        let mut cos_v = Vec::with_capacity(c.max_seq_len * half);
        let mut sin_v = Vec::with_capacity(c.max_seq_len * half);
        for p in 0..c.max_seq_len {
            for &f in &inv_freq {
                let ang = p as f32 * f;
                cos_v.push(ang.cos());
                sin_v.push(ang.sin());
            }
        }
        let cos = Tensor::from_vec(cos_v, (c.max_seq_len, half), dev)?.to_dtype(dtype)?;
        let sin = Tensor::from_vec(sin_v, (c.max_seq_len, half), dev)?.to_dtype(dtype)?;
        Ok((cos, sin))
    }

    pub fn new(vb: &VarBuilder, c: &ModelConfig) -> candle_core::Result<Self> {
        let dev = vb.device();
        let wte = embedding(c.vocab_size, c.dim, vb.pp("wte"))?;
        let mut blocks = Vec::with_capacity(c.n_layers);
        for i in 0..c.n_layers {
            blocks.push(LayerBlock::new(c, vb.pp(format!("layer.{i}")))?);
        }
        let norm_f = RmsNorm::new(c.dim, 1e-5, vb.pp("norm_f"))?;
        let lm_head = linear_no_bias(c.dim, c.vocab_size, vb.pp("lm_head"))?;
        let (cos, sin) = Self::build_rope(c, vb.dtype(), dev)?;
        Ok(Self {
            wte,
            blocks,
            norm_f,
            lm_head,
            cos,
            sin,
            max_seq_len: c.max_seq_len,
            cfg: c.clone(),
            shard_dir: None,
        })
    }

    pub fn new_streamed(
        vb_head: &VarBuilder,
        c: &ModelConfig,
        shard_dir: &str,
    ) -> candle_core::Result<Self> {
        let dev = vb_head.device();
        let wte = embedding(c.vocab_size, c.dim, vb_head.pp("wte"))?;
        let norm_f = RmsNorm::new(c.dim, 1e-5, vb_head.pp("norm_f"))?;
        let lm_head = linear_no_bias(c.dim, c.vocab_size, vb_head.pp("lm_head"))?;
        let (cos, sin) = Self::build_rope(c, vb_head.dtype(), dev)?;
        Ok(Self {
            wte,
            blocks: Vec::new(),
            norm_f,
            lm_head,
            cos,
            sin,
            max_seq_len: c.max_seq_len,
            cfg: c.clone(),
            shard_dir: Some(shard_dir.to_string()),
        })
    }

    pub fn forward(&self, ids: &Tensor, _p: usize) -> candle_core::Result<Tensor> {
        let (_b, s) = ids.dims2()?;
        let dev = ids.device();
        let mut x = self.wte.forward(ids)?;
        let md: Vec<f32> = (0..s)
            .flat_map(|i| (0..s).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
            .collect();
        let mask = Tensor::from_vec(md, (1, 1, s, s), dev)?.to_dtype(x.dtype())?;
        if let Some(dir) = &self.shard_dir {
            let ctx = cudarc::driver::CudaContext::new(0)
                .map_err(|e| candle_core::Error::Msg(format!("cuda ctx: {e}")))?;
            let deq = crate::tok::dequant::TokDequant::new(ctx)
                .map_err(|e| candle_core::Error::Msg(format!("deq: {e}")))?;
            let delta_path = format!("{}_deltas.safetensors", dir.trim_end_matches("_shards"));
            let deltas = if std::path::Path::new(&delta_path).exists() {
                Some(
                    candle_core::safetensors::load(&delta_path, &Device::Cpu)
                        .map_err(|e| candle_core::Error::Msg(format!("deltas: {e}")))?,
                )
            } else {
                None
            };
            for i in 0..self.cfg.n_layers {
                x = {
                    let path = AdaptiveMemory::shard_path(dir, i);
                    let cpu_map = AdaptiveMemory::load_shard_any(&path, &deq)
                        .map_err(|e| candle_core::Error::Msg(format!("shard: {e}")))?;
                    let mut tensors = std::collections::HashMap::with_capacity(cpu_map.len());
                    for (k, v) in cpu_map {
                        tensors.insert(k, v.to_device(dev)?);
                    }
                    if let Some(dmap) = &deltas {
                        let prefix = format!("layer.{}.", i);
                        let keys: Vec<String> = tensors
                            .keys()
                            .filter(|k| k.starts_with(&prefix) && !k.contains("norm"))
                            .cloned()
                            .collect();
                        for k in keys {
                            if let (Some(a), Some(b)) = (
                                dmap.get(&format!("{}.lora_a", k)),
                                dmap.get(&format!("{}.lora_b", k)),
                            ) {
                                let bp = k.strip_suffix(".weight").unwrap_or(&k);
                                tensors.insert(format!("{}.lora_a", bp), a.to_device(dev)?);
                                tensors.insert(format!("{}.lora_b", bp), b.to_device(dev)?);
                            }
                        }
                    }
                    let vb = VarBuilder::from_tensors(tensors, x.dtype(), dev);
                    let blk = LayerBlock::new(&self.cfg, vb.pp(format!("layer.{i}")))?;
                    blk.forward_kv(&x, Some(&mask), &self.cos, &self.sin, 0, None)?
                        .detach()
                };
            }
        } else {
            for b in &self.blocks {
                x = b.forward_kv(&x, Some(&mask), &self.cos, &self.sin, 0, None)?;
            }
        }
        self.lm_head.forward(&self.norm_f.forward(&x)?)
    }

    pub fn forward_step(
        &self,
        ids: &Tensor,
        offset: usize,
        caches: &mut [Option<(Tensor, Tensor)>],
    ) -> candle_core::Result<Tensor> {
        let (_b, s) = ids.dims2()?;
        let dev = ids.device();
        let mut x = self.wte.forward(ids)?;
        let mask = if s > 1 {
            let md: Vec<f32> = (0..s)
                .flat_map(|i| (0..s).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
                .collect();
            Some(Tensor::from_vec(md, (1, 1, s, s), dev)?.to_dtype(x.dtype())?)
        } else {
            None
        };
        if let Some(dir) = &self.shard_dir {
            for i in 0..self.cfg.n_layers {
                x = {
                    let path = AdaptiveMemory::shard_path(dir, i);
                    let mut tensors = candle_core::safetensors::load(&path, dev)?;
                    let delta_path =
                        format!("{}_deltas.safetensors", dir.trim_end_matches("_shards"));
                    if std::path::Path::new(&delta_path).exists() {
                        let deltas = candle_core::safetensors::load(&delta_path, dev)?;
                        let prefix = format!("layer.{}.", i);
                        let keys: Vec<String> = tensors
                            .keys()
                            .filter(|k| k.starts_with(&prefix) && !k.contains("norm"))
                            .cloned()
                            .collect();
                        for k in keys {
                            if let (Some(a), Some(b)) = (
                                deltas.get(&format!("{}.lora_a", k)),
                                deltas.get(&format!("{}.lora_b", k)),
                            ) {
                                let w_base = tensors.get(&k).unwrap();
                                let delta = (b.matmul(a)? * 0.25)?;
                                tensors.insert(k, (w_base + delta)?);
                            }
                        }
                    }
                    let vb = VarBuilder::from_tensors(tensors, x.dtype(), dev);
                    let blk = LayerBlock::new(&self.cfg, vb.pp(format!("layer.{i}")))?;
                    blk.forward_kv(
                        &x,
                        mask.as_ref(),
                        &self.cos,
                        &self.sin,
                        offset,
                        Some(&mut caches[i]),
                    )?
                    .detach()
                };
            }
        } else {
            for (i, b) in self.blocks.iter().enumerate() {
                x = b
                    .forward_kv(
                        &x,
                        mask.as_ref(),
                        &self.cos,
                        &self.sin,
                        offset,
                        Some(&mut caches[i]),
                    )?
                    .detach();
            }
        }
        Ok(self.lm_head.forward(&self.norm_f.forward(&x)?)?.detach())
    }

    pub fn generate(
        &self,
        prompt: &str,
        tok: &crate::tokenizer::BpeTokenizer,
        max_t: usize,
        temp: f32,
        dev: &Device,
    ) -> Result<String> {
        use rand::{distributions::Distribution, distributions::WeightedIndex, thread_rng};
        let mut toks = tok.encode(prompt);
        if toks.is_empty() {
            toks.push(32);
        }
        let start_keep = toks
            .len()
            .saturating_sub(self.max_seq_len.saturating_sub(max_t).max(32));
        let mut ctx = toks[start_keep..].to_vec();
        let mut caches: Vec<Option<(Tensor, Tensor)>> = vec![None; self.cfg.n_layers];
        let mut rng = thread_rng();

        let inp = Tensor::from_vec(ctx.clone(), (1, ctx.len()), dev)?;
        let mut logits = self.forward_step(&inp, 0, &mut caches)?;
        let mut offset = ctx.len();
        let rep_penalty = 1.15f32;
        let top_p = 0.9f32;

        for _ in 0..max_t {
            if offset >= self.max_seq_len {
                break;
            }
            let last_idx = logits.dim(1)? - 1;
            let mut lg = logits
                .get(0)?
                .get(last_idx)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;

            let recent_start = toks.len().saturating_sub(64);
            for &prev_id in &toks[recent_start..] {
                if let Some(score) = lg.get_mut(prev_id as usize) {
                    if *score > 0.0 {
                        *score /= rep_penalty;
                    } else {
                        *score *= rep_penalty;
                    }
                }
            }

            let t = temp.max(0.05);
            let ml = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut indexed: Vec<(usize, f32)> = lg
                .iter()
                .enumerate()
                .map(|(i, &l)| (i, ((l - ml) / t).exp()))
                .collect();
            let sum_exp: f32 = indexed.iter().map(|(_, p)| p).sum();
            for (_, p) in indexed.iter_mut() {
                *p /= sum_exp;
            }
            indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            let mut cum = 0.0f32;
            let mut kept_ids = Vec::new();
            let mut kept_probs = Vec::new();
            for (id, p) in indexed {
                kept_ids.push(id as u32);
                kept_probs.push(p);
                cum += p;
                if cum >= top_p && kept_ids.len() >= 1 {
                    break;
                }
            }

            let dist = WeightedIndex::new(&kept_probs)?;
            let next_id = kept_ids[dist.sample(&mut rng)];
            toks.push(next_id);
            {
                use std::io::Write;
                eprint!(".");
                let _ = std::io::stderr().flush();
            }
            ctx.push(next_id);
            let step_inp = Tensor::from_vec(vec![next_id], (1, 1), dev)?;
            logits = self.forward_step(&step_inp, offset, &mut caches)?;
            offset += 1;
        }
        Ok(tok.decode(&toks))
    }
}
