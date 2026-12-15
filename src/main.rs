mod atlas;
mod datum;
mod tok;
use anyhow::Result;
use candle_core::{DType, Device, Tensor, Var};
use candle_nn::{embedding, linear_no_bias, Module, VarBuilder, VarMap};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
use tracing_subscriber::EnvFilter;

mod data;
mod memory;
mod model;
mod optimizer;
mod tokenizer;
mod zenith;

use data::TextLoader;
use memory::{AdaptiveMemory, MemoryTier};
use model::{LayerBlock, ModelConfig, RmsNorm, SpectraModel};
use optimizer::{FullAdamState, SpectraOptimizer};
use tokenizer::BpeTokenizer;
use zenith::{ZenithConfig, ZenithOrchestrator};

#[derive(Serialize, Deserialize, Default)]
struct TrainState {
    step: usize,
    cursor: usize,
}

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Tokenizer {
        #[arg(long, default_value = "dataset_mega.txt")]
        text_file: String,
        #[arg(long, default_value_t = 32768)]
        vocab_size: usize,
        #[arg(long, default_value = "tokenizer_mega.json")]
        out: String,
    },
    Prepare {
        #[arg(long, default_value = "dataset_mega.txt")]
        text_file: String,
        #[arg(long, default_value = "tokenizer_mega.json")]
        tokenizer: String,
        #[arg(long, default_value = "dataset_mega.bin")]
        out: String,
    },
    Init {
        #[arg(long, default_value = "10b")]
        preset: String,
        #[arg(long)]
        dim: Option<usize>,
        #[arg(long)]
        layers: Option<usize>,
        #[arg(long)]
        heads: Option<usize>,
        #[arg(long, default_value = "tokenizer_mega.json")]
        tokenizer: String,
        #[arg(long, default_value = "weights_10b.safetensors")]
        out: String,
        #[arg(long, default_value = "config_10b.json")]
        config: String,
    },
    Train {
        #[arg(long, default_value = "cuda")]
        device: String,
        #[arg(long, default_value = "spectra")]
        mode: String,
        #[arg(long, default_value_t = 5000)]
        steps: usize,
        #[arg(long, default_value_t = 1)]
        batch_size: usize,
        #[arg(long, default_value_t = 4)]
        grad_accum: usize,
        #[arg(long, default_value_t = 128)]
        seq_len: usize,
        #[arg(long, default_value_t = 2e-4)]
        lr: f32,
        #[arg(long, default_value_t = 250)]
        save_every: usize,
        #[arg(long)]
        text_file: Option<String>,
        #[arg(long, default_value = "tokenizer_mega.json")]
        tokenizer: String,
        #[arg(long, default_value = "weights_10b.safetensors")]
        weights: String,
        #[arg(long, default_value = "config_10b.json")]
        config: String,
        #[arg(long)]
        verbose: bool,
    },
    Generate {
        #[arg(long, default_value = "cuda")]
        device: String,
        #[arg(long, default_value = "tokenizer_mega.json")]
        tokenizer: String,
        #[arg(long, default_value = "weights_10b.safetensors")]
        weights: String,
        #[arg(long, default_value = "config_10b.json")]
        config: String,
        #[arg(
            long,
            default_value = "Р В Р’В Р РЋРЎСџР В Р Р‹Р В РІР‚С™Р В Р’В Р РЋРІР‚ВР В Р’В Р В РІР‚В Р В Р’В Р вЂ™Р’ВµР В Р Р‹Р Р†Р вЂљРЎв„ў"
        )]
        prompt: String,
        #[arg(long, default_value_t = 60)]
        tokens: usize,
        #[arg(long, default_value_t = 0.65)]
        temp: f32,
    },
    Chat {
        #[arg(long, default_value = "cuda")]
        device: String,
        #[arg(long, default_value = "tokenizer_mega.json")]
        tokenizer: String,
        #[arg(long, default_value = "weights_10b.safetensors")]
        weights: String,
        #[arg(long, default_value = "config_10b.json")]
        config: String,
        #[arg(long, default_value_t = 60)]
        tokens: usize,
        #[arg(long, default_value_t = 0.65)]
        temp: f32,
    },
}
struct Trainer {
    model: SpectraModel,
    varmap: VarMap,
    device: Device,
    base_lr: f32,
    total_steps: usize,
    weight_decay: f32,
    zenith: ZenithOrchestrator,
    spectra_2d: HashMap<String, SpectraOptimizer>,
    full_1d: HashMap<String, FullAdamState>,
    baseline_full: HashMap<String, FullAdamState>,
    use_baseline: bool,
}

impl Trainer {
    pub fn new(
        device: Device,
        total_steps: usize,
        use_baseline: bool,
        cfg: &ModelConfig,
        w_path: &str,
    ) -> Result<Self> {
        let mut varmap = VarMap::new();
        let dtype = if device.is_cuda() {
            DType::BF16
        } else {
            DType::F32
        };
        let model = {
            let vb = VarBuilder::from_varmap(&varmap, dtype, &device);
            SpectraModel::new(&vb, cfg)?
        };
        if Path::new(w_path).exists() {
            varmap.load(w_path)?;
            println!("SPECTRA: loaded {}", w_path);
        }
        let offload = AdaptiveMemory::detect(cfg.params_count(), device.is_cuda()).tier
            != MemoryTier::FullGpu;
        let (mut spectra_2d, mut full_1d, mut baseline_full) =
            (HashMap::new(), HashMap::new(), HashMap::new());
        for (name, var) in varmap.data().lock().unwrap().iter() {
            let t = var.as_tensor();
            let dims = t.dims().to_vec();
            let rank = t.rank();
            if use_baseline {
                baseline_full.insert(name.clone(), FullAdamState::new(&dims, &device, offload)?);
                continue;
            }
            match rank {
                2 => {
                    let r = if name.contains("norm")
                        || name.contains("wte")
                        || name.contains("lm_head")
                    {
                        0
                    } else {
                        64
                    };
                    if r > 0 && dims[1] > r {
                        let mut opt = SpectraOptimizer::new(dims[0], dims[1], r, &device, offload)?;
                        opt.refresh_every = 150;
                        spectra_2d.insert(name.clone(), opt);
                    } else {
                        full_1d.insert(name.clone(), FullAdamState::new(&dims, &device, offload)?);
                    }
                }
                1 => {
                    full_1d.insert(name.clone(), FullAdamState::new(&dims, &device, offload)?);
                }
                _ => {}
            }
        }
        Ok(Self {
            model,
            varmap,
            device,
            base_lr: 8e-4,
            total_steps,
            weight_decay: 0.01,
            zenith: ZenithOrchestrator::new(ZenithConfig::default()),
            spectra_2d,
            full_1d,
            baseline_full,
            use_baseline,
        })
    }
    fn get_lr(&self, step: usize) -> f32 {
        let w = (self.total_steps / 15).max(1);
        if step < w {
            self.base_lr * (step as f32 / w as f32)
        } else {
            let p = (step - w) as f32 / (self.total_steps - w).max(1) as f32;
            self.base_lr * 0.15
                + (self.base_lr - self.base_lr * 0.15)
                    * 0.5
                    * (1.0 + (p * std::f32::consts::PI).cos())
        }
    }
    fn forward_and_loss(&self, batch: &Tensor) -> Result<(Tensor, Tensor, f32)> {
        let logits = self.model.forward(batch, 0)?.to_dtype(DType::F32)?;
        let s = batch.dim(1)?;
        let ls = logits.narrow(1, 0, s - 1)?.flatten_to(1)?;
        let ts = batch.narrow(1, 1, s - 1)?.flatten_all()?;
        let loss = candle_nn::loss::cross_entropy(&ls, &ts)?;
        let v = loss.to_scalar::<f32>()?;
        Ok((logits, loss, v))
    }
    pub fn train_step_accum(
        &mut self,
        loader: &mut TextLoader,
        grad_accum: usize,
        step: usize,
    ) -> Result<(f32, String)> {
        let mut accum: HashMap<String, Tensor> = HashMap::new();
        let mut total_loss = 0.0f32;
        let k = grad_accum.max(1);
        let scale = 1.0 / (k as f64);
        let (mut t_data, mut t_fwd, mut t_bwd) = (0.0f32, 0.0f32, 0.0f32);
        for _ in 0..k {
            let td = Instant::now();
            let b = loader.next_batch()?;
            let (_bs, s) = b.dims2()?;
            t_data += td.elapsed().as_secs_f32();

            let tf = Instant::now();
            let logits = self
                .model
                .forward(&b.narrow(1, 0, s - 1)?, 0)?
                .to_dtype(DType::F32)?;
            let loss = (candle_nn::loss::cross_entropy(
                &logits.flatten_to(1)?,
                &b.narrow(1, 1, s - 1)?.flatten_all()?,
            )? * scale)?;
            let lv = loss.to_scalar::<f32>()? * (k as f32);
            if lv.is_finite() {
                total_loss += lv;
            }
            t_fwd += tf.elapsed().as_secs_f32();

            let tb = Instant::now();
            let grads = loss.backward()?;
            for (name, var) in self.varmap.data().lock().unwrap().iter() {
                if let Some(g) = grads.get(var) {
                    let gb = g.to_dtype(DType::BF16)?.detach();
                    match accum.get_mut(name) {
                        Some(a) => {
                            *a = (&*a + &gb)?;
                        }
                        None => {
                            accum.insert(name.clone(), gb);
                        }
                    }
                }
            }
            t_bwd += tb.elapsed().as_secs_f32();
        }
        let _ = self.device.synchronize();
        let to = Instant::now();
        let lr = self.get_lr(step);
        let mut nsq_t = Tensor::zeros((), DType::F32, &self.device)?;
        for g in accum.values() {
            let s = g.to_dtype(DType::F32)?.sqr()?.sum_all()?;
            nsq_t = (nsq_t + s)?;
        }
        let nsq = nsq_t.to_scalar::<f32>()?;
        if nsq.is_finite() && nsq > 0.0 {
            let clip = 1.0f32.min(1.0 / (nsq.sqrt() + 1e-6));
            for (name, var) in self.varmap.data().lock().unwrap().iter() {
                let Some(grad) = accum.get(name) else {
                    continue;
                };
                let g = (grad.to_dtype(DType::F32)? * (clip as f64))?;
                let w = var.as_tensor();
                let wd = (w * ((lr * self.weight_decay) as f64))?.to_dtype(w.dtype())?;
                if self.use_baseline {
                    if let Some(opt) = self.baseline_full.get_mut(name) {
                        let d = opt.step(&g, lr, 0.9, 0.999, 1e-8)?;
                        var.set(&(&(w + &d.to_dtype(w.dtype())?)? - wd)?)?;
                    }
                } else if let Some(opt) = self.spectra_2d.get_mut(name) {
                    let d = opt.step(&g, lr, 0.9, 0.999, 1e-8, &self.device)?;
                    var.set(&(&(w + &d.to_dtype(w.dtype())?)? - wd)?)?;
                } else if let Some(opt) = self.full_1d.get_mut(name) {
                    let d = opt.step(&g, lr, 0.9, 0.999, 1e-8)?;
                    var.set(&(&(w + &d.to_dtype(w.dtype())?)? - wd)?)?;
                }
            }
            if step % 25 == 0 {
                self.zenith.post_step(&self.varmap, step)?;
            }
        }
        let _ = self.device.synchronize();
        let t_opt = to.elapsed().as_secs_f32();
        let prof = format!(
            "data={:.2}s fwd={:.2}s bwd={:.2}s opt={:.2}s",
            t_data, t_fwd, t_bwd, t_opt
        );
        Ok((total_loss / (k as f32), prof))
    }

    pub fn eval_loss(&self, b: &Tensor) -> Result<f32> {
        Ok(self.forward_and_loss(b)?.2)
    }
    pub fn checkpoint_save(&self, p: &str) -> Result<()> {
        self.varmap.save(p)?;
        Ok(())
    }
    pub fn finalize_and_save(&self, p: &str) -> Result<()> {
        self.zenith.finalize(&self.varmap)?;
        self.varmap.save(p)?;
        Ok(())
    }
}
struct StreamedTrainer {
    cfg: ModelConfig,
    device: Device,
    shard_dir: String,
    head_path: String,
    delta_path: String,
    base_lr: f32,
    total_steps: usize,
    delta_vm: VarMap,
    delta_opt: HashMap<String, FullAdamState>,
    head_opt: HashMap<String, FullAdamState>,
    deq: std::sync::Arc<tok::dequant::TokDequant>,
}

impl StreamedTrainer {
    pub fn new(
        device: Device,
        total_steps: usize,
        cfg: &ModelConfig,
        w_path: &str,
    ) -> Result<Self> {
        let shard_dir = format!("{}_shards", w_path);
        let delta_path = format!("{}_deltas.safetensors", w_path);
        let hidden = ((cfg.dim * 8 / 3 + 63) / 64) * 64;
        let shapes: Vec<(&str, Vec<usize>)> = vec![
            ("q_proj.weight", vec![cfg.dim, cfg.dim]),
            ("k_proj.weight", vec![cfg.dim, cfg.dim]),
            ("v_proj.weight", vec![cfg.dim, cfg.dim]),
            ("o_proj.weight", vec![cfg.dim, cfg.dim]),
            ("gate_proj.weight", vec![hidden, cfg.dim]),
            ("up_proj.weight", vec![hidden, cfg.dim]),
            ("down_proj.weight", vec![cfg.dim, hidden]),
        ];

        let mut delta_vm = VarMap::new();
        let vb_d = VarBuilder::from_varmap(&delta_vm, DType::BF16, &Device::Cpu);
        let rank = 64usize;
        for i in 0..cfg.n_layers {
            for (wname, shp) in &shapes {
                let base_key = format!("layer.{}.{}", i, wname);
                let _a = vb_d.get_with_hints(
                    (rank, shp[1]),
                    &format!("{}.lora_a", base_key),
                    candle_nn::Init::Randn {
                        mean: 0.0,
                        stdev: 0.01,
                    },
                )?;
                let _b = vb_d.get_with_hints(
                    (shp[0], rank),
                    &format!("{}.lora_b", base_key),
                    candle_nn::Init::Const(0.0),
                )?;
            }
        }
        if Path::new(&delta_path).exists() {
            delta_vm.load(&delta_path)?;
            println!(
                "[DELTA-STREAM] Загружены сохранённые дельты из {} (167 МБ)",
                delta_path
            );
        }

        let mut delta_opt = HashMap::new();
        for (name, var) in delta_vm.data().lock().unwrap().iter() {
            delta_opt.insert(
                name.clone(),
                FullAdamState::new(var.as_tensor().dims(), &device, true)?,
            );
        }

        Ok(Self {
            cfg: cfg.clone(),
            device,
            shard_dir,
            head_path: w_path.to_string(),
            delta_path,
            base_lr: 2e-4,
            total_steps,
            delta_vm,
            delta_opt,
            head_opt: HashMap::new(),
            deq: std::sync::Arc::new(
                tok::dequant::TokDequant::new(
                    cudarc::driver::CudaContext::new(0)
                        .map_err(|e| anyhow::anyhow!("cuda ctx: {e}"))?,
                )
                .map_err(|e| anyhow::anyhow!("tok dequant: {e}"))?,
            ),
        })
    }
    fn build_layer_from_cpu_map(
        &self,
        i: usize,
        cpu_map: HashMap<String, Tensor>,
        delta_map: &HashMap<String, Var>,
    ) -> Result<LayerBlock> {
        let mut tmap: HashMap<String, Tensor> = HashMap::with_capacity(cpu_map.len());
        for (k, v) in cpu_map {
            tmap.insert(k, v.to_device(&self.device)?);
        }
        let prefix = format!("layer.{}.", i);
        let keys: Vec<String> = tmap
            .keys()
            .filter(|k| k.starts_with(&prefix) && !k.contains("norm"))
            .cloned()
            .collect();
        for k in keys {
            if let (Some(a_var), Some(b_var)) = (
                delta_map.get(&format!("{}.lora_a", k)),
                delta_map.get(&format!("{}.lora_b", k)),
            ) {
                let base_prefix = k.strip_suffix(".weight").unwrap_or(&k);
                tmap.insert(
                    format!("{}.lora_a", base_prefix),
                    a_var.as_tensor().to_device(&self.device)?,
                );
                tmap.insert(
                    format!("{}.lora_b", base_prefix),
                    b_var.as_tensor().to_device(&self.device)?,
                );
            }
        }
        let vb = VarBuilder::from_tensors(tmap, DType::BF16, &self.device);
        Ok(LayerBlock::new(&self.cfg, vb.pp(format!("layer.{i}")))?)
    }

    fn load_shard_any(
        path: &str,
        deq: &tok::dequant::TokDequant,
    ) -> Result<HashMap<String, Tensor>> {
        let mut map = candle_core::safetensors::load(path, &Device::Cpu)?;
        let q4_path = format!("{}.q4", path);
        if Path::new(&q4_path).exists() {
            let blob = std::fs::read(&q4_path)?;
            let mut off = 4usize;
            let count = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
            for _ in 0..count {
                let nlen =
                    u32::from_le_bytes([blob[off], blob[off + 1], blob[off + 2], blob[off + 3]])
                        as usize;
                off += 4;
                let name = std::str::from_utf8(&blob[off..off + nlen])?.to_string();
                off += nlen;
                let r = u32::from_le_bytes([blob[off], blob[off + 1], blob[off + 2], blob[off + 3]])
                    as usize;
                off += 4;
                let c = u32::from_le_bytes([blob[off], blob[off + 1], blob[off + 2], blob[off + 3]])
                    as usize;
                off += 4;
                let qlen =
                    u32::from_le_bytes([blob[off], blob[off + 1], blob[off + 2], blob[off + 3]])
                        as usize;
                off += 4;
                let q4 = tok::dequant::Int4Layer::from_bytes(&blob[off..off + qlen])
                    .map_err(|e| anyhow::anyhow!(e))?;
                off += qlen;
                let bf16_vec = deq.dequant_to_bf16(&q4).map_err(|e| anyhow::anyhow!(e))?;
                let t = Tensor::from_vec(bf16_vec, (r, c), &Device::Cpu)?;
                map.insert(name, t);
            }
        }
        Ok(map)
    }

    fn spawn_prefetch(
        &self,
        order: Vec<usize>,
    ) -> std::sync::mpsc::Receiver<(usize, Result<HashMap<String, Tensor>>)> {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let dir = self.shard_dir.clone();
        let deq = self.deq.clone();
        std::thread::spawn(move || {
            for idx in order {
                let path = AdaptiveMemory::shard_path(&dir, idx);
                let res = Self::load_shard_any(&path, &deq);
                if tx.send((idx, res)).is_err() {
                    break;
                }
            }
        });
        rx
    }

    pub fn train_step_multi(
        &mut self,
        loader: &mut TextLoader,
        grad_accum: usize,
        step: usize,
        save_every: usize,
    ) -> Result<(f32, String)> {
        let dtype = DType::BF16;
        let k_batches = grad_accum.max(1);
        let (mut t_load, mut t_fwd, mut t_bwd, mut t_opt, mut t_save) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut layer_loads = 0usize;

        let mut batches = Vec::with_capacity(k_batches);
        for _ in 0..k_batches {
            batches.push(loader.next_batch()?);
        }
        let (_b, s) = batches[0].dims2()?;
        let (cos, sin) = SpectraModel::build_rope(&self.cfg, dtype, &self.device)?;
        let md: Vec<f32> = (0..s)
            .flat_map(|i| (0..s).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
            .collect();
        let mask = Tensor::from_vec(md, (1, 1, s, s), &self.device)?.to_dtype(dtype)?;

        let tl = Instant::now();
        let mut head_vm = VarMap::new();
        let vb_head = VarBuilder::from_varmap(&head_vm, dtype, &self.device);
        let wte = embedding(self.cfg.vocab_size, self.cfg.dim, vb_head.pp("wte"))?;
        let norm_f = RmsNorm::new(self.cfg.dim, 1e-5, vb_head.pp("norm_f"))?;
        let lm_head = linear_no_bias(self.cfg.dim, self.cfg.vocab_size, vb_head.pp("lm_head"))?;
        if Path::new(&self.head_path).exists() {
            head_vm.load(&self.head_path)?;
        }
        t_load += tl.elapsed().as_secs_f32();

        let tf = Instant::now();
        let mut cur_states: Vec<Tensor> = Vec::with_capacity(k_batches);
        for b in &batches {
            cur_states.push(wte.forward(b)?.detach().to_device(&Device::Cpu)?);
        }
        drop(wte);
        drop(norm_f);
        drop(lm_head);
        drop(head_vm);
        t_fwd += tf.elapsed().as_secs_f32();

        let mut layer_inputs: Vec<Vec<Tensor>> = Vec::with_capacity(self.cfg.n_layers);
        let delta_guard = self.delta_vm.data().lock().unwrap().clone();

        let rx_fwd = self.spawn_prefetch((0..self.cfg.n_layers).collect());
        for i in 0..self.cfg.n_layers {
            layer_inputs.push(cur_states.clone());
            let tl = Instant::now();
            let (_idx, cpu_res) = rx_fwd
                .recv()
                .map_err(|e| anyhow::anyhow!("prefetch recv: {e}"))?;
            let blk = self.build_layer_from_cpu_map(i, cpu_res?, &delta_guard)?;
            t_load += tl.elapsed().as_secs_f32();
            layer_loads += 1;

            let tf = Instant::now();
            for m in 0..k_batches {
                let x_gpu = cur_states[m].to_device(&self.device)?;
                let y_gpu = blk
                    .forward_kv(&x_gpu, Some(&mask), &cos, &sin, 0, None)?
                    .detach();
                cur_states[m] = y_gpu.to_device(&Device::Cpu)?;
            }
            t_fwd += tf.elapsed().as_secs_f32();
        }
        let mut head_vm = VarMap::new();
        let vb_head = VarBuilder::from_varmap(&head_vm, dtype, &self.device);
        let _wte2 = embedding(self.cfg.vocab_size, self.cfg.dim, vb_head.pp("wte"))?;
        let norm_f = RmsNorm::new(self.cfg.dim, 1e-5, vb_head.pp("norm_f"))?;
        let lm_head = linear_no_bias(self.cfg.dim, self.cfg.vocab_size, vb_head.pp("lm_head"))?;
        if Path::new(&self.head_path).exists() {
            head_vm.load(&self.head_path)?;
        }
        let mut head_accum: HashMap<String, Tensor> = HashMap::new();
        let mut grad_upstreams: Vec<Tensor> = Vec::with_capacity(k_batches);
        let mut total_loss = 0.0f32;
        let scale = 1.0 / (k_batches as f64);

        let tb = Instant::now();
        for m in 0..k_batches {
            let x_top = Var::from_tensor(&cur_states[m].to_device(&self.device)?)?;
            let logits = lm_head
                .forward(&norm_f.forward(x_top.as_tensor())?)?
                .to_dtype(DType::F32)?;
            let ls = logits.narrow(1, 0, s - 1)?.flatten_to(1)?;
            let ts = batches[m].narrow(1, 1, s - 1)?.flatten_all()?;
            let loss = (candle_nn::loss::cross_entropy(&ls, &ts)? * scale)?;
            let lv = loss.to_scalar::<f32>()? * (k_batches as f32);
            if lv.is_finite() {
                total_loss += lv;
            }

            let grads_h = loss.backward()?;
            grad_upstreams.push(grads_h.get(&x_top).unwrap().detach());
            for (name, var) in head_vm.data().lock().unwrap().iter() {
                if let Some(g) = grads_h.get(var) {
                    let gf = g.to_dtype(DType::F32)?;
                    match head_accum.get_mut(name) {
                        Some(a) => {
                            *a = (&*a + &gf)?;
                        }
                        None => {
                            head_accum.insert(name.clone(), gf);
                        }
                    }
                }
            }
        }
        t_bwd += tb.elapsed().as_secs_f32();

        let lr = self.base_lr * (1.0 - 0.8 * (step as f32 / self.total_steps.max(1) as f32));
        let to = Instant::now();
        for (name, var) in head_vm.data().lock().unwrap().iter() {
            if let Some(g) = head_accum.get(name) {
                let w = var.as_tensor();
                if !self.head_opt.contains_key(name) {
                    self.head_opt.insert(
                        name.clone(),
                        FullAdamState::new(w.dims(), &self.device, true)?,
                    );
                }
                let opt = self.head_opt.get_mut(name).unwrap();
                let d = opt.step(g, lr, 0.9, 0.999, 1e-8)?;
                var.set(&(w + &d.to_dtype(w.dtype())?)?)?;
            }
        }
        t_opt += to.elapsed().as_secs_f32();
        let ts = Instant::now();
        AdaptiveMemory::save_layer_shard(&head_vm, &self.head_path)?;
        drop(_wte2);
        drop(norm_f);
        drop(lm_head);
        drop(head_vm);
        t_save += ts.elapsed().as_secs_f32();

        let mut delta_accum: HashMap<String, Tensor> = HashMap::new();
        let rx_bwd = self.spawn_prefetch((0..self.cfg.n_layers).rev().collect());
        for i in (0..self.cfg.n_layers).rev() {
            let tl = Instant::now();
            let (_idx, cpu_res) = rx_bwd
                .recv()
                .map_err(|e| anyhow::anyhow!("prefetch recv: {e}"))?;
            let blk = self.build_layer_from_cpu_map(i, cpu_res?, &delta_guard)?;
            t_load += tl.elapsed().as_secs_f32();
            layer_loads += 1;

            let tb = Instant::now();
            for m in 0..k_batches {
                let x_var = Var::from_tensor(&layer_inputs[i][m].to_device(&self.device)?)?;
                let y_out = blk.forward_kv(x_var.as_tensor(), Some(&mask), &cos, &sin, 0, None)?;
                let surrogate = (y_out * &grad_upstreams[m])?.sum_all()?;
                let grads_l = surrogate.backward()?;
                grad_upstreams[m] = grads_l.get(&x_var).unwrap().detach();

                let prefix = format!("layer.{}.", i);
                for (name, var) in &delta_guard {
                    if name.starts_with(&prefix) {
                        if let Some(g) = grads_l.get(var) {
                            let gf = g.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
                            match delta_accum.get_mut(name) {
                                Some(a) => {
                                    *a = (&*a + &gf)?;
                                }
                                None => {
                                    delta_accum.insert(name.clone(), gf);
                                }
                            }
                        }
                    }
                }
            }
            t_bwd += tb.elapsed().as_secs_f32();
        }

        let to = Instant::now();
        for (name, var) in &delta_guard {
            if let Some(g) = delta_accum.get(name) {
                let w = var.as_tensor();
                if let Some(opt) = self.delta_opt.get_mut(name) {
                    let d = opt.step(g, lr, 0.9, 0.999, 1e-8)?;
                    var.set(&(w + &d.to_dtype(w.dtype())?)?)?;
                }
            }
        }
        t_opt += to.elapsed().as_secs_f32();

        let ts = Instant::now();
        if save_every == 0 || step % save_every == 0 || step == self.total_steps {
            self.delta_vm.save(&self.delta_path)?;
        }
        t_save += ts.elapsed().as_secs_f32();

        let prof = format!(
            "loads={} | load={:.1}s fwd={:.1}s bwd={:.1}s opt={:.1}s save={:.1}s",
            layer_loads, t_load, t_fwd, t_bwd, t_opt, t_save
        );
        Ok((total_loss / (k_batches as f32), prof))
    }
}
fn build_device(s: &str) -> Device {
    if s.eq_ignore_ascii_case("cuda") {
        Device::new_cuda(0).unwrap_or(Device::Cpu)
    } else {
        Device::Cpu
    }
}

fn main() -> Result<()> {
    if std::env::var("RAYON_NUM_THREADS").is_err() {
        std::env::set_var("RAYON_NUM_THREADS", "8");
    }
    let cli = Cli::parse();
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::new("warn"))
        .init();
    match cli.command {
        Commands::Tokenizer {
            text_file,
            vocab_size,
            out,
        } => {
            let txt = std::fs::read_to_string(&text_file)?;
            let tok = BpeTokenizer::train(&txt, vocab_size);
            tok.save(&out)?;
            println!(
                "TOKENIZER SAVED: {} (vocab_size = {})",
                out,
                tok.vocab_size()
            );
        }
        Commands::Prepare {
            text_file,
            tokenizer,
            out,
        } => {
            let tok = BpeTokenizer::load(&tokenizer)?;
            let count = TextLoader::compile_to_bin(&text_file, &tok, &out)?;
            println!(
                "BINARY DATASET READY: {} ({} BPE tokens, ~0 MB RAM at train)",
                out, count
            );
        }
        Commands::Init {
            preset,
            dim,
            layers,
            heads,
            tokenizer,
            out,
            config,
        } => {
            let mut cfg = ModelConfig::from_preset(&preset);
            if let Some(d) = dim {
                cfg.dim = d;
            }
            if let Some(l) = layers {
                cfg.n_layers = l;
            }
            if let Some(h) = heads {
                cfg.n_heads = h;
            }
            if Path::new(&tokenizer).exists() {
                cfg.vocab_size = BpeTokenizer::load(&tokenizer)?.vocab_size();
            }
            let mem = AdaptiveMemory::detect(cfg.params_count(), true);
            mem.print_plan();
            cfg.save(&config)?;

            if mem.tier == MemoryTier::NvmeStream {
                let shard_dir = format!("{}_shards", out);
                AdaptiveMemory::ensure_shard_dir(&shard_dir)?;
                let head_vm = VarMap::new();
                let vb_h = VarBuilder::from_varmap(&head_vm, DType::BF16, &Device::Cpu);
                let _wte = embedding(cfg.vocab_size, cfg.dim, vb_h.pp("wte"))?;
                let _nf = RmsNorm::new(cfg.dim, 1e-5, vb_h.pp("norm_f"))?;
                let _lm = linear_no_bias(cfg.dim, cfg.vocab_size, vb_h.pp("lm_head"))?;
                AdaptiveMemory::save_layer_shard(&head_vm, &out)?;
                for i in 0..cfg.n_layers {
                    let vm = VarMap::new();
                    let vb = VarBuilder::from_varmap(&vm, DType::BF16, &Device::Cpu);
                    let _blk = LayerBlock::new(&cfg, vb.pp(format!("layer.{i}")))?;
                    AdaptiveMemory::save_layer_shard_int4(
                        &vm,
                        &AdaptiveMemory::shard_path(&shard_dir, i),
                    )?;
                    if (i + 1) % 8 == 0 || i + 1 == cfg.n_layers {
                        println!(
                            "  [SHARD INIT] Слой {}/{} сохранён на диск",
                            i + 1,
                            cfg.n_layers
                        );
                    }
                }
            } else {
                let varmap = VarMap::new();
                let vb = VarBuilder::from_varmap(&varmap, DType::BF16, &Device::Cpu);
                let _m = SpectraModel::new(&vb, &cfg)?;
                varmap.save(&out)?;
            }
            println!(
                "SUCCESS! Saved {} and {} (vocab={}, params ~ {:.3}B)",
                out,
                config,
                cfg.vocab_size,
                cfg.params_count() as f64 / 1e9
            );
        }
        Commands::Train {
            device,
            mode,
            steps,
            batch_size,
            grad_accum,
            seq_len,
            lr,
            save_every,
            text_file,
            tokenizer,
            weights,
            config,
            verbose,
        } => {
            let dev = build_device(&device);
            let tok = if Path::new(&tokenizer).exists() {
                BpeTokenizer::load(&tokenizer)?
            } else {
                BpeTokenizer::train("hello world", 256)
            };
            let cfg = if Path::new(&config).exists() {
                ModelConfig::load(&config)?
            } else {
                ModelConfig::from_preset("100m")
            };
            let caps = atlas::probe(atlas::Select::MaxFreeVram);
            let disp = atlas::dispatch(&caps, None);
            atlas::report(&caps, &disp);
            let mem = AdaptiveMemory::detect(cfg.params_count(), dev.is_cuda());
            mem.print_plan();
            let (batch_size, grad_accum, seq_len) = mem.adapt_plan(batch_size, grad_accum, seq_len);
            println!("[SPECTRA AUTO-BATCH] Адаптировано под 8 ГБ VRAM: micro_batch={} x grad_accum={} x seq_len={} ({} токенов/шаг)", batch_size, grad_accum, seq_len, batch_size * grad_accum * seq_len);

            let mut loader = if let Some(p) = text_file {
                TextLoader::from_file(&p, &tok, seq_len, batch_size, &dev)?
            } else {
                TextLoader::from_builtin(&tok, seq_len, batch_size, &dev)?
            };
            let eval_b = loader.random_batch()?;
            let t0 = Instant::now();

            if mem.tier == MemoryTier::NvmeStream {
                let mut st = StreamedTrainer::new(dev, steps, &cfg, &weights)?;
                st.base_lr = lr;
                let state_path = format!("{}_state.json", weights);
                let mut state: TrainState = if Path::new(&state_path).exists() {
                    serde_json::from_str(&std::fs::read_to_string(&state_path).unwrap_or_default())
                        .unwrap_or_default()
                } else {
                    TrainState::default()
                };
                let start_step = state.step + 1;
                loader.cursor = state.cursor;
                let toks_per_step = batch_size * grad_accum.max(1) * seq_len;
                if start_step > 1 {
                    println!(
                        "[RESUME] Продолжаю обучение 10B с шага {} (cursor={})!",
                        start_step, loader.cursor
                    );
                }
                for s in start_step..=steps {
                    let t_step = Instant::now();
                    let (lv, prof) = st.train_step_multi(&mut loader, grad_accum, s, save_every)?;
                    let dt_step = t_step.elapsed().as_secs_f32().max(0.01);
                    let tok_sec = (toks_per_step as f32) / dt_step;
                    state.step = s;
                    state.cursor = loader.cursor;
                    let _ = std::fs::write(
                        &state_path,
                        serde_json::to_string(&state).unwrap_or_default(),
                    );
                    if verbose {
                        eprintln!(
                            "stream step {:>5}/{} | train {:>7.4} | {:.2} tok/s | step {:.0}s | {}",
                            s, steps, lv, tok_sec, dt_step, prof
                        );
                    }
                }
                println!("DONE STREAMING! time={:.1}s", t0.elapsed().as_secs_f32());
            } else {
                let use_base = mode.eq_ignore_ascii_case("baseline");
                let mut tr = Trainer::new(dev, steps, use_base, &cfg, &weights)?;
                tr.base_lr = lr;
                let mut last = 0.0;
                let state_path = format!("{}_state.json", weights);
                let mut state: TrainState = if Path::new(&state_path).exists() {
                    serde_json::from_str(&std::fs::read_to_string(&state_path).unwrap_or_default())
                        .unwrap_or_default()
                } else {
                    TrainState::default()
                };
                let start_step = state.step + 1;
                loader.cursor = state.cursor;
                if start_step > 1 {
                    println!(
                        "[RESUME] Продолжаю обучение с шага {} (cursor={})!",
                        start_step, loader.cursor
                    );
                }
                let log_ev = if cfg.params_count() > 200_000_000 {
                    1
                } else {
                    25
                };
                let step_toks = (batch_size * grad_accum * seq_len) as f32;
                for s in start_step..=steps {
                    let t_st = Instant::now();
                    let (lv, prof) = tr.train_step_accum(&mut loader, grad_accum, s)?;
                    last = lv;
                    let dt_st = t_st.elapsed().as_secs_f32().max(0.001);
                    let tok_sec = step_toks / dt_st;
                    if verbose && (s % log_ev == 0 || s == steps) {
                        let ev_str = format!("{:>7.4}", tr.eval_loss(&eval_b)?);
                        eprintln!("step {:>5}/{} | train {:>7.4} | eval {} | {:>6.1} tok/s | step {:.1}s | {}", s, steps, last, ev_str, tok_sec, dt_st, prof);
                    }
                    if save_every > 0 && s % save_every == 0 && s < steps {
                        tr.checkpoint_save(&weights)?;
                        state.step = s;
                        state.cursor = loader.cursor;
                        let _ = std::fs::write(
                            &state_path,
                            serde_json::to_string(&state).unwrap_or_default(),
                        );
                        eprintln!("[CHECKPOINT SAVED -> {} at step {}]", weights, s);
                    }
                }
                let fe = tr.eval_loss(&eval_b)?;
                tr.finalize_and_save(&weights)?;
                println!(
                    "DONE! train={:.4}, eval={:.4}, saved={}, time={:.1}s",
                    last,
                    fe,
                    weights,
                    t0.elapsed().as_secs_f32()
                );
            }
        }
        Commands::Generate {
            device,
            tokenizer,
            weights,
            config,
            prompt,
            tokens,
            temp,
        } => {
            let dev = build_device(&device);
            let tok = BpeTokenizer::load(&tokenizer)?;
            let cfg = ModelConfig::load(&config)?;
            let caps = atlas::probe(atlas::Select::MaxFreeVram);
            let disp = atlas::dispatch(&caps, None);
            atlas::report(&caps, &disp);
            let mem = AdaptiveMemory::detect(cfg.params_count(), dev.is_cuda());
            let dtype = DType::BF16;
            let tensors = candle_core::safetensors::load(&weights, &Device::Cpu)?;
            let vb = VarBuilder::from_tensors(tensors, dtype, &dev);
            let m = if mem.tier == MemoryTier::NvmeStream {
                SpectraModel::new_streamed(&vb, &cfg, &format!("{}_shards", weights))?
            } else {
                SpectraModel::new(&vb, &cfg)?
            };
            println!(
                "\n--- OUTPUT ---\n{}\n--------------\n",
                m.generate(&prompt, &tok, tokens, temp, &dev)?
            );
        }
        Commands::Chat {
            device,
            tokenizer,
            weights,
            config,
            tokens,
            temp,
        } => {
            use std::io::{self, Write};
            let dev = build_device(&device);
            let tok = BpeTokenizer::load(&tokenizer)?;
            let cfg = ModelConfig::load(&config)?;
            let caps = atlas::probe(atlas::Select::MaxFreeVram);
            let disp = atlas::dispatch(&caps, None);
            atlas::report(&caps, &disp);
            let mem = AdaptiveMemory::detect(cfg.params_count(), dev.is_cuda());
            let dtype = DType::BF16;
            let tensors = candle_core::safetensors::load(&weights, &Device::Cpu)?;
            let vb = VarBuilder::from_tensors(tensors, dtype, &dev);
            let m = if mem.tier == MemoryTier::NvmeStream {
                SpectraModel::new_streamed(&vb, &cfg, &format!("{}_shards", weights))?
            } else {
                SpectraModel::new(&vb, &cfg)?
            };
            println!("\n=== DIALOG INFERENCE (/clear РІР‚вЂќ РЎРѓР В±РЎР‚Р С•РЎРѓ, /exit РІР‚вЂќ Р Р†РЎвЂ№РЎвЂ¦Р С•Р Т‘) ===");
            let mut history = String::new();
            loop {
                print!("\nР вЂ™РЎвЂ№: ");
                io::stdout().flush()?;
                let mut line = String::new();
                if io::stdin().read_line(&mut line)? == 0 {
                    break;
                }
                let msg = line.trim();
                if msg.is_empty() {
                    continue;
                }
                if msg == "/exit" {
                    break;
                }
                if msg == "/clear" {
                    history.clear();
                    println!("[Р С™Р С•Р Р…РЎвЂљР ВµР С”РЎРѓРЎвЂљ Р С•РЎвЂЎР С‘РЎвЂ°Р ВµР Р…]");
                    continue;
                }
                history.push_str(&format!("Р СџР С•Р В»РЎРЉР В·Р С•Р Р†Р В°РЎвЂљР ВµР В»РЎРЉ: {}\nР С’РЎРѓРЎРѓР С‘РЎРѓРЎвЂљР ВµР Р…РЎвЂљ:", msg));
                let full = m.generate(&history, &tok, tokens, temp, &dev)?;
                let reply_part = full.get(history.len()..).unwrap_or("");
                let clean_reply = reply_part
                    .split("Р СџР С•Р В»РЎРЉР В·Р С•Р Р†Р В°РЎвЂљР ВµР В»РЎРЉ:")
                    .next()
                    .unwrap_or(reply_part)
                    .split("\nР С’РЎРѓРЎРѓР С‘РЎРѓРЎвЂљР ВµР Р…РЎвЂљ:")
                    .next()
                    .unwrap_or(reply_part)
                    .trim();
                println!("Р С’РЎРѓРЎРѓР С‘РЎРѓРЎвЂљР ВµР Р…РЎвЂљ: {}", clean_reply);
                history.push_str(&format!(" {}\n", clean_reply));
            }
        }
    }
    Ok(())
}
