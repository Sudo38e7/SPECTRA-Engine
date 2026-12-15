use anyhow::Result;
use candle_core::Tensor;
use candle_nn::VarMap;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MemoryTier {
    FullGpu,
    RamOffload,
    NvmeStream,
}

#[allow(dead_code)]
pub struct AdaptiveMemory {
    pub tier: MemoryTier,
    pub model_gb: f64,
    pub gpu_window_layers: usize,
}

impl AdaptiveMemory {
    pub fn detect(params_count: usize, _is_cuda: bool) -> Self {
        let model_gb = (params_count as f64 * 2.0) / (1024.0 * 1024.0 * 1024.0);
        let (tier, win) = if model_gb <= 1.2 {
            (MemoryTier::FullGpu, 999)
        } else if model_gb <= 3.5 {
            (MemoryTier::RamOffload, 999)
        } else {
            (MemoryTier::NvmeStream, 1)
        };
        Self {
            tier,
            model_gb,
            gpu_window_layers: win,
        }
    }

    pub fn adapt_plan(
        &self,
        req_bs: usize,
        req_accum: usize,
        req_seq: usize,
    ) -> (usize, usize, usize) {
        if self.model_gb > 65.0 {
            return (1, 4, 256);
        }
        if self.model_gb > 25.0 {
            return (1, 8, 512);
        }
        if self.model_gb > 6.2 {
            return (1, 8, 1024);
        }
        let target_toks = (req_bs.max(1) * req_accum.max(1) * req_seq.max(64)).max(4096);
        let (safe_bs, safe_seq) = if self.model_gb <= 1.2 {
            (req_bs.max(1).min(4), req_seq.clamp(256, 1024))
        } else if self.model_gb <= 2.5 {
            (1, 256)
        } else {
            (1, 512)
        };
        let toks_per_micro = safe_bs * safe_seq;
        let safe_accum = ((target_toks + toks_per_micro - 1) / toks_per_micro).max(1);
        (safe_bs, safe_accum, safe_seq)
    }

    pub fn print_plan(&self) {
        let mode_str = match self.tier {
            MemoryTier::FullGpu => "FULL VRAM (веса + оптимизатор SPECTRA на GPU, градиенты BF16 на GPU)",
            MemoryTier::RamOffload => "HYBRID VRAM + DDR5 RAM OFFLOAD (веса на GPU, оптимизатор SPECTRA в DDR5)",
            MemoryTier::NvmeStream => "ADAPTIVE NVMe LAYER-STREAMING (послойный конвейер Диск <-> DDR5 <-> VRAM + Low-Rank Delta)",
        };
        println!(
            "[SPECTRA AUTO-MEMORY] Размер весов (BF16): {:.2} ГБ | Режим: {}",
            self.model_gb, mode_str
        );
    }

    pub fn ensure_shard_dir(dir: &str) -> Result<()> {
        if !Path::new(dir).exists() {
            fs::create_dir_all(dir)?;
        }
        Ok(())
    }

    pub fn load_shard_any(
        path: &str,
        deq: &crate::tok::dequant::TokDequant,
    ) -> Result<HashMap<String, Tensor>> {
        let mut map = candle_core::safetensors::load(path, &candle_core::Device::Cpu)?;
        let q4_path = format!("{}.q4", path);
        if std::path::Path::new(&q4_path).exists() {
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
                let q4 = crate::tok::dequant::Int4Layer::from_bytes(&blob[off..off + qlen])
                    .map_err(|e| anyhow::anyhow!(e))?;
                off += qlen;
                let bf16_vec = deq.dequant_to_bf16(&q4).map_err(|e| anyhow::anyhow!(e))?;
                let t = Tensor::from_vec(bf16_vec, (r, c), &candle_core::Device::Cpu)?;
                map.insert(name, t);
            }
        }
        Ok(map)
    }

    pub fn shard_path(dir: &str, layer_idx: usize) -> String {
        format!("{}/layer_{:03}.safetensors", dir, layer_idx)
    }

    pub fn save_layer_shard(vm: &VarMap, path: &str) -> Result<()> {
        let data = vm.data().lock().unwrap();
        let mut map: HashMap<String, Tensor> = HashMap::with_capacity(data.len());
        for (name, var) in data.iter() {
            map.insert(
                name.clone(),
                var.as_tensor().to_device(&candle_core::Device::Cpu)?,
            );
        }
        drop(data);
        candle_core::safetensors::save(&map, path)?;
        Ok(())
    }

    pub fn save_layer_shard_int4(vm: &VarMap, path: &str) -> Result<()> {
        let data = vm.data().lock().unwrap();
        let mut norm_map: HashMap<String, Tensor> = HashMap::new();
        let mut q4_entries: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for (name, var) in data.iter() {
            let t = var.as_tensor().to_device(&candle_core::Device::Cpu)?;
            if t.rank() == 2 && !name.contains("norm") {
                let dims = t.dims().to_vec();
                let flat = t
                    .to_dtype(candle_core::DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let q4 = crate::tok::dequant::Int4Layer::quantize_f32(&flat, 128).to_bytes();
                q4_entries.push((name.clone(), dims, q4));
            } else {
                norm_map.insert(name.clone(), t);
            }
        }
        drop(data);
        candle_core::safetensors::save(&norm_map, path)?;
        let q4_path = format!("{}.q4", path);
        let mut blob: Vec<u8> = Vec::new();
        blob.extend_from_slice(&(q4_entries.len() as u32).to_le_bytes());
        for (name, dims, q4) in q4_entries {
            let nb = name.as_bytes();
            blob.extend_from_slice(&(nb.len() as u32).to_le_bytes());
            blob.extend_from_slice(nb);
            blob.extend_from_slice(&(dims[0] as u32).to_le_bytes());
            blob.extend_from_slice(&(dims[1] as u32).to_le_bytes());
            blob.extend_from_slice(&(q4.len() as u32).to_le_bytes());
            blob.extend_from_slice(&q4);
        }
        std::fs::write(&q4_path, blob)?;
        Ok(())
    }
}
