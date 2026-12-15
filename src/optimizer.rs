use candle_core::{DType, Device, Result, Tensor};
use std::collections::HashMap;
use std::path::Path;

fn orthogonalize_columns(mat: &Tensor) -> Result<Tensor> {
    let (rows, cols) = mat.dims2()?;
    let mut vecs: Vec<Vec<f32>> = Vec::with_capacity(cols);
    let data = mat.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    for c in 0..cols {
        let mut v: Vec<f32> = (0..rows).map(|r| data[r][c]).collect();
        for prev in &vecs {
            let dot: f32 = v.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
            for r in 0..rows {
                v[r] -= dot * prev[r];
            }
        }
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-6 {
            for r in 0..rows {
                v[r] /= norm;
            }
        } else {
            for r in 0..rows {
                v[r] = if r == c % rows { 1.0 } else { 0.0 };
            }
        }
        vecs.push(v);
    }
    let mut flat = vec![0.0f32; rows * cols];
    for c in 0..cols {
        for r in 0..rows {
            flat[r * cols + c] = vecs[c][r];
        }
    }
    Tensor::from_vec(flat, (rows, cols), mat.device())
}

#[allow(dead_code)]
pub struct SpectraOptimizer {
    pub proj: Tensor,
    pub proj_t: Tensor,
    pub m_proj: Tensor,
    pub v_proj: Tensor,
    pub rank: usize,
    pub step_count: usize,
    pub refresh_every: usize,
    pub state_device: Device,
}

#[allow(dead_code)]
impl SpectraOptimizer {
    pub fn new(
        out_dim: usize,
        in_dim: usize,
        rank: usize,
        device: &Device,
        offload: bool,
    ) -> Result<Self> {
        let state_dev = if offload { Device::Cpu } else { device.clone() };
        let mut flat = vec![0.0f32; in_dim * rank];
        for r in 0..in_dim {
            for c in 0..rank {
                let angle = ((r * 31 + c * 17 + 7) as f32) * 0.137;
                flat[r * rank + c] = angle.sin();
            }
        }
        let raw = Tensor::from_vec(flat, (in_dim, rank), &Device::Cpu)?;
        let proj = orthogonalize_columns(&raw)?.to_device(&state_dev)?;
        let zeros = Tensor::zeros((out_dim, rank), DType::F32, &state_dev)?;
        let proj_t = proj.t()?.contiguous()?;
        Ok(Self {
            proj,
            proj_t,
            m_proj: zeros.clone(),
            v_proj: zeros,
            rank,
            step_count: 0,
            refresh_every: 150,
            state_device: state_dev,
        })
    }

    pub fn load_or_new(
        name: &str,
        out_dim: usize,
        in_dim: usize,
        rank: usize,
        device: &Device,
        offload: bool,
        opt_path: &str,
    ) -> Result<Self> {
        let mut s = Self::new(out_dim, in_dim, rank, device, offload)?;
        if Path::new(opt_path).exists() {
            if let Ok(map) = candle_core::safetensors::load(opt_path, &s.state_device) {
                if let (Some(p), Some(m), Some(v)) = (
                    map.get(&format!("{name}.proj")),
                    map.get(&format!("{name}.m")),
                    map.get(&format!("{name}.v")),
                ) {
                    s.proj = p.clone();
                    s.proj_t = p.t()?.contiguous()?;
                    s.m_proj = m.clone();
                    s.v_proj = v.clone();
                    s.step_count = 1;
                }
            }
        }
        Ok(s)
    }

    pub fn export_tensors(&self, name: &str, out: &mut HashMap<String, Tensor>) -> Result<()> {
        out.insert(format!("{name}.proj"), self.proj.to_device(&Device::Cpu)?);
        out.insert(format!("{name}.m"), self.m_proj.to_device(&Device::Cpu)?);
        out.insert(format!("{name}.v"), self.v_proj.to_device(&Device::Cpu)?);
        Ok(())
    }

    pub fn align_to_grad(&mut self, grad_f32: &Tensor) -> Result<()> {
        let dev = grad_f32.device();
        let p_old = self.proj.to_device(dev)?;
        let z1 = grad_f32.t()?.matmul(&grad_f32.matmul(&p_old)?)?;
        let p_new_cpu = orthogonalize_columns(&z1.to_device(&Device::Cpu)?)?;
        let p_new = p_new_cpu.to_device(dev)?;
        let rot = p_old.t()?.matmul(&p_new)?.to_device(&self.state_device)?;
        self.m_proj = self.m_proj.matmul(&rot)?;
        self.v_proj = self.v_proj.matmul(&rot.sqr()?)?;
        self.proj = p_new.to_device(&self.state_device)?;
        self.proj_t = self.proj.t()?.contiguous()?;
        Ok(())
    }

    pub fn step(
        &mut self,
        grad: &Tensor,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        compute_dev: &Device,
    ) -> Result<Tensor> {
        let dt = grad.dtype();
        let grad = &grad.to_dtype(DType::F32)?;
        if self.step_count == 0
            || (self.refresh_every > 0 && self.step_count % self.refresh_every == 0)
        {
            self.align_to_grad(grad)?;
        }
        self.step_count += 1;
        let proj_gpu = self.proj.to_device(compute_dev)?;
        let g_proj = grad.matmul(&proj_gpu)?;
        let bc1 = 1.0 - beta1.powi(self.step_count as i32);
        let bc2 = 1.0 - beta2.powi(self.step_count as i32);
        let mut m = self.m_proj.to_device(compute_dev)?;
        let mut v = self.v_proj.to_device(compute_dev)?;
        m = ((&m * (beta1 as f64))? + (&g_proj * ((1.0 - beta1) as f64))?)?;
        v = ((&v * (beta2 as f64))? + (&g_proj.sqr()? * ((1.0 - beta2) as f64))?)?;
        let m_hat = (&m / (bc1 as f64))?;
        let v_hat = (&v / (bc2 as f64))?;
        let update_proj = (&m_hat / (&v_hat.sqrt()? + (eps as f64))?)?;
        let proj_t_gpu = self.proj_t.to_device(compute_dev)?;
        let full_update = update_proj.matmul(&proj_t_gpu)?;
        self.m_proj = m.to_device(&self.state_device)?;
        self.v_proj = v.to_device(&self.state_device)?;
        (full_update * (-lr as f64))?.to_dtype(dt)
    }
}

pub struct FullAdamState {
    pub m: Tensor,
    pub v: Tensor,
    pub step_count: usize,
    pub state_device: Device,
}

#[allow(dead_code)]
impl FullAdamState {
    pub fn new(shape: &[usize], device: &Device, offload: bool) -> Result<Self> {
        let state_dev = if offload { Device::Cpu } else { device.clone() };
        Ok(Self {
            m: Tensor::zeros(shape, DType::F32, &state_dev)?,
            v: Tensor::zeros(shape, DType::F32, &state_dev)?,
            step_count: 0,
            state_device: state_dev,
        })
    }

    pub fn load_or_new(
        name: &str,
        shape: &[usize],
        device: &Device,
        offload: bool,
        opt_path: &str,
    ) -> Result<Self> {
        let mut s = Self::new(shape, device, offload)?;
        if Path::new(opt_path).exists() {
            if let Ok(map) = candle_core::safetensors::load(opt_path, &s.state_device) {
                if let (Some(m), Some(v)) =
                    (map.get(&format!("{name}.m")), map.get(&format!("{name}.v")))
                {
                    s.m = m.clone();
                    s.v = v.clone();
                    s.step_count = 1;
                }
            }
        }
        Ok(s)
    }

    pub fn export_tensors(&self, name: &str, out: &mut HashMap<String, Tensor>) -> Result<()> {
        out.insert(format!("{name}.m"), self.m.to_device(&Device::Cpu)?);
        out.insert(format!("{name}.v"), self.v.to_device(&Device::Cpu)?);
        Ok(())
    }

    pub fn step(
        &mut self,
        grad: &Tensor,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
    ) -> Result<Tensor> {
        let dt = grad.dtype();
        let compute_dev = grad.device();
        let grad = &grad.to_dtype(DType::F32)?;
        self.step_count += 1;
        let bc1 = 1.0 - beta1.powi(self.step_count as i32);
        let bc2 = 1.0 - beta2.powi(self.step_count as i32);
        let mut m = self.m.to_device(compute_dev)?;
        let mut v = self.v.to_device(compute_dev)?;
        m = ((&m * (beta1 as f64))? + (grad * ((1.0 - beta1) as f64))?)?;
        v = ((&v * (beta2 as f64))? + (grad.sqr()? * ((1.0 - beta2) as f64))?)?;
        let m_hat = (&m / (bc1 as f64))?;
        let v_hat = (&v / (bc2 as f64))?;
        let update = (&m_hat / (&v_hat.sqrt()? + (eps as f64))?)?;
        self.m = m.to_device(&self.state_device)?;
        self.v = v.to_device(&self.state_device)?;
        (update * (-lr as f64))?.to_dtype(dt)
    }
}
