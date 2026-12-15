#![allow(dead_code)]
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use half::bf16;
use std::sync::Arc;
use std::time::Instant;

const KERNEL_SRC: &str = include_str!("kernels.cu");
const MAGIC: u32 = 0x494E5434;

#[derive(Clone)]
pub struct Int4Layer {
    pub numel: u32,
    pub group_size: u32,
    pub scales: Vec<f32>,
    pub zeros: Vec<f32>,
    pub qweight: Vec<u8>,
}

impl Int4Layer {
    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 12 {
            return Err("int4: file too short".into());
        }
        let rd = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        if rd(0) != MAGIC {
            return Err("int4: bad magic".into());
        }
        let numel = rd(4);
        let group_size = rd(8);
        if numel == 0 || group_size == 0 {
            return Err("int4: zero numel/group".into());
        }
        let n = numel as usize;
        let g = group_size as usize;
        let ng = (n + g - 1) / g;
        let packed = (n + 1) / 2;
        let expect = 12 + ng * 8 + packed;
        if buf.len() != expect {
            return Err(format!("int4: len {} != expected {}", buf.len(), expect));
        }
        let f32s = |o: usize, cnt: usize| -> Vec<f32> {
            buf[o..o + cnt * 4]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        Ok(Self {
            numel,
            group_size,
            scales: f32s(12, ng),
            zeros: f32s(12 + ng * 4, ng),
            qweight: buf[12 + ng * 8..].to_vec(),
        })
    }

    pub fn quantize_f32(w: &[f32], group_size: usize) -> Self {
        let n = w.len();
        let g = group_size.max(1);
        let ng = (n + g - 1) / g;
        let mut scales = Vec::with_capacity(ng);
        let mut zeros = Vec::with_capacity(ng);
        let mut qweight = vec![0u8; (n + 1) / 2];
        for gi in 0..ng {
            let start = gi * g;
            let end = (start + g).min(n);
            let slice = &w[start..end];
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &v in slice {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            let sc = ((mx - mn) / 15.0).max(1e-8);
            let ze = (-mn / sc).clamp(0.0, 15.0);
            scales.push(sc);
            zeros.push(ze);
            for (idx, &v) in slice.iter().enumerate() {
                let i = start + idx;
                let q = ((v / sc + ze).round() as i32).clamp(0, 15) as u8;
                if i & 1 == 0 {
                    qweight[i >> 1] |= q;
                } else {
                    qweight[i >> 1] |= q << 4;
                }
            }
        }
        Self {
            numel: n as u32,
            group_size: g as u32,
            scales,
            zeros,
            qweight,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + self.scales.len() * 8 + self.qweight.len());
        out.extend_from_slice(&MAGIC.to_le_bytes());
        out.extend_from_slice(&self.numel.to_le_bytes());
        out.extend_from_slice(&self.group_size.to_le_bytes());
        for &s in &self.scales {
            out.extend_from_slice(&s.to_le_bytes());
        }
        for &z in &self.zeros {
            out.extend_from_slice(&z.to_le_bytes());
        }
        out.extend_from_slice(&self.qweight);
        out
    }

    pub fn load_from_file(path: &str) -> Result<Self, String> {
        let buf = std::fs::read(path).map_err(|e| e.to_string())?;
        Self::from_bytes(&buf)
    }
}

pub struct VerifyReport {
    pub numel: usize,
    pub mismatches: u64,
    pub max_abs_err: f32,
    pub mean_abs_err: f32,
}
pub struct BenchReport {
    pub htod_ms: f64,
    pub kernel_ms: f64,
    pub dtoh_ms: f64,
    pub htod_bytes: usize,
    pub dtoh_bytes: usize,
    pub iters: u32,
}

pub struct TokDequant {
    stream: Arc<CudaStream>,
    func: CudaFunction,
}

impl TokDequant {
    pub fn new(ctx: Arc<CudaContext>) -> Result<Self, String> {
        let (maj, min) = ctx.compute_capability().map_err(|e| e.to_string())?;
        let arch: &'static str = Box::leak(format!("compute_{maj}{min}").into_boxed_str());
        let src = KERNEL_SRC.trim_start_matches('\u{feff}');
        let ptx = compile_ptx_with_opts(
            src,
            CompileOptions {
                arch: Some(arch),
                ..Default::default()
            },
        )
        .or_else(|_| {
            compile_ptx_with_opts(
                src,
                CompileOptions {
                    arch: Some("compute_80"),
                    ..Default::default()
                },
            )
        })
        .map_err(|e| format!("nvrtc: {e:?}"))?;
        let module = ctx.load_module(ptx).map_err(|e| e.to_string())?;
        let func = module
            .load_function("dequant_int4_bf16")
            .map_err(|e| e.to_string())?;
        Ok(Self {
            stream: ctx.default_stream(),
            func,
        })
    }

    fn launch(
        &self,
        q: &CudaSlice<u8>,
        sc: &CudaSlice<f32>,
        ze: &CudaSlice<f32>,
        out: &mut CudaSlice<u16>,
        n: u32,
        g: u32,
    ) -> Result<(), String> {
        let cfg = LaunchConfig::for_num_elems(n);
        let mut b = self.stream.launch_builder(&self.func);
        b.arg(q);
        b.arg(sc);
        b.arg(ze);
        b.arg(out);
        b.arg(&n);
        b.arg(&g);
        unsafe { b.launch(cfg) }.map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn dequant_to_bf16(&self, layer: &Int4Layer) -> Result<Vec<bf16>, String> {
        let m = |e: cudarc::driver::DriverError| e.to_string();
        let q = self.stream.clone_htod(&layer.qweight).map_err(m)?;
        let sc = self.stream.clone_htod(&layer.scales).map_err(m)?;
        let ze = self.stream.clone_htod(&layer.zeros).map_err(m)?;
        let mut out = self
            .stream
            .alloc_zeros::<u16>(layer.numel as usize)
            .map_err(m)?;
        self.launch(&q, &sc, &ze, &mut out, layer.numel, layer.group_size)?;
        self.stream.synchronize().map_err(m)?;
        let bits: Vec<u16> = self.stream.clone_dtoh(&out).map_err(m)?;
        Ok(bits.into_iter().map(bf16::from_bits).collect())
    }

    pub fn bench(&self, layer: &Int4Layer, iters: u32) -> Result<(BenchReport, Vec<u16>), String> {
        let m = |e: cudarc::driver::DriverError| e.to_string();
        let t0 = Instant::now();
        let q = self.stream.clone_htod(&layer.qweight).map_err(m)?;
        let sc = self.stream.clone_htod(&layer.scales).map_err(m)?;
        let ze = self.stream.clone_htod(&layer.zeros).map_err(m)?;
        self.stream.synchronize().map_err(m)?;
        let htod_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut out = self
            .stream
            .alloc_zeros::<u16>(layer.numel as usize)
            .map_err(m)?;
        self.launch(&q, &sc, &ze, &mut out, layer.numel, layer.group_size)?;
        self.stream.synchronize().map_err(m)?;
        let t1 = Instant::now();
        for _ in 0..iters {
            self.launch(&q, &sc, &ze, &mut out, layer.numel, layer.group_size)?;
        }
        self.stream.synchronize().map_err(m)?;
        let kernel_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let t2 = Instant::now();
        let host: Vec<u16> = self.stream.clone_dtoh(&out).map_err(m)?;
        let dtoh_ms = t2.elapsed().as_secs_f64() * 1000.0;
        Ok((
            BenchReport {
                htod_ms,
                kernel_ms,
                dtoh_ms,
                htod_bytes: layer.qweight.len() + (layer.scales.len() + layer.zeros.len()) * 4,
                dtoh_bytes: host.len() * 2,
                iters,
            },
            host,
        ))
    }

    pub fn verify(&self, layer: &Int4Layer, out_host: &[u16]) -> Result<VerifyReport, String> {
        cpu_verify(layer, out_host)
    }
}

pub fn cpu_verify(layer: &Int4Layer, out_host: &[u16]) -> Result<VerifyReport, String> {
    let n = layer.numel as usize;
    if out_host.len() != n {
        return Err("verify: len mismatch".into());
    }
    let g = layer.group_size as usize;
    let (mut mismatches, mut max_err, mut sum, mut i) = (0u64, 0f32, 0f64, 0usize);
    for gi in 0..layer.scales.len() {
        let (sc, ze, end) = (layer.scales[gi], layer.zeros[gi], (i + g).min(n));
        while i < end {
            let byte = layer.qweight[i >> 1];
            let q = if i & 1 == 0 { byte & 0xF } else { byte >> 4 };
            let w = (q as f32 - ze) * sc;
            if bf16::from_f32(w).to_bits() != out_host[i] {
                mismatches += 1;
            }
            let err = (bf16::from_bits(out_host[i]).to_f32() - w).abs();
            if err > max_err {
                max_err = err;
            }
            sum += err as f64;
            i += 1;
        }
    }
    Ok(VerifyReport {
        numel: n,
        mismatches,
        max_abs_err: max_err,
        mean_abs_err: (sum / n as f64) as f32,
    })
}
