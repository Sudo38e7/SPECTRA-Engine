#![allow(unexpected_cfgs)]
#![allow(dead_code)]
use anyhow::{bail, Result};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cuda,
    Metal,
    Cpu,
    Unsupported(&'static str),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compute {
    BF16,
    F16,
    F32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    FlashV3,
    FlashV2,
    FlashV1,
    Naive,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prov {
    Measured,
    Spec,
    Inferred,
    Unknown,
}
#[derive(Clone, Copy, Debug)]
pub struct Provenance {
    pub sm: Prov,
    pub vram: Prov,
    pub pcie: Prov,
    pub driver: Prov,
}

#[derive(Clone, Debug)]
pub struct Caps {
    pub ordinal: usize,
    pub backend: Backend,
    pub name: String,
    pub sm: Option<(i32, i32)>,
    pub vram_total: u64,
    pub vram_free: u64,
    pub driver: Option<String>,
    pub pcie_gen: Option<u32>,
    pub pcie_lanes: Option<u32>,
    pub hbm_bps: Option<f64>,
    pub prov: Provenance,
    pub tensor_cores: bool,
    pub fp16_tc: bool,
    pub bf16_tc: bool,
    pub tf32: bool,
    pub int8_tc: bool,
    pub int4_tc: bool,
    pub fp8_tc: bool,
    pub fp4_tc: bool,
    pub sparse24_tc: bool,
}

impl Caps {
    pub fn from_sm(ordinal: usize, name: &str, maj: i32, min: i32, total: u64, free: u64) -> Self {
        let sm = maj * 10 + min;
        Self {
            ordinal,
            backend: Backend::Cuda,
            name: name.to_string(),
            sm: Some((maj, min)),
            vram_total: total,
            vram_free: free,
            driver: None,
            pcie_gen: None,
            pcie_lanes: None,
            hbm_bps: None,
            prov: Provenance {
                sm: Prov::Measured,
                vram: Prov::Measured,
                pcie: Prov::Unknown,
                driver: Prov::Unknown,
            },
            tensor_cores: sm >= 70,
            fp16_tc: sm >= 70,
            bf16_tc: sm >= 80,
            tf32: sm >= 80,
            int8_tc: sm >= 75,
            int4_tc: (75..=89).contains(&sm),
            fp8_tc: sm >= 89,
            fp4_tc: sm >= 100,
            sparse24_tc: sm >= 80,
        }
    }
    pub fn cpu() -> Self {
        Self {
            ordinal: 0,
            backend: Backend::Cpu,
            name: "CPU".into(),
            sm: None,
            vram_total: 0,
            vram_free: 0,
            driver: None,
            pcie_gen: None,
            pcie_lanes: None,
            hbm_bps: None,
            prov: Provenance {
                sm: Prov::Unknown,
                vram: Prov::Unknown,
                pcie: Prov::Unknown,
                driver: Prov::Unknown,
            },
            tensor_cores: false,
            fp16_tc: false,
            bf16_tc: false,
            tf32: false,
            int8_tc: false,
            int4_tc: false,
            fp8_tc: false,
            fp4_tc: false,
            sparse24_tc: false,
        }
    }
    pub fn metal(name: &str) -> Self {
        let mut c = Self::cpu();
        c.backend = Backend::Metal;
        c.name = name.to_string();
        c
    }
    pub fn sm_num(&self) -> i32 {
        self.sm.map(|(a, b)| a * 10 + b).unwrap_or(0)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AttnQuery {
    pub head_dim: usize,
    pub seq_len: usize,
}

#[derive(Clone, Debug)]
pub struct Dispatch {
    pub compute: Compute,
    pub accum: Compute,
    pub loss_scaling: bool,
    pub attention: Attention,
    pub dequant_out: Compute,
    pub nvrtc_arch: Vec<&'static str>,
    pub use_tf32: bool,
    pub sparse24_compute: bool,
    pub link_bps: f64,
    pub reasons: Vec<String>,
    pub warnings: Vec<String>,
}
pub fn pick_compute(c: &Caps) -> (Compute, String) {
    if c.bf16_tc {
        return (Compute::BF16, "BF16 tensor cores (sm>=80)".into());
    }
    if c.fp16_tc {
        return (
            Compute::F16,
            "BF16 нет (sm<80) -> FP16 tensor cores + loss scaling".into(),
        );
    }
    if c.backend == Backend::Cpu {
        return (Compute::F32, "CPU -> F32".into());
    }
    (Compute::F32, "нет tensor cores -> F32".into())
}

pub fn pick_attention(c: &Caps, q: Option<&AttnQuery>) -> (Attention, String) {
    if let Some(q) = q {
        if q.head_dim > 256 {
            return (
                Attention::Naive,
                format!("head_dim={} > 256: flash неприменим -> naive", q.head_dim),
            );
        }
    }
    let sm = c.sm_num();
    if sm == 90 {
        return (Attention::FlashV3, "Hopper: FlashAttention v3".into());
    }
    if sm >= 80 {
        let note = if sm >= 100 {
            "Blackwell: FA3 не подтверждён -> v2"
        } else {
            "FlashAttention v2 (sm>=80)"
        };
        return (Attention::FlashV2, note.into());
    }
    if sm >= 75 {
        return (
            Attention::FlashV1,
            "Turing: v2 не поддерживает -> flash-attn-v1".into(),
        );
    }
    (Attention::Naive, "нет flash для этой arch -> naive".into())
}

pub fn arch_ladder(c: &Caps) -> Vec<&'static str> {
    let mut v = Vec::new();
    if let Some((maj, min)) = c.sm {
        let s: &'static str = match (maj, min) {
            (12, 0) => "compute_120",
            (10, 0) => "compute_100",
            (9, 0) => "compute_90",
            (8, 9) => "compute_89",
            (8, 6) => "compute_86",
            (8, 0) => "compute_80",
            (7, 5) => "compute_75",
            (7, 0) => "compute_70",
            (6, 1) => "compute_61",
            (6, 0) => "compute_60",
            _ => "compute_70",
        };
        v.push(s);
    }
    for s in ["compute_80", "compute_70", "compute_60"] {
        if !v.contains(&s) {
            v.push(s);
        }
    }
    v
}

pub fn pcie_bps(gen: u32, lanes: u32) -> f64 {
    let per_lane = match gen {
        1 => 0.25e9,
        2 => 0.5e9,
        3 => 0.985e9,
        4 => 1.969e9,
        5 => 3.938e9,
        6 => 7.563e9,
        _ => 0.0,
    };
    per_lane * lanes as f64
}

fn driver_major(d: &str) -> Option<u32> {
    d.split('.').next()?.parse().ok()
}
fn required_driver(cuda_major: u32) -> u32 {
    match cuda_major {
        13 => 580,
        12 => 525,
        11 => 450,
        _ => 0,
    }
}

pub fn dispatch(c: &Caps, q: Option<&AttnQuery>) -> Dispatch {
    let (compute, r1) = pick_compute(c);
    let (attention, r2) = pick_attention(c, q);
    let mut reasons = vec![r1, r2];
    let mut warnings = Vec::new();
    let loss_scaling = matches!(compute, Compute::F16);
    if loss_scaling {
        reasons.push("FP16: включён dynamic loss scaling, аккумуляция градиентов в F32".into());
    }
    if c.sm.is_some() && !c.int4_tc {
        reasons.push(
            "INT4 tensor cores нет: INT4 = хранение/стриминг, matmul в compute-точности".into(),
        );
    }
    if c.fp4_tc {
        reasons.push("FP4 tensor cores (Blackwell): доступен NVFP4-путь".into());
    }
    if !c.sparse24_tc && c.sm.is_some() {
        reasons.push("2:4 sparsity без compute-выигрыша (sm<80): только экономия байт".into());
    }
    let link_bps = match (c.pcie_gen, c.pcie_lanes) {
        (Some(g), Some(l)) => pcie_bps(g, l),
        _ => {
            warnings.push(
                "PCIe gen/lanes неизвестны: link_bps=0, стриминг-план не опирайся на него".into(),
            );
            0.0
        }
    };
    if let Some(d) = &c.driver {
        if let (Some(dm), Ok(cv)) = (driver_major(d), std::env::var("CUDARC_CUDA_VERSION")) {
            let cuda_major = cv.parse::<u32>().unwrap_or(0) / 1000;
            let need = required_driver(cuda_major);
            if need > 0 && dm < need {
                warnings.push(format!("driver {} < {} требуется для CUDA {}: понизь CUDARC_CUDA_VERSION или обнови драйвер", dm, need, cuda_major));
            }
        }
    }
    if c.prov.sm == Prov::Inferred {
        warnings.push("sm выведен по имени GPU (Inferred), не замерен: проверь compute_cap".into());
    }
    if c.backend == Backend::Cuda && c.vram_free < (1 << 30) {
        warnings.push("свободного VRAM < 1 GiB: план обучения будет вырожденным".into());
    }
    if let Some(bw) = c.hbm_bps {
        reasons.push(format!("HBM bandwidth: {:.1} GB/s", bw / 1e9));
    }
    Dispatch {
        compute,
        accum: Compute::F32,
        loss_scaling,
        attention,
        dequant_out: compute,
        nvrtc_arch: arch_ladder(c),
        use_tf32: c.tf32 && matches!(compute, Compute::F32),
        sparse24_compute: c.sparse24_tc,
        link_bps,
        reasons,
        warnings,
    }
}
fn infer_sm(name: &str) -> Option<(i32, i32)> {
    let n = name.to_ascii_lowercase();
    const TABLE: [(&str, (i32, i32)); 14] = [
        ("5090", (12, 0)),
        ("5080", (12, 0)),
        ("5070", (12, 0)),
        ("5060", (12, 0)),
        ("b200", (10, 0)),
        ("h100", (9, 0)),
        ("4090", (8, 9)),
        ("l4", (8, 9)),
        ("3090", (8, 6)),
        ("3080", (8, 6)),
        ("a100", (8, 0)),
        ("2080", (7, 5)),
        ("t4", (7, 5)),
        ("v100", (7, 0)),
    ];
    for (k, v) in TABLE {
        if n.contains(k) {
            return Some(v);
        }
    }
    if n.contains("1080") || n.contains("1070") {
        return Some((6, 1));
    }
    None
}

fn smi(query: &str) -> Option<String> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu", query, "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).to_string())
}

pub fn parse_smi_line(line: &str) -> Result<Caps> {
    let p: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if p.len() < 4 {
        bail!("ожидалось >=4 полей, got {}", p.len());
    }
    let ordinal: usize = p[0].parse().unwrap_or(0);
    let name = p[1];
    let total: u64 = p[2].parse().unwrap_or(0);
    let free: u64 = p[3].parse().unwrap_or(0);
    let (sm, sm_prov) = if p.len() >= 5 {
        let cc: Vec<&str> = p[4].split('.').collect();
        if cc.len() == 2 {
            match (cc[0].parse::<i32>(), cc[1].parse::<i32>()) {
                (Ok(a), Ok(b)) => (Some((a, b)), Prov::Measured),
                _ => (infer_sm(name), Prov::Inferred),
            }
        } else {
            (infer_sm(name), Prov::Inferred)
        }
    } else {
        (infer_sm(name), Prov::Inferred)
    };

    let mut c = match sm {
        Some((a, b)) => Caps::from_sm(ordinal, name, a, b, total * 1024 * 1024, free * 1024 * 1024),
        None => {
            let mut u = Caps::cpu();
            u.backend = Backend::Cuda;
            u.ordinal = ordinal;
            u.name = name.to_string();
            u.vram_total = total * 1024 * 1024;
            u.vram_free = free * 1024 * 1024;
            u
        }
    };
    c.prov.sm = sm_prov;
    if p.len() >= 6 && !p[5].contains("N/A") {
        c.driver = Some(p[5].to_string());
        c.prov.driver = Prov::Measured;
    }
    if p.len() >= 8 {
        c.pcie_gen = p[6].parse().ok();
        c.pcie_lanes = p[7].parse().ok();
        if c.pcie_gen.is_some() && c.pcie_lanes.is_some() {
            c.prov.pcie = Prov::Measured;
        }
    }
    Ok(c)
}

pub fn probe_all() -> Vec<Caps> {
    const FULL: &str = "index,name,memory.total,memory.free,compute_cap,driver_version,pcie.link.gen.current,pcie.link.width.current";
    const SHORT: &str = "index,name,memory.total,memory.free";
    let text = smi(FULL).or_else(|| smi(SHORT));
    if let Some(t) = text {
        let v: Vec<Caps> = t.lines().filter_map(|l| parse_smi_line(l).ok()).collect();
        if !v.is_empty() {
            return v;
        }
    }
    if cfg!(feature = "metal") {
        return vec![Caps::metal("Apple Metal")];
    }
    vec![Caps::cpu()]
}

static CACHE: OnceLock<Vec<Caps>> = OnceLock::new();
pub fn probe_all_cached() -> Vec<Caps> {
    CACHE.get_or_init(probe_all).clone()
}

#[derive(Clone, Copy, Debug)]
pub enum Select {
    MaxFreeVram,
    Ordinal(usize),
    First,
}

pub fn select(all: &[Caps], policy: Select) -> Caps {
    match policy {
        Select::Ordinal(i) => all
            .iter()
            .find(|c| c.ordinal == i)
            .cloned()
            .unwrap_or_else(|| all[0].clone()),
        Select::First => all[0].clone(),
        Select::MaxFreeVram => all
            .iter()
            .max_by_key(|c| c.vram_free)
            .cloned()
            .unwrap_or_else(|| all[0].clone()),
    }
}

pub fn probe(policy: Select) -> Caps {
    select(&probe_all_cached(), policy)
}

pub fn report(c: &Caps, d: &Dispatch) {
    println!(
        "[ATLAS] #{} {} backend={:?} sm={:?} vram_free={:.2} GiB",
        c.ordinal,
        c.name,
        c.backend,
        c.sm,
        c.vram_free as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!(
        "[ATLAS] tc={} bf16={} fp16={} tf32={} int8={} int4={} fp8={} fp4={} sparse24={}",
        c.tensor_cores,
        c.bf16_tc,
        c.fp16_tc,
        c.tf32,
        c.int8_tc,
        c.int4_tc,
        c.fp8_tc,
        c.fp4_tc,
        c.sparse24_tc
    );
    println!(
        "[ATLAS] compute={:?} accum={:?} loss_scaling={} attn={:?} link={:.1} GB/s(spec)",
        d.compute,
        d.accum,
        d.loss_scaling,
        d.attention,
        d.link_bps / 1e9
    );
    println!(
        "[ATLAS] provenance sm={:?} vram={:?} pcie={:?} driver={:?}",
        c.prov.sm, c.prov.vram, c.prov.pcie, c.prov.driver
    );
    for r in &d.reasons {
        println!("[ATLAS] {r}");
    }
    for w in &d.warnings {
        println!("[ATLAS] WARN {w}");
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn sm(a: i32, b: i32) -> Caps {
        Caps::from_sm(0, "test", a, b, 8 << 30, 7 << 30)
    }

    #[test]
    fn ordinal_preserved() {
        let c = parse_smi_line("1, NVIDIA GeForce RTX 5060 Ti, 8188, 7100, 12.0").unwrap();
        assert_eq!(c.ordinal, 1);
        assert_eq!(c.sm, Some((12, 0)));
    }
    #[test]
    fn parse_full_eight_fields() {
        let c = parse_smi_line("0, RTX 5060 Ti, 8188, 7100, 12.0, 580.65.06, 5, 8").unwrap();
        assert_eq!(c.pcie_gen, Some(5));
        assert_eq!(c.pcie_lanes, Some(8));
        assert_eq!(c.prov.pcie, Prov::Measured);
        assert_eq!(c.driver.as_deref(), Some("580.65.06"));
    }
    #[test]
    fn short_line_infers_sm() {
        let c = parse_smi_line("0, NVIDIA GeForce RTX 4090, 24564, 23000").unwrap();
        assert_eq!(c.sm, Some((8, 9)));
        assert_eq!(c.prov.sm, Prov::Inferred);
    }
    #[test]
    fn pascal_f32_naive() {
        let c = sm(6, 1);
        assert_eq!(pick_compute(&c).0, Compute::F32);
        assert_eq!(pick_attention(&c, None).0, Attention::Naive);
        assert!(!c.sparse24_tc);
    }
    #[test]
    fn turing_f16_needs_loss_scaling() {
        let c = sm(7, 5);
        let d = dispatch(&c, None);
        assert_eq!(d.compute, Compute::F16);
        assert!(d.loss_scaling);
        assert_eq!(d.accum, Compute::F32);
        assert_eq!(d.attention, Attention::FlashV1);
        assert!(!d.sparse24_compute);
    }
    #[test]
    fn ampere_bf16_no_loss_scaling() {
        let d = dispatch(&sm(8, 6), None);
        assert_eq!(d.compute, Compute::BF16);
        assert!(!d.loss_scaling);
        assert!(d.sparse24_compute);
    }
    #[test]
    fn hopper_fa3_no_int4() {
        let c = sm(9, 0);
        assert!(!c.int4_tc && c.fp8_tc && !c.fp4_tc);
        assert_eq!(pick_attention(&c, None).0, Attention::FlashV3);
    }
    #[test]
    fn blackwell_fa2_fp4() {
        let c = sm(12, 0);
        assert!(c.fp4_tc && !c.int4_tc);
        assert_eq!(pick_attention(&c, None).0, Attention::FlashV2);
    }
    #[test]
    fn head_dim_blocks_flash() {
        let q = AttnQuery {
            head_dim: 512,
            seq_len: 1024,
        };
        assert_eq!(pick_attention(&sm(12, 0), Some(&q)).0, Attention::Naive);
    }
    #[test]
    fn pcie_gen5_x8() {
        let b = pcie_bps(5, 8);
        assert!(b > 30e9 && b < 33e9, "b={b}");
    }
    #[test]
    fn arch_ladder_down_only() {
        let l = arch_ladder(&sm(12, 0));
        assert_eq!(l[0], "compute_120");
        assert!(l.contains(&"compute_80") && !l.contains(&"compute_89"));
    }
    #[test]
    fn select_max_free_vram() {
        let a = Caps::from_sm(0, "A", 8, 0, 8 << 30, 2 << 30);
        let b = Caps::from_sm(1, "B", 8, 0, 8 << 30, 6 << 30);
        let all = vec![a, b];
        assert_eq!(select(&all, Select::MaxFreeVram).ordinal, 1);
        assert_eq!(select(&all, Select::Ordinal(0)).ordinal, 0);
    }
    #[test]
    fn old_driver_warns_for_cuda13() {
        let mut c = sm(12, 0);
        c.driver = Some("550.54".into());
        std::env::set_var("CUDARC_CUDA_VERSION", "13000");
        let d = dispatch(&c, None);
        assert!(d.warnings.iter().any(|w| w.contains("driver")));
    }
    #[test]
    fn cpu_fallback() {
        let c = Caps::cpu();
        let d = dispatch(&c, None);
        assert_eq!(d.compute, Compute::F32);
        assert_eq!(d.attention, Attention::Naive);
        assert_eq!(d.link_bps, 0.0);
    }
}
