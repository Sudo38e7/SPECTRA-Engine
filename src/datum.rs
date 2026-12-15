#![allow(dead_code)]
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const GIB: f64 = (1024 * 1024 * 1024) as f64;
pub const INT4_BPP: f64 = 0.5625;
pub const SP24_BPP: f64 = 0.4063;

#[derive(Clone, Copy, Debug)]
pub struct Capability {
    pub vram_free: u64,
    pub nvme_bps: f64,
    pub tflops_bf16: f64,
    pub overhead: u64,
    pub measured: bool,
}

impl Capability {
    pub fn conservative() -> Self {
        Self {
            vram_free: probe_vram_free().unwrap_or(6 * 1024 * 1024 * 1024),
            nvme_bps: 5.0e8,
            tflops_bf16: 50.0e12,
            overhead: (0.9 * GIB) as u64,
            measured: false,
        }
    }
    pub fn load_or_conservative() -> Self {
        match Self::load() {
            Ok(Some(c)) => c,
            _ => Self::conservative(),
        }
    }
    pub fn io_secs(&self, bytes: f64) -> f64 {
        if self.nvme_bps <= 0.0 {
            f64::INFINITY
        } else {
            bytes / self.nvme_bps
        }
    }
    pub fn bf16_secs(&self, flops: f64) -> f64 {
        if self.tflops_bf16 <= 0.0 {
            f64::INFINITY
        } else {
            flops / self.tflops_bf16
        }
    }
    pub fn usable_vram(&self) -> f64 {
        self.vram_free as f64 - self.overhead as f64
    }
    fn path() -> PathBuf {
        let base = std::env::var("APPDATA")
            .map(PathBuf::from)
            .or_else(|_| {
                std::env::var("HOME")
                    .map(PathBuf::from)
                    .map(|h| h.join(".config"))
            })
            .unwrap_or_else(|_| std::env::temp_dir());
        base.join("spectra").join("datum.json")
    }
    pub fn load() -> Result<Option<Self>> {
        let p = Self::path();
        if !p.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&p).context("read datum.json")?;
        let v: serde_json::Value = serde_json::from_str(&text).context("parse datum.json")?;
        let h = &v["cap"];
        let gf = |k: &str| h[k].as_f64().with_context(|| format!("missing {k}"));
        let gu = |k: &str| h[k].as_u64().with_context(|| format!("missing {k}"));
        Ok(Some(Self {
            vram_free: gu("vram_free")?,
            nvme_bps: gf("nvme_bps")?,
            tflops_bf16: gf("tflops_bf16")?,
            overhead: gu("overhead")?,
            measured: true,
        }))
    }
    pub fn save(&self) -> Result<()> {
        let p = Self::path();
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let json = format!(
            r#"{{"cap":{{"vram_free":{},"nvme_bps":{},"tflops_bf16":{},"overhead":{}}},"measured_at":{}}}"#,
            self.vram_free, self.nvme_bps, self.tflops_bf16, self.overhead, now
        );
        std::fs::write(&p, json).context("write datum.json")?;
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub enum Efficiency {
    Unknown,
    Measured { factor: f64, source: String },
}
impl Efficiency {
    pub fn factor(&self) -> Option<f64> {
        match self {
            Self::Measured { factor, .. } => Some(*factor),
            Self::Unknown => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    BF16,
    Int8Weights,
    Int4Weights,
}

#[derive(Clone, Copy, Debug)]
pub struct ModelSpec {
    pub params: f64,
    pub d: usize,
    pub layers: usize,
    pub seq_len: usize,
    pub vocab: usize,
    pub pretrained_base: bool,
    pub precision: Precision,
}
impl ModelSpec {
    pub fn validate(&self) -> Result<()> {
        if self.params <= 0.0 {
            bail!("params must be > 0");
        }
        if self.d == 0 || self.layers == 0 {
            bail!("d/layers must be > 0");
        }
        if self.seq_len < 64 {
            bail!("seq_len {} too small (min 64)", self.seq_len);
        }
        if self.vocab < 1000 {
            bail!("vocab {} suspicious (min 1000)", self.vocab);
        }
        let est = self.layers as f64 * 12.0 * (self.d as f64).powi(2);
        let ratio = self.params / est;
        if !(0.3..=3.0).contains(&ratio) {
            bail!(
                "params={:.2e} не согласуется с d={}, layers={} (est {:.2e}, ratio {:.2})",
                self.params,
                self.d,
                self.layers,
                est,
                ratio
            );
        }
        Ok(())
    }
    fn min_tokens(&self) -> usize {
        self.seq_len.max(64)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizerChoice {
    Adam,
    Adafactor,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bottleneck {
    IoBound,
    ComputeBound,
    Balanced,
}
impl Bottleneck {
    fn of(io: f64, comp: f64) -> Self {
        let r = if io <= 0.0 && comp <= 0.0 {
            1.0
        } else if io <= 0.0 {
            0.0
        } else if comp <= 0.0 {
            f64::INFINITY
        } else {
            io / comp
        };
        if r > 1.5 {
            Self::IoBound
        } else if r < 0.67 {
            Self::ComputeBound
        } else {
            Self::Balanced
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::IoBound => "I/O",
            Self::ComputeBound => "compute",
            Self::Balanced => "balanced",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Mode {
    FullVram,
    Stream { window: usize },
    Adapters { rank: usize },
    Reject { reason: String },
}
#[derive(Clone, Debug)]
pub struct Suggestion {
    pub name: &'static str,
    pub est_mult: f64,
    pub note: &'static str,
}
#[derive(Clone, Debug)]
pub struct VsCurrent {
    pub current_tok_s: f64,
    pub planned_tok_s: f64,
    pub delta_x: f64,
    pub realistic_known: bool,
    pub verdict: &'static str,
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub mode: Mode,
    pub tokens_per_step: usize,
    pub io_secs: f64,
    pub compute_secs: f64,
    pub step_secs: f64,
    pub ceiling: f64,
    pub realistic: Option<f64>,
    pub bottleneck: Bottleneck,
    pub cap_measured: bool,
    pub warnings: Vec<String>,
    pub suggestions: Vec<Suggestion>,
    pub vs_current: Option<VsCurrent>,
}
impl Plan {
    pub fn gap(&self, current: f64) -> String {
        if current <= 0.0 {
            return "текущий throughput не измерен".into();
        }
        let ratio = self.ceiling / current;
        if ratio > 5.0 {
            format!("потолок {:.0} / текущее {:.0} = ×{:.0}; {:.1}% времени НЕ compute. Сначала nsys-профиль аномалии.", self.ceiling, current, ratio, (1.0 - 1.0 / ratio) * 100.0)
        } else {
            format!(
                "текущее {:.0} близко к потолку {:.0} — софт эффективен.",
                current, self.ceiling
            )
        }
    }
    pub fn report(&self) {
        let mode = match &self.mode {
            Mode::FullVram => "FullVram".to_string(),
            Mode::Stream { window } => format!("Stream{{k={window}}}"),
            Mode::Adapters { rank } => format!("Adapters{{r={rank}}}"),
            Mode::Reject { reason } => format!("REJECT: {reason}"),
        };
        println!("[DATUM] mode={mode}");
        if !matches!(self.mode, Mode::Reject { .. }) {
            println!(
                "[DATUM] tokens/step={} io={:.1}s compute={:.1}s step={:.1}s bottleneck={}",
                self.tokens_per_step,
                self.io_secs,
                self.compute_secs,
                self.step_secs,
                self.bottleneck.as_str()
            );
            match self.realistic {
                Some(r) => println!(
                    "[DATUM] ceiling={:.0} realistic={:.0} tok/s (cap_measured={})",
                    self.ceiling, r, self.cap_measured
                ),
                None => println!(
                    "[DATUM] ceiling={:.0} realistic=UNKNOWN (cap_measured={})",
                    self.ceiling, self.cap_measured
                ),
            }
        }
        for w in &self.warnings {
            println!("[DATUM] WARN {w}");
        }
        for s in &self.suggestions {
            println!("[DATUM] TIP {} (×{:.1}) — {}", s.name, s.est_mult, s.note);
        }
    }
}

#[derive(Clone, Debug)]
pub struct PlannerConfig {
    pub min_acceptable_tok_s: f64,
    pub use_grad_checkpoint: bool,
}
impl Default for PlannerConfig {
    fn default() -> Self {
        Self {
            min_acceptable_tok_s: 5.0,
            use_grad_checkpoint: true,
        }
    }
}

fn act_bytes_per_token(d: usize, layers: usize, checkpoint: bool) -> f64 {
    let d2 = 2.0 * d as f64;
    if checkpoint {
        d2 * layers as f64 * 2.0 + d2 * 15.0
    } else {
        d2 * layers as f64 * 15.0
    }
}
fn weight_bytes(p: f64, prec: Precision) -> f64 {
    match prec {
        Precision::BF16 => p * 2.0,
        Precision::Int8Weights => p,
        Precision::Int4Weights => p * INT4_BPP,
    }
}
fn grad_bytes(p: f64) -> f64 {
    p * 2.0
}
fn opt_state_bytes(p: f64, opt: OptimizerChoice) -> f64 {
    match opt {
        OptimizerChoice::Adam => p * 8.0,
        OptimizerChoice::Adafactor => p * 0.0001,
    }
}
fn mk(mode: Mode, tokens: usize, io: f64, comp: f64, cap_measured: bool) -> Plan {
    let step = io.max(comp);
    let ceiling = if step > 0.0 {
        tokens as f64 / step
    } else {
        0.0
    };
    Plan {
        mode,
        tokens_per_step: tokens,
        io_secs: io,
        compute_secs: comp,
        step_secs: step,
        ceiling,
        realistic: None,
        bottleneck: Bottleneck::of(io, comp),
        cap_measured,
        warnings: vec![],
        suggestions: vec![],
        vs_current: None,
    }
}
fn mk_reject(reason: &str, cap_measured: bool) -> Plan {
    let mut p = mk(
        Mode::Reject {
            reason: reason.into(),
        },
        0,
        0.0,
        0.0,
        cap_measured,
    );
    p.ceiling = 0.0;
    p
}

fn try_full_vram(
    m: &ModelSpec,
    cap: &Capability,
    cfg: &PlannerConfig,
    opt: OptimizerChoice,
) -> Option<Plan> {
    let v = cap.usable_vram();
    let base =
        weight_bytes(m.params, m.precision) + grad_bytes(m.params) + opt_state_bytes(m.params, opt);
    if base >= v {
        return None;
    }
    let tokens =
        ((v - base) / act_bytes_per_token(m.d, m.layers, cfg.use_grad_checkpoint)) as usize;
    if tokens < m.min_tokens() {
        return None;
    }
    Some(mk(
        Mode::FullVram,
        tokens,
        0.0,
        cap.bf16_secs(6.0 * m.params * tokens as f64),
        cap.measured,
    ))
}

fn try_stream(
    m: &ModelSpec,
    cap: &Capability,
    cfg: &PlannerConfig,
    opt: OptimizerChoice,
    k: usize,
) -> Option<Plan> {
    let v = cap.usable_vram();
    let per_layer = (m.params / m.layers as f64) * 4.0;
    let base = k as f64 * per_layer + opt_state_bytes(m.params, opt);
    if base >= v {
        return None;
    }
    let tokens =
        ((v - base) / act_bytes_per_token(m.d, m.layers, cfg.use_grad_checkpoint)) as usize;
    if tokens < m.min_tokens() {
        return None;
    }
    let io = cap.io_secs(2.0 * INT4_BPP * m.params + 4.0 * m.params + INT4_BPP * m.params);
    Some(mk(
        Mode::Stream { window: k },
        tokens,
        io,
        cap.bf16_secs(6.0 * m.params * tokens as f64),
        cap.measured,
    ))
}

fn try_adapters(m: &ModelSpec, cap: &Capability, cfg: &PlannerConfig, r: usize) -> Option<Plan> {
    let v = cap.usable_vram();
    let per_layer = (m.params / m.layers as f64) * 2.0;
    let adap = m.layers as f64 * 7.0 * (2.0 * m.d as f64) * r as f64 * 4.0;
    let base = per_layer + adap;
    if base >= v {
        return None;
    }
    let tokens =
        ((v - base) / act_bytes_per_token(m.d, m.layers, cfg.use_grad_checkpoint)) as usize;
    if tokens < m.min_tokens() {
        return None;
    }
    Some(mk(
        Mode::Adapters { rank: r },
        tokens,
        cap.io_secs(INT4_BPP * m.params),
        cap.bf16_secs(4.0 * m.params * tokens as f64),
        cap.measured,
    ))
}

fn suggest(m: &ModelSpec, plan: &Plan) -> Vec<Suggestion> {
    let mut out = Vec::new();
    match plan.bottleneck {
        Bottleneck::IoBound => {
            out.push(Suggestion {
                name: "INT4 weights (Crusher)",
                est_mult: 1.7,
                note: "I/O-bound: меньше байт на шаг = прямой выигрыш",
            });
            out.push(Suggestion {
                name: "Pinned + async prefetch",
                est_mult: 1.4,
                note: "убрать блокировку compute на load",
            });
        }
        Bottleneck::ComputeBound => {
            if m.seq_len >= 4096 {
                out.push(Suggestion {
                    name: "Flash-Attn v2",
                    est_mult: 1.4,
                    note: "attn доля растёт с seq, при seq>=4k оправдано",
                });
            } else {
                out.push(Suggestion {
                    name: "Flash-Attn v2 (пропустить)",
                    est_mult: 1.05,
                    note: "attn ~2% FLOPs при seq<4k, выигрыш мал",
                });
            }
            out.push(Suggestion {
                name: "CUDA Graphs",
                est_mult: 1.15,
                note: "для launch-bound, нужен nsys",
            });
            out.push(Suggestion {
                name: "Fused RMSNorm + SwiGLU",
                est_mult: 1.2,
                note: "меньше kernel launches",
            });
        }
        Bottleneck::Balanced => {
            out.push(Suggestion {
                name: "Gradient checkpointing",
                est_mult: 1.0,
                note: "trade compute на память, уже включён",
            });
        }
    }
    if plan.ceiling > 0.0 && plan.ceiling < 10.0 {
        out.push(Suggestion {
            name: "Меньшая модель",
            est_mult: 1.0,
            note: "большая модель не отдаст приемлемую скорость на этом железе",
        });
    }
    out
}

pub fn plan_with(
    m: &ModelSpec,
    cap: &Capability,
    eff: &Efficiency,
    cfg: &PlannerConfig,
    opt: OptimizerChoice,
    current_tok_s: Option<f64>,
) -> Result<Plan> {
    m.validate()?;
    if cap.vram_free == 0 {
        bail!("vram_free=0, probe failed");
    }
    let v = cap.usable_vram();
    let mut warnings = Vec::new();
    let mut p = if 4.0 * m.params < v {
        try_full_vram(m, cap, cfg, opt)
            .unwrap_or_else(|| mk_reject("FullVram не влезает", cap.measured))
    } else if m.pretrained_base {
        let mut found = None;
        for &r in &[16usize, 32, 64] {
            if let Some(pl) = try_adapters(m, cap, cfg, r) {
                found = Some(pl);
                break;
            }
        }
        found.unwrap_or_else(|| mk_reject("Adapters не влезают", cap.measured))
    } else {
        warnings.push("pretrained_base=false: full training через streaming; скорость может быть ниже min_acceptable.".into());
        let mut found = None;
        for &k in &[2usize, 1] {
            if let Some(pl) = try_stream(m, cap, cfg, opt, k) {
                found = Some(if pl.ceiling < cfg.min_acceptable_tok_s {
                    mk_reject(&format!("full training ceiling {:.1} < min {:.1}: adapters (pretrained) или меньшая модель", pl.ceiling, cfg.min_acceptable_tok_s), cap.measured)
                } else {
                    pl
                });
                break;
            }
        }
        found.unwrap_or_else(|| mk_reject("окно не влезает в VRAM", cap.measured))
    };
    p.realistic = eff.factor().map(|f| p.ceiling * f);
    if eff.factor().is_none() && !matches!(p.mode, Mode::Reject { .. }) {
        warnings.push(
            "Efficiency::Unknown: realistic не выдаётся. Запусти профиль обучения (nsys).".into(),
        );
    }
    if !cap.measured {
        warnings.push("Capability не измерена (conservative). Запусти datum_bench.".into());
    }
    if let Some(cur) = current_tok_s {
        if !matches!(p.mode, Mode::Reject { .. }) {
            match p.realistic {
                Some(planned) => {
                    let delta = planned / cur.max(1e-9);
                    let verdict = if delta > 1.1 {
                        "лучше"
                    } else if delta < 0.9 {
                        "хуже — не меняй конфиг"
                    } else {
                        "примерно так же"
                    };
                    p.vs_current = Some(VsCurrent {
                        current_tok_s: cur,
                        planned_tok_s: planned,
                        delta_x: delta,
                        realistic_known: true,
                        verdict,
                    });
                    if delta < 0.9 {
                        warnings.push(format!(
                            "planned {:.0} < current {:.0} — не меняй конфиг",
                            planned, cur
                        ));
                    }
                }
                None => {
                    p.vs_current = Some(VsCurrent {
                        current_tok_s: cur,
                        planned_tok_s: 0.0,
                        delta_x: 0.0,
                        realistic_known: false,
                        verdict: "сравнение невозможно без nsys",
                    });
                }
            }
        }
    }
    p.warnings.extend(warnings);
    p.suggestions = suggest(m, &p);
    Ok(p)
}

pub fn probe_vram_free() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let mb: u64 = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()?;
    Some(mb * 1024 * 1024)
}

pub fn probe_nvme_cold(path: &Path) -> Result<f64> {
    use std::io::Read;
    let len = std::fs::metadata(path).context("stat")?.len();
    if len < 1 << 30 {
        bail!("файл < 1 GiB — мал для холодного замера");
    }
    let mut f = std::fs::File::open(path)?;
    let mut buf = vec![0u8; 64 * 1024 * 1024];
    let mut total = 0u64;
    let t = Instant::now();
    loop {
        match f.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => total += n as u64,
            Err(e) => return Err(e.into()),
        }
    }
    let dt = t.elapsed().as_secs_f64();
    Ok(if dt > 0.0 { total as f64 / dt } else { 0.0 })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn cap() -> Capability {
        Capability {
            vram_free: 7_600_000_000,
            nvme_bps: 3e9,
            tflops_bf16: 100e12,
            overhead: (0.9 * GIB) as u64,
            measured: true,
        }
    }
    fn m_1b() -> ModelSpec {
        ModelSpec {
            params: 1.06e9,
            d: 2048,
            layers: 24,
            seq_len: 1024,
            vocab: 11513,
            pretrained_base: false,
            precision: Precision::BF16,
        }
    }
    fn m_10b() -> ModelSpec {
        ModelSpec {
            params: 9.771e9,
            d: 4096,
            layers: 48,
            seq_len: 1024,
            vocab: 11513,
            pretrained_base: false,
            precision: Precision::BF16,
        }
    }
    fn m_100b(base: bool) -> ModelSpec {
        ModelSpec {
            params: 100e9,
            d: 10240,
            layers: 96,
            seq_len: 512,
            vocab: 11513,
            pretrained_base: base,
            precision: Precision::BF16,
        }
    }
    fn eff() -> Efficiency {
        Efficiency::Measured {
            factor: 0.35,
            source: "test".into(),
        }
    }

    #[test]
    fn validate_rejects_bad_spec() {
        let mut m = m_1b();
        m.params = 1e15;
        assert!(m.validate().is_err());
        let mut m = m_1b();
        m.seq_len = 10;
        assert!(m.validate().is_err());
        let mut m = m_1b();
        m.vocab = 100;
        assert!(m.validate().is_err());
    }
    #[test]
    fn one_b_full_vram() {
        let p = plan_with(
            &m_1b(),
            &cap(),
            &eff(),
            &PlannerConfig::default(),
            OptimizerChoice::Adafactor,
            None,
        )
        .unwrap();
        assert_eq!(p.mode, Mode::FullVram);
        assert!(p.ceiling > 10000.0);
        assert_eq!(p.bottleneck, Bottleneck::ComputeBound);
        let r = p.realistic.unwrap();
        assert!(r > 3000.0 && r < 8000.0);
    }
    #[test]
    fn ten_b_streams_io_bound() {
        let p = plan_with(
            &m_10b(),
            &cap(),
            &eff(),
            &PlannerConfig::default(),
            OptimizerChoice::Adafactor,
            None,
        )
        .unwrap();
        assert!(matches!(p.mode, Mode::Stream { .. }));
        assert!(p.ceiling > 100.0 && p.ceiling < 1000.0);
        assert_eq!(p.bottleneck, Bottleneck::IoBound);
    }
    #[test]
    fn hundred_b_pretrain_rejects() {
        let p = plan_with(
            &m_100b(false),
            &cap(),
            &eff(),
            &PlannerConfig::default(),
            OptimizerChoice::Adafactor,
            None,
        )
        .unwrap();
        assert!(matches!(p.mode, Mode::Reject { .. }));
    }
    #[test]
    fn hundred_b_finetune_adapters() {
        let p = plan_with(
            &m_100b(true),
            &cap(),
            &eff(),
            &PlannerConfig::default(),
            OptimizerChoice::Adafactor,
            None,
        )
        .unwrap();
        assert!(matches!(p.mode, Mode::Adapters { .. }));
        assert!(p.ceiling > 30.0);
    }
    #[test]
    fn unknown_efficiency_no_realistic() {
        let p = plan_with(
            &m_1b(),
            &cap(),
            &Efficiency::Unknown,
            &PlannerConfig::default(),
            OptimizerChoice::Adafactor,
            None,
        )
        .unwrap();
        assert!(p.realistic.is_none());
        assert!(p.warnings.iter().any(|w| w.contains("Unknown")));
    }
    #[test]
    fn measured_efficiency_realistic_below_ceiling() {
        let p = plan_with(
            &m_1b(),
            &cap(),
            &eff(),
            &PlannerConfig::default(),
            OptimizerChoice::Adafactor,
            None,
        )
        .unwrap();
        assert!(p.realistic.unwrap() < p.ceiling);
    }
    #[test]
    fn vs_current_warns_when_slower() {
        let p = plan_with(
            &m_10b(),
            &cap(),
            &eff(),
            &PlannerConfig::default(),
            OptimizerChoice::Adafactor,
            Some(1000.0),
        )
        .unwrap();
        let vc = p.vs_current.expect("vs_current");
        assert!(vc.delta_x < 1.0);
        assert!(p.warnings.iter().any(|w| w.contains("не меняй")));
    }
    #[test]
    fn vs_current_unknown_no_false_comparison() {
        let p = plan_with(
            &m_1b(),
            &cap(),
            &Efficiency::Unknown,
            &PlannerConfig::default(),
            OptimizerChoice::Adafactor,
            Some(82.0),
        )
        .unwrap();
        let vc = p.vs_current.expect("vs_current present");
        assert!(!vc.realistic_known);
        assert_eq!(vc.delta_x, 0.0);
        assert!(vc.verdict.contains("невозможно"));
        assert!(!p.warnings.iter().any(|w| w.contains("не меняй")));
    }
    #[test]
    fn suggestions_match_io_bottleneck() {
        let p = plan_with(
            &m_10b(),
            &cap(),
            &eff(),
            &PlannerConfig::default(),
            OptimizerChoice::Adafactor,
            None,
        )
        .unwrap();
        let names: Vec<_> = p.suggestions.iter().map(|s| s.name).collect();
        assert!(names
            .iter()
            .any(|n| n.contains("INT4") || n.contains("prefetch")));
    }
    #[test]
    fn gap_points_at_anomaly() {
        let p = plan_with(
            &m_10b(),
            &cap(),
            &eff(),
            &PlannerConfig::default(),
            OptimizerChoice::Adafactor,
            None,
        )
        .unwrap();
        let g = p.gap(0.213);
        assert!(g.contains("nsys"));
    }
    #[test]
    fn report_runs() {
        let p = plan_with(
            &m_1b(),
            &cap(),
            &eff(),
            &PlannerConfig::default(),
            OptimizerChoice::Adafactor,
            Some(82.0),
        )
        .unwrap();
        p.report();
    }
}
