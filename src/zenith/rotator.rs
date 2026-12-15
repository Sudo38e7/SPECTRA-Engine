use candle_core::{Device, Result, Tensor};
use candle_nn::VarMap;
use std::collections::HashMap;

pub struct WeightRotator {
    pub shadow: HashMap<String, Tensor>,
    pub decay: f32,
    pub snapshots: Vec<HashMap<String, Tensor>>,
    pub max_snapshots: usize,
    pub snapshot_interval: usize,
    pub last_snapshot_step: usize,
}

impl WeightRotator {
    pub fn new(decay: f32, max_snapshots: usize, snapshot_interval: usize) -> Self {
        Self {
            shadow: HashMap::new(),
            decay,
            snapshots: Vec::with_capacity(max_snapshots),
            max_snapshots,
            snapshot_interval,
            last_snapshot_step: 0,
        }
    }
    pub fn update_ema(&mut self, varmap: &VarMap) -> Result<()> {
        for (name, var) in varmap.data().lock().unwrap().iter() {
            let current = var.as_tensor().detach().to_device(&Device::Cpu)?;
            let new_shadow = match self.shadow.get(name) {
                Some(s) => {
                    ((s * (self.decay as f64))? + (&current * ((1.0 - self.decay) as f64))?)?
                }
                None => current,
            };
            self.shadow.insert(name.clone(), new_shadow);
        }
        Ok(())
    }
    pub fn apply_ema(&self, varmap: &VarMap) -> Result<()> {
        for (name, var) in varmap.data().lock().unwrap().iter() {
            if let Some(s) = self.shadow.get(name) {
                var.set(&s.to_device(var.as_tensor().device())?)?;
            }
        }
        Ok(())
    }
    pub fn maybe_snapshot(&mut self, varmap: &VarMap, step: usize) -> Result<bool> {
        if step - self.last_snapshot_step < self.snapshot_interval {
            return Ok(false);
        }
        let mut snap = HashMap::new();
        for (name, var) in varmap.data().lock().unwrap().iter() {
            snap.insert(
                name.clone(),
                var.as_tensor().detach().to_device(&Device::Cpu)?,
            );
        }
        if self.snapshots.len() >= self.max_snapshots {
            self.snapshots.remove(0);
        }
        self.snapshots.push(snap);
        self.last_snapshot_step = step;
        Ok(true)
    }
    pub fn soup_merge(&self, varmap: &VarMap, k: usize) -> Result<()> {
        if self.snapshots.is_empty() {
            return Ok(());
        }
        let k = k.min(self.snapshots.len());
        let selected = &self.snapshots[self.snapshots.len() - k..];
        for (name, var) in varmap.data().lock().unwrap().iter() {
            let mut sum: Option<Tensor> = None;
            let mut count = 0usize;
            for snap in selected {
                if let Some(t) = snap.get(name) {
                    sum = Some(match sum {
                        Some(s) => (s + t)?,
                        None => t.clone(),
                    });
                    count += 1;
                }
            }
            if let Some(s) = sum {
                if count > 0 {
                    var.set(&(s / count as f64)?.to_device(var.as_tensor().device())?)?;
                }
            }
        }
        Ok(())
    }
    pub fn blend_ema_soup(&self, varmap: &VarMap, alpha: f32, k: usize) -> Result<()> {
        if self.shadow.is_empty() {
            return Ok(());
        }
        if self.snapshots.is_empty() {
            return self.apply_ema(varmap);
        }
        let k = k.min(self.snapshots.len());
        let selected = &self.snapshots[self.snapshots.len() - k..];
        for (name, var) in varmap.data().lock().unwrap().iter() {
            let ema = match self.shadow.get(name) {
                Some(t) => t,
                None => continue,
            };
            let mut sum: Option<Tensor> = None;
            let mut count = 0usize;
            for snap in selected {
                if let Some(t) = snap.get(name) {
                    sum = Some(match sum {
                        Some(s) => (s + t)?,
                        None => t.clone(),
                    });
                    count += 1;
                }
            }
            if let Some(soup_sum) = sum {
                let soup = (soup_sum / count as f64)?;
                let blended = ((ema * (alpha as f64))? + (&soup * ((1.0 - alpha) as f64))?)?;
                var.set(&blended.to_device(var.as_tensor().device())?)?;
            }
        }
        Ok(())
    }
}
