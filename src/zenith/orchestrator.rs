use crate::zenith::{
    curriculum::CurriculumScheduler, monitor::QualityMonitor, reward::RewardEngine,
    rotator::WeightRotator,
};
use candle_core::{Result, Tensor};
use candle_nn::VarMap;

#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum FinalMerge {
    EmaOnly,
    SoupOnly,
    Blend,
}

pub struct ZenithConfig {
    pub ema_decay: f32,
    pub snapshot_interval: usize,
    pub reward_buffer_size: usize,
    pub reward_temperature: f32,
    pub curriculum_target_loss: f32,
    pub final_merge: FinalMerge,
    pub soup_k: usize,
}

impl Default for ZenithConfig {
    fn default() -> Self {
        Self {
            ema_decay: 0.995,
            snapshot_interval: 100,
            reward_buffer_size: 128,
            reward_temperature: 0.5,
            curriculum_target_loss: 4.0,
            final_merge: FinalMerge::Blend,
            soup_k: 3,
        }
    }
}

pub struct ZenithOrchestrator {
    pub monitor: QualityMonitor,
    pub reward: RewardEngine,
    pub rotator: WeightRotator,
    pub curriculum: CurriculumScheduler,
    pub config: ZenithConfig,
}

impl ZenithOrchestrator {
    pub fn new(config: ZenithConfig) -> Self {
        Self {
            monitor: QualityMonitor::new(50),
            reward: RewardEngine::new(config.reward_buffer_size, config.reward_temperature),
            rotator: WeightRotator::new(config.ema_decay, 5, config.snapshot_interval),
            curriculum: CurriculumScheduler::new(config.curriculum_target_loss),
            config,
        }
    }
    pub fn post_step(&mut self, varmap: &VarMap, step: usize) -> Result<()> {
        self.rotator.update_ema(varmap)?;
        let _ = self.rotator.maybe_snapshot(varmap, step)?;
        Ok(())
    }
    pub fn evaluate_and_reward(
        &mut self,
        logits: &Tensor,
        loss: f32,
        step: usize,
        total_steps: usize,
    ) -> Result<f32> {
        let snapshot = self.monitor.measure(logits, loss, step)?;
        let reward = self
            .reward
            .compute_reward(&snapshot, self.monitor.baseline_loss);
        self.reward.maybe_store(step, reward);
        let progress = step as f32 / total_steps.max(1) as f32;
        let rwr_weight = self.reward.weight_from_reward(reward, progress);
        let _ = self.curriculum.update(loss);
        tracing::debug!(
            step = step,
            loss = loss,
            ppl = snapshot.perplexity,
            reward = reward,
            rwr_weight = rwr_weight,
            difficulty = self.curriculum.difficulty,
            "zenith step"
        );
        Ok(rwr_weight)
    }
    pub fn finalize(&self, varmap: &VarMap) -> Result<()> {
        match self.config.final_merge {
            FinalMerge::EmaOnly => self.rotator.apply_ema(varmap)?,
            FinalMerge::SoupOnly => self.rotator.soup_merge(varmap, self.config.soup_k)?,
            FinalMerge::Blend => self
                .rotator
                .blend_ema_soup(varmap, 0.5, self.config.soup_k)?,
        }
        Ok(())
    }
}
