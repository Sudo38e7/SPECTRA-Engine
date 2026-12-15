use crate::zenith::monitor::QualitySnapshot;
use std::collections::VecDeque;

#[allow(dead_code)]
pub struct RewardedSample {
    pub step: usize,
    pub reward: f32,
}

pub struct RewardEngine {
    pub buffer: VecDeque<RewardedSample>,
    pub max_size: usize,
    pub base_temperature: f32,
}

impl RewardEngine {
    pub fn new(max_size: usize, base_temperature: f32) -> Self {
        Self {
            buffer: VecDeque::with_capacity(max_size),
            max_size,
            base_temperature,
        }
    }
    pub fn compute_reward(&self, quality: &QualitySnapshot, baseline_loss: f32) -> f32 {
        ((baseline_loss - quality.loss) / (baseline_loss + 1e-6)).tanh()
    }
    pub fn weight_from_reward(&self, reward: f32, progress: f32) -> f32 {
        let temp = (self.base_temperature * (1.0 - progress * 0.8)).max(0.01);
        ((reward / temp).exp()).clamp(0.2, 2.0)
    }
    pub fn maybe_store(&mut self, step: usize, reward: f32) {
        if reward > 0.1 {
            if self.buffer.len() >= self.max_size {
                self.buffer.pop_front();
            }
            self.buffer.push_back(RewardedSample { step, reward });
        }
    }
}
