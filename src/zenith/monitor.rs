use candle_core::{Result, Tensor, D};
use std::collections::VecDeque;

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct QualitySnapshot {
    pub loss: f32,
    pub entropy: f32,
    pub perplexity: f32,
    pub is_improving: bool,
}

pub struct QualityMonitor {
    pub baseline_loss: f32,
    pub loss_window: VecDeque<f32>,
    window_size: usize,
}

impl QualityMonitor {
    pub fn new(window_size: usize) -> Self {
        Self {
            baseline_loss: 8.0,
            loss_window: VecDeque::with_capacity(window_size),
            window_size,
        }
    }
    pub fn measure(&mut self, logits: &Tensor, loss: f32, step: usize) -> Result<QualitySnapshot> {
        let entropy = if step % 10 == 0 {
            let probs = candle_nn::ops::softmax(logits, D::Minus1)?;
            let log_probs = probs.clamp(1e-10, 1.0)?.log()?;
            (probs.mul(&log_probs)?.sum_all()?.neg()?).to_scalar::<f32>()?
        } else {
            0.0
        };
        self.loss_window.push_back(loss);
        if self.loss_window.len() > self.window_size {
            self.loss_window.pop_front();
        }
        self.baseline_loss = self.baseline_loss * 0.99 + loss * 0.01;
        let is_improving = self.loss_window.len() >= 10 && {
            let first: f32 = self.loss_window.iter().take(5).sum::<f32>() / 5.0;
            let last: f32 = self.loss_window.iter().rev().take(5).sum::<f32>() / 5.0;
            last < first * 0.95
        };
        Ok(QualitySnapshot {
            loss,
            entropy,
            perplexity: loss.exp(),
            is_improving,
        })
    }
}
