pub struct CurriculumScheduler {
    pub difficulty: f32,
    pub target_loss: f32,
    pub adjust_rate: f32,
    pub loss_history: Vec<f32>,
}

impl CurriculumScheduler {
    pub fn new(target_loss: f32) -> Self {
        Self {
            difficulty: 0.1,
            target_loss,
            adjust_rate: 0.02,
            loss_history: Vec::with_capacity(50),
        }
    }
    pub fn update(&mut self, current_loss: f32) -> f32 {
        self.loss_history.push(current_loss);
        if self.loss_history.len() > 50 {
            self.loss_history.remove(0);
        }
        let recent: f32 = self.loss_history.iter().sum::<f32>() / self.loss_history.len() as f32;
        if recent < self.target_loss * 0.8 {
            self.difficulty = (self.difficulty + self.adjust_rate).min(1.0);
        } else if recent > self.target_loss * 1.2 {
            self.difficulty = (self.difficulty - self.adjust_rate).max(0.0);
        }
        self.difficulty
    }
}
