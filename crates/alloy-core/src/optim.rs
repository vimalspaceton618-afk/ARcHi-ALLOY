//! Deterministic, serialized CPU AdamW reference optimizer.
//! Uses FP64 to test equations; BF16/FP32 GPU mixed precision is not implemented.
use crate::{error, model::CpuModel, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdamW {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub step: u64,
    pub first: Vec<f64>,
    pub second: Vec<f64>,
    /// Per-parameter Adam steps: a parameter with grad=None must not advance,
    /// decay or update stale first/second moments. Empty means legacy v1.
    #[serde(default)]
    pub individual_steps: Vec<u64>,
}
impl AdamW {
    pub fn new(parameter_count: usize, lr: f64) -> Result<Self> {
        if parameter_count == 0 || !lr.is_finite() || lr <= 0.0 {
            return Err(error("Invalid AdamW parameter count / learning rate"));
        }
        Ok(Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 0,
            first: vec![0.0; parameter_count],
            second: vec![0.0; parameter_count],
            individual_steps: vec![0; parameter_count],
        })
    }
    pub fn validate(&self, parameter_count: usize) -> Result<()> {
        if self.first.len() != parameter_count
            || self.second.len() != parameter_count
            || (!self.individual_steps.is_empty() && self.individual_steps.len() != parameter_count)
            || self.individual_steps.iter().any(|&n| n > self.step)
            || !self.lr.is_finite()
            || self.lr <= 0.0
            || !(0.0..1.0).contains(&self.beta1)
            || !(0.0..1.0).contains(&self.beta2)
            || !self.eps.is_finite()
            || self.eps <= 0.0
            || !self.weight_decay.is_finite()
            || self.weight_decay < 0.0
            || !self.first.iter().chain(&self.second).all(|v| v.is_finite())
        {
            return Err(error("Invalid optimizer state"));
        }
        Ok(())
    }
    pub fn update(
        &mut self,
        model: &mut CpuModel,
        gradients: &[f64],
        max_norm: f64,
    ) -> Result<f64> {
        self.update_with_activity(model, gradients, &vec![true; gradients.len()], max_norm)
    }

    pub fn update_with_activity(
        &mut self,
        model: &mut CpuModel,
        gradients: &[f64],
        active: &[bool],
        max_norm: f64,
    ) -> Result<f64> {
        model.validate()?;
        self.validate(model.weights.len())?;
        if gradients.len() != model.weights.len()
            || active.len() != gradients.len()
            || !max_norm.is_finite()
            || max_norm <= 0.0
            || !gradients.iter().all(|g| g.is_finite())
        {
            return Err(error("Invalid gradients or clipping threshold"));
        }
        let norm = gradients
            .iter()
            .zip(active.iter())
            .filter(|(_, &present)| present)
            .map(|(&g, _)| g * g)
            .sum::<f64>()
            .sqrt();
        if !norm.is_finite() {
            return Err(error("Non-finite gradient norm"));
        }
        let scale = (max_norm / norm.max(1e-20)).min(1.0);
        let next_step = self
            .step
            .checked_add(1)
            .ok_or_else(|| error("Optimizer step overflow"))?;
        let mut individual_steps = if self.individual_steps.is_empty() {
            vec![self.step; gradients.len()] // legacy dense v1 checkpoint migration
        } else {
            self.individual_steps.clone()
        };
        let mut weights = model.weights.clone();
        let mut first = self.first.clone();
        let mut second = self.second.clone();
        for j in 0..weights.len() {
            if !active[j] {
                continue;
            }
            individual_steps[j] += 1;
            let b1_correction = 1.0 - self.beta1.powf(individual_steps[j] as f64);
            let b2_correction = 1.0 - self.beta2.powf(individual_steps[j] as f64);
            let grad = gradients[j] * scale;
            first[j] = self.beta1 * first[j] + (1.0 - self.beta1) * grad;
            second[j] = self.beta2 * second[j] + (1.0 - self.beta2) * grad * grad;
            let m_hat = first[j] / b1_correction;
            let v_hat = second[j] / b2_correction;
            weights[j] *= 1.0 - self.lr * self.weight_decay;
            weights[j] -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
        }
        if !weights
            .iter()
            .chain(&first)
            .chain(&second)
            .all(|value| value.is_finite())
        {
            return Err(error("AdamW update would produce non-finite state"));
        }
        model.weights = weights;
        self.first = first;
        self.second = second;
        self.individual_steps = individual_steps;
        self.step = next_step;
        Ok(norm)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelConfig;

    #[test]
    fn absent_expert_parameters_skip_moments_decay_and_local_step() {
        let cfg = ModelConfig {
            vocab_size: 16,
            context: 3,
            width: 8,
            heads: 2,
            ff_width: 8,
            layers: 1,
            experts: 3,
            top_k: 1,
        };
        let mut model = CpuModel::new(cfg, 19).unwrap();
        let mut reference_model = model.clone();
        let mut opt = AdamW::new(model.weights.len(), 0.02).unwrap();
        let mut reference_opt = AdamW::new(model.weights.len(), 0.02).unwrap();
        let gradient = vec![0.5; model.weights.len()];
        let before = model.weights.clone();
        let mut first_active = vec![false; gradient.len()];
        first_active[0] = true;
        opt.update_with_activity(&mut model, &gradient, &first_active, 1.0)
            .unwrap();
        assert_eq!(opt.individual_steps[0], 1);
        assert_eq!(opt.individual_steps[1], 0);
        assert_eq!(model.weights[1], before[1]);
        assert_eq!(opt.first[1], 0.0);
        assert_eq!(opt.second[1], 0.0);
        let mut second_active = vec![false; gradient.len()];
        second_active[1] = true;
        opt.update_with_activity(&mut model, &gradient, &second_active, 1.0)
            .unwrap();
        reference_opt
            .update_with_activity(&mut reference_model, &gradient, &second_active, 1.0)
            .unwrap();
        assert_eq!(model.weights[1], reference_model.weights[1]);
        assert_eq!(opt.individual_steps[0], 1);
        assert_eq!(opt.individual_steps[1], 1);
        assert_eq!(opt.step, 2);
    }

    #[test]
    fn step_increments_once_and_changes_parameters() {
        let cfg = ModelConfig {
            vocab_size: 16,
            context: 3,
            width: 4,
            heads: 2,
            ff_width: 6,
            layers: 1,
            experts: 2,
            top_k: 1,
        };
        let mut model = CpuModel::new(cfg, 31).unwrap();
        let mut opt = AdamW::new(model.weights.len(), 0.005).unwrap();
        let before = model.weights.clone();
        let (_, grad) = model.loss_and_grad(&[1, 2], &[2, 3]).unwrap();
        let norm = opt.update(&mut model, &grad, 1.0).unwrap();
        assert!(norm.is_finite() && norm > 0.0);
        assert_eq!(opt.step, 1);
        assert_ne!(before, model.weights);
    }
}
