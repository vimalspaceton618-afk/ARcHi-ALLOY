//! Tiny TARS-like causal self-attention + top-k SwiGLU MoE language model.
//! Source semantic parity with ADA's Python TARS has NOT yet been established.
use crate::{error, graph::Tape, Result};
use serde::{Deserialize, Serialize};

/// Matches the current Python TARS NeuralConfig default. A configurable
/// weight remains a future parity-contract milestone.
pub const ROUTER_AUX_WEIGHT: f64 = 0.01;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub context: usize,
    pub width: usize,
    pub heads: usize,
    pub ff_width: usize,
    pub layers: usize,
    pub experts: usize,
    pub top_k: usize,
}
impl Default for ModelConfig {
    fn default() -> Self {
        Self { vocab_size: 256, context: 8, width: 8, heads: 2,
            ff_width: 12, layers: 1, experts: 4, top_k: 2 }
    }
}
impl ModelConfig {
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size < 2 || self.context < 2 || self.width == 0
            || self.heads == 0 || self.width % self.heads != 0
            || self.ff_width == 0 || self.layers == 0 || self.experts == 0
            || self.top_k == 0 || self.top_k > self.experts {
            return Err(error("Invalid TARS model dimensions or top-k"));
        }
        // Scalar-graph reference must never silently allocate production-scale models.
        if self.vocab_size > 512 || self.context > 32 || self.width > 32
            || self.ff_width > 128 || self.layers > 3 || self.experts > 16 {
            return Err(error("CPU oracle scale limit exceeded; use a reviewed GPU backend"));
        }
        Ok(())
    }
    pub fn parameter_count(&self) -> usize {
        (self.vocab_size + self.context) * self.width
            + self.layers * (4 * self.width * self.width
                + 3 * self.experts * self.width * self.ff_width
                + self.width * self.experts + 2 * self.width)
            + self.width
    }
    pub fn projected_131b_reference_count() -> u64 {
        let (v, seq, d, l, ff, experts) = (32768u64, 4096u64, 4096u64, 40u64, 16384u64, 16u64);
        (v + seq) * d + l * (4*d*d + 3*experts*d*ff + d*experts + 2*d) + d
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuModel {
    pub config: ModelConfig,
    pub weights: Vec<f64>,
}

#[derive(Clone, Copy)]
struct ExpertLayout { gate: usize, up: usize, down: usize }
#[derive(Clone)]
struct LayerLayout {
    norm1: usize, q: usize, k: usize, v: usize, o: usize,
    norm2: usize, router: usize, experts: Vec<ExpertLayout>,
}
struct Layout { token_embedding: usize, position_embedding: usize, layers: Vec<LayerLayout>, last_norm: usize, size: usize }

impl Layout {
    fn from_config(c: &ModelConfig) -> Self {
        let mut p = 0usize;
        fn alloc(cursor: &mut usize, size: usize) -> usize {
            let start = *cursor;
            *cursor += size;
            start
        }
        let token_embedding = alloc(&mut p, c.vocab_size * c.width);
        let position_embedding = alloc(&mut p, c.context * c.width);
        let mut layers = Vec::with_capacity(c.layers);
        for _ in 0..c.layers {
            let norm1 = alloc(&mut p, c.width);
            let q = alloc(&mut p, c.width * c.width);
            let k = alloc(&mut p, c.width * c.width);
            let v = alloc(&mut p, c.width * c.width);
            let o = alloc(&mut p, c.width * c.width);
            let norm2 = alloc(&mut p, c.width);
            let router = alloc(&mut p, c.width * c.experts);
            let mut experts = Vec::new();
            for _ in 0..c.experts {
                experts.push(ExpertLayout {
                    gate: alloc(&mut p, c.width * c.ff_width),
                    up: alloc(&mut p, c.width * c.ff_width),
                    down: alloc(&mut p, c.ff_width * c.width),
                });
            }
            layers.push(LayerLayout { norm1, q, k, v, o, norm2, router, experts });
        }
        let last_norm = alloc(&mut p, c.width);
        Self { token_embedding, position_embedding, layers, last_norm, size: p }
    }
}
#[derive(Clone, Copy)]
struct DeterministicRng(u64);
impl DeterministicRng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}
impl CpuModel {
    pub fn new(config: ModelConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let layout = Layout::from_config(&config);
        if layout.size != config.parameter_count() { return Err(error("Layout count mismatch")); }
        let mut rng = DeterministicRng(seed.max(1));
        let mut weights = (0..layout.size).map(|_| rng.next() * 0.05).collect::<Vec<_>>();
        for layer in &layout.layers {
            for j in 0..config.width {
                weights[layer.norm1 + j] = 1.0;
                weights[layer.norm2 + j] = 1.0;
            }
        }
        for j in 0..config.width { weights[layout.last_norm + j] = 1.0; }
        Ok(Self { config, weights })
    }
    pub fn validate(&self) -> Result<()> {
        self.config.validate()?;
        if self.weights.len() != self.config.parameter_count() || !self.weights.iter().all(|w| w.is_finite()) {
            return Err(error("Invalid model parameters or non-finite weight"));
        }
        Ok(())
    }
    pub fn loss_and_grad(&self, tokens: &[usize], targets: &[usize]) -> Result<(f64, Vec<f64>)> {
        self.loss_and_grad_masked(tokens, targets, &vec![true; tokens.len()])
    }
    /// Only active next-token targets contribute to cross-entropy. Masked positions
    /// remain in the causal context but contribute no direct target loss.
    pub fn loss_and_grad_masked(&self, tokens: &[usize], targets: &[usize], mask: &[bool]) -> Result<(f64, Vec<f64>)> {
        let (_, total, gradients, _) = self.compute_masked(tokens, targets, mask, true)?;
        Ok((total, gradients.expect("backward requested")))
    }

    /// Returns a per-parameter presence mask. Unselected experts have no
    /// gradient (None), unlike selected experts with a zero-valued gradient.
    pub fn loss_and_grad_masked_with_activity(
        &self, tokens: &[usize], targets: &[usize], mask: &[bool],
    ) -> Result<(f64, Vec<f64>, Vec<bool>)> {
        let (_, total, gradients, activity) = self.compute_masked(tokens, targets, mask, true)?;
        Ok((total, gradients.expect("backward requested"), activity))
    }

    /// (language, auxiliary, total) forward-only metrics, without backward.
    pub fn loss_components_masked(
        &self, tokens: &[usize], targets: &[usize], mask: &[bool],
    ) -> Result<(f64, f64, f64)> {
        let (lm, total, _, _) = self.compute_masked(tokens, targets, mask, false)?;
        Ok((lm, (total - lm) / ROUTER_AUX_WEIGHT, total))
    }

    fn compute_masked(
        &self, tokens: &[usize], targets: &[usize], mask: &[bool], backward: bool,
    ) -> Result<(f64, f64, Option<Vec<f64>>, Vec<bool>)> {
        self.validate()?;
        let c = &self.config;
        if tokens.len() != targets.len() || mask.len() != tokens.len()
            || !mask.iter().any(|&active| active)
            || tokens.is_empty() || tokens.len() > c.context
            || tokens.iter().chain(targets.iter()).any(|&id| id >= c.vocab_size) {
            return Err(error("Invalid token sequence, target or context length"));
        }
        let layout = Layout::from_config(c);
        let mut t = Tape::new();
        let w = self.weights.iter().map(|&value| t.leaf(value)).collect::<Vec<_>>();
        let mut activity = vec![true; w.len()];
        for layer in &layout.layers {
            for expert in &layer.experts {
                let n = c.width * c.ff_width;
                for j in expert.gate..expert.gate + n { activity[j] = false; }
                for j in expert.up..expert.up + n { activity[j] = false; }
                for j in expert.down..expert.down + n { activity[j] = false; }
            }
        }
        let mut auxiliary_sum = t.leaf(0.0);
        let mut hidden = Vec::new();
        for (position, &token) in tokens.iter().enumerate() {
            let mut state = Vec::new();
            for i in 0..c.width {
                state.push(t.add(w[layout.token_embedding + token * c.width + i],
                                 w[layout.position_embedding + position * c.width + i]));
            }
            hidden.push(state);
        }
        for layer in &layout.layers {
            let normed = hidden.iter().map(|row| rms_norm(&mut t, row, &w, layer.norm1)).collect::<Vec<_>>();
            let qs = normed.iter().map(|row| linear(&mut t, row, &w, layer.q, c.width)).collect::<Vec<_>>();
            let ks = normed.iter().map(|row| linear(&mut t, row, &w, layer.k, c.width)).collect::<Vec<_>>();
            let vs = normed.iter().map(|row| linear(&mut t, row, &w, layer.v, c.width)).collect::<Vec<_>>();
            let head_width = c.width / c.heads;
            let mut after_attention = Vec::new();
            for position in 0..tokens.len() {
                let mut concat = Vec::with_capacity(c.width);
                for head in 0..c.heads {
                    let offset = head * head_width;
                    let mut scores = Vec::new();
                    for key_row in ks.iter().take(position + 1) {
                        let mut dot = t.leaf(0.0);
                        for j in 0..head_width {
                            let pair = t.mul(qs[position][offset + j], key_row[offset + j]);
                            dot = t.add(dot, pair);
                        }
                        scores.push(t.scale(dot, 1.0 / (head_width as f64).sqrt()));
                    }
                    let probs = softmax(&mut t, &scores);
                    for j in 0..head_width {
                        let mut value = t.leaf(0.0);
                        for earlier in 0..=position {
                            let term = t.mul(probs[earlier], vs[earlier][offset + j]);
                            value = t.add(value, term);
                        }
                        concat.push(value);
                    }
                }
                let projected = linear(&mut t, &concat, &w, layer.o, c.width);
                let residual = hidden[position].iter().zip(projected.iter())
                    .map(|(&a, &b)| t.add(a, b)).collect::<Vec<_>>();
                after_attention.push(residual);
            }
            let mut next = Vec::new();
            let mut router_importance: Vec<Vec<usize>> = Vec::new();
            let mut router_load = vec![0usize; c.experts];
            for state in &after_attention {
                let normalized = rms_norm(&mut t, state, &w, layer.norm2);
                let logits = linear(&mut t, &normalized, &w, layer.router, c.experts);
                let probabilities = softmax(&mut t, &logits);
                let mut selected = (0..c.experts).collect::<Vec<_>>();
                selected.sort_by(|&a, &b| t.value(probabilities[b]).total_cmp(&t.value(probabilities[a])).then(a.cmp(&b)));
                selected.truncate(c.top_k);
                // Python TARS: softmax over all experts, then normalize the
                // selected scores. This preserves gradients for top_k > 1.
                let mut selected_sum = t.leaf(0.0);
                for &expert_idx in &selected {
                    selected_sum = t.add(selected_sum, probabilities[expert_idx]);
                    router_load[expert_idx] += 1;
                }
                let gates = selected.iter().map(|&i| t.div(probabilities[i], selected_sum))
                    .collect::<Vec<_>>();
                router_importance.push(probabilities);
                let mut combined = (0..c.width).map(|_| t.leaf(0.0)).collect::<Vec<_>>();
                for (slot, &expert_idx) in selected.iter().enumerate() {
                    let expert = layer.experts[expert_idx];
                    let n = c.width * c.ff_width;
                    for j in expert.gate..expert.gate + n { activity[j] = true; }
                    for j in expert.up..expert.up + n { activity[j] = true; }
                    for j in expert.down..expert.down + n { activity[j] = true; }
                    let gated = linear(&mut t, &normalized, &w, expert.gate, c.ff_width);
                    let up = linear(&mut t, &normalized, &w, expert.up, c.ff_width);
                    let mut middle = Vec::new();
                    for j in 0..c.ff_width {
                        let sig = t.sigmoid(gated[j]);
                        let silu = t.mul(gated[j], sig);
                        middle.push(t.mul(silu, up[j]));
                    }
                    let out = linear(&mut t, &middle, &w, expert.down, c.width);
                    for j in 0..c.width {
                        let weighted = t.mul(out[j], gates[slot]);
                        combined[j] = t.add(combined[j], weighted);
                    }
                }
                next.push(state.iter().zip(combined.iter())
                    .map(|(&a, &b)| t.add(a, b)).collect::<Vec<_>>());
            }
            // TARS: n_experts * sum(softmax(logits).mean(tokens) *
            // topk-onehot.mean(tokens, choices)); load is non-differentiable.
            let mut layer_aux = t.leaf(0.0);
            for (expert_idx, &selected_count) in router_load.iter().enumerate() {
                let mut importance_sum = t.leaf(0.0);
                for probabilities in &router_importance {
                    importance_sum = t.add(importance_sum, probabilities[expert_idx]);
                }
                let mean_importance = t.scale(importance_sum, 1.0 / router_importance.len() as f64);
                let load = selected_count as f64 / (router_importance.len() * c.top_k) as f64;
                let weighted = t.scale(mean_importance, load * c.experts as f64);
                layer_aux = t.add(layer_aux, weighted);
            }
            auxiliary_sum = t.add(auxiliary_sum, layer_aux);
            hidden = next;
        }
        let mut total_loss = t.leaf(0.0);
        for (position, state) in hidden.iter().enumerate() {
            if !mask[position] { continue; }
            let normalized = rms_norm(&mut t, state, &w, layout.last_norm);
            let mut logits = Vec::with_capacity(c.vocab_size);
            for token in 0..c.vocab_size {
                let mut score = t.leaf(0.0);
                for (j, &value) in normalized.iter().enumerate() {
                    let item = t.mul(value, w[layout.token_embedding + token * c.width + j]);
                    score = t.add(score, item);
                }
                logits.push(score);
            }
            let max = logits.iter().map(|&id| t.value(id)).fold(f64::NEG_INFINITY, f64::max);
            let mut denom = t.leaf(0.0);
            for &logit in &logits {
                let constant = t.leaf(max);
                let centered = t.sub(logit, constant); // log-sum-exp stabilization
                let exponential = t.exp(centered);
                denom = t.add(denom, exponential);
            }
            let log_denom = t.ln(denom);
            let offset = t.leaf(max);
            let lse = t.add(log_denom, offset);
            let ce = t.sub(lse, logits[targets[position]]);
            total_loss = t.add(total_loss, ce);
        }
        let active_targets = mask.iter().filter(|&&active| active).count();
        let avg = t.scale(total_loss, 1.0 / active_targets as f64);
        let mean_aux = t.scale(auxiliary_sum, 1.0 / c.layers as f64);
        let scaled_aux = t.scale(mean_aux, ROUTER_AUX_WEIGHT);
        let objective = t.add(avg, scaled_aux);
        let language = t.value(avg);
        let total = t.value(objective);
        if !language.is_finite() || !total.is_finite() {
            return Err(error("Non-finite training objective"));
        }
        let gradients = if backward {
            t.backward(objective);
            let gradients = w.iter().map(|&id| t.grad(id)).collect::<Vec<_>>();
            if !gradients.iter().all(|g| g.is_finite()) {
                return Err(error("Non-finite gradients"));
            }
            Some(gradients)
        } else {
            None
        };
        Ok((language, total, gradients, activity))
    }
    pub fn loss(&self, tokens: &[usize], targets: &[usize]) -> Result<f64> {
        Ok(self.loss_and_grad(tokens, targets)?.0)
    }
    pub fn loss_masked(&self, tokens: &[usize], targets: &[usize], mask: &[bool]) -> Result<f64> {
        // Evaluation deliberately excludes router auxiliary regularization.
        let (language, _, _, _) = self.compute_masked(tokens, targets, mask, false)?;
        Ok(language)
    }
}

fn linear(t: &mut Tape, x: &[usize], w: &[usize], start: usize, output: usize) -> Vec<usize> {
    let mut result = Vec::with_capacity(output);
    for column in 0..output {
        let mut sum = t.leaf(0.0);
        for (row, &input) in x.iter().enumerate() {
            let product = t.mul(input, w[start + row * output + column]);
            sum = t.add(sum, product);
        }
        result.push(sum);
    }
    result
}
fn rms_norm(t: &mut Tape, x: &[usize], w: &[usize], start: usize) -> Vec<usize> {
    let mut squared = t.leaf(0.0);
    for &item in x {
        let mul = t.mul(item, item);
        squared = t.add(squared, mul);
    }
    let mean = t.scale(squared, 1.0 / x.len() as f64);
    let eps = t.leaf(1e-6);
    let stabilized = t.add(mean, eps);
    let inverse = t.rsqrt(stabilized);
    x.iter().enumerate().map(|(j, &id)| {
        let norm = t.mul(id, inverse);
        t.mul(norm, w[start + j])
    }).collect()
}
fn softmax(t: &mut Tape, logits: &[usize]) -> Vec<usize> {
    let max = logits.iter().map(|&id| t.value(id)).fold(f64::NEG_INFINITY, f64::max);
    let mut exps = Vec::new();
    let mut sum = t.leaf(0.0);
    let constant = t.leaf(max);
    for &logit in logits {
        let centered = t.sub(logit, constant);
        let e = t.exp(centered);
        sum = t.add(sum, e);
        exps.push(e);
    }
    exps.into_iter().map(|e| t.div(e, sum)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parameter_count_matches_layout_and_reference() {
        let cfg = ModelConfig::default();
        assert_eq!(CpuModel::new(cfg.clone(), 42).unwrap().weights.len(), cfg.parameter_count());
        assert_eq!(ModelConfig::projected_131b_reference_count(), 131_687_321_600);
    }
    #[test]
    fn attention_moe_backward_is_finite() {
        let cfg = ModelConfig { vocab_size: 16, context: 3, width: 4, heads: 2, ff_width: 5,
            layers: 1, experts: 3, top_k: 2 };
        let model = CpuModel::new(cfg, 47).unwrap();
        let (loss, grad) = model.loss_and_grad(&[1, 2, 3], &[2, 3, 4]).unwrap();
        assert!(loss.is_finite() && loss > 0.0);
        assert_eq!(grad.len(), model.weights.len());
        assert!(grad.iter().any(|g| g.abs() > 1e-12));
    }
    #[test]
    fn masked_targets_do_not_change_loss_or_gradients() {
        let config = ModelConfig { vocab_size: 16, context: 3, width: 4, heads: 2,
            ff_width: 5, layers: 1, experts: 3, top_k: 2 };
        let model = CpuModel::new(config, 2026).unwrap();
        let (loss, grad) = model.loss_and_grad_masked(&[1, 2, 3], &[4, 5, 6], &[true, false, true]).unwrap();
        let (alternative, alt_grad) = model.loss_and_grad_masked(
            &[1, 2, 3], &[4, 15, 6], &[true, false, true]).unwrap();
        assert_eq!(loss, alternative);
        assert_eq!(grad, alt_grad);
        let unmasked = model.loss_and_grad(&[1, 2, 3], &[4, 5, 6]).unwrap();
        let all_true = model.loss_and_grad_masked(
            &[1, 2, 3], &[4, 5, 6], &[true, true, true]).unwrap();
        assert_eq!(unmasked, all_true);
        assert!(model.loss_and_grad_masked(&[1, 2, 3], &[4, 5, 6], &[false, false, false]).is_err());
        assert!(model.loss_and_grad_masked(&[1, 2, 3], &[4, 5, 6], &[true]).is_err());
    }
    #[test]
    fn invalid_configuration_rejected() {
        let mut c = ModelConfig::default();
        c.top_k = c.experts + 1;
        assert!(CpuModel::new(c, 1).is_err());
    }
}
