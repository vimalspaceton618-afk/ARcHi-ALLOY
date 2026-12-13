//! Burn 0.22.1 Flex reference implementation of the *real tiny TARS block*
//! with causal multi-head attention, RMSNorm, tied embeddings, top-K routed
//! SwiGLU experts, masked LM loss and differentiable router load-balancing.
//!
//! The same FP32 graph serves Flex and experimental multi-device workers.
//! Model weights are imported from the ALLOY source-ordered flat f64 fixture.
//! The tensor graph and its gradients are computed by Burn, not ALLOY's tape.

use alloy_core::{
    error,
    mesh::Fabric,
    model::{BatchObjective, CpuModel, ModelConfig, ROUTER_AUX_WEIGHT},
    Result,
};
use burn::tensor::{activation, Device, Tensor, TensorData};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct BurnTarsResult {
    pub device: &'static str,
    pub language_loss: f64,
    pub router_aux_loss: f64,
    pub total_loss: f64,
    pub gradients: Vec<f64>,
    pub present: Vec<bool>,
    pub logits: Vec<f64>,
    pub routes: Vec<Vec<Vec<usize>>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BurnTarsParity {
    pub device: &'static str,
    pub parameters: usize,
    pub configurations: usize,
    pub language_loss_abs: f64,
    pub router_loss_abs: f64,
    pub objective_abs: f64,
    pub gradient_max_abs: f64,
    pub gradient_relative_l2: f64,
    pub selected_expert_presence_equal: bool,
    pub passed: bool,
    pub optimizer_executed: bool,
}

#[derive(Clone)]
struct Expert {
    gate: usize,
    up: usize,
    down: usize,
}

#[derive(Clone)]
struct Block {
    norm1: usize,
    q: usize,
    k: usize,
    v: usize,
    o: usize,
    norm2: usize,
    router: usize,
    experts: Vec<Expert>,
}

struct SourceWeights {
    tensors: Vec<Tensor<2>>,
    lengths: Vec<usize>,
    token: usize,
    position: usize,
    blocks: Vec<Block>,
    final_norm: usize,
}

impl SourceWeights {
    fn create(model: &CpuModel, device: &Device) -> Result<Self> {
        model.validate()?;
        let c = &model.config;
        let mut cursor = 0;
        let mut tensors = Vec::new();
        let mut lengths = Vec::new();
        fn parameter(
            model: &CpuModel,
            device: &Device,
            cursor: &mut usize,
            tensors: &mut Vec<Tensor<2>>,
            lengths: &mut Vec<usize>,
            rows: usize,
            cols: usize,
        ) -> Result<usize> {
            let count = rows
                .checked_mul(cols)
                .ok_or_else(|| error("Burn parameter dimensions overflow"))?;
            let end = cursor
                .checked_add(count)
                .ok_or_else(|| error("Burn parameter offsets overflow"))?;
            if end > model.weights.len() {
                return Err(error("Truncated TARS flattened parameter layout"));
            }
            let id = tensors.len();
            let values: Vec<f32> = model.weights[*cursor..end]
                .iter()
                .map(|&value| value as f32)
                .collect();
            if !values.iter().all(|v| v.is_finite()) {
                return Err(error("Float32 cast produced non-finite weight"));
            }
            let weight = Tensor::<2>::from_data(TensorData::new(values, [rows, cols]), device)
                .require_grad();
            tensors.push(weight);
            lengths.push(count);
            *cursor = end;
            Ok(id)
        }
        macro_rules! p {
            ($rows:expr, $cols:expr) => {
                parameter(
                    model,
                    device,
                    &mut cursor,
                    &mut tensors,
                    &mut lengths,
                    $rows,
                    $cols,
                )?
            };
        }
        let token = p!(c.vocab_size, c.width);
        let position = p!(c.context, c.width);
        let mut blocks = Vec::new();
        for _ in 0..c.layers {
            let norm1 = p!(1, c.width);
            let q = p!(c.width, c.width);
            let k = p!(c.width, c.width);
            let v = p!(c.width, c.width);
            let o = p!(c.width, c.width);
            let norm2 = p!(1, c.width);
            let router = p!(c.width, c.experts);
            let mut experts = Vec::new();
            for _ in 0..c.experts {
                experts.push(Expert {
                    gate: p!(c.width, c.ff_width),
                    up: p!(c.width, c.ff_width),
                    down: p!(c.ff_width, c.width),
                });
            }
            blocks.push(Block {
                norm1,
                q,
                k,
                v,
                o,
                norm2,
                router,
                experts,
            });
        }
        let final_norm = p!(1, c.width);
        if cursor != model.weights.len() {
            return Err(error("Unexpected trailing TARS weights"));
        }
        Ok(Self {
            tensors,
            lengths,
            token,
            position,
            blocks,
            final_norm,
        })
    }

    fn get(&self, id: usize) -> Tensor<2> {
        self.tensors[id].clone()
    }

    fn flatten_grads(&self, grads: &burn::tensor::Gradients) -> Result<(Vec<f64>, Vec<bool>)> {
        let mut values = Vec::with_capacity(self.lengths.iter().sum());
        let mut presence = Vec::with_capacity(values.capacity());
        for (tensor, &count) in self.tensors.iter().zip(self.lengths.iter()) {
            if let Some(gradient) = tensor.grad(grads) {
                if gradient.device() != tensor.device() {
                    return Err(error("Burn gradient left its parameter device"));
                }
                let data = gradient
                    .to_data()
                    .try_to_vec::<f32>()
                    .map_err(|e| error(format!("Burn gradient extraction failed: {e}")))?;
                if data.len() != count {
                    return Err(error("Burn returned incorrect parameter gradient shape"));
                }
                for grad in data {
                    if !grad.is_finite() {
                        return Err(error("Burn returned non-finite gradient"));
                    }
                    values.push(f64::from(grad));
                    presence.push(true);
                }
            } else {
                values.extend(std::iter::repeat_n(0.0, count));
                presence.extend(std::iter::repeat_n(false, count));
            }
        }
        Ok((values, presence))
    }
}

fn tensor_value(tensor: &Tensor<2>) -> Result<f64> {
    let values = tensor
        .clone()
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| error(format!("Burn scalar extraction failed: {e}")))?;
    if values.len() != 1 {
        return Err(error("Expected [1,1] Burn scalar"));
    }
    Ok(f64::from(values[0]))
}

fn read_values(tensor: &Tensor<2>) -> Result<Vec<f64>> {
    Ok(tensor
        .clone()
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| error(format!("Burn tensor extraction failed: {e}")))?
        .into_iter()
        .map(f64::from)
        .collect())
}

fn rmsnorm(x: Tensor<2>, weights: &SourceWeights, id: usize) -> Tensor<2> {
    // Equivalent to Python TARS RMSNorm with eps=1e-6 for f32 input.
    let inverse = ((x.clone() * x.clone()).mean_dim(1) + 1.0e-6)
        .sqrt()
        .recip();
    x * inverse * weights.get(id)
}

fn linear(x: Tensor<2>, weights: &SourceWeights, id: usize) -> Tensor<2> {
    x.matmul(weights.get(id))
}

fn topk_indices(
    probabilities: &Tensor<2>,
    config: &ModelConfig,
    positions: usize,
) -> Result<Vec<Vec<usize>>> {
    let data = probabilities
        .clone()
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| error(format!("Burn router probability extraction failed: {e}")))?;
    if data.len() != positions * config.experts {
        return Err(error("Unexpected Burn MoE routing tensor shape"));
    }
    let mut picks = Vec::with_capacity(positions);
    for position in 0..positions {
        let mut candidates: Vec<usize> = (0..config.experts).collect();
        candidates.sort_by(|&left, &right| {
            let a = data[position * config.experts + left];
            let b = data[position * config.experts + right];
            b.total_cmp(&a).then(left.cmp(&right))
        });
        candidates.truncate(config.top_k);
        picks.push(candidates);
    }
    Ok(picks)
}

/// Compute a full tiny TARS forward/backward graph with Burn Flex f32.
/// No production training step is committed and no checkpoint is modified.
pub fn forward_backward(
    model: &CpuModel,
    input: &[usize],
    targets: &[usize],
    loss_mask: &[bool],
) -> Result<BurnTarsResult> {
    execute(
        model,
        input,
        targets,
        loss_mask,
        Device::flex(),
        "burn-flex-cpu-f32",
        None,
    )
}

pub(crate) fn execute(
    model: &CpuModel,
    input: &[usize],
    targets: &[usize],
    loss_mask: &[bool],
    device: Device,
    label: &'static str,
    batch: Option<&BatchObjective>,
) -> Result<BurnTarsResult> {
    model.validate()?;
    let c = &model.config;
    let n = input.len();
    if n == 0
        || n > c.context
        || n != targets.len()
        || n != loss_mask.len()
        || (batch.is_none() && !loss_mask.iter().any(|&enabled| enabled))
        || input
            .iter()
            .chain(targets.iter())
            .any(|&id| id >= c.vocab_size)
    {
        return Err(error("Invalid tiny TARS Burn tokens, targets or mask"));
    }
    let device = device.autodiff();
    let parameters = SourceWeights::create(model, &device)?;
    let mut rows = Vec::with_capacity(n);
    for (position, &token_id) in input.iter().enumerate() {
        let embedding = parameters
            .get(parameters.token)
            .slice([token_id..token_id + 1, 0..c.width]);
        let position_embedding = parameters
            .get(parameters.position)
            .slice([position..position + 1, 0..c.width]);
        rows.push(embedding + position_embedding);
    }
    let mut hidden = Tensor::cat(rows, 0);
    let mut routes = Vec::with_capacity(c.layers);
    let mut auxiliary_layers = Vec::with_capacity(c.layers);
    for block in &parameters.blocks {
        let normalized = rmsnorm(hidden.clone(), &parameters, block.norm1);
        let q = linear(normalized.clone(), &parameters, block.q);
        let k = linear(normalized.clone(), &parameters, block.k);
        let v = linear(normalized, &parameters, block.v);
        let head_width = c.width / c.heads;
        let mut head_outputs = Vec::with_capacity(c.heads);
        for h in 0..c.heads {
            let offset = h * head_width;
            let qh = q.clone().slice([0..n, offset..offset + head_width]);
            let kh = k.clone().slice([0..n, offset..offset + head_width]);
            let vh = v.clone().slice([0..n, offset..offset + head_width]);
            let mut causal = vec![0.0f32; n * n];
            for row in 0..n {
                for col in row + 1..n {
                    causal[row * n + col] = -1.0e9;
                }
            }
            let bias = Tensor::<2>::from_data(TensorData::new(causal, [n, n]), &device);
            let scores = qh.matmul(kh.transpose()) / (head_width as f32).sqrt();
            let probabilities = activation::softmax(scores + bias, 1);
            head_outputs.push(probabilities.matmul(vh));
        }
        let attended = linear(Tensor::cat(head_outputs, 1), &parameters, block.o);
        hidden = hidden + attended;

        let normed = rmsnorm(hidden.clone(), &parameters, block.norm2);
        let probs = activation::softmax(linear(normed.clone(), &parameters, block.router), 1);
        let selected = topk_indices(&probs, c, n)?;
        let mut counts = vec![0usize; c.experts];
        let mut new_rows = Vec::with_capacity(n);
        for (position, chosen) in selected.iter().enumerate() {
            let row = normed.clone().slice([position..position + 1, 0..c.width]);
            let mut selected_sum = Tensor::<2>::zeros([1, 1], &device);
            for &expert_id in chosen {
                counts[expert_id] += 1;
                selected_sum = selected_sum
                    + probs
                        .clone()
                        .slice([position..position + 1, expert_id..expert_id + 1]);
            }
            let mut output = Tensor::<2>::zeros([1, c.width], &device);
            for &expert_id in chosen {
                let expert = &block.experts[expert_id];
                let score = probs
                    .clone()
                    .slice([position..position + 1, expert_id..expert_id + 1])
                    / selected_sum.clone();
                let gate = activation::silu(linear(row.clone(), &parameters, expert.gate));
                let up = linear(row.clone(), &parameters, expert.up);
                let result = linear(gate * up, &parameters, expert.down);
                output = output + result * score;
            }
            new_rows.push(output);
        }
        hidden = hidden + Tensor::cat(new_rows, 0);
        let importance = probs.sum_dim(0) / batch.map_or(n, BatchObjective::positions) as f32;
        let mut layer_aux = Tensor::<2>::zeros([1, 1], &device);
        for (expert_id, &count) in counts.iter().enumerate() {
            let mean_load = batch.map_or_else(
                || count as f32 / (n * c.top_k) as f32,
                |b| b.load(routes.len(), expert_id) as f32,
            );
            layer_aux = layer_aux
                + importance.clone().slice([0..1, expert_id..expert_id + 1])
                    * (c.experts as f32 * mean_load);
        }
        routes.push(selected);
        auxiliary_layers.push(layer_aux);
    }
    let normalized = rmsnorm(hidden, &parameters, parameters.final_norm);
    let logits = normalized.matmul(parameters.get(parameters.token).transpose());
    if logits.device() != device {
        return Err(error("TARS logits were computed on an unexpected device"));
    }
    let logits_data = read_values(&logits)?;
    let log_probs = activation::log_softmax(logits, 1);
    let mut lm = Tensor::<2>::zeros([1, 1], &device);
    let mut active_count = 0;
    for (position, (&target_id, &active)) in targets.iter().zip(loss_mask).enumerate() {
        if active {
            lm = lm
                - log_probs
                    .clone()
                    .slice([position..position + 1, target_id..target_id + 1]);
            active_count += 1;
        }
    }
    if active_count == 0 {
        // Keep present zero gradients distinct from absent expert gradients.
        lm = log_probs.sum_dim(0).sum_dim(1) * 0.0;
    }
    let lm = lm / batch.map_or(active_count, BatchObjective::supervised) as f32;
    let mut aux = Tensor::<2>::zeros([1, 1], &device);
    for layer_aux in auxiliary_layers {
        aux = aux + layer_aux;
    }
    aux = aux / c.layers as f32;
    let total = lm.clone() + aux.clone() * ROUTER_AUX_WEIGHT as f32;
    let language_loss = tensor_value(&lm)?;
    let router_aux_loss = tensor_value(&aux)?;
    let total_loss = tensor_value(&total)?;
    if !language_loss.is_finite() || !router_aux_loss.is_finite() || !total_loss.is_finite() {
        return Err(error("Non-finite Burn TARS objective"));
    }
    let grads = total.sum().backward();
    let (gradients, present) = parameters.flatten_grads(&grads)?;
    Ok(BurnTarsResult {
        device: label,
        language_loss,
        router_aux_loss,
        total_loss,
        gradients,
        present,
        logits: logits_data,
        routes,
    })
}

/// Compare Burn's independent model graph with ALLOY's audited f64 TARS oracle.
pub fn parity(
    model: &CpuModel,
    input: &[usize],
    target: &[usize],
    mask: &[bool],
) -> Result<BurnTarsParity> {
    let burn = forward_backward(model, input, target, mask)?;
    let (reference_lm, reference_aux, reference_total) =
        model.loss_components_masked(input, target, mask)?;
    let (_, expected_gradients, expected_present) =
        model.loss_and_grad_masked_with_activity(input, target, mask)?;
    if burn.gradients.len() != expected_gradients.len() {
        return Err(error("Burn and reference gradient lengths differ"));
    }
    let mut sum_squared = 0.0;
    let mut ref_squared = 0.0;
    let mut max_abs = 0.0f64;
    for (&actual, &expected) in burn.gradients.iter().zip(expected_gradients.iter()) {
        max_abs = max_abs.max((actual - expected).abs());
        sum_squared += (actual - expected).powi(2);
        ref_squared += expected.powi(2);
    }
    let relative_l2 = (sum_squared / ref_squared.max(1e-30)).sqrt();
    let exact_presence = burn.present == expected_present;
    let language_diff = (burn.language_loss - reference_lm).abs();
    let router_diff = (burn.router_aux_loss - reference_aux).abs();
    let objective_diff = (burn.total_loss - reference_total).abs();
    let passed = language_diff <= 3e-3
        && router_diff <= 3e-3
        && objective_diff <= 3e-3
        && max_abs <= 3e-3
        && relative_l2 <= 2e-2
        && exact_presence;
    Ok(BurnTarsParity {
        device: burn.device,
        parameters: model.weights.len(),
        configurations: 1,
        language_loss_abs: language_diff,
        router_loss_abs: router_diff,
        objective_abs: objective_diff,
        gradient_max_abs: max_abs,
        gradient_relative_l2: relative_l2,
        selected_expert_presence_equal: exact_presence,
        passed,
        optimizer_executed: false,
    })
}

/// Replay every Python step from the initial weights, without teacher forcing.
/// The exact two-expert tie is a fixture, not a general PyTorch ordering rule.
#[derive(Debug, Clone, Default, Serialize)]
pub struct PythonBurnParity {
    pub checked_cases: usize,
    pub checked_steps: usize,
    pub max_logit_abs: f64,
    pub max_language_loss_abs: f64,
    pub max_router_aux_loss_abs: f64,
    pub max_total_loss_abs: f64,
    pub max_gradient_abs: f64,
    pub max_gradient_relative_l2: f64,
    pub max_norm_abs: f64,
    pub max_weight_abs: f64,
    pub max_first_abs: f64,
    pub max_second_abs: f64,
    pub all_expert_presence_match: bool,
    pub all_clocks_match: bool,
    pub all_routes_match: bool,
    pub passed: bool,
    pub device: &'static str,
    pub optimizer: &'static str,
    pub ordinal: usize,
    pub hardware: Option<String>,
}

#[derive(serde::Deserialize)]
struct PythonTraceCase {
    name: String,
    config: ModelConfig,
    weights: Vec<f64>,
    steps: Vec<PythonStep>,
}

#[derive(serde::Deserialize)]
struct PythonStep {
    routes: Vec<Vec<Vec<usize>>>,
    logits: Vec<f64>,
    gradient_norm: f64,
    after_adamw: Vec<f64>,
    first: Vec<f64>,
    second: Vec<f64>,
    individual_steps: Vec<u64>,
    input: Vec<usize>,
    target: Vec<usize>,
    mask: Vec<bool>,
    language_loss: f64,
    router_aux_loss: f64,
    total_loss: f64,
    gradients: Vec<f64>,
    present: Vec<bool>,
}

pub(crate) fn max_error(actual: &[f64], expected: &[f64]) -> Result<f64> {
    if actual.len() != expected.len() || actual.is_empty() {
        return Err(error("Python trace tensor shape mismatch"));
    }
    actual
        .iter()
        .zip(expected)
        .try_fold(0.0_f64, |max, (a, b)| {
            let delta = (a - b).abs();
            if !delta.is_finite() {
                return Err(error("Non-finite Python parity delta"));
            }
            Ok(max.max(delta))
        })
}

pub fn check_python_fixture(fixture: serde_json::Value) -> Result<PythonBurnParity> {
    check_python_fixture_on(fixture, Fabric::Flex, 0)
}

/// Replay the same reference and optimizer on one explicitly selected device.
pub fn check_python_fixture_on(
    fixture: serde_json::Value,
    fabric: Fabric,
    ordinal: usize,
) -> Result<PythonBurnParity> {
    let probe = crate::parallel::probe(fabric, ordinal)?;
    if fabric != Fabric::Flex
        && fixture["source_sha256"]
            != "b67e694b40072ee3707545e4cb8df7f2580e416dbc7ce4c66ea8d984e599913a"
    {
        return Err(error("GPU comparison requires the pinned TARS fixture"));
    }
    if fixture["reference"] != "Python TARS tars.neural.TarsSparseTransformer" {
        return Err(error("Unrecognized Python TARS reference source"));
    }
    let cases: Vec<PythonTraceCase> = serde_json::from_value(fixture["cases"].clone())?;
    let mut report = PythonBurnParity {
        all_expert_presence_match: true,
        all_clocks_match: true,
        all_routes_match: true,
        device: probe.label,
        ordinal,
        hardware: probe.hardware.map(|(identity, _)| identity),
        optimizer: "tensor-adamw-f32",
        ..Default::default()
    };
    let mut names = std::collections::BTreeSet::new();
    for case in cases {
        if !names.insert(case.name.clone()) || case.steps.len() < 2 {
            return Err(error("Expected distinct multi-step Python cases"));
        }
        let mut model = CpuModel {
            config: case.config,
            weights: case.weights,
        };
        for w in &mut model.weights {
            *w = f64::from(*w as f32);
        }
        let mut opt = alloy_core::optim::AdamW::new(model.weights.len(), 0.005)?;
        for step in case.steps {
            let result = execute(
                &model,
                &step.input,
                &step.target,
                &step.mask,
                probe.device.clone(),
                probe.label,
                None,
            )
            .map_err(|e| {
                error(format!(
                    "Python parity {} step {}: {e}",
                    case.name,
                    opt.step + 1
                ))
            })?;
            report.max_logit_abs = report
                .max_logit_abs
                .max(max_error(&result.logits, &step.logits)?);
            report.max_gradient_abs = report
                .max_gradient_abs
                .max(max_error(&result.gradients, &step.gradients)?);
            let delta = result
                .gradients
                .iter()
                .zip(&step.gradients)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>();
            let reference = step.gradients.iter().map(|x| x * x).sum::<f64>();
            let relative = (delta / reference.max(1e-30)).sqrt();
            if !relative.is_finite() {
                return Err(error("Non-finite gradient relative error"));
            }
            report.max_gradient_relative_l2 = report.max_gradient_relative_l2.max(relative);
            report.max_language_loss_abs = report
                .max_language_loss_abs
                .max((result.language_loss - step.language_loss).abs());
            report.max_router_aux_loss_abs = report
                .max_router_aux_loss_abs
                .max((result.router_aux_loss - step.router_aux_loss).abs());
            report.max_total_loss_abs = report
                .max_total_loss_abs
                .max((result.total_loss - step.total_loss).abs());
            report.all_expert_presence_match &= result.present == step.present;
            let norm = super::burn_adamw::update_on(
                &mut model,
                &mut opt,
                &result.gradients,
                &result.present,
                probe.device.clone(),
            )?;
            report.max_norm_abs = report.max_norm_abs.max((norm - step.gradient_norm).abs());
            report.max_weight_abs = report
                .max_weight_abs
                .max(max_error(&model.weights, &step.after_adamw)?);
            report.max_first_abs = report
                .max_first_abs
                .max(max_error(&opt.first, &step.first)?);
            report.max_second_abs = report
                .max_second_abs
                .max(max_error(&opt.second, &step.second)?);
            report.all_routes_match &= result.routes == step.routes;
            report.all_clocks_match &= opt.individual_steps == step.individual_steps;
            report.checked_steps += 1;
        }
        report.checked_cases += 1;
    }
    if fabric != Fabric::Flex
        && (!names.contains("tars_native_labels")
            || !names.contains("ada_token_256")
            || report.checked_steps < 21)
    {
        return Err(error("GPU comparison requires both label objectives"));
    }
    report.passed = [
        "gate0_top2",
        "top1_sparse",
        "two_expert_boundary_tie",
        "all_experts_two_layers",
    ]
    .iter()
    .all(|&n| names.contains(n))
        && report.max_logit_abs <= 1e-4
        && report.max_language_loss_abs <= 3e-3
        && report.max_router_aux_loss_abs <= 3e-3
        && report.max_total_loss_abs <= 3e-3
        && report.max_gradient_abs <= 5e-4
        && report.max_gradient_relative_l2 <= 5e-3
        && report.max_norm_abs <= 5e-4
        && report.max_weight_abs <= 5e-5
        && report.max_first_abs <= 5e-5
        && report.max_second_abs <= 5e-7
        && report.all_expert_presence_match
        && report.all_routes_match
        && report.all_clocks_match;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(cfg: ModelConfig, input: &[usize], mask: &[bool]) {
        let m = CpuModel::new(cfg, 71).unwrap();
        let targets: Vec<usize> = input
            .iter()
            .map(|&x| (x + 1) % m.config.vocab_size)
            .collect();
        let result = parity(&m, input, &targets, mask).unwrap();
        assert!(result.passed, "Burn TARS f32 mismatch: {result:?}");
    }

    #[test]
    fn tars_top2_moe_causal_multihead_parity() {
        check(
            ModelConfig {
                vocab_size: 16,
                context: 3,
                width: 8,
                heads: 2,
                ff_width: 8,
                layers: 1,
                experts: 3,
                top_k: 2,
            },
            &[1, 6, 3],
            &[true, false, true],
        );
    }

    #[test]
    fn tars_top1_sparse_expert_activity_parity() {
        check(
            ModelConfig {
                vocab_size: 16,
                context: 3,
                width: 8,
                heads: 2,
                ff_width: 8,
                layers: 1,
                experts: 4,
                top_k: 1,
            },
            &[1, 3, 5],
            &[true, true, true],
        );
    }

    #[test]
    fn tars_two_layers_all_experts_parity() {
        check(
            ModelConfig {
                vocab_size: 16,
                context: 3,
                width: 8,
                heads: 2,
                ff_width: 8,
                layers: 2,
                experts: 3,
                top_k: 3,
            },
            &[1, 6],
            &[true, false],
        );
    }

    #[test]
    fn empty_mask_rejected_before_burn_execution() {
        let m = CpuModel::new(
            ModelConfig {
                vocab_size: 16,
                context: 3,
                width: 8,
                heads: 2,
                ff_width: 8,
                layers: 1,
                experts: 3,
                top_k: 2,
            },
            33,
        )
        .unwrap();
        assert!(forward_backward(&m, &[1, 2], &[2, 3], &[false, false]).is_err());
    }
}
