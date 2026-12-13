//! Sparse AdamW on Burn Flex CPU. The coordinator stages an entire step before
//! committing it. Only active entries enter the tensors, so idle experts keep
//! their exact weights, moments and clocks even when momentum is nonzero.
use alloy_core::{error, model::CpuModel, optim::AdamW, Result};
use burn::tensor::{Device, Tensor, TensorData};

fn read(t: Tensor<1>) -> Result<Vec<f32>> {
    t.to_data()
        .try_to_vec::<f32>()
        .map_err(|e| error(format!("AdamW tensor read failed: {e}")))
}

fn close(actual: f64, expected: f64, floor: f64) -> bool {
    actual.is_finite()
        && expected.is_finite()
        && (actual - expected).abs() <= floor + 2e-5 * expected.abs()
}

// Keep the FP32 reduction depth bounded. A long flat sum loses small
// squared gradients after large entries, perturbing every clipped moment.
fn gradient_norm(gradients: Tensor<1>) -> Result<f32> {
    let mut squares = gradients.clone() * gradients;
    let [mut length] = squares.dims();
    while length > 32 {
        let rows = length.div_ceil(32);
        let padding = rows * 32 - length;
        if padding != 0 {
            let zeros = Tensor::<1>::zeros([padding], &squares.device());
            squares = Tensor::cat(vec![squares, zeros], 0);
        }
        squares = squares.reshape([rows, 32]).sum_dim(1).reshape([rows]);
        length = rows;
    }
    Ok(read(squares.sum().sqrt())?[0])
}

/// Compare the two optimizers on identical gradients, independently of
/// the graph parity check. The scalar result is never copied into the update.
pub(crate) fn update(
    model: &mut CpuModel,
    opt: &mut AdamW,
    gradients: &[f64],
    present: &[bool],
) -> Result<f64> {
    update_on(model, opt, gradients, present, Device::flex())
}

pub(crate) fn update_on(
    model: &mut CpuModel,
    opt: &mut AdamW,
    gradients: &[f64],
    present: &[bool],
    device: Device,
) -> Result<f64> {
    let mut reference = model.clone();
    let mut expected = opt.clone();
    let expected_norm = expected.update_with_activity(&mut reference, gradients, present, 1.0)?;
    let ids: Vec<_> = present
        .iter()
        .enumerate()
        .filter_map(|(i, &on)| on.then_some(i))
        .collect();
    if ids.is_empty() || opt.individual_steps.len() != gradients.len() {
        return Err(error(
            "Tensor AdamW requires activity and complete per-weight clocks",
        ));
    }
    let tensor =
        |values: Vec<f32>| Tensor::<1>::from_data(TensorData::new(values, [ids.len()]), &device);
    let gather = |xs: &[f64]| tensor(ids.iter().map(|&i| xs[i] as f32).collect());
    let correction = |beta: f64| {
        tensor(
            ids.iter()
                .map(|&i| (1.0 - beta.powf((opt.individual_steps[i] + 1) as f64)) as f32)
                .collect(),
        )
    };
    let g = gather(gradients);
    let norm = gradient_norm(g.clone())?;
    if !close(norm.into(), expected_norm, 1e-7) {
        return Err(error("Tensor AdamW gradient norm disagrees with FP64"));
    }
    let g = g * (1.0 / norm.max(1.0));
    let m = gather(&opt.first) * opt.beta1 as f32 + g.clone() * (1.0 - opt.beta1) as f32;
    let v = gather(&opt.second) * opt.beta2 as f32 + (g.clone() * g) * (1.0 - opt.beta2) as f32;
    let m_hat = m.clone() / correction(opt.beta1);
    let v_hat = v.clone() / correction(opt.beta2);
    let w = gather(&model.weights) * (1.0 - opt.lr * opt.weight_decay) as f32
        - m_hat * opt.lr as f32 / (v_hat.sqrt() + opt.eps as f32);
    if w.device() != device || m.device() != device || v.device() != device {
        return Err(error("AdamW output left the optimizer device"));
    }
    let (weights, first, second) = (read(w)?, read(m)?, read(v)?);
    for (j, &i) in ids.iter().enumerate() {
        if !close(weights[j].into(), reference.weights[i], 2e-6)
            || !close(first[j].into(), expected.first[i], 2e-8)
            || !close(second[j].into(), expected.second[i], 2e-10)
        {
            return Err(error(format!(
                "Tensor AdamW disagrees with FP64 at parameter {i}, step {}, \
                 norm delta {:.3e}, weight delta {:.3e}, m delta {:.3e}, v delta {:.3e}",
                opt.step + 1,
                f64::from(norm) - expected_norm,
                f64::from(weights[j]) - reference.weights[i],
                f64::from(first[j]) - expected.first[i],
                f64::from(second[j]) - expected.second[i]
            )));
        }
    }
    for (j, &i) in ids.iter().enumerate() {
        model.weights[i] = weights[j].into();
        opt.first[i] = first[j].into();
        opt.second[i] = second[j].into();
        opt.individual_steps[i] += 1;
    }
    opt.step += 1;
    Ok(norm.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_core::model::ModelConfig;

    #[test]
    fn gradient_norm_retains_small_terms_after_a_large_component() {
        let mut values = vec![0.0002_f32; 4099];
        values[0] = 1.0;
        let expected = (1.0_f64 + 4098.0 * f64::from(values[1]).powi(2)).sqrt();
        let data = TensorData::new(values, [4099]);
        let tensor = Tensor::<1>::from_data(data, &Device::flex());
        let norm = gradient_norm(tensor).unwrap();
        assert!((f64::from(norm) - expected).abs() < 1e-6);
    }

    #[test]
    fn clips_only_present_gradients_and_preserves_idle_momentum_until_reactivation() {
        let mut model = CpuModel::new(
            ModelConfig {
                vocab_size: 8,
                context: 2,
                width: 4,
                heads: 1,
                ff_width: 4,
                layers: 1,
                experts: 2,
                top_k: 1,
            },
            9,
        )
        .unwrap();
        let n = model.weights.len();
        let mut opt = AdamW::new(n, 0.005).unwrap();
        let mut gradients = vec![99.; n];
        gradients[..2].copy_from_slice(&[3., 4.]);
        let mut active = vec![false; n];
        active[..2].fill(true);
        assert_eq!(
            update(&mut model, &mut opt, &gradients, &active).unwrap(),
            5.
        );
        assert!((opt.first[0] - 0.06).abs() < 1e-7);
        let idle = (model.weights[0], opt.first[0], opt.second[0]);
        active[0] = false;
        gradients[1] = 0.;
        assert_eq!(
            update(&mut model, &mut opt, &gradients, &active).unwrap(),
            0.
        );
        assert_eq!(idle, (model.weights[0], opt.first[0], opt.second[0]));
        active[0] = true;
        update(&mut model, &mut opt, &gradients, &active).unwrap();
        assert_eq!(&opt.individual_steps[..3], &[2, 3, 0]);
        assert_eq!(opt.step, 3);
    }
}
