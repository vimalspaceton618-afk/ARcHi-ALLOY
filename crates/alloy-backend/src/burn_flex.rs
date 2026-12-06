//! Burn 0.22.1 Flex CPU autodiff probe, separate from TARS model training.
//! Future CUDA/ROCm backends must pass this numerical gate independently.

use super::BurnProbeResult;
use alloy_core::{error, graph::Tape, Result};
use burn::tensor::{Device, Tensor};

pub fn check() -> Result<BurnProbeResult> {
    let device = Device::flex().autodiff();
    let x = Tensor::<1>::from_floats([2.0_f32, 3.0_f32], &device).require_grad();
    let loss = (x.clone() * x.clone()).sum();
    let grads = loss.backward();
    let dx = x
        .grad(&grads)
        .ok_or_else(|| error("Burn Flex did not return gradients"))?;
    let actual = dx
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| error(format!("Burn Flex gradient extraction failed: {e}")))?;
    if actual.len() != 2 {
        return Err(error("Burn Flex output shape changed"));
    }

    // Compare the same reverse-mode objective in the independent ALLOY tape.
    let mut tape = Tape::new();
    let a = tape.leaf(2.0);
    let b = tape.leaf(3.0);
    let aa = tape.mul(a, a);
    let bb = tape.mul(b, b);
    let result = tape.add(aa, bb);
    tape.backward(result);
    let expected = [tape.grad(a), tape.grad(b)];
    let error = actual
        .iter()
        .zip(expected)
        .map(|(&value, reference)| (f64::from(value) - reference).abs())
        .fold(0.0_f64, f64::max);
    if !error.is_finite() || error > 1e-5 {
        return Err(crate::error(format!(
            "Burn Flex autodiff gradient mismatch: {error}"
        )));
    }
    Ok(BurnProbeResult {
        backend: "burn-flex",
        device: "cpu",
        autodiff: true,
        gradient_max_absolute_error: error,
        tensor_training_ready: true,
        tars_training_ready: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn burn_flex_autodiff_matches_independent_cpu_tape() {
        let probe = check().unwrap();
        assert!(probe.autodiff);
        assert!(probe.tensor_training_ready);
        assert!(!probe.tars_training_ready);
        assert!(probe.gradient_max_absolute_error <= 1e-5);
    }
}
