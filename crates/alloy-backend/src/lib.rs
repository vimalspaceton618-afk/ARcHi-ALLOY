//! ALLOY training backend contract. CPU oracle is the only backend currently
//! authorized to update model weights. Burn Flex is a CPU autodiff *probe*,
//! NOT a drop-in replacement for TARS or a CUDA/ROCm training implementation.
//!
//! This crate avoids device "auto" choices: no CUDA/ROCm fallback to CPU is
//! permitted, and GPU availability is never inferred from a crate feature.

use alloy_core::{checkpoint::TrainingState, data::Sequence, error, Result};
use serde::Serialize;

#[cfg(feature = "burn-flex")]
mod burn_flex;

#[cfg(feature = "burn-flex")]
pub mod burn_tars;

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct BackendCapability {
    pub name: &'static str,
    pub device: &'static str,
    pub training: bool,
    pub probe: bool,
    pub precision: &'static str,
    pub evidence: &'static str,
}

/// Truthful capability inventory. The Burn CPU probe does not implement
/// TARS training and must not be presented as a training backend.
pub fn capabilities() -> Vec<BackendCapability> {
    vec![
        BackendCapability {
            name: "cpu-oracle",
            device: "cpu",
            training: true,
            probe: false,
            precision: "f64",
            evidence: "TARS source loss/gradient/AdamW parity for frozen tiny CPU cases",
        },
        BackendCapability {
            name: "burn-flex",
            device: "cpu",
            training: false,
            probe: cfg!(feature = "burn-flex"),
            precision: "f32",
            evidence: "Opt-in tensor/autograd numerical probe only",
        },
        BackendCapability {
            name: "cuda",
            device: "nvidia-gpu",
            training: false,
            probe: false,
            precision: "unverified",
            evidence: "No CUDA training, kernels or GPU validation",
        },
        BackendCapability {
            name: "rocm",
            device: "amd-gpu",
            training: false,
            probe: false,
            precision: "unverified",
            evidence: "No ROCm training, kernels or GPU validation",
        },
    ]
}

#[derive(Clone, Debug, Serialize)]
pub struct StepReport {
    pub backend: &'static str,
    pub objective: f64,
    pub gradient_norm: f64,
    pub active_parameters: usize,
    pub optimizer_step: u64,
}

/// A backend handles precisely one optimizer step; data cursor advancement,
/// release governance and checkpoint publication are exclusively the
/// coordinator's responsibility and must occur only *after* success.
pub trait TrainBackend {
    fn name(&self) -> &'static str;
    fn train_step(&self, state: &mut TrainingState, batch: &Sequence) -> Result<StepReport>;
}

#[derive(Clone, Copy, Debug)]
pub struct CpuOracle;

impl TrainBackend for CpuOracle {
    fn name(&self) -> &'static str {
        "cpu-oracle"
    }

    fn train_step(&self, state: &mut TrainingState, batch: &Sequence) -> Result<StepReport> {
        state.validate()?;
        let next = state
            .processed_sequences
            .checked_add(1)
            .ok_or_else(|| error("Training cursor overflow"))?;
        let (objective, gradients, present) = state.model.loss_and_grad_masked_with_activity(
            &batch.input,
            &batch.target,
            &batch.loss_mask,
        )?;
        let active_parameters = present.iter().filter(|&&value| value).count();
        let gradient_norm =
            state
                .optimizer
                .update_with_activity(&mut state.model, &gradients, &present, 1.0)?;
        state.processed_sequences = next;
        state.validate()?;
        Ok(StepReport {
            backend: self.name(),
            objective,
            gradient_norm,
            active_parameters,
            optimizer_step: state.optimizer.step,
        })
    }
}

/// No automatic fallback. Requests for a backend without a verified TARS
/// training implementation are rejected *before* training starts.
pub fn select_training_backend(name: &str) -> Result<CpuOracle> {
    match name {
        "cpu-oracle" => Ok(CpuOracle),
        "burn-flex" => Err(error(
            "Burn Flex supports a gradient probe only; TARS training parity not implemented",
        )),
        "cuda" => Err(error(
            "CUDA training backend is unavailable; no GPU kernels or parity verified",
        )),
        "rocm" => Err(error(
            "ROCm training backend is unavailable; no GPU kernels or parity verified",
        )),
        _ => Err(error(
            "Unknown ALLOY training backend (explicit selection required)",
        )),
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct BurnProbeResult {
    pub backend: &'static str,
    pub device: &'static str,
    pub autodiff: bool,
    pub gradient_max_absolute_error: f64,
    pub tensor_training_ready: bool,
    pub tars_training_ready: bool,
}

#[cfg(feature = "burn-flex")]
pub fn burn_flex_probe() -> Result<BurnProbeResult> {
    burn_flex::check()
}

#[cfg(not(feature = "burn-flex"))]
pub fn burn_flex_probe() -> Result<BurnProbeResult> {
    Err(error(
        "Burn Flex probe disabled; build with --features burn-flex",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_core::{
        model::{CpuModel, ModelConfig},
        optim::AdamW,
    };

    fn state() -> TrainingState {
        let config = ModelConfig {
            vocab_size: 16,
            context: 3,
            width: 8,
            heads: 2,
            ff_width: 8,
            layers: 1,
            experts: 3,
            top_k: 1,
        };
        let model = CpuModel::new(config, 41).unwrap();
        TrainingState {
            optimizer: AdamW::new(model.weights.len(), 0.005).unwrap(),
            model,
            processed_sequences: 0,
            training_source_sha256: "0".repeat(64),
            release_manifest_sha256: None,
            tokenizer_sha256: None,
            export_manifest_sha256: None,
            native_cursor: None,
            training_backend: None,
        }
    }

    #[test]
    fn unsupported_requests_fail_closed() {
        for request in ["burn-flex", "cuda", "rocm", "auto", "wgpu", ""] {
            assert!(select_training_backend(request).is_err(), "{request}");
        }
        assert!(select_training_backend("cpu-oracle").is_ok());
        let capabilities = capabilities();
        assert_eq!(capabilities.iter().filter(|b| b.training).count(), 1);
        assert!(!capabilities.iter().any(|b| b.name == "cuda" && b.probe));
    }

    #[test]
    fn cpu_backend_agrees_with_direct_reference_and_advances_one_step() {
        let initial = state();
        let batch = Sequence {
            input: vec![1, 2, 3],
            target: vec![2, 3, 4],
            loss_mask: vec![true, false, true],
        };
        let mut via_backend = initial.clone();
        let mut direct = initial;
        let (loss, gradients, present) = direct
            .model
            .loss_and_grad_masked_with_activity(&batch.input, &batch.target, &batch.loss_mask)
            .unwrap();
        let direct_norm = direct
            .optimizer
            .update_with_activity(&mut direct.model, &gradients, &present, 1.0)
            .unwrap();
        direct.processed_sequences += 1;

        let step = CpuOracle.train_step(&mut via_backend, &batch).unwrap();
        assert_eq!(step.objective, loss);
        assert_eq!(step.gradient_norm, direct_norm);
        assert_eq!(step.optimizer_step, 1);
        assert_eq!(
            step.active_parameters,
            present.iter().filter(|&&b| b).count()
        );
        assert_eq!(via_backend.model.weights, direct.model.weights);
        assert_eq!(via_backend.optimizer.first, direct.optimizer.first);
        assert_eq!(via_backend.optimizer.second, direct.optimizer.second);
        assert_eq!(
            via_backend.optimizer.individual_steps,
            direct.optimizer.individual_steps
        );
        assert_eq!(via_backend.processed_sequences, 1);
    }

    #[test]
    fn failed_step_preserves_checkpoint_state_and_cursor() {
        let mut before = state();
        let original = serde_json::to_vec(&before).unwrap();
        let invalid = Sequence {
            input: vec![1, 2, 3],
            target: vec![2, 3, 4],
            loss_mask: vec![false, false, false],
        };
        assert!(CpuOracle.train_step(&mut before, &invalid).is_err());
        assert_eq!(serde_json::to_vec(&before).unwrap(), original);
    }
}
