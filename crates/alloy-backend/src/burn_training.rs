//! Parity-guarded Burn Flex CPU training with explicit optimizer identity.
use super::{burn_tars, StepReport, TrainBackend};
use alloy_core::checkpoint::{BURN_HOST, BURN_TENSOR};
use alloy_core::{checkpoint::TrainingState, data::Sequence, error, Result};

#[derive(Clone, Copy, Debug)]
pub enum BurnFlexTraining {
    Host,
    Tensor,
}

impl TrainBackend for BurnFlexTraining {
    fn name(&self) -> &'static str {
        match self {
            Self::Host => BURN_HOST,
            Self::Tensor => BURN_TENSOR,
        }
    }

    fn train_step(&self, state: &mut TrainingState, batch: &Sequence) -> Result<StepReport> {
        state.validate()?;
        if state.training_backend.as_deref() != Some(self.name()) {
            return Err(error(
                "Burn Flex training requires a matching backend-bound native checkpoint",
            ));
        }
        let next_counter = state
            .processed_sequences
            .checked_add(1)
            .ok_or_else(|| error("Burn Flex training step overflow"))?;

        // Independent Burn f32 tensor graph, not the ALLOY scalar CPU tape.
        let calculated = burn_tars::forward_backward(
            &state.model,
            &batch.input,
            &batch.target,
            &batch.loss_mask,
        )?;
        let (lm, aux, oracle) =
            state
                .model
                .loss_components_masked(&batch.input, &batch.target, &batch.loss_mask)?;
        let (_, reference_grads, presence) = state.model.loss_and_grad_masked_with_activity(
            &batch.input,
            &batch.target,
            &batch.loss_mask,
        )?;
        if calculated.present != presence || calculated.gradients.len() != reference_grads.len() {
            return Err(error("Burn/FP64 oracle expert gradient presence differs"));
        }
        let mut delta_sq = 0.0;
        let mut ref_sq = 0.0;
        let mut max_abs = 0.0f64;
        for (&actual, &expected) in calculated.gradients.iter().zip(reference_grads.iter()) {
            let diff = actual - expected;
            delta_sq += diff * diff;
            ref_sq += expected * expected;
            max_abs = max_abs.max(diff.abs());
        }
        let relative = (delta_sq / ref_sq.max(1e-30)).sqrt();
        if !calculated.total_loss.is_finite()
            || (calculated.language_loss - lm).abs() > 3e-3
            || (calculated.router_aux_loss - aux).abs() > 3e-3
            || (calculated.total_loss - oracle).abs() > 3e-3
            || !relative.is_finite()
            || relative > 2e-2
            || max_abs > 3e-3
        {
            return Err(error(format!(
                "Burn CPU training numerical gate failed (gradient relative={relative:.4e}, max={max_abs:.4e})",
            )));
        }

        // Transactional update: state and cursor cannot advance on any failed
        // model computation, gradient validation, optimizer, or serialization.
        let mut next = state.clone();
        let gradient_norm = match self {
            Self::Host => next.optimizer.update_with_activity(
                &mut next.model,
                &calculated.gradients,
                &calculated.present,
                1.0,
            )?,
            Self::Tensor => super::burn_adamw::update(
                &mut next.model,
                &mut next.optimizer,
                &calculated.gradients,
                &calculated.present,
            )?,
        };
        next.processed_sequences = next_counter;
        next.validate()?;
        let report = StepReport {
            backend: self.name(),
            objective: calculated.total_loss,
            gradient_norm,
            active_parameters: calculated.present.iter().filter(|&&b| b).count(),
            optimizer_step: next.optimizer.step,
        };
        *state = next;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_core::{
        checkpoint::{self, TrainingState},
        model::{CpuModel, ModelConfig},
        native_packed::Cursor,
        optim::AdamW,
    };
    use std::{
        fs,
        time::{SystemTime, UNIX_EPOCH},
    };

    fn create_state() -> TrainingState {
        let model = CpuModel::new(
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
            41,
        )
        .unwrap();
        TrainingState {
            optimizer: AdamW::new(model.weights.len(), 0.005).unwrap(),
            model,
            processed_sequences: 0,
            training_source_sha256: "a".repeat(64),
            release_manifest_sha256: Some("a".repeat(64)),
            tokenizer_sha256: Some("b".repeat(64)),
            export_manifest_sha256: None,
            native_cursor: Some(Cursor::default()),
            data_parallel: None,
            training_backend: Some("burn-flex-cpu-f32".to_owned()),
        }
    }

    fn batches() -> Vec<Sequence> {
        vec![
            Sequence {
                input: vec![1, 6, 3],
                target: vec![6, 3, 11],
                loss_mask: vec![true, false, true],
            },
            Sequence {
                input: vec![5, 4, 7],
                target: vec![4, 7, 15],
                loss_mask: vec![true, false, false],
            },
            Sequence {
                input: vec![7, 9, 12],
                target: vec![9, 12, 8],
                loss_mask: vec![false, false, true],
            },
        ]
    }

    #[test]
    fn burn_cpu_runs_real_optimizer_steps_and_keeps_sparse_moments() {
        let mut state = create_state();
        let start = state.model.weights.clone();
        for (i, batch) in batches().iter().enumerate() {
            let result = BurnFlexTraining::Host
                .train_step(&mut state, batch)
                .unwrap();
            assert_eq!(result.backend, "burn-flex-cpu-f32");
            assert_eq!(result.optimizer_step, (i + 1) as u64);
            assert!(result.objective.is_finite());
            assert!(result.gradient_norm.is_finite());
        }
        assert_ne!(start, state.model.weights);
        assert_eq!(state.processed_sequences, 3);
        assert_eq!(state.optimizer.step, 3);
        assert_eq!(state.training_backend.as_deref(), Some("burn-flex-cpu-f32"));
        assert!(state.optimizer.first.iter().any(|x| *x != 0.0));
        assert_eq!(
            state.optimizer.individual_steps.len(),
            state.model.weights.len()
        );
    }

    #[test]
    fn checkpoint_disk_restart_matches_continuous_burn_training_exactly() {
        check_restart(BurnFlexTraining::Host);
        check_restart(BurnFlexTraining::Tensor);
    }

    fn tensor_state() -> TrainingState {
        let mut state = create_state();
        state.training_backend = Some(BURN_TENSOR.into());
        crate::select_training_backend("burn-flex-tensor")
            .unwrap()
            .initialize_weights(&mut state.model);
        state
    }

    fn check_restart(backend: BurnFlexTraining) {
        let mut continuous = match backend {
            BurnFlexTraining::Tensor => tensor_state(),
            BurnFlexTraining::Host => create_state(),
        };
        let mut interrupted = continuous.clone();
        let sequences = batches();
        for (index, batch) in sequences.iter().enumerate() {
            backend.train_step(&mut continuous, batch).unwrap();
            continuous.native_cursor = Some(Cursor {
                shard_index: 0,
                row_group: 0,
                row: index + 1,
                epoch: 0,
            });
        }
        backend.train_step(&mut interrupted, &sequences[0]).unwrap();
        interrupted.native_cursor = Some(Cursor {
            shard_index: 0,
            row_group: 0,
            row: 1,
            epoch: 0,
        });
        let path = std::env::temp_dir().join(format!(
            "alloy-burn-restart-{}.json",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        checkpoint::save(&path, &interrupted).unwrap();
        let mut resumed = checkpoint::load(&path).unwrap();
        assert_eq!(resumed.training_backend.as_deref(), Some(backend.name()));
        for (index, batch) in sequences.iter().enumerate().skip(1) {
            backend.train_step(&mut resumed, batch).unwrap();
            resumed.native_cursor = Some(Cursor {
                shard_index: 0,
                row_group: 0,
                row: index + 1,
                epoch: 0,
            });
        }
        assert_eq!(
            serde_json::to_vec(&resumed).unwrap(),
            serde_json::to_vec(&continuous).unwrap()
        );
        if backend.name() == BURN_TENSOR {
            let original = fs::read_to_string(&path).unwrap();
            assert!(original.contains("alloy-cpu-checkpoint-v5"));
            fs::write(&path, original.replace("checkpoint-v5", "checkpoint-v4")).unwrap();
            assert!(checkpoint::load(&path).is_err());
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn tensor_rejects_invalid_state_and_failed_update_is_atomic() {
        let mut state = tensor_state();
        let batch = &batches()[0];
        assert!(BurnFlexTraining::Host
            .train_step(&mut state, batch)
            .is_err());
        state.optimizer.individual_steps.clear();
        assert!(state.validate().is_err());
        let mut state = tensor_state();
        state.optimizer.second[0] = -1.0;
        assert!(state.validate().is_err());
        state.optimizer.second[0] = 0.1_f64;
        assert!(state.validate().is_err());
        state.optimizer.second[0] = 0.;
        state.optimizer.lr = f64::MAX;
        let before = serde_json::to_vec(&state).unwrap();
        assert!(BurnFlexTraining::Tensor
            .train_step(&mut state, batch)
            .is_err());
        assert_eq!(before, serde_json::to_vec(&state).unwrap());
    }

    #[test]
    fn fails_closed_without_backend_pin_or_supervised_targets() {
        let mut state = create_state();
        let batch = batches().remove(0);
        let initial = serde_json::to_vec(&state).unwrap();
        let mut invalid = batch.clone();
        invalid.loss_mask.fill(false);
        assert!(BurnFlexTraining::Host
            .train_step(&mut state, &invalid)
            .is_err());
        assert_eq!(serde_json::to_vec(&state).unwrap(), initial);
        state.training_backend = None;
        assert!(BurnFlexTraining::Host
            .train_step(&mut state, &batch)
            .is_err());
    }
}
