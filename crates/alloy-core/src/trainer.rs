//! Deterministic single-process trainer. The step limit is CPU-oracle bounded.
use crate::{
    checkpoint::TrainingState, data::Corpus, error, model::CpuModel, optim::AdamW, Result,
};

pub fn initialize(corpus: &Corpus, model: CpuModel, lr: f64) -> Result<TrainingState> {
    if corpus.split != "train" && corpus.split != "synthetic-fixture" {
        return Err(error("Training may not consume validation/test split"));
    }
    let optimizer = AdamW::new(model.weights.len(), lr)?;
    Ok(TrainingState {
        model,
        optimizer,
        processed_sequences: 0,
        training_source_sha256: corpus.corpus_sha256.clone(),
        release_manifest_sha256: corpus.release_sha256.clone(),
        tokenizer_sha256: corpus.tokenizer_sha256.clone(),
        export_manifest_sha256: corpus.export_manifest_sha256.clone(),
        native_cursor: None,
        data_parallel: None,
        training_backend: None,
    })
}
pub fn verify_source(state: &TrainingState, corpus: &Corpus) -> Result<()> {
    state.validate()?;
    if state.training_source_sha256 != corpus.corpus_sha256
        || state.release_manifest_sha256 != corpus.release_sha256
        || state.tokenizer_sha256 != corpus.tokenizer_sha256
        || state.export_manifest_sha256 != corpus.export_manifest_sha256
    {
        return Err(error(
            "Checkpoint dataset, tokenizer or immutable export changed",
        ));
    }
    Ok(())
}
pub fn train_to_step(
    state: &mut TrainingState,
    corpus: &Corpus,
    target_step: u64,
) -> Result<Vec<f64>> {
    verify_source(state, corpus)?;
    if corpus.split != "train" && corpus.split != "synthetic-fixture" {
        return Err(error("Validation/test data cannot be used for training"));
    }
    if corpus.sequences.is_empty() || target_step > 1000 || target_step < state.optimizer.step {
        return Err(error("Invalid CPU training budget or empty dataset"));
    }
    let mut losses = Vec::new();
    while state.optimizer.step < target_step {
        let sample =
            &corpus.sequences[(state.processed_sequences as usize) % corpus.sequences.len()];
        let (loss, gradients, present) = state.model.loss_and_grad_masked_with_activity(
            &sample.input,
            &sample.target,
            &sample.loss_mask,
        )?;
        state
            .optimizer
            .update_with_activity(&mut state.model, &gradients, &present, 1.0)?;
        state.processed_sequences += 1;
        losses.push(loss);
    }
    Ok(losses)
}
pub fn evaluate(model: &CpuModel, corpus: &Corpus, max_sequences: usize) -> Result<f64> {
    if max_sequences == 0 || corpus.sequences.is_empty() {
        return Err(error("Empty evaluation"));
    }
    let sample_count = max_sequences.min(corpus.sequences.len());
    let mut total = 0.0;
    let mut supervised = 0usize;
    for row in corpus.sequences.iter().take(sample_count) {
        let count = row.loss_mask.iter().filter(|&&active| active).count();
        if count == 0 {
            return Err(error("Evaluation block has no supervised tokens"));
        }
        total += model.loss_masked(&row.input, &row.target, &row.loss_mask)? * count as f64;
        supervised += count;
    }
    Ok(total / supervised as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelConfig;
    #[test]
    fn deterministic_resume_is_identical_to_full_run() {
        let corpus =
            Corpus::from_fixture("{\"text\":\"abcdefghijklmnopabcdefghijklmnop\"}", 2).unwrap();
        let cfg = ModelConfig {
            vocab_size: 256,
            context: 2,
            width: 2,
            heads: 1,
            ff_width: 3,
            layers: 1,
            experts: 2,
            top_k: 1,
        };
        let model = CpuModel::new(cfg, 77).unwrap();
        let mut uninterrupted = initialize(&corpus, model.clone(), 0.01).unwrap();
        let mut resumed = initialize(&corpus, model, 0.01).unwrap();
        train_to_step(&mut uninterrupted, &corpus, 3).unwrap();
        train_to_step(&mut resumed, &corpus, 1).unwrap();
        train_to_step(&mut resumed, &corpus, 3).unwrap();
        assert_eq!(uninterrupted.model.weights, resumed.model.weights);
        assert_eq!(uninterrupted.optimizer.first, resumed.optimizer.first);
        assert_eq!(uninterrupted.optimizer.second, resumed.optimizer.second);
    }

    #[test]
    fn evaluation_is_weighted_by_supervised_tokens() {
        let mut corpus =
            Corpus::from_fixture("{\"text\":\"abcdefghijklmnopqrstuvwxyz\"}", 3).unwrap();
        corpus.sequences = vec![
            crate::data::Sequence {
                input: vec![1, 2, 3],
                target: vec![2, 3, 4],
                loss_mask: vec![true, false, false],
            },
            crate::data::Sequence {
                input: vec![7, 8, 9],
                target: vec![8, 9, 10],
                loss_mask: vec![true, true, true],
            },
        ];
        let cfg = ModelConfig {
            vocab_size: 16,
            context: 3,
            width: 8,
            heads: 2,
            ff_width: 8,
            layers: 1,
            experts: 2,
            top_k: 2,
        };
        let model = CpuModel::new(cfg, 21).unwrap();
        let first = model
            .loss_masked(
                &corpus.sequences[0].input,
                &corpus.sequences[0].target,
                &corpus.sequences[0].loss_mask,
            )
            .unwrap();
        let second = model
            .loss_masked(
                &corpus.sequences[1].input,
                &corpus.sequences[1].target,
                &corpus.sequences[1].loss_mask,
            )
            .unwrap();
        let expected = (first + 3.0 * second) / 4.0;
        assert!((evaluate(&model, &corpus, usize::MAX).unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn saved_disk_checkpoint_restarts_with_identical_weights_and_moments() {
        use std::{
            fs,
            time::{SystemTime, UNIX_EPOCH},
        };
        let corpus =
            Corpus::from_fixture("{\"text\":\"abcdefghijklmnopabcdefghijklmnop\"}", 2).unwrap();
        let cfg = ModelConfig {
            vocab_size: 256,
            context: 2,
            width: 8,
            heads: 2,
            ff_width: 8,
            layers: 1,
            experts: 3,
            top_k: 1,
        };
        let model = CpuModel::new(cfg, 11).unwrap();
        let mut continuous = initialize(&corpus, model.clone(), 0.01).unwrap();
        let mut interrupted = initialize(&corpus, model, 0.01).unwrap();
        train_to_step(&mut continuous, &corpus, 3).unwrap();
        train_to_step(&mut interrupted, &corpus, 1).unwrap();
        let path = std::env::temp_dir().join(format!(
            "alloy-disk-restart-{}.json",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        crate::checkpoint::save(&path, &interrupted).unwrap();
        let mut restarted = crate::checkpoint::load(&path).unwrap();
        train_to_step(&mut restarted, &corpus, 3).unwrap();
        assert_eq!(continuous.model.weights, restarted.model.weights);
        assert_eq!(continuous.optimizer.first, restarted.optimizer.first);
        assert_eq!(continuous.optimizer.second, restarted.optimizer.second);
        assert_eq!(
            continuous.optimizer.individual_steps,
            restarted.optimizer.individual_steps
        );
        assert_eq!(
            continuous.processed_sequences,
            restarted.processed_sequences
        );
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn changed_packed_export_or_tokenizer_rejects_restart() {
        let mut corpus =
            Corpus::from_fixture("{\"text\":\"abcdefghijklmnopabcdefghijklmnop\"}", 2).unwrap();
        corpus.release_sha256 = Some("a".repeat(64));
        corpus.tokenizer_sha256 = Some("b".repeat(64));
        corpus.export_manifest_sha256 = Some("c".repeat(64));
        let cfg = ModelConfig {
            vocab_size: 256,
            context: 2,
            width: 8,
            heads: 2,
            ff_width: 8,
            layers: 1,
            experts: 2,
            top_k: 2,
        };
        let state = initialize(&corpus, CpuModel::new(cfg, 55).unwrap(), 0.001).unwrap();
        let mut changed = corpus.clone();
        changed.tokenizer_sha256 = Some("d".repeat(64));
        assert!(verify_source(&state, &changed).is_err());
        changed = corpus.clone();
        changed.export_manifest_sha256 = Some("e".repeat(64));
        assert!(verify_source(&state, &changed).is_err());
    }

    #[test]
    fn eval_split_cannot_train() {
        let mut corpus =
            Corpus::from_fixture("{\"text\":\"abcdefghijklmnopqrstuvwxyz\"}", 2).unwrap();
        corpus.split = "test".into();
        let cfg = ModelConfig {
            vocab_size: 256,
            context: 2,
            width: 2,
            heads: 1,
            ff_width: 3,
            layers: 1,
            experts: 2,
            top_k: 1,
        };
        assert!(initialize(&corpus, CpuModel::new(cfg, 1).unwrap(), 0.001).is_err());
    }
}
