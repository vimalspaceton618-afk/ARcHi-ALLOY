//! Deterministic single-process trainer. The step limit is CPU-oracle bounded.
use crate::{checkpoint::TrainingState, data::Corpus, error, model::CpuModel, optim::AdamW, Result};

pub fn initialize(corpus: &Corpus, model: CpuModel, lr: f64) -> Result<TrainingState> {
    if corpus.split != "train" && corpus.split != "synthetic-fixture" {
        return Err(error("Training may not consume validation/test split"));
    }
    let optimizer = AdamW::new(model.weights.len(), lr)?;
    Ok(TrainingState { model, optimizer, processed_sequences: 0,
        training_source_sha256: corpus.corpus_sha256.clone(),
        release_manifest_sha256: corpus.release_sha256.clone() })
}
pub fn train_to_step(state: &mut TrainingState, corpus: &Corpus, target_step: u64) -> Result<Vec<f64>> {
    state.validate()?;
    if state.training_source_sha256 != corpus.corpus_sha256
        || state.release_manifest_sha256 != corpus.release_sha256 {
        return Err(error("Training corpus or immutable release changed since checkpoint"));
    }
    if corpus.split != "train" && corpus.split != "synthetic-fixture" {
        return Err(error("Validation/test data cannot be used for training"));
    }
    if corpus.sequences.is_empty() || target_step > 1000 || target_step < state.optimizer.step {
        return Err(error("Invalid CPU training budget or empty dataset"));
    }
    let mut losses = Vec::new();
    while state.optimizer.step < target_step {
        let sample = &corpus.sequences[(state.processed_sequences as usize) % corpus.sequences.len()];
        let (loss, gradients) = state.model.loss_and_grad_masked(&sample.input, &sample.target, &sample.loss_mask)?;
        state.optimizer.update(&mut state.model, &gradients, 1.0)?;
        state.processed_sequences += 1;
        losses.push(loss);
    }
    Ok(losses)
}
pub fn evaluate(model: &CpuModel, corpus: &Corpus, max_sequences: usize) -> Result<f64> {
    if max_sequences == 0 || corpus.sequences.is_empty() { return Err(error("Empty evaluation")); }
    let sample_count = max_sequences.min(corpus.sequences.len());
    let mut total = 0.0;
    for row in corpus.sequences.iter().take(sample_count) {
        total += model.loss_masked(&row.input, &row.target, &row.loss_mask)?;
    }
    Ok(total / sample_count as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelConfig;
    #[test]
    fn deterministic_resume_is_identical_to_full_run() {
        let corpus = Corpus::from_fixture("{\"text\":\"abcdefghijklmnopabcdefghijklmnop\"}", 2).unwrap();
        let cfg = ModelConfig { vocab_size: 256, context: 2, width: 2, heads: 1,
            ff_width: 3, layers: 1, experts: 2, top_k: 1 };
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
    fn eval_split_cannot_train() {
        let mut corpus = Corpus::from_fixture("{\"text\":\"abcdefghijklmnopqrstuvwxyz\"}", 2).unwrap();
        corpus.split = "test".into();
        let cfg = ModelConfig { vocab_size: 256, context: 2, width: 2, heads: 1,
            ff_width: 3, layers: 1, experts: 2, top_k: 1 };
        assert!(initialize(&corpus, CpuModel::new(cfg, 1).unwrap(), 0.001).is_err());
    }
}
