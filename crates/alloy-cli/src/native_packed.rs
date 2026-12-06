use super::{needed, number, option, out_dir, packed_reference_config, verify_ada_governance};
use alloy_backend::{select_training_backend, TrainBackend};
use alloy_core::{
    checkpoint::{self, TrainingState},
    error,
    model::{CpuModel, ModelConfig},
    native_packed::{Cursor, Info, Release},
    optim::AdamW,
    Result,
};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

fn config(info: &Info) -> ModelConfig {
    packed_reference_config(info.vocab_size, info.sequence_length)
}

fn validate_checkpoint(state: &TrainingState, info: &Info) -> Result<Cursor> {
    if state.release_manifest_sha256.as_deref() != Some(&info.release_manifest_sha256)
        || state.tokenizer_sha256.as_deref() != Some(&info.tokenizer_sha256)
        || state.model.config != config(info)
    {
        return Err(error(
            "Checkpoint native ADA release, tokenizer or model changed",
        ));
    }
    state
        .native_cursor
        .ok_or_else(|| error("Expected a native ADA checkpoint"))
}

fn open(args: &[String]) -> Result<Release<impl Fn(&str) -> Result<()> + '_>> {
    let root = PathBuf::from(needed(args, "--release-dir")?);
    let pin = needed(args, "--pin")?;
    Release::open(&root, &pin, |pin| verify_ada_governance(args, pin))
}

pub fn inspect(args: &[String]) -> Result<()> {
    let release = open(args)?;
    let mut splits = BTreeMap::new();
    for name in ["train", "validation", "test"] {
        let (blocks, active) = release.verify_split(name)?;
        splits.insert(
            name,
            serde_json::json!({"blocks": blocks, "active_targets": active}),
        );
    }
    release.check_active()?;
    println!(
        "{}",
        serde_json::json!({ "release": release.info(), "splits": splits })
    );
    Ok(())
}

pub fn train(args: &[String]) -> Result<()> {
    // Reject misspelled backend/resume flags before defaults can start a different run.
    let mut seen = std::collections::BTreeSet::new();
    for pair in args.chunks(2) {
        let flag = pair[0].as_str();
        if !matches!(
            flag,
            "--release-dir"
                | "--pin"
                | "--status"
                | "--python"
                | "--steps"
                | "--out"
                | "--backend"
                | "--checkpoint-every"
                | "--resume"
        ) || pair.len() != 2
            || pair[1].starts_with("--")
            || !seen.insert(flag)
        {
            return Err(error(format!(
                "Unknown, repeated or incomplete training option: {flag}"
            )));
        }
    }
    let release = open(args)?;
    let info = release.info();
    let target = number(args, "--steps", 1)? as u64;
    if !(1..=1000).contains(&target) {
        return Err(error("Native packed CPU oracle requires 1..=1000 steps"));
    }
    let backend =
        select_training_backend(option(args, "--backend").as_deref().unwrap_or("cpu-oracle"))?;
    let cadence = number(args, "--checkpoint-every", 0)? as u64;
    let path = out_dir(args).join("checkpoint.json");
    let mut state = if let Some(path) = option(args, "--resume") {
        checkpoint::load(Path::new(&path))?
    } else {
        let mut model = CpuModel::new(config(info), 2026)?;
        backend.initialize_weights(&mut model);
        TrainingState {
            optimizer: AdamW::new(model.weights.len(), 0.005)?,
            model,
            processed_sequences: 0,
            training_source_sha256: info.release_manifest_sha256.clone(),
            release_manifest_sha256: Some(info.release_manifest_sha256.clone()),
            tokenizer_sha256: Some(info.tokenizer_sha256.clone()),
            export_manifest_sha256: None,
            native_cursor: Some(Cursor::default()),
            training_backend: (backend.name() != "cpu-oracle").then(|| backend.name().to_owned()),
        }
    };
    if state.training_backend.as_deref().unwrap_or("cpu-oracle") != backend.name() {
        return Err(error(
            "Requested backend differs from immutable checkpoint backend",
        ));
    }
    let cursor = validate_checkpoint(&state, info)?;
    let mut stream = release.stream("train", cursor, true)?;
    if target < state.optimizer.step {
        return Err(error("Requested step precedes checkpoint step"));
    }
    let first_step = state.optimizer.step;
    while state.optimizer.step < target {
        let row = stream
            .next_sequence()?
            .ok_or_else(|| error("ADA training split is empty"))?;
        backend.train_step(&mut state, &row)?;
        state.native_cursor = Some(stream.cursor());
        if cadence != 0 && state.optimizer.step < target && state.optimizer.step % cadence == 0 {
            release.check_active()?;
            checkpoint::save(&path, &state)?;
        }
    }
    release.check_active()?;
    checkpoint::save(&path, &state)?;
    println!(
        "{}",
        serde_json::json!({
            "backend": backend.name(), "checkpoint": path, "release": info,
            "precision": if backend.name() == checkpoint::BURN_TENSOR { "f32 Burn graph + f32 tensor AdamW" } else if backend.name() == checkpoint::BURN_HOST {
                "f32 Burn graph + f64 AdamW host state"
            } else {
                "f64 CPU scalar oracle"
            },
            "gpu_trained": false,
            "steps": state.optimizer.step, "steps_executed": state.optimizer.step - first_step,
            "cursor": state.native_cursor,
        })
    );
    Ok(())
}

pub fn evaluate(args: &[String]) -> Result<()> {
    let split = option(args, "--split").unwrap_or_else(|| "validation".into());
    if !matches!(split.as_str(), "validation" | "test") {
        return Err(error(
            "Native packed evaluation requires validation or test",
        ));
    }
    let state = checkpoint::load(Path::new(&needed(args, "--checkpoint")?))?;
    let release = open(args)?;
    validate_checkpoint(&state, release.info())?;
    let mut stream = release.stream(&split, Cursor::default(), false)?;
    let mut blocks = 0;
    let mut supervised = 0;
    let mut total = 0.0;
    while let Some(row) = stream.next_sequence()? {
        let count = row.loss_mask.iter().filter(|&&active| active).count() as u64;
        total += state
            .model
            .loss_masked(&row.input, &row.target, &row.loss_mask)?
            * count as f64;
        supervised += count;
        blocks += 1;
    }
    release.verify_counts(&split, blocks, supervised)?;
    if supervised == 0 {
        return Err(error("Native packed evaluation split is empty"));
    }
    release.check_active()?;
    println!(
        "{}",
        serde_json::json!({
            "release": release.info(), "split": split, "loss": total / supervised as f64,
            "evaluated_blocks": blocks, "supervised_tokens": supervised,
            "steps": state.optimizer.step,
            "training_backend": state.training_backend.as_deref().unwrap_or("cpu-oracle"),
            "evaluation_backend": "cpu-oracle-f64",
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_options_cannot_silently_select_default_training() {
        for line in [
            "--backend=cuda",
            "--backend",
            "--backend cpu-oracle --backend burn-flex-tensor",
            "--resume --steps",
            "--checkpoint-every",
        ] {
            let args: Vec<_> = line.split_whitespace().map(str::to_owned).collect();
            assert!(train(&args)
                .unwrap_err()
                .to_string()
                .contains("training option"));
        }
    }
}
