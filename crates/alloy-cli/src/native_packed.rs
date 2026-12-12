use super::{needed, number, option, out_dir, packed_reference_config, verify_ada_governance};
use alloy_backend::{select_training_backend, SelectedBackend, TrainBackend};
use alloy_core::mesh::{DataParallel, Fabric};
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

fn placement(args: &[String]) -> Result<DataParallel> {
    for flag in ["--backend", "--devices"] {
        if args.iter().filter(|a| a.as_str() == flag).count() != 1 {
            return Err(error(format!("Expected exactly one {flag}")));
        }
    }
    let fabric = match needed(args, "--backend")?.as_str() {
        "dp-cuda" => Fabric::Cuda,
        "dp-rocm" => Fabric::Rocm,
        "dp-flex" => Fabric::Flex,
        _ => {
            return Err(error(
                "Expected dp-cuda, dp-rocm or explicit CPU test backend dp-flex",
            ))
        }
    };
    let devices = needed(args, "--devices")?
        .split(',')
        .map(|id| {
            id.parse::<usize>()
                .map_err(|_| error("Expected comma-separated device ordinals"))
        })
        .collect::<Result<Vec<_>>>()?;
    let plan = DataParallel {
        fabric,
        devices,
        hardware: Vec::new(),
        accumulation_steps: number(args, "--accumulation-steps", 1)?,
    };
    plan.validate()?;
    #[cfg(feature = "burn-flex")]
    {
        alloy_backend::parallel::preflight(&plan)
    }
    #[cfg(not(feature = "burn-flex"))]
    Err(error(
        "Build with multi-cuda, multi-rocm or burn-flex for data parallelism",
    ))
}

fn check_dp_options(args: &[String], parity: bool) -> Result<()> {
    let mut seen = std::collections::BTreeSet::new();
    for pair in args.chunks(2) {
        let flag = pair[0].as_str();
        if !(matches!(flag, "--backend" | "--devices" | "--accumulation-steps")
            || (parity && flag == "--fixture"))
            || pair.len() != 2
            || pair[1].starts_with("--")
            || !seen.insert(flag)
        {
            return Err(error(format!(
                "Unknown, repeated or incomplete data parallel option: {flag}"
            )));
        }
    }
    Ok(())
}

pub fn preflight(args: &[String]) -> Result<()> {
    check_dp_options(args, false)?;
    let plan = placement(args)?;
    println!(
        "{}",
        serde_json::json!({
            "placement":plan, "world_size":plan.devices.len(),
            "accumulation_steps":plan.accumulation_steps, "rows_per_update":plan.rows_per_update()?,
            "optimizer_device":plan.devices[0], "device_arithmetic_passed":true,
            "gpu":plan.fabric!=Fabric::Flex,"reduction":"host-rank-order","training_validated":false
        })
    );
    Ok(())
}

enum Execution {
    Local(SelectedBackend),
    Parallel(DataParallel),
}

impl Execution {
    fn name(&self) -> &'static str {
        match self {
            Self::Local(b) => b.name(),
            Self::Parallel(_) => checkpoint::BURN_DP,
        }
    }
    fn plan(&self) -> Option<&DataParallel> {
        match self {
            Self::Local(_) => None,
            Self::Parallel(p) => Some(p),
        }
    }
    fn initialize(&self, model: &mut CpuModel) {
        match self {
            Self::Local(b) => b.initialize_weights(model),
            Self::Parallel(_) => {
                for w in &mut model.weights {
                    *w = f64::from(*w as f32);
                }
            }
        }
    }
    fn step(
        &self,
        state: &mut TrainingState,
        rows: &[alloy_core::data::Sequence],
    ) -> Result<serde_json::Value> {
        match self {
            Self::Local(b) => Ok(serde_json::to_value(b.train_step(state, &rows[0])?)?),
            #[cfg(feature = "burn-flex")]
            Self::Parallel(plan) => Ok(serde_json::to_value(alloy_backend::parallel::train_step(
                plan, state, rows,
            )?)?),
            #[cfg(not(feature = "burn-flex"))]
            Self::Parallel(_) => Err(error("Data parallelism disabled")),
        }
    }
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
                | "--devices"
                | "--accumulation-steps"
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
    let name = option(args, "--backend").unwrap_or_else(|| "cpu-oracle".into());
    let backend = if name.starts_with("dp-") {
        Execution::Parallel(placement(args)?)
    } else {
        if option(args, "--devices").is_some() || option(args, "--accumulation-steps").is_some() {
            return Err(error(
                "--devices and --accumulation-steps require an explicit dp-* backend",
            ));
        }
        Execution::Local(select_training_backend(&name)?)
    };
    let width = backend.plan().map_or(1, |p| p.devices.len());
    let batch_size = backend
        .plan()
        .map_or(Ok(1), DataParallel::rows_per_update)?;
    let release = open(args)?;
    let info = release.info();
    let target = number(args, "--steps", 1)? as u64;
    if !(1..=1000).contains(&target) {
        return Err(error("Native packed reference requires 1..=1000 steps"));
    }
    let cadence = number(args, "--checkpoint-every", 0)? as u64;
    let path = out_dir(args).join("checkpoint.json");
    let mut state = if let Some(path) = option(args, "--resume") {
        checkpoint::load(Path::new(&path))?
    } else {
        let mut model = CpuModel::new(config(info), 2026)?;
        backend.initialize(&mut model);
        TrainingState {
            optimizer: AdamW::new(model.weights.len(), 0.005)?,
            model,
            processed_sequences: 0,
            training_source_sha256: info.release_manifest_sha256.clone(),
            release_manifest_sha256: Some(info.release_manifest_sha256.clone()),
            tokenizer_sha256: Some(info.tokenizer_sha256.clone()),
            export_manifest_sha256: None,
            native_cursor: Some(Cursor::default()),
            data_parallel: backend.plan().cloned(),
            training_backend: (backend.name() != "cpu-oracle").then(|| backend.name().to_owned()),
        }
    };
    if state.training_backend.as_deref().unwrap_or("cpu-oracle") != backend.name()
        || state.data_parallel.as_ref() != backend.plan()
    {
        return Err(error(
            "Requested backend or rank placement differs from checkpoint",
        ));
    }
    let cursor = validate_checkpoint(&state, info)?;
    let mut stream = release.train_stream(cursor, state.processed_sequences)?;
    if target < state.optimizer.step {
        return Err(error("Requested step precedes checkpoint step"));
    }
    let first_step = state.optimizer.step;
    let mut last_step = None;
    while state.optimizer.step < target {
        let rows = (0..batch_size)
            .map(|_| {
                stream
                    .next_sequence()?
                    .ok_or_else(|| error("ADA training split is empty"))
            })
            .collect::<Result<Vec<_>>>()?;
        last_step = Some(backend.step(&mut state, &rows)?);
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
            "precision": if backend.plan().is_some() { "f32 replicas and rank-zero AdamW, f64 host sum" } else if backend.name() == checkpoint::BURN_TENSOR { "f32 Burn graph + f32 tensor AdamW" } else if backend.name() == checkpoint::BURN_HOST {
                "f32 Burn graph + f64 AdamW host state"
            } else {
                "f64 CPU scalar oracle"
            },
            "gpu_trained": state.optimizer.step>first_step && backend.plan().is_some_and(|p|p.fabric!=Fabric::Flex),
            "data_parallel":backend.plan(),"world_size":width,"last_step":last_step,
            "processed_sequences":state.processed_sequences, "rows_per_update":batch_size,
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
            "evaluation_backend": "cpu-oracle-f64","data_parallel":state.data_parallel,
        })
    );
    Ok(())
}

#[cfg(feature = "burn-flex")]
pub fn parity(args: &[String]) -> Result<()> {
    check_dp_options(args, true)?;
    let plan = placement(args)?;
    let fixture = serde_json::from_slice(&std::fs::read(needed(args, "--fixture")?)?)?;
    println!("{}", alloy_backend::parallel::parity(&plan, fixture)?);
    Ok(())
}
#[cfg(not(feature = "burn-flex"))]
pub fn parity(_: &[String]) -> Result<()> {
    Err(error("Build a data-parallel backend first"))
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
