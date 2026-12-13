//! ALLOY-RS: Rust-native experimental training command line.
mod native_packed;
mod tars_trace;
use alloy_core::{
    checkpoint::{self, TrainingState},
    data::Corpus,
    error,
    mesh::MeshPlan,
    model::{CpuModel, ModelConfig},
    packed,
    trainer::{self, evaluate},
    Result,
};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

const DEMO: &str = include_str!("../../../fixtures/tiny.jsonl");

fn option(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|pair| pair[0] == flag)
        .map(|pair| pair[1].clone())
}
fn needed(args: &[String], flag: &str) -> Result<String> {
    option(args, flag).ok_or_else(|| error(format!("Missing required {flag}")))
}
fn number(args: &[String], flag: &str, default: usize) -> Result<usize> {
    match option(args, flag) {
        Some(value) => Ok(value
            .parse::<usize>()
            .map_err(|_| error(format!("Invalid {flag}")))?),
        None => Ok(default),
    }
}
fn out_dir(args: &[String]) -> PathBuf {
    PathBuf::from(option(args, "--out").unwrap_or_else(|| "alloy-run".to_owned()))
}
fn reference_config() -> ModelConfig {
    ModelConfig {
        vocab_size: 256,
        context: 4,
        width: 4,
        heads: 2,
        ff_width: 6,
        layers: 1,
        experts: 2,
        top_k: 2,
    }
}

fn train_corpus(args: &[String], demo: bool) -> Result<(Corpus, PathBuf)> {
    let dir = out_dir(args);
    let context = reference_config().context;
    let corpus = if demo {
        Corpus::from_fixture(DEMO, context)?
    } else {
        // The exporter is an ADA-Datasets v0.4-integrated *document* adapter.
        // v0.1 uses byte IDs, NOT the released 32768-token BPE.
        if !args.iter().any(|a| a == "--experimental-byte-adapter") {
            return Err(error("Approved data training is blocked until --experimental-byte-adapter is explicitly acknowledged; v0.1 uses byte IDs, not native ADA BPE token IDs"));
        }
        let export = PathBuf::from(needed(args, "--export")?);
        let pin = needed(args, "--pin")?;
        if !args.iter().any(|a| a == "--governance-reviewed") {
            return Err(error("Provide --governance-reviewed only after checking active ADA-Datasets release status separately"));
        }
        Corpus::from_ada_export(&export, &pin, "train", context)?
    };
    Ok((corpus, dir))
}
fn run_train(args: &[String], demo: bool) -> Result<()> {
    let (corpus, dir) = train_corpus(args, demo)?;
    let steps = number(args, "--steps", 3)?;
    if steps == 0 || steps > 1000 {
        return Err(error("CPU oracle requires 1..=1000 steps"));
    }
    let checkpoint_path = dir.join("checkpoint.json");
    fs::create_dir_all(&dir)?;
    let mut state: TrainingState = if let Some(previous) = option(args, "--resume") {
        checkpoint::load(Path::new(&previous))?
    } else {
        trainer::initialize(&corpus, CpuModel::new(reference_config(), 2026)?, 0.01)?
    };
    if state.model.config != reference_config() {
        return Err(error(
            "Checkpoint architecture differs from CPU oracle configuration",
        ));
    }
    let before = evaluate(&state.model, &corpus, 2)?;
    let losses = trainer::train_to_step(&mut state, &corpus, steps as u64)?;
    // Only save after successful training. No raw documents are stored.
    checkpoint::save(&checkpoint_path, &state)?;
    let after = evaluate(&state.model, &corpus, 2)?;
    println!(
        "{}",
        serde_json::json!({
            "status":"trained_cpu_reference",
            "steps_total":state.optimizer.step,
            "steps_executed":losses.len(),
            "loss_before":before,
            "loss_after":after,
            "parameters":state.model.weights.len(),
            "backend":"rust-cpu-f64-oracle",
            "checkpoint":checkpoint_path.display().to_string(),
            "dataset_sha256":state.training_source_sha256,
            "release_manifest_sha256":state.release_manifest_sha256,
            "gpu_trained":false,
            "131b_trained":false
        })
    );
    Ok(())
}
fn run_eval(args: &[String]) -> Result<()> {
    let path = PathBuf::from(needed(args, "--checkpoint")?);
    let state = checkpoint::load(&path)?;
    let corpus = if args.iter().any(|a| a == "--demo") {
        Corpus::from_fixture(DEMO, state.model.config.context)?
    } else {
        let dir = PathBuf::from(needed(args, "--export")?);
        let pin = needed(args, "--pin")?;
        let split = option(args, "--split").unwrap_or_else(|| "validation".to_owned());
        if split == "train" {
            return Err(error(
                "Evaluation requires held-out validation or test split",
            ));
        }
        Corpus::from_ada_export(&dir, &pin, &split, state.model.config.context)?
    };
    if let Some(ref release) = state.release_manifest_sha256 {
        if corpus.release_sha256.as_ref() != Some(release) {
            return Err(error("Evaluation release differs from training checkpoint"));
        }
    } else if corpus.release_sha256.is_some() {
        return Err(error(
            "Synthetic checkpoint cannot silently evaluate on external data",
        ));
    }
    let score = evaluate(&state.model, &corpus, 5)?;
    println!(
        "{}",
        serde_json::json!({"split":corpus.split,"loss":score,"steps":state.optimizer.step,
        "release":state.release_manifest_sha256,"backend":"rust-cpu-f64-oracle"})
    );
    Ok(())
}
fn run_plan(args: &[String]) -> Result<()> {
    let mesh = MeshPlan {
        total_devices: number(args, "--gpus", 256)?,
        tensor: number(args, "--tp", 2)?,
        pipeline: number(args, "--pp", 8)?,
        data: number(args, "--dp", 16)?,
        expert: number(args, "--ep", 8)?,
    };
    mesh.validate()?;
    println!(
        "{}",
        serde_json::json!({
            "topology":mesh,
            "expert_replica_groups":mesh.replication_groups()?,
            "reference_parameters":ModelConfig::projected_131b_reference_count(),
            "estimated_raw_training_state_gib":mesh.estimate_state_gib(
                ModelConfig::projected_131b_reference_count(), 16)?,
            "topology_only":true,
            "gpu_memory_fit_verified":false,
            "distributed_execution_implemented":false
        })
    );
    Ok(())
}

fn verify_ada_governance(args: &[String], release_pin: &str) -> Result<()> {
    let status = PathBuf::from(needed(args, "--status")?);
    if !status.is_file() || status.is_symlink() {
        return Err(error("ADA governance status file is missing or unsafe"));
    }
    // The authoritative Python ADA-Datasets governance implementation is
    // deliberately reused, not reimplemented from an incomplete Rust guess.
    let python = option(args, "--python").unwrap_or_else(|| "python3".to_owned());
    let script = "import sys; from pathlib import Path; \
        from ada_datasets.release_governance import assert_release_active; \
        assert_release_active(Path(sys.argv[1]),sys.argv[2]); \
        sys.stdout.buffer.write(('active:' + sys.argv[2]).encode('ascii'))";
    let result = Command::new(python)
        .arg("-c")
        .arg(script)
        .arg(&status)
        .arg(release_pin)
        .output()?;
    // A successful no-op interpreter must not count as an active release.
    if !result.status.success() || result.stdout != format!("active:{release_pin}").as_bytes() {
        return Err(error(
            "ADA release is inactive, quarantined, or its status cannot be verified",
        ));
    }
    Ok(())
}

fn packed_args(args: &[String], split: &str) -> Result<(Corpus, packed::PackedInfo)> {
    let pin = needed(args, "--pin")?;
    let export_sha = needed(args, "--export-sha")?;
    verify_ada_governance(args, &pin)?;
    let root = PathBuf::from(needed(args, "--export")?);
    packed::load(&root, &pin, &export_sha, split)
}

fn packed_reference_config(vocab_size: usize, context: usize) -> ModelConfig {
    ModelConfig {
        vocab_size,
        context,
        width: 2,
        heads: 1,
        ff_width: 3,
        layers: 1,
        experts: 2,
        top_k: 1,
    }
}

fn run_packed_inspect(args: &[String]) -> Result<()> {
    let split = option(args, "--split").unwrap_or_else(|| "train".to_owned());
    let (_, summary) = packed_args(args, &split)?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

fn run_packed_train(args: &[String]) -> Result<()> {
    let (corpus, summary) = packed_args(args, "train")?;
    let steps = number(args, "--steps", 1)?;
    if !(1..=1000).contains(&steps) {
        return Err(error("Packed CPU oracle requires 1..=1000 steps"));
    }
    let expected = packed_reference_config(summary.vocab_size, summary.sequence_length);
    expected.validate()?;
    let dir = out_dir(args);
    let mut state: TrainingState = if let Some(resume) = option(args, "--resume") {
        checkpoint::load(Path::new(&resume))?
    } else {
        trainer::initialize(&corpus, CpuModel::new(expected.clone(), 2026)?, 0.005)?
    };
    if state.model.config != expected {
        return Err(error(
            "Resume checkpoint does not match packed BPE vocabulary/context",
        ));
    }
    trainer::verify_source(&state, &corpus)?;
    let before = evaluate(&state.model, &corpus, 1)?;
    let losses = trainer::train_to_step(&mut state, &corpus, steps as u64)?;
    // Ensure an in-flight release quarantine cannot silently become a checkpoint.
    verify_ada_governance(args, &summary.release_manifest_sha256)?;
    fs::create_dir_all(&dir)?;
    let checkpoint_path = dir.join("checkpoint.json");
    checkpoint::save(&checkpoint_path, &state)?;
    let after = evaluate(&state.model, &corpus, 1)?;
    println!(
        "{}",
        serde_json::json!({
            "status": "trained_cpu_packed_bpe_reference",
            "backend": "rust-cpu-f64-oracle",
            "steps": state.optimizer.step,
            "steps_executed": losses.len(),
            "loss_before": before,
            "loss_after": after,
            "tokens_vocab": summary.vocab_size,
            "context": summary.sequence_length,
            "tokenizer_sha256": summary.tokenizer_sha256,
            "release_sha256": summary.release_manifest_sha256,
            "export_manifest_sha256": summary.export_manifest_sha256,
            "checkpoint": checkpoint_path.display().to_string(),
            "cuda_or_rocm": false,
            "source_tars_parity_proven": false
        })
    );
    Ok(())
}

fn run_packed_eval(args: &[String]) -> Result<()> {
    let split = option(args, "--split").unwrap_or_else(|| "validation".to_owned());
    if split == "train" {
        return Err(error("Packed evaluation must use validation or test"));
    }
    let state = checkpoint::load(Path::new(&needed(args, "--checkpoint")?))?;
    let (corpus, summary) = packed_args(args, &split)?;
    if state.release_manifest_sha256.as_deref() != Some(summary.release_manifest_sha256.as_str())
        || state.tokenizer_sha256.as_deref() != Some(summary.tokenizer_sha256.as_str())
        || state.export_manifest_sha256.as_deref() != Some(summary.export_manifest_sha256.as_str())
        || state.model.config
            != packed_reference_config(summary.vocab_size, summary.sequence_length)
    {
        return Err(error(
            "Packed evaluation checkpoint/architecture/release mismatch",
        ));
    }
    println!(
        "{}",
        serde_json::json!({
            "split": split,
            "loss": evaluate(&state.model, &corpus, usize::MAX)?,
            "evaluated_blocks": corpus.sequences.len(),
            "supervised_tokens": corpus.sequences.iter()
                .map(|row| row.loss_mask.iter().filter(|&&active| active).count()).sum::<usize>(),
            "steps": state.optimizer.step,
            "release_sha256": summary.release_manifest_sha256
        })
    );
    Ok(())
}

/// Compare ALLOY's gradient semantics with a fixture produced by the actual
/// pinned Python TARS implementation. Independent reference, no GPU required.
fn run_tars_parity(args: &[String]) -> Result<()> {
    let fixture_path = PathBuf::from(needed(args, "--fixture")?);
    if fixture_path.is_symlink() {
        return Err(error("Parity fixture must not be a symbolic link"));
    }
    let fixture: serde_json::Value = serde_json::from_slice(&fs::read(fixture_path)?)?;
    if fixture["reference"] != "Python TARS tars.neural.TarsSparseTransformer" {
        return Err(error("Unrecognized neural reference fixture"));
    }
    if let Some(cases) = fixture.get("cases") {
        return tars_trace::check(cases.clone());
    }
    let config: ModelConfig = serde_json::from_value(fixture["config"].clone())?;
    let weights: Vec<f64> = serde_json::from_value(fixture["weights"].clone())?;
    let expected_gradients: Vec<f64> = serde_json::from_value(fixture["gradients"].clone())?;
    let tokens: Vec<usize> = serde_json::from_value(fixture["input"].clone())?;
    let targets: Vec<usize> = serde_json::from_value(fixture["target"].clone())?;
    let mask: Vec<bool> = serde_json::from_value(fixture["mask"].clone())?;
    let mut model = CpuModel { config, weights };
    model.validate()?;
    if expected_gradients.len() != model.weights.len() {
        return Err(error(
            "Python fixture gradient count differs from Rust model",
        ));
    }
    let (language, auxiliary, total) = model.loss_components_masked(&tokens, &targets, &mask)?;
    let (objective, actual_gradients) = model.loss_and_grad_masked(&tokens, &targets, &mask)?;
    let get = |name: &str| -> Result<f64> {
        fixture[name]
            .as_f64()
            .ok_or_else(|| error(format!("Missing {name}")))
    };
    let reference_lm = get("language_loss")?;
    let reference_aux = get("router_aux_loss")?;
    let reference_total = get("total_loss")?;
    let mut diff_sq = 0.0;
    let mut ref_sq = 0.0;
    let mut max_abs = 0.0f64;
    for (&actual, &expected) in actual_gradients.iter().zip(expected_gradients.iter()) {
        let diff = actual - expected;
        diff_sq += diff * diff;
        ref_sq += expected * expected;
        max_abs = max_abs.max(diff.abs());
    }
    let relative_l2 = (diff_sq / ref_sq.max(1e-30)).sqrt();
    let expected_after: Vec<f64> = serde_json::from_value(fixture["after_adamw"].clone())?;
    if expected_after.len() != model.weights.len() {
        return Err(error(
            "Python optimizer fixture weight count differs from Rust",
        ));
    }
    let (_, update_gradients, activity) =
        model.loss_and_grad_masked_with_activity(&tokens, &targets, &mask)?;
    let mut adamw = alloy_core::optim::AdamW::new(model.weights.len(), 0.005)?;
    adamw.update_with_activity(&mut model, &update_gradients, &activity, 1.0)?;
    let adamw_max_abs = model
        .weights
        .iter()
        .zip(expected_after.iter())
        .map(|(&actual, &reference)| (actual - reference).abs())
        .fold(0.0f64, f64::max);
    let pass = (language - reference_lm).abs() <= 1e-4
        && (auxiliary - reference_aux).abs() <= 1e-4
        && (total - reference_total).abs() <= 1e-4
        && (objective - reference_total).abs() <= 1e-4
        && relative_l2 <= 5e-3
        && max_abs <= 5e-4
        && adamw_max_abs <= 5e-5;
    println!(
        "{}",
        serde_json::json!({
            "reference":fixture["reference"],
            "parameters":model.weights.len(),
            "language_loss":language,
            "reference_language_loss":reference_lm,
            "auxiliary_loss":auxiliary,
            "reference_auxiliary_loss":reference_aux,
            "total_loss":objective,
            "reference_total_loss":reference_total,
            "gradient_relative_l2":relative_l2,
            "gradient_max_absolute_error":max_abs,
            "adamw_step_max_absolute_error":adamw_max_abs,
            "passed":pass,
            "backend":"rust-cpu-f64-oracle",
            "precision_note":"Python TARS RMSNorm explicitly accumulates variance in FP32"
        })
    );
    if !pass {
        return Err(error(
            "Python TARS / Rust training-objective numerical parity failed",
        ));
    }
    Ok(())
}

#[cfg(feature = "burn-flex")]
fn run_burn_tars_parity(args: &[String]) -> Result<()> {
    use alloy_core::mesh::Fabric;
    let mut seen = std::collections::BTreeSet::new();
    for pair in args.chunks(2) {
        let flag = pair[0].as_str();
        if !matches!(flag, "--fixture" | "--backend" | "--device")
            || pair.len() != 2
            || pair[1].starts_with("--")
            || !seen.insert(flag)
        {
            return Err(error(format!("Invalid or repeated parity option: {flag}")));
        }
    }
    let fabric = match option(args, "--backend").as_deref() {
        None | Some("burn-flex") if !seen.contains("--device") => Fabric::Flex,
        Some("cuda") => Fabric::Cuda,
        Some("rocm") => Fabric::Rocm,
        _ => return Err(error("Expected burn-flex or an explicit cuda/rocm device")),
    };
    if fabric != Fabric::Flex && !(seen.contains("--fixture") && seen.contains("--device")) {
        return Err(error("GPU parity requires --fixture and --device"));
    }
    if let Some(path) = option(args, "--fixture") {
        let path = PathBuf::from(path);
        if path.is_symlink() {
            return Err(error("Source parity fixture cannot be a symbolic link"));
        }
        let value: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
        let ordinal = number(args, "--device", 0)?;
        let report = alloy_backend::burn_tars::check_python_fixture_on(value, fabric, ordinal)?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        if !report.passed {
            return Err(error("Burn and pinned Python TARS parity failed"));
        }
    } else {
        let cfg = ModelConfig {
            vocab_size: 16,
            context: 3,
            width: 8,
            heads: 2,
            ff_width: 8,
            layers: 1,
            experts: 3,
            top_k: 2,
        };
        let model = CpuModel::new(cfg, 71)?;
        let report = alloy_backend::burn_tars::parity(
            &model,
            &[1, 6, 3],
            &[6, 3, 11],
            &[true, false, true],
        )?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        if !report.passed {
            return Err(error("Burn Flex and f64 TARS oracle parity failed"));
        }
    }
    Ok(())
}

#[cfg(not(feature = "burn-flex"))]
fn run_burn_tars_parity(_args: &[String]) -> Result<()> {
    Err(error(
        "Burn TARS parity disabled; build with --features burn-flex",
    ))
}

fn usage() {
    println!(
        r#"ARcHi ALLOY-RS v{} research training runtime
Commands:
  alloy demo [--steps 3] [--out alloy-run] [--resume CHECKPOINT]
  alloy train --export PRIVATE_DIR --pin SHA64 --governance-reviewed --experimental-byte-adapter [--steps 3] [--out DIR] [--resume CHECKPOINT]
  alloy eval --checkpoint FILE --demo
  alloy eval --checkpoint FILE --export PRIVATE_DIR --pin SHA64 [--split validation|test]
  alloy inspect --checkpoint FILE
  alloy plan [--gpus 256 --tp 2 --pp 8 --dp 16 --ep 8]
  alloy backend-capabilities
  alloy dp-preflight --backend dp-cuda|dp-rocm|dp-flex --devices 0,1 [--accumulation-steps N]
  alloy dp-parity --backend dp-cuda|dp-rocm|dp-flex --devices 0,1 [--accumulation-steps 1|2] --fixture PYTHON_TRACE_JSON
  alloy burn-flex-probe             (requires --features burn-flex)
  alloy burn-tars-parity [--fixture PYTHON_TRACE_JSON]  (Burn Flex CPU reference)
  alloy burn-tars-parity --fixture PYTHON_TRACE_JSON --backend cuda|rocm --device ORDINAL
  Native backends: cpu-oracle (default), burn-flex, burn-flex-tensor, dp-flex, dp-cuda, dp-rocm.
  Parallel runs require at least two distinct devices. Devices × accumulation steps must be <= 64.
  alloy tars-parity --fixture PINNED_PYTHON_TARS_JSON
  alloy packed-inspect --export DIR --pin ADA_SHA --export-sha EXPORT_SHA --status REGISTRY [--split train|validation|test]
  alloy train-packed --export DIR --pin ADA_SHA --export-sha EXPORT_SHA --status REGISTRY [--steps 1] [--out DIR] [--resume FILE]
  alloy eval-packed --checkpoint FILE --export DIR --pin ADA_SHA --export-sha EXPORT_SHA --status REGISTRY [--split validation|test]
  alloy native-packed-inspect --release-dir DIR --pin ADA_SHA --status REGISTRY
  alloy train-native-packed --release-dir DIR --pin ADA_SHA --status REGISTRY [--backend NAME] [--devices 0,1] [--accumulation-steps N] [--steps 1] [--checkpoint-every N] [--out DIR] [--resume FILE]
  alloy eval-native-packed --release-dir DIR --pin ADA_SHA --status REGISTRY --checkpoint FILE [--split validation|test]
  (On Windows use --python python; Linux defaults to python3)

Native training preserves ADA BPE IDs and masks. Experimental single-host GPU
ranks require multi-cuda or multi-rocm. dp-flex is a CPU test using burn-flex."#,
        env!("CARGO_PKG_VERSION")
    );
}
fn run() -> Result<()> {
    let mut args = env::args().skip(1).collect::<Vec<_>>();
    if args.is_empty() {
        usage();
        return Ok(());
    }
    let command = args.remove(0);
    match command.as_str() {
        "demo" => run_train(&args, true),
        "train" => run_train(&args, false),
        "eval" => run_eval(&args),
        "inspect" => {
            let state = checkpoint::load(Path::new(&needed(&args, "--checkpoint")?))?;
            println!(
                "{}",
                serde_json::json!({
                    "config":state.model.config,
                    "parameters":state.model.weights.len(),
                    "steps":state.optimizer.step,
                    "corpus_sha256":state.training_source_sha256,
                    "release_sha256":state.release_manifest_sha256,
                    "training_backend":state.training_backend.as_deref().unwrap_or("cpu-oracle"),
                    "data_parallel":state.data_parallel,"processed_sequences":state.processed_sequences,
                    "checkpoint_verified":true
                })
            );
            Ok(())
        }
        "plan" => run_plan(&args),
        "dp-preflight" => native_packed::preflight(&args),
        "dp-parity" => native_packed::parity(&args),
        "backend-capabilities" => {
            println!(
                "{}",
                serde_json::to_string_pretty(&alloy_backend::capabilities())?
            );
            Ok(())
        }
        "burn-flex-probe" => {
            let result = alloy_backend::burn_flex_probe()?;
            println!("{}", serde_json::to_string_pretty(&result)?);
            Ok(())
        }
        "burn-tars-parity" => run_burn_tars_parity(&args),
        "tars-parity" => run_tars_parity(&args),
        "packed-inspect" => run_packed_inspect(&args),
        "train-packed" => run_packed_train(&args),
        "eval-packed" => run_packed_eval(&args),
        "native-packed-inspect" => native_packed::inspect(&args),
        "train-native-packed" => native_packed::train(&args),
        "eval-native-packed" => native_packed::evaluate(&args),
        "--version" | "-V" => {
            println!("alloy {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "-h" | "--help" | "help" => {
            usage();
            Ok(())
        }
        _ => Err(error(format!("Unknown command: {command}"))),
    }
}
fn main() {
    if let Err(err) = run() {
        eprintln!("ALLOY error: {err}");
        std::process::exit(1);
    }
}
