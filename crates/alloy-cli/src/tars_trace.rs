use alloy_core::{
    checkpoint::{self, TrainingState},
    error,
    model::{CpuModel, ModelConfig},
    optim::AdamW,
    Result,
};
use serde::Deserialize;
use std::{
    fs,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Deserialize)]
struct Case {
    name: String,
    config: ModelConfig,
    weights: Vec<f64>,
    steps: Vec<Step>,
}

#[derive(Deserialize)]
struct Step {
    input: Vec<usize>,
    target: Vec<usize>,
    mask: Vec<bool>,
    routes: alloy_core::model::Routes,
    logits: Vec<f64>,
    language_loss: f64,
    router_aux_loss: f64,
    total_loss: f64,
    gradient_norm: f64,
    gradients: Vec<f64>,
    present: Vec<bool>,
    after_adamw: Vec<f64>,
    first: Vec<f64>,
    second: Vec<f64>,
    individual_steps: Vec<u64>,
}

fn errors(actual: &[f64], expected: &[f64]) -> Result<(f64, f64)> {
    if actual.len() != expected.len() {
        return Err(error("Python/Rust parameter count differs"));
    }
    let mut max = 0.0f64;
    let mut squared_error = 0.0;
    let mut squared_reference = 0.0;
    for (&a, &b) in actual.iter().zip(expected) {
        if !a.is_finite() || !b.is_finite() {
            return Err(error("Non-finite parity data"));
        }
        max = max.max((a - b).abs());
        squared_error += (a - b).powi(2);
        squared_reference += b.powi(2);
    }
    Ok((max, (squared_error / squared_reference.max(1e-30)).sqrt()))
}

fn run_step(state: &mut TrainingState, step: &Step) -> Result<f64> {
    let (objective, gradients, active) =
        state
            .model
            .loss_and_grad_masked_with_activity(&step.input, &step.target, &step.mask)?;
    if active != step.present {
        return Err(error("Python grad=None and Rust parameter activity differ"));
    }
    let norm = state
        .optimizer
        .update_with_activity(&mut state.model, &gradients, &active, 1.0)?;
    state.processed_sequences += 1;
    let (grad_abs, grad_relative) = errors(&gradients, &step.gradients)?;
    let (weights_abs, _) = errors(&state.model.weights, &step.after_adamw)?;
    let (first_abs, _) = errors(&state.optimizer.first, &step.first)?;
    let (second_abs, _) = errors(&state.optimizer.second, &step.second)?;
    println!(
        "{}",
        serde_json::json!({
            "step": state.optimizer.step, "gradient_max_absolute_error": grad_abs,
            "gradient_relative_l2": grad_relative, "weight_max_absolute_error": weights_abs,
            "moment_first_max_absolute_error": first_abs, "moment_second_max_absolute_error": second_abs,
        })
    );
    if (objective - step.total_loss).abs() > 1e-4
        || (norm - step.gradient_norm).abs() > 5e-4
        || grad_relative > 5e-3
        || grad_abs > 5e-4
        || weights_abs > 5e-5
        || first_abs > 5e-5
        || second_abs > 5e-7
        || state.optimizer.individual_steps != step.individual_steps
    {
        return Err(error("Python/Rust multi-step numerical parity failed"));
    }
    Ok(objective)
}

fn check_case(case: Case, path: &Path) -> Result<()> {
    let model = CpuModel {
        config: case.config,
        weights: case.weights,
    };
    model.validate()?;
    if case.steps.len() < 2 {
        return Err(error("Parity trace needs multiple updates"));
    }
    let mut continuous = TrainingState {
        optimizer: AdamW::new(model.weights.len(), 0.005)?,
        model,
        processed_sequences: 0,
        training_source_sha256: "0".repeat(64),
        release_manifest_sha256: None,
        tokenizer_sha256: None,
        export_manifest_sha256: None,
        native_cursor: None,
        data_parallel: None,
        training_backend: None,
    };
    println!(
        "{}",
        serde_json::json!({ "case": case.name, "parameters": continuous.model.weights.len() })
    );
    let mut resumed = None;
    for (i, step) in case.steps.iter().enumerate() {
        let trace = continuous.model.forward_trace(&step.input)?;
        let (logit_error, _) = errors(&trace.logits, &step.logits)?;
        if trace.routes != step.routes || logit_error > 1e-4 {
            return Err(error(format!(
                "Python/Rust ordered routes or logits differ at step {}",
                i + 1
            )));
        }
        let (language, aux, total) =
            continuous
                .model
                .loss_components_masked(&step.input, &step.target, &step.mask)?;
        if (language - step.language_loss).abs() > 1e-4
            || (aux - step.router_aux_loss).abs() > 1e-4
            || (total - step.total_loss).abs() > 1e-4
        {
            return Err(error("Python/Rust loss components differ"));
        }
        let objective = run_step(&mut continuous, step)?;
        if i == 0 {
            // ALLOY requires at least one supervised token per packed block.
            let disabled = vec![false; step.mask.len()];
            if continuous
                .model
                .loss_and_grad_masked(&step.input, &step.target, &disabled)
                .is_ok()
            {
                return Err(error("All-masked batch was accepted"));
            }
            checkpoint::save(path, &continuous)?;
            resumed = Some(checkpoint::load(path)?);
        } else if let Some(state) = &mut resumed {
            if run_step(state, step)? != objective {
                return Err(error(
                    "Restarted objective differs from uninterrupted execution",
                ));
            }
        }
        if let Some(state) = &resumed {
            if serde_json::to_vec(state)? != serde_json::to_vec(&continuous)? {
                return Err(error("Disk restart changed the numerical training trace"));
            }
        }
    }
    Ok(())
}

pub fn check(cases: serde_json::Value) -> Result<()> {
    let cases: Vec<Case> = serde_json::from_value(cases)?;
    if cases.is_empty() {
        return Err(error("No TARS parity cases"));
    }
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir =
        std::env::temp_dir().join(format!("alloy-tars-parity-{}-{stamp}", std::process::id()));
    fs::create_dir(&dir)?;
    let path = dir.join("checkpoint.json");
    let result = cases.into_iter().try_for_each(|case| {
        let name = case.name.clone();
        check_case(case, &path).map_err(|err| error(format!("{name}: {err}")))
    });
    if path.is_file() {
        fs::remove_file(&path)?;
    }
    fs::remove_dir(dir)?;
    result
}
