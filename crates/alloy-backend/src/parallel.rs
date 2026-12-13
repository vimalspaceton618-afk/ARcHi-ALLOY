//! Synchronous, single-host data parallelism. Each worker receives one row
//! per round and a full immutable model. The coordinator sums in rank order, clips
//! once and applies one optimizer step on the first device.
use crate::{
    burn_adamw,
    burn_tars::{self, BurnTarsResult},
};
use alloy_core::{
    checkpoint::{TrainingState, BURN_DP},
    data::Sequence,
    error,
    mesh::{DataParallel, Fabric},
    model::{BatchObjective, CpuModel},
    optim::AdamW,
    Result,
};
use burn::tensor::{Device, Tensor};
use serde::Serialize;
use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    thread,
};

fn device(fabric: Fabric, ordinal: usize) -> Result<Device> {
    let _ = ordinal;
    match fabric {
        Fabric::Flex => Ok(Device::flex()),
        #[cfg(feature = "multi-cuda")]
        Fabric::Cuda => Ok(Device::cuda(ordinal)),
        #[cfg(not(feature = "multi-cuda"))]
        Fabric::Cuda => Err(error("CUDA ranks require --features multi-cuda")),
        #[cfg(feature = "multi-rocm")]
        Fabric::Rocm => Ok(Device::rocm(ordinal)),
        #[cfg(not(feature = "multi-rocm"))]
        Fabric::Rocm => Err(error("ROCm ranks require --features multi-rocm")),
    }
}

fn label(fabric: Fabric) -> &'static str {
    match fabric {
        Fabric::Flex => "burn-flex-cpu-f32",
        Fabric::Cuda => "burn-cuda-f32",
        Fabric::Rocm => "burn-rocm-f32",
    }
}

#[cfg(any(feature = "multi-cuda", feature = "multi-rocm"))]
fn gpu_identity(d: &Device) -> Result<(String, String)> {
    let identity = d
        .identity()
        .ok_or_else(|| error("Runtime did not identify the GPU"))?;
    let physical = identity
        .physical
        .ok_or_else(|| error("Missing physical GPU identity"))?;
    let address = physical
        .pci_address
        .map(|x| format!("pci:{x:?}"))
        .or_else(|| physical.luid.map(|x| format!("luid:{x:?}")))
        .ok_or_else(|| {
            error("Cannot distinguish GPU ranks without a PCI address or adapter LUID")
        })?;
    Ok((
        format!("{} {} {}", identity.name, identity.fingerprint, address),
        address,
    ))
}

// Recheck placement inside worker threads and on the optimizer path.
// A changed runtime mapping must fail before committing an update.
fn bound_device(plan: &DataParallel, rank: usize) -> Result<Device> {
    let d = device(plan.fabric, plan.devices[rank])?;
    #[cfg(any(feature = "multi-cuda", feature = "multi-rocm"))]
    if plan.fabric != Fabric::Flex && gpu_identity(&d)?.0 != plan.hardware[rank] {
        return Err(error(format!("Physical device changed at rank {rank}")));
    }
    Ok(d)
}

pub(crate) struct Probe {
    pub device: Device,
    pub hardware: Option<(String, String)>,
    pub label: &'static str,
}

pub(crate) fn probe(fabric: Fabric, id: usize) -> Result<Probe> {
    let visible = match fabric {
        #[cfg(feature = "multi-cuda")]
        Fabric::Cuda => Device::enumerate(burn::tensor::DeviceType::Cuda)
            .into_vec()
            .len(),
        #[cfg(feature = "multi-rocm")]
        Fabric::Rocm => Device::enumerate(burn::tensor::DeviceType::Rocm)
            .into_vec()
            .len(),
        _ => usize::MAX,
    };
    if id >= visible {
        return Err(error(format!(
            "Device {id} unavailable ({visible} visible)"
        )));
    }
    let d = device(fabric, id)?;
    #[cfg(any(feature = "multi-cuda", feature = "multi-rocm"))]
    let hardware = if fabric == Fabric::Flex {
        None
    } else {
        Some(gpu_identity(&d)?)
    };
    #[cfg(not(any(feature = "multi-cuda", feature = "multi-rocm")))]
    let hardware = None;
    let x = Tensor::<1>::from_floats([2.0_f32, 3.0], &d);
    let values = (x.clone() * x)
        .sum()
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| error(format!("Device {id} read failed: {e}")))?;
    if values != [13.0] {
        return Err(error(format!("Device {id} arithmetic failed")));
    }
    Ok(Probe {
        device: d,
        hardware,
        label: label(fabric),
    })
}

/// Never infer hardware availability from a Cargo feature. Force computation
/// and a blocking read on every requested device before opening a run.
pub fn preflight(plan: &DataParallel) -> Result<DataParallel> {
    plan.validate()?;
    catch_unwind(AssertUnwindSafe(|| -> Result<DataParallel> {
        let mut bound = plan.clone();
        bound.hardware.clear();
        let mut addresses = std::collections::BTreeSet::new();
        for &id in &plan.devices {
            if let Some((hardware, address)) = probe(plan.fabric, id)?.hardware {
                if !addresses.insert(address) {
                    return Err(error("Multiple ranks resolve to the same physical GPU"));
                }
                bound.hardware.push(hardware);
            }
        }
        bound.validate_bound()?;
        Ok(bound)
    }))
    .map_err(|_| {
        error(
            "Device initialization failed. Check the selected runtime, drivers and visible devices",
        )
    })?
}

#[derive(Debug, Serialize)]
pub struct ParallelReport {
    pub step: u64,
    pub sequences: usize,
    pub accumulation_steps: usize,
    pub supervised_tokens: usize,
    pub objective: f64,
    pub gradient_norm: f64,
    pub active_parameters: usize,
    pub max_rank_gradient_relative_l2: f64,
}

fn check_rank(
    model: &CpuModel,
    row: &Sequence,
    objective: &BatchObjective,
    row_index: usize,
    actual: &BurnTarsResult,
) -> Result<f64> {
    let (loss, reference, active) = model.batch_contribution(row, objective)?;
    if actual.routes != objective.routes[row_index]
        || actual.present != active
        || actual.gradients.len() != reference.len()
        || !actual.total_loss.is_finite()
        || (actual.total_loss - loss).abs() > 3e-3
    {
        return Err(error(format!(
            "Row {row_index} route, activity or objective differs from FP64"
        )));
    }
    let (mut delta, mut norm) = (0., 0.);
    for (&g, r) in actual.gradients.iter().zip(reference) {
        if !g.is_finite() || !r.is_finite() || (g - r).abs() > 3e-3 {
            return Err(error(format!(
                "Row {row_index} gradient failed FP64 comparison"
            )));
        }
        delta += (g - r).powi(2);
        norm += r * r;
    }
    let relative = (delta / norm.max(1e-30_f64)).sqrt();
    if !relative.is_finite() || relative > 2e-2 {
        return Err(error(format!(
            "Row {row_index} relative gradient error {relative}"
        )));
    }
    Ok(relative)
}

pub fn train_step(
    plan: &DataParallel,
    state: &mut TrainingState,
    rows: &[Sequence],
) -> Result<ParallelReport> {
    run(plan, state, rows, |rank, model, row, objective| {
        replica(plan, rank, model, row, objective)
    })
}

fn replica(
    plan: &DataParallel,
    rank: usize,
    model: &CpuModel,
    row: &Sequence,
    objective: &BatchObjective,
) -> Result<BurnTarsResult> {
    burn_tars::execute(
        model,
        &row.input,
        &row.target,
        &row.loss_mask,
        bound_device(plan, rank)?,
        label(plan.fabric),
        Some(objective),
    )
}

struct Update {
    report: ParallelReport,
    gradients: Vec<f64>,
    present: Vec<bool>,
    routes: Vec<alloy_core::model::Routes>,
}

fn run<F>(
    plan: &DataParallel,
    state: &mut TrainingState,
    rows: &[Sequence],
    worker: F,
) -> Result<ParallelReport>
where
    F: Fn(usize, &CpuModel, &Sequence, &BatchObjective) -> Result<BurnTarsResult> + Sync,
{
    state.validate()?;
    if state.training_backend.as_deref() != Some(BURN_DP)
        || state.data_parallel.as_ref() != Some(plan)
        || rows.len() != plan.rows_per_update()?
    {
        return Err(error("Expected one row per pinned rank per round"));
    }
    let mut next = state.clone();
    let update = advance(plan, &mut next.model, &mut next.optimizer, rows, worker)?;
    next.processed_sequences = next
        .processed_sequences
        .checked_add(rows.len() as u64)
        .ok_or_else(|| error("Sequence counter overflow"))?;
    next.validate()?;
    *state = next;
    Ok(update.report)
}

fn advance<F>(
    plan: &DataParallel,
    model: &mut CpuModel,
    optimizer: &mut AdamW,
    rows: &[Sequence],
    worker: F,
) -> Result<Update>
where
    F: Fn(usize, &CpuModel, &Sequence, &BatchObjective) -> Result<BurnTarsResult> + Sync,
{
    if rows.len() != plan.rows_per_update()? {
        return Err(error("Batch size differs from pinned accumulation plan"));
    }

    // All rounds share one global LM denominator and router load distribution.
    // Keep only one round of worker gradients live. A later failure discards
    // the reduction without touching the optimizer or publishing progress.
    let objective = BatchObjective::plan(model, rows)?;
    let width = plan.devices.len();
    let mut gradients = vec![0.0; model.weights.len()];
    let mut present = vec![false; gradients.len()];
    let mut total = 0.;
    let mut max_error = 0.0_f64;
    for (round, batch) in rows.chunks_exact(width).enumerate() {
        let results = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(width);
            for (rank, row) in batch.iter().enumerate() {
                let (worker, objective, model) = (&worker, &objective, &*model);
                handles.push(
                    thread::Builder::new()
                        .spawn_scoped(scope, move || worker(rank, model, row, objective)),
                );
            }
            // Join all started ranks even if a sibling failed to start or panicked.
            handles
                .into_iter()
                .map(|handle| {
                    handle?
                        .join()
                        .unwrap_or_else(|_| Err(error("Worker panicked")))
                })
                .collect::<Vec<Result<_>>>()
        });
        for (rank, result) in results.into_iter().enumerate() {
            let result =
                result.map_err(|e| error(format!("Round {round} rank {rank} failed: {e}")))?;
            let index = round * width + rank;
            max_error = max_error.max(check_rank(model, &rows[index], &objective, index, &result)?);
            total += result.total_loss;
            for (i, &active) in result.present.iter().enumerate() {
                if active {
                    gradients[i] += result.gradients[i];
                    present[i] = true;
                }
            }
        }
    }
    if !total.is_finite() || !gradients.iter().all(|g| g.is_finite()) {
        return Err(error("Non-finite accumulated objective or gradient"));
    }
    let norm = catch_unwind(AssertUnwindSafe(|| {
        burn_adamw::update_on(
            model,
            optimizer,
            &gradients,
            &present,
            bound_device(plan, 0)?,
        )
    }))
    .map_err(|_| error("Rank zero optimizer failed"))??;
    let report = ParallelReport {
        step: optimizer.step,
        sequences: rows.len(),
        accumulation_steps: plan.accumulation_steps,
        supervised_tokens: objective.supervised(),
        objective: total,
        gradient_norm: norm,
        active_parameters: present.iter().filter(|&&v| v).count(),
        max_rank_gradient_relative_l2: max_error,
    };
    Ok(Update {
        report,
        gradients,
        present,
        routes: objective.routes,
    })
}

#[derive(serde::Deserialize)]
struct Trace {
    config: alloy_core::model::ModelConfig,
    weights: Vec<f64>,
    steps: Vec<TraceStep>,
}
#[derive(serde::Deserialize)]
struct TraceStep {
    input: Vec<Vec<usize>>,
    target: Vec<Vec<usize>>,
    mask: Vec<Vec<bool>>,
    routes: alloy_core::model::Routes,
    total_loss: f64,
    gradient_norm: f64,
    gradients: Vec<f64>,
    present: Vec<bool>,
    after_adamw: Vec<f64>,
    first: Vec<f64>,
    second: Vec<f64>,
    individual_steps: Vec<u64>,
}

/// Compare the same worker, reduction and optimizer code with one independent
/// batched PyTorch graph. Never reload reference weights between steps.
pub fn parity(plan: &DataParallel, fixture: serde_json::Value) -> Result<serde_json::Value> {
    use burn_tars::max_error;
    plan.validate_bound()?;
    if fixture["reference"] != "Python TARS tars.neural.TarsSparseTransformer"
        || plan.devices.len() != 2
    {
        return Err(error(
            "Expected pinned Python TARS fixture and exactly two ranks",
        ));
    }
    let key = match plan.accumulation_steps {
        1 => "parallel",
        2 => "parallel_accumulated",
        _ => return Err(error("Pinned parity supports one or two rounds")),
    };
    let size = plan.rows_per_update()?;
    let trace: Trace = serde_json::from_value(fixture[key].clone())?;
    if trace.steps.len() != 4 {
        return Err(error("Expected four batched updates"));
    }
    let mut model = CpuModel {
        config: trace.config,
        weights: trace
            .weights
            .into_iter()
            .map(|x| f64::from(x as f32))
            .collect(),
    };
    model.validate()?;
    let mut opt = AdamW::new(model.weights.len(), 0.005)?;
    let mut maxima = [0.0_f64; 6];
    let mut step_digests = Vec::with_capacity(trace.steps.len());
    for step in trace.steps {
        if step.input.len() != size || step.target.len() != size || step.mask.len() != size {
            return Err(error("Invalid Python batch size"));
        }
        let rows = step
            .input
            .into_iter()
            .zip(step.target)
            .zip(step.mask)
            .map(|((input, target), loss_mask)| Sequence {
                input,
                target,
                loss_mask,
            })
            .collect::<Vec<_>>();
        let result = advance(plan, &mut model, &mut opt, &rows, |rank, m, row, obj| {
            replica(plan, rank, m, row, obj)
        })?;
        let routes: Vec<Vec<_>> = (0..model.config.layers)
            .map(|l| {
                result
                    .routes
                    .iter()
                    .flat_map(|r| r[l].iter().cloned())
                    .collect()
            })
            .collect();
        if routes != step.routes
            || result.present != step.present
            || opt.individual_steps != step.individual_steps
        {
            return Err(error(format!(
                "Batched routes, activity or clocks differ at step {}",
                opt.step
            )));
        }
        let errors = [
            (result.report.objective - step.total_loss).abs(),
            (result.report.gradient_norm - step.gradient_norm).abs(),
            max_error(&result.gradients, &step.gradients)?,
            max_error(&model.weights, &step.after_adamw)?,
            max_error(&opt.first, &step.first)?,
            max_error(&opt.second, &step.second)?,
        ];
        for ((max, err), limit) in maxima
            .iter_mut()
            .zip(errors)
            .zip([3e-3, 5e-4, 5e-4, 5e-5, 5e-5, 5e-7])
        {
            if !err.is_finite() || err > limit {
                return Err(error(format!(
                    "Batched parity failed at step {}: {errors:?}",
                    opt.step
                )));
            }
            *max = max.max(err);
        }
        // Compare the complete numerical trajectory across independent processes.
        // Never export the weights, gradients, or optimizer tensors in the report.
        let bytes = serde_json::to_vec(&(
            &result.report,
            &result.gradients,
            &result.present,
            &routes,
            &model.weights,
            &opt,
        ))?;
        step_digests.push(alloy_core::data::sha256(&bytes));
    }
    Ok(
        serde_json::json!({"passed":true,"placement":plan,"steps":opt.step,"routes_activity_and_clocks_match":true,
        "step_sha256":step_digests, "optimizer_device":plan.devices[0],
        "max_absolute_error":{"objective":maxima[0],"norm":maxima[1],"gradient":maxima[2],"weight":maxima[3],"first":maxima[4],"second":maxima[5]}}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_core::{model::ModelConfig, native_packed::Cursor};

    fn fixture() -> (DataParallel, TrainingState, Vec<Sequence>) {
        let plan = DataParallel {
            fabric: Fabric::Flex,
            devices: vec![0, 1],
            hardware: Vec::new(),
            accumulation_steps: 1,
        };
        let mut model = CpuModel::new(
            ModelConfig {
                vocab_size: 16,
                context: 3,
                width: 8,
                heads: 2,
                ff_width: 8,
                layers: 1,
                experts: 4,
                top_k: 1,
            },
            41,
        )
        .unwrap();
        for w in &mut model.weights {
            *w = f64::from(*w as f32);
        }
        let state = TrainingState {
            optimizer: AdamW::new(model.weights.len(), 0.005).unwrap(),
            model,
            processed_sequences: 0,
            training_source_sha256: "a".repeat(64),
            release_manifest_sha256: Some("a".repeat(64)),
            tokenizer_sha256: Some("b".repeat(64)),
            export_manifest_sha256: None,
            native_cursor: Some(Cursor::default()),
            training_backend: Some(BURN_DP.into()),
            data_parallel: Some(plan.clone()),
        };
        let rows = vec![
            Sequence {
                input: vec![1, 6, 3],
                target: vec![6, 3, 11],
                loss_mask: vec![true, false, true],
            },
            Sequence {
                input: vec![5],
                target: vec![4],
                loss_mask: vec![false],
            },
        ];
        (plan, state, rows)
    }

    #[test]
    fn rejects_missing_duplicate_and_reordered_ranks() {
        let (mut plan, mut state, rows) = fixture();
        assert!(train_step(&plan, &mut state, &rows[..1]).is_err());
        plan.devices.reverse();
        assert!(train_step(&plan, &mut state, &rows).is_err());
        for ids in [vec![], vec![0], vec![1, 1]] {
            plan.devices = ids;
            assert!(preflight(&plan).is_err());
        }
    }

    #[test]
    fn failed_panicked_or_corrupt_rank_cannot_advance_state() {
        let (plan, mut state, rows) = fixture();
        let before = serde_json::to_vec(&state).unwrap();
        for failure in 0..4 {
            let result = run(&plan, &mut state, &rows, |rank, m, row, obj| {
                let mut output = replica(&plan, rank, m, row, obj)?;
                if rank == 1 {
                    match failure {
                        0 => return Err(error("injected rank loss")),
                        1 => panic!("injected worker panic"),
                        2 => output.gradients[0] = f64::NAN,
                        _ => output.routes.clear(),
                    }
                }
                Ok(output)
            });
            assert!(result.is_err());
            assert_eq!(before, serde_json::to_vec(&state).unwrap());
        }
        let report = train_step(&plan, &mut state, &rows).unwrap();
        assert_eq!(
            (
                report.step,
                report.supervised_tokens,
                state.processed_sequences
            ),
            (1, 2, 2)
        );
        assert_eq!(state.native_cursor, Some(Cursor::default()));
        assert!(state.optimizer.individual_steps.contains(&0));
        state.processed_sequences = 1;
        assert!(state.validate().is_err());
    }

    #[test]
    fn two_rounds_match_four_ranks_and_commit_only_after_the_last_row() {
        let (mut plan, mut state, mut rows) = fixture();
        let mut wide_plan = plan.clone();
        wide_plan.devices = vec![0, 1, 2, 3];
        let mut wide = state.clone();
        wide.data_parallel = Some(wide_plan.clone());
        plan.accumulation_steps = 2;
        state.data_parallel = Some(plan.clone());
        rows.extend([
            Sequence {
                input: vec![3, 9],
                target: vec![9, 1],
                loss_mask: vec![false, true],
            },
            Sequence {
                input: vec![7, 4],
                target: vec![4, 5],
                loss_mask: vec![true, true],
            },
        ]);
        let before = serde_json::to_vec(&state).unwrap();
        assert!(train_step(&plan, &mut state, &rows[..2]).is_err());
        let failure = run(&plan, &mut state, &rows, |rank, model, row, obj| {
            if rank == 1 && row.input == [7, 4] {
                return Err(error("injected last-round failure"));
            }
            replica(&plan, rank, model, row, obj)
        })
        .unwrap_err();
        assert!(failure.to_string().contains("last-round failure"));
        assert_eq!(serde_json::to_vec(&state).unwrap(), before);
        for step in 1..=2 {
            let a = train_step(&plan, &mut state, &rows).unwrap();
            let b = train_step(&wide_plan, &mut wide, &rows).unwrap();
            assert_eq!((a.step, a.sequences, a.supervised_tokens), (step, 4, 5));
            assert_eq!(a.objective, b.objective);
            assert_eq!(a.gradient_norm, b.gradient_norm);
            assert_eq!(state.model.weights, wide.model.weights);
            assert_eq!(state.optimizer.first, wide.optimizer.first);
            assert_eq!(state.optimizer.second, wide.optimizer.second);
            assert_eq!(
                state.optimizer.individual_steps,
                wide.optimizer.individual_steps
            );
            assert_eq!(state.processed_sequences, 4 * step);
            rows.rotate_left(1);
        }
        state.processed_sequences /= 2;
        assert!(state.validate().is_err());
    }

    #[test]
    fn four_ranks_commit_once_and_empty_global_batch_fails() {
        let (mut plan, mut state, mut rows) = fixture();
        plan.devices = vec![0, 1, 2, 3];
        state.data_parallel = Some(plan.clone());
        rows.extend(rows.clone());
        let report = train_step(&plan, &mut state, &rows).unwrap();
        assert_eq!(
            (
                report.step,
                report.supervised_tokens,
                state.processed_sequences
            ),
            (1, 4, 4)
        );
        for row in &mut rows {
            row.loss_mask.fill(false);
        }
        assert!(train_step(&plan, &mut state, &rows).is_err());
        assert_eq!(state.optimizer.step, 1);
    }
}
