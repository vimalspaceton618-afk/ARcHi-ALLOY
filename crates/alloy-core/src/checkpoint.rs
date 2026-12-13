//! Checked, atomically written single-host checkpoints with optimizer + cursor state.
//! This is a single-process reference, NOT a distributed checkpoint format.
use crate::{data::sha256, error, model::CpuModel, optim::AdamW, Result};
use serde::{Deserialize, Serialize};
use std::{fs, io::Write, path::Path};

pub const BURN_DP: &str = "burn-dp-f32-host-sum-v1";
pub const BURN_HOST: &str = "burn-flex-cpu-f32";
pub const BURN_TENSOR: &str = "burn-flex-cpu-f32-tensor-adamw";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainingState {
    pub model: CpuModel,
    pub optimizer: AdamW,
    pub processed_sequences: u64,
    pub training_source_sha256: String,
    pub release_manifest_sha256: Option<String>,
    /// Required on new packed checkpoints; None for legacy CPU byte checkpoints.
    #[serde(default)]
    pub tokenizer_sha256: Option<String>,
    #[serde(default)]
    pub export_manifest_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_cursor: Option<crate::native_packed::Cursor>,
    /// Explicit identity for opt-in Burn FP32 training. Omitted
    /// in legacy v1-v3 CPU checkpoints for backward compatibility.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_parallel: Option<crate::mesh::DataParallel>,
}
impl TrainingState {
    pub fn validate(&self) -> Result<()> {
        self.model.validate()?;
        self.optimizer.validate(self.model.weights.len())?;
        if let Some(backend) = self.training_backend.as_deref() {
            if !matches!(backend, BURN_HOST | BURN_TENSOR | BURN_DP)
                || self.optimizer.individual_steps.len() != self.model.weights.len()
                || self.native_cursor.is_none()
                || self.release_manifest_sha256.is_none()
            {
                return Err(error(
                    "Unsupported or incomplete checkpoint backend identity",
                ));
            }
        }
        if matches!(
            self.training_backend.as_deref(),
            Some(BURN_TENSOR | BURN_DP)
        ) && (!self
            .model
            .weights
            .iter()
            .chain(&self.optimizer.first)
            .chain(&self.optimizer.second)
            .all(|&x| f64::from(x as f32) == x)
            || self.optimizer.second.iter().any(|&x| x < 0.0))
        {
            return Err(error(
                "Tensor checkpoint requires exact FP32 weights and valid FP32 moments",
            ));
        }
        if self.data_parallel.is_some() != (self.training_backend.as_deref() == Some(BURN_DP)) {
            return Err(error("Checkpoint backend and rank placement disagree"));
        }
        let width = if let Some(plan) = &self.data_parallel {
            plan.validate_bound()?;
            plan.rows_per_update()? as u64
        } else {
            1
        };
        if self.optimizer.step.checked_mul(width) != Some(self.processed_sequences) {
            return Err(error("Training cursor and optimizer step disagree"));
        }
        if self.training_source_sha256.len() != 64 {
            return Err(error("Invalid corpus SHA pin"));
        }
        if self.native_cursor.is_some() {
            if self.export_manifest_sha256.is_some()
                || self.tokenizer_sha256.is_none()
                || self.release_manifest_sha256.as_deref() != Some(&self.training_source_sha256)
                || !crate::packed::sha_valid(&self.training_source_sha256)
            {
                return Err(error("Invalid native ADA checkpoint lineage"));
            }
        } else if self.tokenizer_sha256.is_some() != self.export_manifest_sha256.is_some() {
            return Err(error("Incomplete packed-export checkpoint lineage"));
        }
        for sha in [&self.tokenizer_sha256, &self.export_manifest_sha256]
            .into_iter()
            .flatten()
        {
            if sha.len() != 64
                || !sha
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            {
                return Err(error("Invalid checkpoint lineage SHA-256"));
            }
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct Envelope {
    format: String,
    payload_sha256: String,
    payload_json: String,
}
fn format_for(state: &TrainingState) -> &'static str {
    match state.training_backend.as_deref() {
        Some(BURN_DP)
            if state
                .data_parallel
                .as_ref()
                .is_some_and(|p| p.accumulation_steps > 1) =>
        {
            "alloy-dp-checkpoint-v7"
        }
        Some(BURN_DP) => "alloy-dp-checkpoint-v6",
        Some(BURN_TENSOR) => "alloy-cpu-checkpoint-v5",
        Some(BURN_HOST) => "alloy-cpu-checkpoint-v4",
        _ if state.native_cursor.is_some() => "alloy-cpu-checkpoint-v3",
        _ if state.export_manifest_sha256.is_some() => "alloy-cpu-checkpoint-v2",
        _ => "alloy-cpu-checkpoint-v1",
    }
}

pub fn save(path: &Path, state: &TrainingState) -> Result<()> {
    state.validate()?;
    let serialized = serde_json::to_vec(state)?;
    let envelope = Envelope {
        format: format_for(state).into(),
        payload_sha256: sha256(&serialized),
        payload_json: String::from_utf8(serialized)?,
    };
    let encoded = serde_json::to_vec_pretty(&envelope)?;
    publish(path, |stream| stream.write_all(&encoded))
}

/// A failed writer owns only the file it created. A left-over staging file
/// after process death must neither block a retry nor be adopted by one.
fn publish(path: &Path, write: impl FnOnce(&mut fs::File) -> std::io::Result<()>) -> Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);

    let parent = path
        .parent()
        .ok_or_else(|| error("Checkpoint requires a parent directory"))?;
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    fs::create_dir_all(parent)?;
    let (temp, mut stream) = loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let temp = parent.join(format!(".alloy-{}-{id}.tmp", std::process::id()));
        match fs::File::create_new(&temp) {
            Ok(stream) => break (temp, stream),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    let written = write(&mut stream).and_then(|()| stream.sync_all());
    drop(stream);
    if let Err(e) = written.and_then(|()| fs::rename(&temp, path)) {
        let _ = fs::remove_file(&temp);
        return Err(e.into());
    }
    // Rename has already published a complete file. Report a failed directory
    // sync to the caller, since crash durability would then be uncertain.
    #[cfg(unix)]
    fs::File::open(parent)?.sync_all()?;
    Ok(())
}

pub fn load(path: &Path) -> Result<TrainingState> {
    if path.is_symlink() {
        return Err(error("Symlinked checkpoint not allowed"));
    }
    let envelope: Envelope = serde_json::from_slice(&fs::read(path)?)?;
    let digest = sha256(envelope.payload_json.as_bytes());
    if digest != envelope.payload_sha256 {
        return Err(error("Checkpoint integrity failure"));
    }
    let state: TrainingState = serde_json::from_str(&envelope.payload_json)?;
    state.validate()?;
    if envelope.format != format_for(&state) {
        return Err(error("Checkpoint schema does not match backend or lineage"));
    }
    Ok(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelConfig;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn staged_write_and_rename_failures_preserve_the_previous_generation() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("alloy-publish-{stamp}"));
        let path = dir.join("checkpoint.json");
        publish(&path, |file| file.write_all(b"committed")).unwrap();
        let failed = publish(&path, |file| {
            file.write_all(b"partial")?;
            Err(std::io::Error::other("injected failure"))
        });
        assert!(failed.is_err());
        assert_eq!(fs::read(&path).unwrap(), b"committed");
        let occupied = dir.join("directory");
        fs::create_dir(&occupied).unwrap();
        assert!(publish(&occupied, |file| file.write_all(b"new")).is_err());
        assert!(occupied.is_dir());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        publish(&path, |file| file.write_all(b"retried")).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"retried");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn legacy_v1_without_new_identity_fields_is_readable() {
        use std::time::{SystemTime, UNIX_EPOCH};
        let cfg = ModelConfig {
            vocab_size: 8,
            context: 2,
            width: 8,
            heads: 2,
            ff_width: 8,
            layers: 1,
            experts: 2,
            top_k: 1,
        };
        let model = CpuModel::new(cfg, 23).unwrap();
        let opt = AdamW::new(model.weights.len(), 0.001).unwrap();
        let mut payload = serde_json::to_value(TrainingState {
            model,
            optimizer: opt,
            processed_sequences: 0,
            training_source_sha256: "0".repeat(64),
            release_manifest_sha256: None,
            tokenizer_sha256: None,
            export_manifest_sha256: None,
            native_cursor: None,
            data_parallel: None,
            training_backend: None,
        })
        .unwrap();
        let obj = payload.as_object_mut().unwrap();
        obj.remove("tokenizer_sha256");
        obj.remove("export_manifest_sha256");
        obj.get_mut("optimizer")
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove("individual_steps");
        let bytes = serde_json::to_vec(&payload).unwrap();
        let envelope = Envelope {
            format: "alloy-cpu-checkpoint-v1".into(),
            payload_sha256: sha256(&bytes),
            payload_json: String::from_utf8(bytes).unwrap(),
        };
        let path = std::env::temp_dir().join(format!(
            "alloy-legacy-checkpoint-{}.json",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::write(&path, serde_json::to_vec(&envelope).unwrap()).unwrap();
        let loaded = load(&path).unwrap();
        assert!(loaded.optimizer.individual_steps.is_empty());
        assert_eq!(loaded.tokenizer_sha256, None);
        assert_eq!(loaded.export_manifest_sha256, None);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn v2_identity_is_restored_and_incomplete_lineage_is_refused() {
        use std::time::{SystemTime, UNIX_EPOCH};
        let cfg = ModelConfig {
            vocab_size: 8,
            context: 2,
            width: 8,
            heads: 2,
            ff_width: 8,
            layers: 1,
            experts: 2,
            top_k: 1,
        };
        let model = CpuModel::new(cfg, 23).unwrap();
        let state = TrainingState {
            optimizer: AdamW::new(model.weights.len(), 0.001).unwrap(),
            model,
            processed_sequences: 0,
            training_source_sha256: "0".repeat(64),
            release_manifest_sha256: Some("a".repeat(64)),
            tokenizer_sha256: Some("b".repeat(64)),
            export_manifest_sha256: Some("c".repeat(64)),
            native_cursor: None,
            data_parallel: None,
            training_backend: None,
        };
        let path = std::env::temp_dir().join(format!(
            "alloy-v2-{}.json",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        save(&path, &state).unwrap();
        let loaded = load(&path).unwrap();
        assert_eq!(loaded.tokenizer_sha256, state.tokenizer_sha256);
        assert_eq!(loaded.export_manifest_sha256, state.export_manifest_sha256);
        let mut damaged = loaded;
        damaged.export_manifest_sha256 = None;
        assert!(save(&path, &damaged).is_err());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn checkpoint_roundtrip_and_corruption_detected() {
        let cfg = ModelConfig {
            vocab_size: 8,
            context: 2,
            width: 2,
            heads: 1,
            ff_width: 3,
            layers: 1,
            experts: 2,
            top_k: 1,
        };
        let model = CpuModel::new(cfg, 123).unwrap();
        let optimizer = AdamW::new(model.weights.len(), 0.001).unwrap();
        let state = TrainingState {
            model,
            optimizer,
            processed_sequences: 0,
            training_source_sha256: "0".repeat(64),
            release_manifest_sha256: None,
            tokenizer_sha256: None,
            export_manifest_sha256: None,
            native_cursor: None,
            data_parallel: None,
            training_backend: None,
        };
        let path = std::env::temp_dir().join(format!(
            "alloy-checkpoint-{}.json",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        save(&path, &state).unwrap();
        let loaded = load(&path).unwrap();
        assert_eq!(loaded.model.weights, state.model.weights);
        let mut altered = fs::read_to_string(&path).unwrap();
        altered = altered.replacen("\"payload_sha256\": \"", "\"payload_sha256\": \"0", 1);
        fs::write(&path, altered).unwrap();
        assert!(load(&path).is_err());
        fs::remove_file(path).unwrap();
    }
}
