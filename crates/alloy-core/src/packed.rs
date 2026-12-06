//! Verified small-release ADA-Datasets packed-token reader for the Rust CPU oracle.
//! The Python ADA-Datasets loader authoritatively validates the source Parquet,
//! schema and governance status. This reader independently validates the
//! exported immutable payload and loss masks using two off-band SHA pins.
//! A real multi-terabyte release requires an incremental streaming backend.
use crate::{
    data::{sha256, Corpus, Sequence},
    error, Result,
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs, path::Path};

const MAX_SPLIT_BYTES: u64 = 16 * 1024 * 1024;
const MAX_BLOCKS: usize = 4096;
const SPLITS: [&str; 3] = ["train", "validation", "test"];

#[derive(Clone, Debug, Serialize)]
pub struct PackedInfo {
    pub vocab_size: usize,
    pub sequence_length: usize,
    pub tokenizer_sha256: String,
    pub release_manifest_sha256: String,
    pub export_manifest_sha256: String,
    pub blocks: BTreeMap<String, usize>,
    pub active_targets: BTreeMap<String, usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackedRecord {
    input_ids: Vec<usize>,
    loss_mask: Vec<bool>,
}

pub(crate) fn sha_valid(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn checked_file(root: &Path, file: &str) -> Result<Vec<u8>> {
    if file.contains('/') || file.contains('\\') || file == "." || file == ".." {
        return Err(error("Pack file must have a flat relative filename"));
    }
    let path = root.join(file);
    if path.is_symlink() || !path.is_file() || fs::metadata(&path)?.len() > MAX_SPLIT_BYTES {
        return Err(error(format!(
            "Unsafe, missing or oversized packed file: {file}"
        )));
    }
    Ok(fs::read(path)?)
}

/// Returns a fully checked corpus for one split and a verified release summary.
/// Rejects oversized source releases. This is not yet a streaming production loader.
pub fn load(
    root: &Path,
    release_pin: &str,
    export_pin: &str,
    split: &str,
) -> Result<(Corpus, PackedInfo)> {
    if !SPLITS.contains(&split) || !sha_valid(release_pin) || !sha_valid(export_pin) {
        return Err(error("Invalid split or missing independent SHA pins"));
    }
    if root.is_symlink() || !root.is_dir() {
        return Err(error(
            "Packed release must be an existing regular directory",
        ));
    }
    let raw_manifest = checked_file(root, "manifest.json")?;
    if sha256(&raw_manifest) != export_pin {
        return Err(error("Export manifest integrity mismatch"));
    }
    let metadata: serde_json::Value = serde_json::from_slice(&raw_manifest)?;
    if metadata["format"] != "alloy-ada-packed-v1"
        || metadata["schema_version"] != 1
        || metadata["release_manifest_sha256"].as_str() != Some(release_pin)
    {
        return Err(error(
            "Unexpected packed-release schema or original ADA release SHA",
        ));
    }
    let tokenizer_pin = metadata["tokenizer_sha256"]
        .as_str()
        .ok_or_else(|| error("Missing tokenizer pin"))?;
    if !sha_valid(tokenizer_pin) {
        return Err(error("Invalid tokenizer SHA-256"));
    }
    let vocab = metadata["vocab_size"]
        .as_u64()
        .ok_or_else(|| error("Missing vocabulary size"))?;
    let width = metadata["sequence_length"]
        .as_u64()
        .ok_or_else(|| error("Missing sequence length"))?;
    if !(2..=32).contains(&width) || !(2..=512).contains(&vocab) {
        return Err(error(
            "Packed release exceeds CPU reference limits (32 context / 512 vocab)",
        ));
    }
    let vocab = usize::try_from(vocab)?;
    let width = usize::try_from(width)?;
    let specials = metadata["special_tokens"]
        .as_object()
        .ok_or_else(|| error("Missing special tokens"))?;
    if specials.len() != 4 {
        return Err(error("Incorrect ADA special-token count"));
    }
    let mut special_ids = Vec::with_capacity(4);
    for name in ["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"] {
        let id = specials
            .get(name)
            .and_then(|x| x.as_u64())
            .ok_or_else(|| error("Invalid ADA special token mapping"))?;
        if id >= vocab as u64 || special_ids.contains(&id) {
            return Err(error("Duplicate or out-of-range special token ID"));
        }
        special_ids.push(id);
    }
    let pad = usize::try_from(special_ids[0])?;
    let bos = usize::try_from(special_ids[2])?;
    let all_splits = metadata["splits"]
        .as_object()
        .ok_or_else(|| error("Missing split metadata"))?;
    if all_splits.len() != SPLITS.len() {
        return Err(error("Incorrect release split count"));
    }
    let mut summary = PackedInfo {
        vocab_size: vocab,
        sequence_length: width,
        tokenizer_sha256: tokenizer_pin.to_string(),
        release_manifest_sha256: release_pin.to_string(),
        export_manifest_sha256: export_pin.to_string(),
        blocks: BTreeMap::new(),
        active_targets: BTreeMap::new(),
    };
    let mut selected = None;
    for name in SPLITS {
        let entry = all_splits
            .get(name)
            .ok_or_else(|| error("Missing release split"))?;
        let expected_file = format!("{name}.jsonl");
        if entry["file"].as_str() != Some(expected_file.as_str()) {
            return Err(error("Unexpected packed split file name"));
        }
        let expected_sha = entry["sha256"]
            .as_str()
            .ok_or_else(|| error("Split has no checksum"))?;
        if !sha_valid(expected_sha) {
            return Err(error("Malformed packed split checksum"));
        }
        let bytes = checked_file(root, &expected_file)?;
        if sha256(&bytes) != expected_sha {
            return Err(error(format!("Tampered {name} split")));
        }
        let source = std::str::from_utf8(&bytes)?;
        let mut sequences = Vec::new();
        let mut active = 0usize;
        for line in source.lines() {
            if line.trim().is_empty() {
                return Err(error("Empty JSONL line in packed release"));
            }
            let row: PackedRecord = serde_json::from_str(line)?;
            if row.input_ids.len() != width + 1
                || row.loss_mask.len() != width
                || row.input_ids.iter().any(|&id| id >= vocab)
            {
                return Err(error("Bad token ID, shape or mask in packed block"));
            }
            if row.input_ids[0] == pad
                || row
                    .input_ids
                    .iter()
                    .skip_while(|&&id| id != pad)
                    .any(|&id| id != pad)
            {
                return Err(error("Invalid packed-token padding boundary"));
            }
            let expected_mask = row.input_ids[1..].iter().map(|&id| id != pad && id != bos);
            if !row.loss_mask.iter().copied().eq(expected_mask) || !row.loss_mask.contains(&true) {
                return Err(error("Packed loss mask differs from ADA token roles"));
            }
            active += row.loss_mask.iter().filter(|&&x| x).count();
            sequences.push(Sequence {
                input: row.input_ids[..width].to_vec(),
                target: row.input_ids[1..].to_vec(),
                loss_mask: row.loss_mask,
            });
            if sequences.len() > MAX_BLOCKS {
                return Err(error("CPU oracle block limit exceeded"));
            }
        }
        let claimed_blocks = entry["block_count"]
            .as_u64()
            .ok_or_else(|| error("Missing block count"))?;
        let claimed_active = entry["active_targets"]
            .as_u64()
            .ok_or_else(|| error("Missing active target count"))?;
        if claimed_blocks != sequences.len() as u64
            || claimed_active != active as u64
            || sequences.is_empty()
        {
            return Err(error(format!(
                "Packed {name} count or active-target mismatch"
            )));
        }
        summary.blocks.insert(name.to_string(), sequences.len());
        summary.active_targets.insert(name.to_string(), active);
        if split == name {
            selected = Some(Corpus {
                sequences,
                corpus_sha256: expected_sha.to_string(),
                release_sha256: Some(release_pin.to_string()),
                tokenizer_sha256: Some(tokenizer_pin.to_string()),
                export_manifest_sha256: Some(export_pin.to_string()),
                split: name.to_string(),
            });
        }
    }
    Ok((selected.ok_or_else(|| error("Split not present"))?, summary))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn fixture() -> (std::path::PathBuf, String, String) {
        let dir = std::env::temp_dir().join(format!(
            "alloy-packed-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        let release = "a".repeat(64);
        let mut splits = serde_json::Map::new();
        for name in SPLITS {
            let row = serde_json::json!({
                "input_ids": [2, 5, 6, 7, 0],
                "loss_mask": [true, true, true, false]
            })
            .to_string()
                + "\n";
            let file = format!("{name}.jsonl");
            fs::write(dir.join(&file), &row).unwrap();
            splits.insert(
                name.into(),
                serde_json::json!({
                    "file":file, "sha256":sha256(row.as_bytes()),
                    "block_count":1,"active_targets":3
                }),
            );
        }
        let manifest = serde_json::json!({
            "format":"alloy-ada-packed-v1", "schema_version":1,
            "release_manifest_sha256":release,
            "tokenizer_sha256":"b".repeat(64),
            "vocab_size":16, "sequence_length":4,
            "special_tokens":{"<|pad|>":0,"<|unk|>":1,"<|bos|>":2,"<|eos|>":3},
            "splits":splits
        });
        let encoded = manifest.to_string();
        fs::write(dir.join("manifest.json"), &encoded).unwrap();
        (dir, release, sha256(encoded.as_bytes()))
    }

    #[test]
    fn packed_release_preserves_loss_mask_and_ids() {
        let (root, pin, sha) = fixture();
        let (corpus, info) = load(&root, &pin, &sha, "train").unwrap();
        assert_eq!(corpus.sequences[0].input, vec![2, 5, 6, 7]);
        assert_eq!(corpus.sequences[0].target, vec![5, 6, 7, 0]);
        assert_eq!(corpus.sequences[0].loss_mask, vec![true, true, true, false]);
        assert_eq!(info.active_targets["train"], 3);
        assert!(load(&root, &pin, &"0".repeat(64), "train").is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn pack_tampering_and_cross_split_mutation_are_detected() {
        let (root, pin, sha) = fixture();
        fs::write(
            root.join("validation.jsonl"),
            "{\"input_ids\":[],\"loss_mask\":[]}\n",
        )
        .unwrap();
        assert!(load(&root, &pin, &sha, "train").is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn pad_and_bos_positions_must_be_masked() {
        let (root, pin, _) = fixture();
        let row = serde_json::json!({
            "input_ids":[2, 5, 6, 7, 0],
            "loss_mask":[true, true, true, true]
        })
        .to_string()
            + "\n";
        fs::write(root.join("train.jsonl"), &row).unwrap();
        let path = root.join("manifest.json");
        let mut manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        manifest["splits"]["train"]["sha256"] = serde_json::json!(sha256(row.as_bytes()));
        manifest["splits"]["train"]["active_targets"] = serde_json::json!(4);
        let bytes = manifest.to_string();
        fs::write(&path, &bytes).unwrap();
        assert!(load(&root, &pin, &sha256(bytes.as_bytes()), "train").is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
