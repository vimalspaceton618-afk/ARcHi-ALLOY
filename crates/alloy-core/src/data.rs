//! Trusted-to-train boundary. ADA-Datasets v0.4 remains authoritative for
//! rights decisions, curation, split assignment and training tokenization.
//! This v0.1 adapter consumes *verified JSONL document exports* from that
//! pipeline with byte-level CPU oracle encoding. It cannot consume packed
//! BPE token blocks or native Parquet yet.
use crate::{error, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Sequence {
    pub input: Vec<usize>,
    pub target: Vec<usize>,
    pub loss_mask: Vec<bool>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Corpus {
    pub sequences: Vec<Sequence>,
    pub corpus_sha256: String,
    pub release_sha256: Option<String>,
    #[serde(default)]
    pub tokenizer_sha256: Option<String>,
    #[serde(default)]
    pub export_manifest_sha256: Option<String>,
    pub split: String,
}
pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn digest_looks_valid(sha: &str) -> bool {
    sha.len() == 64
        && sha
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}
impl Corpus {
    pub fn from_fixture(text: &str, context: usize) -> Result<Self> {
        Self::decode(text, context, "synthetic-fixture", None)
    }
    pub fn from_ada_export(root: &Path, pin: &str, split: &str, context: usize) -> Result<Self> {
        if !digest_looks_valid(pin) {
            return Err(error(
                "TARS export requires independently pinned 64-hex release SHA",
            ));
        }
        if !matches!(split, "train" | "validation" | "test") {
            return Err(error("Unsupported ADA split"));
        }
        if root.is_symlink() || !root.is_dir() {
            return Err(error("Unsafe or missing export directory"));
        }
        let report_path = root.join("export_manifest.json");
        if report_path.is_symlink() {
            return Err(error("Symlinked export manifest is not allowed"));
        }
        let manifest: serde_json::Value = serde_json::from_slice(&fs::read(report_path)?)?;
        if manifest["format"] != "tars-ada-release-export-v1"
            || manifest["release_manifest_sha256"].as_str() != Some(pin)
        {
            return Err(error("ADA export manifest or release SHA mismatch"));
        }
        // Verify every export split, not just the split selected for training.
        let mut selected = None;
        for (source, file) in [
            ("train", "train.jsonl"),
            ("validation", "valid.jsonl"),
            ("test", "test.jsonl"),
        ] {
            let path = root.join(file);
            if path.is_symlink() {
                return Err(error("Symlinked export data is not allowed"));
            }
            let bytes = fs::read(&path)?;
            let expected = manifest["sha256"][source]
                .as_str()
                .ok_or_else(|| error(format!("Missing ADA export checksum for {source}")))?;
            if !digest_looks_valid(expected) || sha256(&bytes) != expected {
                return Err(error(format!("Corrupt ADA export split: {source}")));
            }
            let actual_count = std::str::from_utf8(&bytes)?
                .lines()
                .filter(|x| !x.trim().is_empty())
                .count();
            if manifest["split_counts"][source].as_u64() != Some(actual_count as u64) {
                return Err(error(format!(
                    "Incorrect ADA export document count: {source}"
                )));
            }
            if source == split {
                selected = Some(bytes);
            }
        }
        let content = String::from_utf8(selected.ok_or_else(|| error("Missing split"))?)?;
        let mut corpus = Self::decode(&content, context, split, Some(pin.to_owned()))?;
        // SHA of the serialized source data, independent of line-ending normalization.
        corpus.corpus_sha256 = sha256(content.as_bytes());
        Ok(corpus)
    }

    fn decode(text: &str, context: usize, split: &str, release: Option<String>) -> Result<Self> {
        if !(2..=32).contains(&context) {
            return Err(error(
                "CPU byte-token reference context must be between 2 and 32",
            ));
        }
        if text.len() > 16 * 1024 * 1024 {
            return Err(error("CPU oracle dataset exceeds 16 MiB"));
        }
        let mut sequences = Vec::new();
        for (index, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let record: serde_json::Value = serde_json::from_str(line)
                .map_err(|e| error(format!("Malformed JSONL at line {}: {e}", index + 1)))?;
            let doc = record["text"]
                .as_str()
                .ok_or_else(|| error(format!("Document at line {} has no text", index + 1)))?;
            let bytes = doc.as_bytes();
            if bytes.len() <= context {
                continue;
            }
            // Non-overlapping windows per document; never concatenate split boundaries.
            for start in (0..bytes.len() - context).step_by(context) {
                let input = bytes[start..start + context]
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                let target = bytes[start + 1..start + context + 1]
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                sequences.push(Sequence {
                    input,
                    target,
                    loss_mask: vec![true; context],
                });
                if sequences.len() > 4096 {
                    return Err(error(
                        "CPU oracle dataset too large; use the scalable data backend",
                    ));
                }
            }
        }
        if sequences.is_empty() {
            return Err(error("Dataset has no complete training sequences"));
        }
        Ok(Self {
            sequences,
            corpus_sha256: sha256(text.as_bytes()),
            release_sha256: release,
            tokenizer_sha256: None,
            export_manifest_sha256: None,
            split: split.to_string(),
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};
    fn unique_path() -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "alloy-test-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }
    #[test]
    fn fixture_has_deterministic_boundaries() {
        let text = r#"{"text":"alpha beta alpha beta"}"#;
        let one = Corpus::from_fixture(text, 4).unwrap();
        let two = Corpus::from_fixture(text, 4).unwrap();
        assert_eq!(one.sequences, two.sequences);
    }
    #[test]
    fn refuses_unpinned_or_tampered_ada_export() {
        let root = unique_path();
        fs::create_dir(&root).unwrap();
        let text = "{\"text\":\"abcdefghijklmno\"}\n";
        let sha = sha256(text.as_bytes());
        for file in ["train.jsonl", "valid.jsonl", "test.jsonl"] {
            fs::write(root.join(file), text).unwrap();
        }
        let pin = "a".repeat(64);
        let manifest = serde_json::json!({
            "format":"tars-ada-release-export-v1",
            "release_manifest_sha256":pin,
            "split_counts":{"train":1,"validation":1,"test":1},
            "sha256":{"train":sha,"validation":sha,"test":sha}
        });
        fs::write(root.join("export_manifest.json"), manifest.to_string()).unwrap();
        assert!(Corpus::from_ada_export(&root, &pin, "train", 4).is_ok());
        assert!(Corpus::from_ada_export(&root, &"0".repeat(64), "train", 4).is_err());
        fs::write(root.join("valid.jsonl"), "{\"text\":\"tampered\"}").unwrap();
        assert!(Corpus::from_ada_export(&root, &pin, "train", 4).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
