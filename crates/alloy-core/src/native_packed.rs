//! Bounded reader for the immutable ADA-Datasets v0.4 packed Parquet contract.
use crate::{data::Sequence, error, Result};
use arrow_array::{Array, BooleanArray, FixedSizeListArray, Int32Array, ListArray, StringArray};
use arrow_schema::DataType;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReader,
    ParquetRecordBatchReaderBuilder,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, File},
    io::{BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

const SPLITS: [&str; 3] = ["train", "validation", "test"];
const MAX_MANIFEST: u64 = 16 * 1024 * 1024;
const MAX_GROUP_BYTES: i64 = 256 * 1024 * 1024;
const MAX_BATCH_VALUES: usize = 262_144;
const MAX_BATCH_ROWS: usize = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Cursor {
    pub shard_index: usize,
    pub row_group: usize,
    pub row: usize,
    pub epoch: u64,
}

#[derive(Deserialize)]
struct Manifest {
    format: String,
    schema_version: u32,
    sequence_length: usize,
    tokenizer: Tokenizer,
    artifacts: BTreeMap<String, String>,
    splits: BTreeMap<String, Split>,
}

#[derive(Deserialize)]
struct Tokenizer {
    path: String,
    sha256: String,
    vocab_size: usize,
    special_tokens: BTreeMap<String, usize>,
}

#[derive(Deserialize)]
struct Split {
    documents: Vec<String>,
    document_count: u64,
    blocks: Vec<String>,
    block_count: u64,
    active_targets: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Info {
    pub release_manifest_sha256: String,
    pub tokenizer_sha256: String,
    pub sequence_length: usize,
    pub vocab_size: usize,
}

pub struct Release<G> {
    root: PathBuf,
    manifest: Manifest,
    info: Info,
    governance: G,
}

fn artifact(root: &Path, name: &str) -> Result<File> {
    let mut path = root.to_path_buf();
    for part in name.split('/') {
        if part.is_empty() || part.ends_with(['.', ' ']) || part.contains(['\\', ':', '\0']) {
            return Err(error("Invalid relative ADA artifact path"));
        }
        path.push(part);
        if fs::symlink_metadata(&path)?.is_symlink() {
            return Err(error("ADA artifact path contains a symlink"));
        }
    }
    if !path.is_file() {
        return Err(error("ADA artifact must be a regular file"));
    }
    Ok(File::open(path)?)
}

fn verify_file(mut file: File, expected: &str, name: &str) -> Result<File> {
    let mut digest = Sha256::new();
    std::io::copy(
        &mut BufReader::with_capacity(1024 * 1024, &mut file),
        &mut digest,
    )?;
    if format!("{:x}", digest.finalize()) != expected {
        return Err(error(format!("ADA artifact SHA-256 mismatch: {name}")));
    }
    file.rewind()?;
    Ok(file)
}

impl<G: Fn(&str) -> Result<()>> Release<G> {
    pub fn open(root: &Path, pin: &str, governance: G) -> Result<Self> {
        if !root.is_dir() || root.is_symlink() || !crate::packed::sha_valid(pin) {
            return Err(error(
                "ADA release requires a regular directory and independent SHA pin",
            ));
        }
        governance(pin)?;
        let mut bytes = Vec::new();
        artifact(root, "manifest.json")?
            .take(MAX_MANIFEST + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_MANIFEST || crate::data::sha256(&bytes) != pin {
            return Err(error("Oversized ADA manifest or release SHA mismatch"));
        }
        let manifest: Manifest = serde_json::from_slice(&bytes)?;
        if manifest.format != "ada-training-release"
            || manifest.schema_version != 2
            || !(2..=65536).contains(&manifest.sequence_length)
            || !(4..=i32::MAX as usize).contains(&manifest.tokenizer.vocab_size)
            || manifest.splits.len() != SPLITS.len()
        {
            return Err(error("Unexpected ADA v0.4 packed-release metadata"));
        }
        let tokenizer = &manifest.tokenizer;
        let specials = ["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"];
        let mut ids = HashSet::new();
        if tokenizer.special_tokens.len() != specials.len()
            || !specials.iter().all(|name| {
                tokenizer
                    .special_tokens
                    .get(*name)
                    .is_some_and(|&id| id < tokenizer.vocab_size && ids.insert(id))
            })
            || manifest.artifacts.get(&tokenizer.path) != Some(&tokenizer.sha256)
            || !crate::packed::sha_valid(&tokenizer.sha256)
        {
            return Err(error("Invalid ADA tokenizer lineage or special IDs"));
        }
        let mut claimed = HashSet::from([tokenizer.path.as_str()]);
        for name in SPLITS {
            let split = manifest
                .splits
                .get(name)
                .ok_or_else(|| error("Missing ADA split"))?;
            if split.block_count < split.blocks.len() as u64
                || (split.block_count == 0) != split.blocks.is_empty()
                || split.document_count < split.documents.len() as u64
                || (split.document_count == 0) != split.documents.is_empty()
                || split.active_targets < split.document_count
                || split.active_targets < split.block_count
                || split.active_targets
                    > split
                        .block_count
                        .saturating_mul(manifest.sequence_length as u64)
                || !split.blocks.iter().chain(&split.documents).all(|path| {
                    claimed.insert(path.as_str())
                        && manifest
                            .artifacts
                            .get(path)
                            .is_some_and(|hash| crate::packed::sha_valid(hash))
                })
            {
                return Err(error(format!("Invalid {name} block metadata")));
            }
        }
        verify_file(
            artifact(root, &tokenizer.path)?,
            &tokenizer.sha256,
            &tokenizer.path,
        )?;
        let info = Info {
            release_manifest_sha256: pin.into(),
            tokenizer_sha256: tokenizer.sha256.clone(),
            sequence_length: manifest.sequence_length,
            vocab_size: tokenizer.vocab_size,
        };
        Ok(Self {
            root: root.into(),
            manifest,
            info,
            governance,
        })
    }

    pub fn info(&self) -> &Info {
        &self.info
    }

    pub fn check_active(&self) -> Result<()> {
        (self.governance)(&self.info.release_manifest_sha256)
    }

    /// The callback must perform the authoritative live ADA governance check.
    /// Callers must keep the pinned release on immutable storage during reads.
    pub fn stream(&self, split: &str, cursor: Cursor, repeat: bool) -> Result<Stream<'_, G>> {
        let split_meta = self
            .manifest
            .splits
            .get(split)
            .ok_or_else(|| error("Unknown ADA split"))?;
        if repeat && split != "train" {
            return Err(error("Only ADA train data can repeat"));
        }
        if cursor.shard_index > split_meta.blocks.len()
            || (cursor.shard_index == split_meta.blocks.len()
                && (cursor.row != 0 || cursor.row_group != 0))
            || (!repeat && cursor.epoch != 0)
        {
            return Err(error("ADA cursor outside split"));
        }
        Ok(Stream {
            release: self,
            split: split_meta,
            cursor,
            repeat,
            shard: None,
            reader: None,
            pending: Vec::new().into_iter(),
            failed: false,
        })
    }

    pub fn verify_split(&self, split: &str) -> Result<(u64, u64)> {
        let mut stream = self.stream(split, Cursor::default(), false)?;
        let mut blocks = 0;
        let mut active_targets = 0;
        while let Some(row) = stream.next_sequence()? {
            blocks += 1;
            active_targets += row.loss_mask.iter().filter(|&&active| active).count() as u64;
        }
        self.verify_counts(split, blocks, active_targets)?;
        Ok((blocks, active_targets))
    }

    pub fn verify_counts(&self, split: &str, blocks: u64, active_targets: u64) -> Result<()> {
        let metadata = self
            .manifest
            .splits
            .get(split)
            .ok_or_else(|| error("Unknown ADA split"))?;
        if blocks != metadata.block_count || active_targets != metadata.active_targets {
            return Err(error("ADA block or supervised target count mismatch"));
        }
        Ok(())
    }
}

struct Shard {
    index: usize,
    file: File,
    metadata: ArrowReaderMetadata,
}

pub struct Stream<'a, G> {
    release: &'a Release<G>,
    split: &'a Split,
    cursor: Cursor,
    repeat: bool,
    shard: Option<Shard>,
    reader: Option<ParquetRecordBatchReader>,
    pending: std::vec::IntoIter<Sequence>,
    failed: bool,
}

impl<G: Fn(&str) -> Result<()>> Stream<'_, G> {
    pub fn cursor(&self) -> Cursor {
        self.cursor
    }

    pub fn next_sequence(&mut self) -> Result<Option<Sequence>> {
        if self.failed {
            return Err(error(
                "ADA stream failed; reopen it at the last successful cursor",
            ));
        }
        let cursor = self.cursor;
        let result = self.read_sequence();
        if result.is_err() {
            self.failed = true;
            self.cursor = cursor;
        }
        result
    }

    fn read_sequence(&mut self) -> Result<Option<Sequence>> {
        if self.cursor.shard_index == self.split.blocks.len() {
            if !self.repeat || self.split.blocks.is_empty() {
                return Ok(None);
            }
            self.cursor = Cursor {
                epoch: self
                    .cursor
                    .epoch
                    .checked_add(1)
                    .ok_or_else(|| error("ADA epoch overflow"))?,
                ..Cursor::default()
            };
        }
        if self.reader.is_none() {
            self.open_group()?;
        }
        if self.pending.len() == 0 {
            self.release.check_active()?;
            let batch = self
                .reader
                .as_mut()
                .unwrap()
                .next()
                .transpose()?
                .ok_or_else(|| error("ADA row group ended before its declared row count"))?;
            self.pending = (0..batch.num_rows())
                .map(|i| decode_row(self.release, &batch, i))
                .collect::<Result<Vec<_>>>()?
                .into_iter();
        }
        let sample = self
            .pending
            .next()
            .ok_or_else(|| error("Empty ADA Arrow batch"))?;
        let shard = self.shard.as_ref().unwrap();
        let metadata = shard.metadata.metadata();
        self.cursor.row += 1;
        if self.cursor.row as i64 == metadata.row_group(self.cursor.row_group).num_rows() {
            self.reader = None;
            self.cursor.row = 0;
            self.cursor.row_group += 1;
            if self.cursor.row_group == metadata.num_row_groups() {
                self.cursor.row_group = 0;
                self.cursor.shard_index += 1;
            }
        }
        Ok(Some(sample))
    }

    fn open_group(&mut self) -> Result<()> {
        if self
            .shard
            .as_ref()
            .is_none_or(|shard| shard.index != self.cursor.shard_index)
        {
            self.release.check_active()?;
            let name = &self.split.blocks[self.cursor.shard_index];
            let pin = &self.release.manifest.artifacts[name];
            let mut file = verify_file(artifact(&self.release.root, name)?, pin, name)?;
            file.seek(SeekFrom::End(-8))?;
            let mut footer = [0; 8];
            file.read_exact(&mut footer)?;
            if &footer[4..] != b"PAR1"
                || u64::from(u32::from_le_bytes(footer[..4].try_into()?)) > MAX_MANIFEST
            {
                return Err(error("Invalid or oversized ADA Parquet footer"));
            }
            let metadata = ArrowReaderMetadata::load(&file, ArrowReaderOptions::default())?;
            check_schema(
                metadata.schema().fields(),
                self.release.info.sequence_length,
            )?;
            self.shard = Some(Shard {
                index: self.cursor.shard_index,
                file,
                metadata,
            });
        }
        let shard = self.shard.as_ref().unwrap();
        let metadata = shard.metadata.metadata();
        if self.cursor.row_group >= metadata.num_row_groups() {
            return Err(error("ADA cursor row group outside shard"));
        }
        let group = metadata.row_group(self.cursor.row_group);
        if self.cursor.row >= usize::try_from(group.num_rows())?
            || group.total_byte_size() <= 0
            || group.total_byte_size() > MAX_GROUP_BYTES
            || group.compressed_size() <= 0
            || group.compressed_size() > MAX_GROUP_BYTES
        {
            return Err(error(
                "ADA row cursor or Parquet group size outside reader limits",
            ));
        }
        let width = self.release.info.sequence_length;
        let batch_rows = (MAX_BATCH_VALUES / (width + 1)).min(MAX_BATCH_ROWS).max(1);
        self.reader = Some(
            ParquetRecordBatchReaderBuilder::new_with_metadata(
                shard.file.try_clone()?,
                shard.metadata.clone(),
            )
            .with_row_groups(vec![self.cursor.row_group])
            .with_offset(self.cursor.row)
            .with_batch_size(batch_rows)
            .build()?,
        );
        Ok(())
    }
}

fn check_schema(fields: &arrow_schema::Fields, width: usize) -> Result<()> {
    if fields.len() != 3
        || fields.iter().any(|field| field.is_nullable())
        || fields[0].name() != "input_ids"
        || fields[1].name() != "loss_mask"
        || fields[2].name() != "document_ids"
        || !matches!(fields[0].data_type(), DataType::FixedSizeList(child, len)
            if child.data_type() == &DataType::Int32 && *len as usize == width + 1)
        || !matches!(fields[1].data_type(), DataType::FixedSizeList(child, len)
            if child.data_type() == &DataType::Boolean && *len as usize == width)
        || !matches!(fields[2].data_type(), DataType::List(child) if child.data_type() == &DataType::Utf8)
    {
        return Err(error("Unexpected ADA packed Parquet schema"));
    }
    Ok(())
}

fn decode_row<G>(
    release: &Release<G>,
    batch: &arrow_array::RecordBatch,
    row: usize,
) -> Result<Sequence> {
    if batch.columns().iter().any(|array| array.is_null(row)) {
        return Err(error("Null ADA packed column"));
    }
    let ids = batch
        .column(0)
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .unwrap()
        .value(row);
    let mask = batch
        .column(1)
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .unwrap()
        .value(row);
    let docs = batch
        .column(2)
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap()
        .value(row);
    let ids = ids.as_any().downcast_ref::<Int32Array>().unwrap();
    let mask = mask.as_any().downcast_ref::<BooleanArray>().unwrap();
    let docs = docs.as_any().downcast_ref::<StringArray>().unwrap();
    let special = &release.manifest.tokenizer.special_tokens;
    let pad = special["<|pad|>"];
    let bos = special["<|bos|>"];
    let ids = ids
        .iter()
        .map(|value| {
            value
                .and_then(|id| usize::try_from(id).ok())
                .filter(|&id| id < release.info.vocab_size)
                .ok_or_else(|| error("Null or out-of-range ADA token ID"))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut seen = HashSet::new();
    if ids[0] == pad
        || ids.iter().skip_while(|&&id| id != pad).any(|&id| id != pad)
        || docs.is_empty()
        || !docs
            .iter()
            .all(|id| id.is_some_and(|id| !id.is_empty() && seen.insert(id)))
    {
        return Err(error("Invalid ADA padding boundary or document IDs"));
    }
    let loss_mask = mask.values().iter().collect::<Vec<_>>();
    if mask.null_count() != 0
        || !loss_mask.contains(&true)
        || !loss_mask
            .iter()
            .copied()
            .eq(ids[1..].iter().map(|&id| id != pad && id != bos))
    {
        return Err(error("ADA loss mask differs from token roles"));
    }
    Ok(Sequence {
        input: ids[..ids.len() - 1].to_vec(),
        target: ids[1..].to_vec(),
        loss_mask,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{
        builder::{BooleanBuilder, FixedSizeListBuilder, Int32Builder, ListBuilder, StringBuilder},
        RecordBatch,
    };
    use arrow_schema::{Field, Schema};
    use parquet::{arrow::ArrowWriter, file::properties::WriterProperties};
    use std::{
        cell::Cell,
        sync::Arc,
        time::{SystemTime, UNIX_EPOCH},
    };

    fn write_shard(path: &Path, rows: &[i32]) -> String {
        let mut ids = FixedSizeListBuilder::new(Int32Builder::new(), 4);
        let mut mask = FixedSizeListBuilder::new(BooleanBuilder::new(), 3);
        let mut docs = ListBuilder::new(StringBuilder::new());
        for &id in rows {
            ids.values().append_slice(&[2, id, 2, 0]);
            ids.append(true);
            mask.values().append_slice(&[true, false, false]);
            mask.append(true);
            docs.values().append_value(format!("document-{id}"));
            docs.append(true);
        }
        let columns: Vec<Arc<dyn Array>> = vec![
            Arc::new(ids.finish()),
            Arc::new(mask.finish()),
            Arc::new(docs.finish()),
        ];
        let schema = Arc::new(Schema::new(
            ["input_ids", "loss_mask", "document_ids"]
                .into_iter()
                .zip(&columns)
                .map(|(name, col)| Field::new(name, col.data_type().clone(), false))
                .collect::<Vec<_>>(),
        ));
        let mut writer = ArrowWriter::try_new(
            File::create(path).unwrap(),
            Arc::clone(&schema),
            Some(
                WriterProperties::builder()
                    .set_max_row_group_size(2)
                    .build(),
            ),
        )
        .unwrap();
        writer
            .write(&RecordBatch::try_new(schema, columns).unwrap())
            .unwrap();
        writer.close().unwrap();
        crate::data::sha256(&fs::read(path).unwrap())
    }

    #[test]
    fn native_cursor_crosses_batch_group_shard_and_epoch_and_rechecks_governance() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("alloy-native-{}-{stamp}", std::process::id()));
        fs::create_dir(&root).unwrap();
        fs::write(root.join("tokenizer.json"), b"fixture-tokenizer").unwrap();
        let tok = crate::data::sha256(b"fixture-tokenizer");
        let a = write_shard(&root.join("a.parquet"), &[5, 6, 7]);
        let b = write_shard(&root.join("b.parquet"), &[8]);
        let empty = serde_json::json!({
            "blocks": [], "block_count": 0, "active_targets": 0,
            "documents": [], "document_count": 0,
        });
        let manifest = serde_json::json!({
            "format": "ada-training-release", "schema_version": 2, "sequence_length": 3,
            "tokenizer": {"path": "tokenizer.json", "sha256": tok, "vocab_size": 16,
                "special_tokens": {"<|pad|>": 0, "<|unk|>": 1, "<|bos|>": 2, "<|eos|>": 3}},
            "artifacts": {"tokenizer.json": tok, "a.parquet": a, "b.parquet": b},
            "splits": {"validation": empty, "test": empty, "train": {
                "blocks": ["a.parquet", "b.parquet"], "block_count": 4, "active_targets": 4,
                "documents": [], "document_count": 0,
            }},
        });
        let bytes = serde_json::to_vec(&manifest).unwrap();
        let pin = crate::data::sha256(&bytes);
        fs::write(root.join("manifest.json"), bytes).unwrap();
        let active = Cell::new(true);
        let release = Release::open(&root, &pin, |sha| {
            assert_eq!(sha, &pin);
            if active.get() {
                Ok(())
            } else {
                Err(error("quarantined"))
            }
        })
        .unwrap();
        assert_eq!(release.verify_split("train").unwrap(), (4, 4));
        assert_eq!(release.verify_split("test").unwrap(), (0, 0));
        assert!(release.stream("test", Cursor::default(), true).is_err());
        let mut initial = release.stream("train", Cursor::default(), true).unwrap();
        let first = initial.next_sequence().unwrap().unwrap();
        assert_eq!(first.input, [2, 5, 2]);
        assert_eq!(first.target, [5, 2, 0]);
        assert_eq!(first.loss_mask, [true, false, false]);
        let mut restarted = release.stream("train", initial.cursor(), true).unwrap();
        for id in [6, 7, 8, 5] {
            assert_eq!(restarted.next_sequence().unwrap().unwrap().target[0], id);
        }
        assert_eq!(
            restarted.cursor(),
            Cursor {
                epoch: 1,
                row: 1,
                ..Cursor::default()
            }
        );
        assert_eq!(restarted.next_sequence().unwrap().unwrap().target[0], 6);
        active.set(false);
        let last = restarted.cursor();
        assert!(restarted.next_sequence().is_err());
        assert_eq!(restarted.cursor(), last);
        drop((initial, restarted));
        fs::remove_dir_all(root).unwrap();
    }
}
