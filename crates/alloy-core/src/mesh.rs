//! Static topology validator. No GPU collectives are launched by this module.
use crate::{error, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshPlan {
    pub total_devices: usize,
    pub tensor: usize,
    pub pipeline: usize,
    pub data: usize,
    pub expert: usize,
}
impl MeshPlan {
    pub fn validate(&self) -> Result<()> {
        if [
            self.total_devices,
            self.tensor,
            self.pipeline,
            self.data,
            self.expert,
        ]
        .contains(&0)
            || self
                .tensor
                .checked_mul(self.pipeline)
                .and_then(|n| n.checked_mul(self.data))
                != Some(self.total_devices)
            || self.data % self.expert != 0
        {
            return Err(error("Invalid TP×PP×DP topology or EP does not divide DP"));
        }
        Ok(())
    }
    pub fn replication_groups(&self) -> Result<usize> {
        self.validate()?;
        Ok(self.data / self.expert)
    }
    pub fn estimate_state_gib(&self, params: u64, bytes_per_param: u64) -> Result<f64> {
        self.validate()?;
        Ok(params as f64 * bytes_per_param as f64 / 1024f64.powi(3))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_reference_layout() {
        let layout = MeshPlan {
            total_devices: 256,
            tensor: 2,
            pipeline: 8,
            data: 16,
            expert: 8,
        };
        assert_eq!(layout.replication_groups().unwrap(), 2);
        let raw_gib = layout.estimate_state_gib(131_687_321_600, 16).unwrap();
        assert!(raw_gib > 1900.0);
        let mut bad = layout.clone();
        bad.expert = 7;
        assert!(bad.validate().is_err());
    }
}

/// Ordered visible device ordinals. Rank zero owns the single optimizer and
/// checkpoint. Flex is a separate CPU test topology, never a GPU fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Fabric {
    Flex,
    Cuda,
    Rocm,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataParallel {
    pub fabric: Fabric,
    pub devices: Vec<usize>,
    /// Runtime-reported physical identity in rank order. Flex uses logical ranks.
    pub hardware: Vec<String>,
}

impl DataParallel {
    pub fn validate_bound(&self) -> Result<()> {
        self.validate()?;
        let expected = if self.fabric == Fabric::Flex {
            0
        } else {
            self.devices.len()
        };
        if self.hardware.len() != expected
            || self.hardware.iter().any(String::is_empty)
            || self
                .hardware
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != expected
        {
            return Err(error("Invalid physical rank identity"));
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        let unique: std::collections::BTreeSet<_> = self.devices.iter().collect();
        if !(2..=64).contains(&self.devices.len()) || unique.len() != self.devices.len() {
            return Err(error(
                "Data parallelism requires 2..=64 distinct device ordinals",
            ));
        }
        Ok(())
    }
}
