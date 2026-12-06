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
