//! ARcHi ALLOY-RS: correctness-first training runtime.
//!
//! v0.1 is an intentionally small CPU reference. It executes genuine
//! autoregressive attention and top-k SwiGLU MoE training, but it is NOT
//! a GPU distributed engine or a scalable 131B implementation.

pub mod checkpoint;
pub mod data;
pub mod graph;
pub mod mesh;
pub mod model;
pub mod native_packed;
pub mod optim;
pub mod packed;
pub mod trainer;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub fn error(message: impl Into<String>) -> Box<dyn std::error::Error + Send + Sync> {
    std::io::Error::other(message.into()).into()
}
