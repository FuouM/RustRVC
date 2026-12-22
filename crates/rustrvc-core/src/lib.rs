//! RustRVC engine: audio I/O, the DSP of RVC's conversion pipeline, faiss feature
//! retrieval and (with the ONNX models) the conversion itself. No UI, no Python.

pub mod audio;
pub mod catalog;
pub mod dsp;
pub mod encode;
pub mod engine;
pub mod f0;
pub mod index;
pub mod kmeans;
pub mod mel;
pub mod noise;
pub mod resample;
pub mod segment;
pub mod settings;
