//! RustRVC training. Dataset preparation mirrors the WebUI's training tab:
//! [`preprocess`] (`train/preprocess.py`), [`extract`] (`train/dataset/extract_f0.py`,
//! `extract_hubert_feature.py`), [`filelist`] (`webui.py` `run_train_model`) and
//! [`retrieval`] (`train/train_index.py`), all in an [`experiment::Experiment`] folder
//! laid out like `logs/<name>`. [`model`] holds the networks [`trainer`] trains on
//! batches from [`data`]; [`export`] writes the trained voice as an RVC small model.

pub mod config;
pub mod data;
pub mod experiment;
pub mod export;
pub mod extract;
pub mod filelist;
pub mod filter;
pub mod model;
pub mod npy;
pub mod preprocess;
pub mod pth;
pub mod retrieval;
pub mod slicer;
pub mod trainer;
