//! PyTorch `.pth` files: state dicts read through burn's PyTorch reader, and
//! `torch.save`'s zip format written here — enough of Python's pickle (protocol 2) for
//! RVC's checkpoints and small models, so the WebUI, `converter/convert.py` and other
//! RVC tools read what the trainer writes.

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use anyhow::{Context, Result, bail};
use pytorch_reader::{DType, PytorchReader};
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

use crate::model::weights::{Named, StateDict};

/// The state dict under `key` (`"model"` in a `G_*.pth`/`D_*.pth` checkpoint, `"weight"`
/// in a small model), widened to f32.
pub fn read_state_dict(path: &Path, key: &str) -> Result<StateDict> {
    let reader = PytorchReader::with_top_level_key(path, key).with_context(|| format!("reading {} ({key})", path.display()))?;
    let mut out = StateDict::new();
    for (name, t) in reader.tensors() {
        let bytes = t.read().with_context(|| format!("reading {name} from {}", path.display()))?;
        let data: Vec<f32> = match t.dtype() {
            DType::F32 => bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
            DType::F16 => bytes.as_chunks::<2>().0.iter().map(|c| half::f16::from_le_bytes(*c).to_f32()).collect(),
            DType::BF16 => bytes.as_chunks::<2>().0.iter().map(|c| half::bf16::from_le_bytes(*c).to_f32()).collect(),
            DType::F64 => bytes.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c) as f32).collect(),
            other => bail!("{name} in {} is {other:?}, not a float tensor", path.display()),
        };
        if data.len() != t.num_elements() {
            bail!("{name} in {} holds {} values for shape {:?}", path.display(), data.len(), t.shape());
        }
        out.insert(name.clone(), Named { shape: t.shape().to_vec(), data });
    }
    Ok(out)
}

/// Element types the writer stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F32,
    /// What `savee` writes (`ckpt[key].half()`).
    F16,
}

/// A Python value to pickle.
#[derive(Debug, Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<Value>),
    Tuple(Vec<Value>),
    /// A plain `dict` with string keys, in this order.
    Dict(Vec<(String, Value)>),
    /// A `collections.OrderedDict` (what `state_dict()` returns).
    OrderedDict(Vec<(String, Value)>),
    Tensor(Named, Precision),
}

impl Value {
    pub fn str(s: impl Into<String>) -> Self {
        Value::Str(s.into())
    }

    /// A state dict as an `OrderedDict` of tensors.
    pub fn state_dict(sd: &StateDict, precision: Precision) -> Self {
        Value::OrderedDict(sd.iter().map(|(k, v)| (k.clone(), Value::Tensor(v.clone(), precision))).collect())
    }
}

/// Pickle opcodes (protocol 2).
mod op {
    pub const PROTO: u8 = 0x80;
    pub const STOP: u8 = b'.';
    pub const NONE: u8 = b'N';
    pub const NEWTRUE: u8 = 0x88;
    pub const NEWFALSE: u8 = 0x89;
    pub const BININT: u8 = b'J';
    pub const LONG1: u8 = 0x8a;
    pub const BINFLOAT: u8 = b'G';
    pub const BINUNICODE: u8 = b'X';
    pub const EMPTY_LIST: u8 = b']';
    pub const APPENDS: u8 = b'e';
    pub const EMPTY_DICT: u8 = b'}';
    pub const SETITEMS: u8 = b'u';
    pub const MARK: u8 = b'(';
    pub const TUPLE: u8 = b't';
    pub const EMPTY_TUPLE: u8 = b')';
    pub const GLOBAL: u8 = b'c';
    pub const REDUCE: u8 = b'R';
    pub const BINPERSID: u8 = b'Q';
}

/// Pickles values, collecting tensor storages as `data/<n>` records.
struct Pickler {
    out: Vec<u8>,
    storages: Vec<Vec<u8>>,
}

impl Pickler {
    fn global(&mut self, module: &str, name: &str) {
        self.out.push(op::GLOBAL);
        self.out.extend(format!("{module}\n{name}\n").as_bytes());
    }

    fn string(&mut self, s: &str) {
        self.out.push(op::BINUNICODE);
        self.out.extend((s.len() as u32).to_le_bytes());
        self.out.extend(s.as_bytes());
    }

    fn int(&mut self, v: i64) {
        if let Ok(small) = i32::try_from(v) {
            self.out.push(op::BININT);
            self.out.extend(small.to_le_bytes());
        } else {
            self.out.extend([op::LONG1, 8]);
            self.out.extend(v.to_le_bytes());
        }
    }

    fn tuple(&mut self, items: impl FnOnce(&mut Self)) {
        self.out.push(op::MARK);
        items(self);
        self.out.push(op::TUPLE);
    }

    fn items(&mut self, entries: &[(String, Value)]) {
        if entries.is_empty() {
            return;
        }
        self.out.push(op::MARK);
        for (k, v) in entries {
            self.string(k);
            self.value(v);
        }
        self.out.push(op::SETITEMS);
    }

    /// `torch._utils._rebuild_tensor_v2(storage, 0, size, stride, False, OrderedDict())`.
    fn tensor(&mut self, t: &Named, precision: Precision) {
        let key = self.storages.len().to_string();
        let bytes: Vec<u8> = match precision {
            Precision::F32 => t.data.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Precision::F16 => t.data.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect(),
        };
        self.storages.push(bytes);
        let mut stride = vec![1usize; t.shape.len()];
        for i in (0..t.shape.len().saturating_sub(1)).rev() {
            stride[i] = stride[i + 1] * t.shape[i + 1];
        }
        self.global("torch._utils", "_rebuild_tensor_v2");
        self.tuple(|p| {
            p.tuple(|p| {
                p.string("storage");
                p.global("torch", if precision == Precision::F32 { "FloatStorage" } else { "HalfStorage" });
                p.string(&key);
                p.string("cpu");
                p.int(t.data.len() as i64);
            });
            p.out.push(op::BINPERSID);
            p.int(0);
            p.tuple(|p| t.shape.iter().for_each(|&d| p.int(d as i64)));
            p.tuple(|p| stride.iter().for_each(|&d| p.int(d as i64)));
            p.out.push(op::NEWFALSE);
            p.global("collections", "OrderedDict");
            p.out.extend([op::EMPTY_TUPLE, op::REDUCE]);
        });
        self.out.push(op::REDUCE);
    }

    fn value(&mut self, v: &Value) {
        match v {
            Value::None => self.out.push(op::NONE),
            Value::Bool(b) => self.out.push(if *b { op::NEWTRUE } else { op::NEWFALSE }),
            Value::Int(i) => self.int(*i),
            Value::Float(f) => {
                self.out.push(op::BINFLOAT);
                self.out.extend(f.to_be_bytes());
            }
            Value::Str(s) => self.string(s),
            Value::List(items) => {
                self.out.push(op::EMPTY_LIST);
                if !items.is_empty() {
                    self.out.push(op::MARK);
                    items.iter().for_each(|i| self.value(i));
                    self.out.push(op::APPENDS);
                }
            }
            Value::Tuple(items) => {
                let items = items.clone();
                self.tuple(|p| items.iter().for_each(|i| p.value(i)));
            }
            Value::Dict(entries) => {
                self.out.push(op::EMPTY_DICT);
                self.items(entries);
            }
            Value::OrderedDict(entries) => {
                self.global("collections", "OrderedDict");
                self.out.extend([op::EMPTY_TUPLE, op::REDUCE]);
                self.items(entries);
            }
            Value::Tensor(t, p) => self.tensor(t, *p),
        }
    }
}

/// `torch.save(value, path)` in the zip format: `archive/data.pkl`, `archive/byteorder`,
/// one `archive/data/<n>` record per tensor (aligned to 64 bytes, as PyTorch aligns
/// them), `archive/version`.
pub fn save(path: &Path, value: &Value) -> Result<()> {
    let mut p = Pickler { out: vec![op::PROTO, 2], storages: Vec::new() };
    p.value(value);
    p.out.push(op::STOP);
    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut zip = ZipWriter::new(BufWriter::new(file));
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored).with_alignment(64).large_file(false);
    let mut record = |name: &str, bytes: &[u8]| -> Result<()> {
        zip.start_file(format!("archive/{name}"), opts)?;
        zip.write_all(bytes)?;
        Ok(())
    };
    record("data.pkl", &p.out)?;
    record("byteorder", b"little")?;
    for (i, s) in p.storages.iter().enumerate() {
        record(&format!("data/{i}"), s)?;
    }
    record("version", b"3\n")?;
    zip.finish()?.flush().with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_dicts_round_trip() {
        let dir = std::env::temp_dir().join(format!("rustrvc-pth-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("g.pth");
        let mut sd = StateDict::new();
        sd.insert("a.weight".into(), Named { shape: vec![2, 3], data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.5] });
        sd.insert("b.bias".into(), Named { shape: vec![1], data: vec![-0.25] });
        let root = Value::Dict(vec![
            ("model".into(), Value::state_dict(&sd, Precision::F32)),
            ("iteration".into(), Value::Int(3)),
            ("learning_rate".into(), Value::Float(1e-4)),
        ]);
        save(&path, &root).unwrap();
        assert_eq!(read_state_dict(&path, "model").unwrap(), sd);
        let half = Value::Dict(vec![("weight".into(), Value::state_dict(&sd, Precision::F16)), ("sr".into(), Value::str("40k"))]);
        save(&path, &half).unwrap();
        assert_eq!(read_state_dict(&path, "weight").unwrap(), sd, "these values are exact in f16");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
