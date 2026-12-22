//! NumPy's `.npy` format (version 1.0), for the training folders' feature and pitch files
//! (`np.save` / `np.load` in `train/`): little-endian `f4`, `f8`, `i4` and `i8`, C order.

use std::{fs, path::Path};

use anyhow::{Context, Result, bail, ensure};

const MAGIC: &[u8] = b"\x93NUMPY";

/// An array read from a `.npy` file, widened to f32 or i64.
#[derive(Debug, Clone, PartialEq)]
pub enum Array {
    F32 { shape: Vec<usize>, data: Vec<f32> },
    I64 { shape: Vec<usize>, data: Vec<i64> },
}

impl Array {
    pub fn shape(&self) -> &[usize] {
        match self {
            Array::F32 { shape, .. } | Array::I64 { shape, .. } => shape,
        }
    }

    /// The values as f32 (`i8`/`i4` arrays converted).
    pub fn into_f32(self) -> Vec<f32> {
        match self {
            Array::F32 { data, .. } => data,
            Array::I64 { data, .. } => data.into_iter().map(|v| v as f32).collect(),
        }
    }

    /// The values as i64; float arrays are refused.
    pub fn into_i64(self) -> Result<Vec<i64>> {
        match self {
            Array::I64 { data, .. } => Ok(data),
            Array::F32 { .. } => bail!("expected an integer array, found floats"),
        }
    }
}

/// `np.load(path)`.
pub fn read(path: &Path) -> Result<Array> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    parse(&bytes).with_context(|| format!("reading {}", path.display()))
}

/// Parses the bytes of a `.npy` file.
pub fn parse(bytes: &[u8]) -> Result<Array> {
    ensure!(bytes.len() >= 10 && &bytes[..6] == MAGIC, "not a .npy file");
    let (header_len, start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => {
            ensure!(bytes.len() >= 12, "truncated .npy header");
            (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12)
        }
        v => bail!(".npy version {v} is not supported"),
    };
    let header = std::str::from_utf8(bytes.get(start..start + header_len).context("truncated .npy header")?)?;
    let descr = field(header, "descr").context("the .npy header has no descr")?;
    let descr = descr.trim_matches(|c| c == '\'' || c == '"');
    ensure!(field(header, "fortran_order").map(str::trim) == Some("False"), "Fortran-ordered arrays are not supported");
    let shape = parse_shape(header)?;
    let count: usize = shape.iter().product();
    let body = &bytes[start + header_len..];
    let take = |size: usize| -> Result<&[u8]> { body.get(..count * size).context("the .npy data is shorter than its shape") };
    Ok(match descr {
        "<f4" => Array::F32 { shape, data: take(4)?.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect() },
        "<f8" => Array::F32 { shape, data: take(8)?.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c) as f32).collect() },
        "<i4" => Array::I64 { shape, data: take(4)?.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c) as i64).collect() },
        "<i8" => Array::I64 { shape, data: take(8)?.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect() },
        other => bail!("unsupported .npy dtype {other}"),
    })
}

/// The text after `'key':` up to the next top-level comma (shapes keep their parentheses).
fn field<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let at = header.find(&format!("'{key}'"))? + key.len() + 2;
    let rest = header[at..].trim_start().strip_prefix(':')?.trim_start();
    let end = if rest.starts_with('(') { rest.find(')')? + 1 } else { rest.find([',', '}'])? };
    Some(&rest[..end])
}

fn parse_shape(header: &str) -> Result<Vec<usize>> {
    let s = field(header, "shape").context("the .npy header has no shape")?;
    let inner = s.trim().trim_start_matches('(').trim_end_matches(')');
    inner
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(|p| p.parse::<usize>().with_context(|| format!("bad .npy shape {s}")))
        .collect()
}

fn header(descr: &str, shape: &[usize]) -> Vec<u8> {
    let dims = match shape {
        [n] => format!("({n},)"),
        _ => format!("({})", shape.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")),
    };
    let mut text = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {dims}, }}");
    // NumPy pads the header with spaces so the data starts on a 64-byte boundary.
    let total = MAGIC.len() + 4 + text.len() + 1;
    text.push_str(&" ".repeat(total.next_multiple_of(64) - total));
    text.push('\n');
    let mut out = MAGIC.to_vec();
    out.extend([1, 0]);
    out.extend((text.len() as u16).to_le_bytes());
    out.extend(text.into_bytes());
    out
}

/// `np.save(path, array)` for f32 data of `shape`.
pub fn write_f32(path: &Path, shape: &[usize], data: &[f32]) -> Result<()> {
    ensure!(shape.iter().product::<usize>() == data.len(), "shape {shape:?} does not hold {} values", data.len());
    let mut out = header("<f4", shape);
    data.iter().for_each(|v| out.extend(v.to_le_bytes()));
    fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}

/// `np.save(path, array)` for i64 data of `shape` (NumPy's default integer on Linux and macOS).
pub fn write_i64(path: &Path, shape: &[usize], data: &[i64]) -> Result<()> {
    ensure!(shape.iter().product::<usize>() == data.len(), "shape {shape:?} does not hold {} values", data.len());
    let mut out = header("<i8", shape);
    data.iter().for_each(|v| out.extend(v.to_le_bytes()));
    fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        let dir = std::env::temp_dir().join(format!("rustrvc-npy-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.npy");
        write_f32(&p, &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(read(&p).unwrap(), Array::F32 { shape: vec![2, 3], data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0] });
        write_i64(&p, &[3], &[1, 2, 255]).unwrap();
        assert_eq!(read(&p).unwrap(), Array::I64 { shape: vec![3], data: vec![1, 2, 255] });
        assert_eq!((fs::read(&p).unwrap().len() - 24) % 64, 0, "the data starts on a 64-byte boundary");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn reads_numpy_headers() {
        // np.save of np.array([1, 2], dtype=np.int32): Windows' default integer.
        let mut b = MAGIC.to_vec();
        let h = "{'descr': '<i4', 'fortran_order': False, 'shape': (2,), }";
        let h = format!("{h}{}\n", " ".repeat((10 + h.len() + 1).next_multiple_of(64) - 10 - h.len() - 1));
        b.extend([1, 0]);
        b.extend((h.len() as u16).to_le_bytes());
        b.extend(h.as_bytes());
        b.extend(1i32.to_le_bytes());
        b.extend(2i32.to_le_bytes());
        assert_eq!(parse(&b).unwrap(), Array::I64 { shape: vec![2], data: vec![1, 2] });
    }
}
