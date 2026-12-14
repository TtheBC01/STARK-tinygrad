//! A minimal reader for numpy `.npy` arrays and the `.npz` archives that hold
//! them.
//!
//! Only what the file formats need: little-endian or single-byte integers, in
//! C order. Everything else is an error. An array's element type is never
//! converted: each caller states the type it expects and an array of any
//! other type is refused.
//!
//! An `.npz` archive is a zip file with one `<key>.npy` member per array.
//! Only stored (uncompressed) members are read, which is what `numpy.savez`
//! writes. `numpy.savez_compressed` archives are refused.

use std::collections::BTreeSet;
use std::fmt;
use std::io::{Cursor, Read};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    I8,
    U8,
    I32,
    I64,
}

impl DType {
    const fn size(self) -> usize {
        match self {
            DType::I8 | DType::U8 => 1,
            DType::I32 => 4,
            DType::I64 => 8,
        }
    }

    fn from_descr(descr: &str) -> Option<Self> {
        match descr {
            "|i1" => Some(DType::I8),
            "|u1" => Some(DType::U8),
            "<i4" => Some(DType::I32),
            "<i8" => Some(DType::I64),
            _ => None,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct NpyError(pub String);

impl fmt::Display for NpyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NpyError {}

fn err<T>(msg: impl Into<String>) -> Result<T, NpyError> {
    Err(NpyError(msg.into()))
}

/// An integer array read from a `.npy` file, widened to `i64` for uniform
/// handling. `dtype` records what the file actually held.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Array {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Vec<i64>,
}

/// The largest array this reader will allocate, in elements.
const MAX_ELEMENTS: usize = 1 << 30;

pub fn parse(bytes: &[u8]) -> Result<Array, NpyError> {
    const MAGIC: &[u8] = b"\x93NUMPY";
    if bytes.len() < 10 || &bytes[..6] != MAGIC {
        return err("not a .npy file");
    }
    let (header_len, header_start): (usize, usize) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => {
            if bytes.len() < 12 {
                return err("truncated .npy header");
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12,
            )
        }
        v => return err(format!("unsupported .npy version {v}")),
    };
    let header_end = header_start
        .checked_add(header_len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| NpyError("truncated .npy header".into()))?;
    let header = std::str::from_utf8(&bytes[header_start..header_end])
        .map_err(|_| NpyError(".npy header is not text".into()))?;

    let descr = quoted_value(header, "descr")?;
    let dtype = DType::from_descr(descr)
        .ok_or_else(|| NpyError(format!("unsupported element type {descr:?}")))?;
    match bare_value(header, "fortran_order")? {
        "False" => {}
        other => return err(format!("fortran_order must be False, got {other}")),
    }
    let shape = shape_value(header)?;

    let n_elements = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .filter(|&n| n <= MAX_ELEMENTS)
        .ok_or_else(|| NpyError("array is too large".into()))?;
    let body = &bytes[header_end..];
    if body.len() != n_elements * dtype.size() {
        return err(format!(
            "expected {} bytes of data for shape {shape:?}, found {}",
            n_elements * dtype.size(),
            body.len()
        ));
    }
    let data = match dtype {
        DType::I8 => body.iter().map(|&b| b as i8 as i64).collect(),
        DType::U8 => body.iter().map(|&b| b as i64).collect(),
        DType::I32 => body
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
            .collect(),
        DType::I64 => body
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect(),
    };
    Ok(Array { dtype, shape, data })
}

/// An open `.npz` archive.
pub struct Npz {
    archive: zip::ZipArchive<Cursor<Vec<u8>>>,
    /// For error messages.
    name: String,
}

impl Npz {
    pub fn open(path: &Path) -> Result<Self, NpyError> {
        let name = path.display().to_string();
        let bytes = std::fs::read(path).map_err(|e| NpyError(format!("{name}: {e}")))?;
        Self::from_bytes(bytes, name)
    }

    pub fn from_bytes(bytes: Vec<u8>, name: String) -> Result<Self, NpyError> {
        let archive = zip::ZipArchive::new(Cursor::new(bytes))
            .map_err(|e| NpyError(format!("{name}: not a readable .npz archive: {e}")))?;
        Ok(Self { archive, name })
    }

    /// The array keys in the archive: member names without `.npy`.
    pub fn keys(&self) -> Result<BTreeSet<String>, NpyError> {
        self.archive
            .file_names()
            .map(|member| {
                let member = member
                    .map_err(|e| NpyError(format!("{}: unreadable member name: {e}", self.name)))?;
                Ok(member.strip_suffix(".npy").unwrap_or(&member).to_string())
            })
            .collect()
    }

    /// Requires the archive to hold exactly these arrays. An archive with a
    /// missing array is unusable; one with an extra array usually means a
    /// misspelled key, so that is refused too.
    pub fn require_keys(&self, expected: &[String]) -> Result<(), NpyError> {
        let expected: BTreeSet<String> = expected.iter().cloned().collect();
        let found = self.keys()?;
        if found != expected {
            return err(format!(
                "{}: expected arrays {expected:?}, found {found:?}",
                self.name
            ));
        }
        Ok(())
    }

    /// Reads one array and requires its element type to be exactly `expected`.
    pub fn array(&mut self, key: &str, expected: DType) -> Result<Array, NpyError> {
        let name = &self.name;
        let mut member = self
            .archive
            .by_name(&format!("{key}.npy"))
            .map_err(|e| NpyError(format!("{name}: array {key:?}: {e}")))?;
        if member.compression() != zip::CompressionMethod::Stored {
            return err(format!(
                "{name}: array {key:?} is compressed; write the archive with numpy.savez, \
                 not savez_compressed"
            ));
        }
        // A stored member is as long as it says; the archive is already in
        // memory, so this cannot read more than the file held.
        let mut bytes = Vec::new();
        member
            .read_to_end(&mut bytes)
            .map_err(|e| NpyError(format!("{name}: array {key:?}: {e}")))?;
        let array = parse(&bytes).map_err(|e| NpyError(format!("{name}: array {key:?}: {e}")))?;
        if array.dtype != expected {
            return err(format!(
                "{name}: array {key:?} has element type {:?}, expected {expected:?}",
                array.dtype
            ));
        }
        Ok(array)
    }
}

/// The text after `'key':` in the header dictionary.
fn after_key<'a>(header: &'a str, key: &str) -> Result<&'a str, NpyError> {
    let needle = format!("'{key}'");
    let at = header
        .find(&needle)
        .ok_or_else(|| NpyError(format!(".npy header has no {key}")))?;
    let rest = header[at + needle.len()..].trim_start();
    rest.strip_prefix(':')
        .map(str::trim_start)
        .ok_or_else(|| NpyError(format!(".npy header: malformed {key}")))
}

fn quoted_value<'a>(header: &'a str, key: &str) -> Result<&'a str, NpyError> {
    let rest = after_key(header, key)?;
    let rest = rest
        .strip_prefix('\'')
        .ok_or_else(|| NpyError(format!(".npy header: {key} is not a string")))?;
    let end = rest
        .find('\'')
        .ok_or_else(|| NpyError(format!(".npy header: unterminated {key}")))?;
    Ok(&rest[..end])
}

fn bare_value<'a>(header: &'a str, key: &str) -> Result<&'a str, NpyError> {
    let rest = after_key(header, key)?;
    let end = rest
        .find([',', '}'])
        .ok_or_else(|| NpyError(format!(".npy header: unterminated {key}")))?;
    Ok(rest[..end].trim())
}

fn shape_value(header: &str) -> Result<Vec<usize>, NpyError> {
    let rest = after_key(header, "shape")?;
    let rest = rest
        .strip_prefix('(')
        .ok_or_else(|| NpyError(".npy header: shape is not a tuple".into()))?;
    let end = rest
        .find(')')
        .ok_or_else(|| NpyError(".npy header: unterminated shape".into()))?;
    rest[..end]
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| {
            part.parse::<usize>()
                .map_err(|_| NpyError(format!(".npy header: bad dimension {part:?}")))
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod testing {
    use super::DType;

    /// Encodes a version 1.0 `.npy` file, the way numpy writes one.
    pub fn encode(descr: &str, shape: &[usize], body: &[u8]) -> Vec<u8> {
        let shape_text = match shape {
            [] => "()".to_string(),
            [n] => format!("({n},)"),
            dims => format!(
                "({})",
                dims.iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        };
        let mut header =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_text}, }}");
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend((header.len() as u16).to_le_bytes());
        out.extend(header.as_bytes());
        out.extend(body);
        out
    }

    /// Builds an `.npz` archive in memory from `(key, .npy bytes)` pairs.
    pub fn encode_npz(members: &[(&str, Vec<u8>)], method: zip::CompressionMethod) -> Vec<u8> {
        use std::io::Write;
        let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default().compression_method(method);
        for (key, bytes) in members {
            writer.start_file(format!("{key}.npy"), options).unwrap();
            writer.write_all(bytes).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    pub fn encode_ints(dtype: DType, shape: &[usize], values: &[i64]) -> Vec<u8> {
        let (descr, body): (&str, Vec<u8>) = match dtype {
            DType::I8 => ("|i1", values.iter().map(|&v| v as i8 as u8).collect()),
            DType::U8 => ("|u1", values.iter().map(|&v| v as u8).collect()),
            DType::I32 => (
                "<i4",
                values
                    .iter()
                    .flat_map(|&v| (v as i32).to_le_bytes())
                    .collect(),
            ),
            DType::I64 => (
                "<i8",
                values.iter().flat_map(|&v| v.to_le_bytes()).collect(),
            ),
        };
        encode(descr, shape, &body)
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{encode, encode_ints, encode_npz};
    use super::*;

    fn sample_npz() -> Npz {
        let bytes = encode_npz(
            &[
                (
                    "fc0.weight",
                    encode_ints(DType::I8, &[2, 2], &[1, -2, 3, -4]),
                ),
                ("fc0.bias", encode_ints(DType::I32, &[2], &[70000, -70000])),
            ],
            zip::CompressionMethod::Stored,
        );
        Npz::from_bytes(bytes, "sample.npz".into()).unwrap()
    }

    #[test]
    fn npz_reads_arrays_by_key() {
        let mut npz = sample_npz();
        assert_eq!(
            npz.keys().unwrap().into_iter().collect::<Vec<_>>(),
            vec!["fc0.bias".to_string(), "fc0.weight".to_string()]
        );
        let weight = npz.array("fc0.weight", DType::I8).unwrap();
        assert_eq!(
            (weight.shape, weight.data),
            (vec![2, 2], vec![1, -2, 3, -4])
        );
        assert_eq!(
            npz.array("fc0.bias", DType::I32).unwrap().data,
            vec![70000, -70000]
        );
    }

    #[test]
    fn npz_refuses_the_wrong_type_and_missing_arrays() {
        let mut npz = sample_npz();
        assert!(npz.array("fc0.weight", DType::I32).is_err());
        assert!(npz.array("fc0.bias", DType::I64).is_err());
        assert!(npz.array("fc0.missing", DType::I8).is_err());
    }

    #[test]
    fn npz_require_keys_refuses_missing_and_extra_arrays() {
        let npz = sample_npz();
        let keys = |names: &[&str]| names.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        npz.require_keys(&keys(&["fc0.weight", "fc0.bias"]))
            .unwrap();
        assert!(npz.require_keys(&keys(&["fc0.weight"])).is_err());
        assert!(npz
            .require_keys(&keys(&["fc0.weight", "fc0.bias", "fc0.extra"]))
            .is_err());
    }

    #[test]
    fn npz_refuses_garbage_without_panicking() {
        for bytes in [
            Vec::new(),
            b"not a zip".to_vec(),
            encode_ints(DType::I8, &[2], &[1, 2]), // a bare .npy is not an .npz
        ] {
            assert!(Npz::from_bytes(bytes, "bad.npz".into()).is_err());
        }
        let mut truncated = encode_npz(
            &[("a", encode_ints(DType::I8, &[4], &[1, 2, 3, 4]))],
            zip::CompressionMethod::Stored,
        );
        truncated.truncate(truncated.len() - 10);
        assert!(Npz::from_bytes(truncated, "bad.npz".into()).is_err());
        // A member that is not a valid .npy.
        let mut npz = Npz::from_bytes(
            encode_npz(&[("a", b"junk".to_vec())], zip::CompressionMethod::Stored),
            "bad.npz".into(),
        )
        .unwrap();
        assert!(npz.array("a", DType::I8).is_err());
    }

    #[test]
    fn reads_each_supported_type() {
        let cases: [(DType, &[i64]); 4] = [
            (DType::I8, &[-128, -1, 0, 127]),
            (DType::U8, &[0, 1, 255, 7]),
            (DType::I32, &[i32::MIN as i64, -1, 0, i32::MAX as i64]),
            (DType::I64, &[i64::MIN, -1, 0, i64::MAX]),
        ];
        for (dtype, values) in cases {
            let array = parse(&encode_ints(dtype, &[2, 2], values)).unwrap();
            assert_eq!(array.dtype, dtype);
            assert_eq!(array.shape, vec![2, 2]);
            assert_eq!(array.data, values);
        }
    }

    #[test]
    fn reads_scalars_and_one_dimensional_shapes() {
        assert_eq!(
            parse(&encode_ints(DType::I8, &[], &[5])).unwrap().shape,
            Vec::<usize>::new()
        );
        assert_eq!(
            parse(&encode_ints(DType::I8, &[3], &[1, 2, 3]))
                .unwrap()
                .shape,
            vec![3]
        );
        assert_eq!(
            parse(&encode_ints(DType::I8, &[0], &[])).unwrap().data,
            Vec::<i64>::new()
        );
    }

    #[test]
    fn refuses_other_element_types() {
        for descr in ["<f4", "<f8", ">i4", "<u4", "<i2", "|b1", "<U3"] {
            assert!(parse(&encode(descr, &[1], &[0; 8])).is_err(), "{descr}");
        }
    }

    #[test]
    fn refuses_fortran_order() {
        let mut bytes = encode_ints(DType::I8, &[2, 2], &[1, 2, 3, 4]);
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let at = text.find("False").unwrap();
        bytes[at..at + 5].copy_from_slice(b"True ");
        assert!(parse(&bytes).is_err());
    }

    #[test]
    fn refuses_a_body_of_the_wrong_length() {
        let mut bytes = encode_ints(DType::I32, &[3], &[1, 2, 3]);
        bytes.pop();
        assert!(parse(&bytes).is_err());
        let mut bytes = encode_ints(DType::I32, &[3], &[1, 2, 3]);
        bytes.push(0);
        assert!(parse(&bytes).is_err());
    }

    #[test]
    fn refuses_garbage_without_panicking() {
        assert!(parse(b"").is_err());
        assert!(parse(b"\x93NUMPY").is_err());
        assert!(parse(b"\x93NUMPY\x01\x00\xff\xff").is_err());
        assert!(parse(b"\x93NUMPY\x09\x00\x00\x00").is_err());
        assert!(parse(b"PK\x03\x04 this is a zip, not an npy").is_err());
        let mut truncated = encode_ints(DType::I8, &[4], &[1, 2, 3, 4]);
        truncated.truncate(40);
        assert!(parse(&truncated).is_err());
        // A shape whose element count overflows.
        let huge = encode("|i1", &[usize::MAX, 2], &[]);
        assert!(parse(&huge).is_err());
    }
}
