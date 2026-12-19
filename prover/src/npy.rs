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
//!
//! A file that numpy would read differently from this reader is dangerous:
//! the verifier would check one output and a person would be shown another.
//! Both formats leave room for that, with a key given twice or a second
//! directory. So this reader takes only the one layout numpy writes, and
//! refuses anything else it finds in a header or an archive. Every byte of an
//! archive has to be accounted for: the members one after another from the
//! first byte, then the directory that lists them, then the end record.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{Cursor, Read};
use std::ops::Range;
use std::path::Path;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    I8,
    U8,
    /// A wide tensor's elements, of 9 to 16 bits.
    I16,
    I32,
    I64,
}

impl DType {
    const fn size(self) -> usize {
        match self {
            DType::I8 | DType::U8 => 1,
            DType::I16 => 2,
            DType::I32 => 4,
            DType::I64 => 8,
        }
    }

    fn from_descr(descr: &str) -> Option<Self> {
        match descr {
            "|i1" => Some(DType::I8),
            "|u1" => Some(DType::U8),
            "<i2" => Some(DType::I16),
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
    if bytes[7] != 0 {
        return err("unsupported .npy version");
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

    let (dtype, shape) = parse_header(header)?;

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
        DType::I16 => body
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as i64)
            .collect(),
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

/// An archive's bytes, held once for the zip library and for this reader.
#[derive(Clone)]
struct Bytes(Rc<Vec<u8>>);

impl AsRef<[u8]> for Bytes {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

/// An open `.npz` archive.
pub struct Npz {
    archive: zip::ZipArchive<Cursor<Bytes>>,
    bytes: Bytes,
    /// Each array's key and where its `.npy` file is in `bytes`, as this
    /// reader found them by walking the archive itself.
    members: BTreeMap<String, Range<usize>>,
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
        let members = check_layout(&bytes).map_err(|why| {
            NpyError(format!(
                "{name}: not an .npz archive as numpy.savez writes one: {why}"
            ))
        })?;
        let bytes = Bytes(Rc::new(bytes));
        let archive = zip::ZipArchive::new(Cursor::new(bytes.clone()))
            .map_err(|e| NpyError(format!("{name}: not a readable .npz archive: {e}")))?;
        Ok(Self {
            archive,
            bytes,
            members: members.into_iter().collect(),
            name,
        })
    }

    /// The array keys in the archive: member names without `.npy`.
    pub fn keys(&self) -> Result<BTreeSet<String>, NpyError> {
        Ok(self.members.keys().cloned().collect())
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
        // The zip library and this reader's own walk of the archive must have
        // found the same bytes for the key. The library also checks them
        // against the member's checksum.
        let found = self.members.get(key).map(|at| &self.bytes.0[at.clone()]);
        if found != Some(&bytes[..]) {
            return err(format!("{name}: array {key:?} can be read two ways"));
        }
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

/// Reads a `.npy` header: a Python dictionary with the keys `descr`,
/// `fortran_order` and `shape`, each once, in any order, and nothing else.
fn parse_header(header: &str) -> Result<(DType, Vec<usize>), NpyError> {
    let mut rest = Header(header);
    let (mut dtype, mut c_order, mut shape) = (None, None, None);
    rest.expect("{")?;
    while !rest.take("}") {
        let key = rest.quoted()?;
        rest.expect(":")?;
        let again = match key {
            "descr" => {
                let descr = rest.quoted()?;
                let found = DType::from_descr(descr)
                    .ok_or_else(|| NpyError(format!("unsupported element type {descr:?}")))?;
                dtype.replace(found).is_some()
            }
            "fortran_order" => {
                if !rest.take("False") {
                    return err(".npy header: fortran_order must be False");
                }
                c_order.replace(()).is_some()
            }
            "shape" => shape.replace(rest.shape()?).is_some(),
            other => return err(format!(".npy header: unexpected key {other:?}")),
        };
        if again {
            return err(format!(".npy header: {key} is there twice"));
        }
        if !rest.take(",") {
            rest.expect("}")?;
            break;
        }
    }
    if !rest.0.trim_matches([' ', '\n']).is_empty() {
        return err(".npy header: text after the dictionary");
    }
    match (dtype, c_order, shape) {
        (Some(dtype), Some(()), Some(shape)) => Ok((dtype, shape)),
        _ => err(".npy header must have descr, fortran_order and shape"),
    }
}

/// The part of a header not read yet.
struct Header<'a>(&'a str);

impl<'a> Header<'a> {
    /// Reads `token` if it is next, after any spaces.
    fn take(&mut self, token: &str) -> bool {
        match self.0.trim_start_matches(' ').strip_prefix(token) {
            Some(rest) => {
                self.0 = rest;
                true
            }
            None => false,
        }
    }

    fn expect(&mut self, token: &str) -> Result<(), NpyError> {
        match self.take(token) {
            true => Ok(()),
            false => err(format!(".npy header: expected {token:?}")),
        }
    }

    /// A string in single quotes, as it is written. One with an escape in it
    /// is none of the strings this reader knows.
    fn quoted(&mut self) -> Result<&'a str, NpyError> {
        self.expect("'")?;
        let (text, rest) = self
            .0
            .split_once('\'')
            .ok_or_else(|| NpyError(".npy header: unterminated string".into()))?;
        self.0 = rest;
        Ok(text)
    }

    /// A tuple of dimensions: `()`, `(3,)` or `(2, 3)`.
    fn shape(&mut self) -> Result<Vec<usize>, NpyError> {
        self.expect("(")?;
        let mut dims = vec![];
        let mut comma = true;
        while !self.take(")") {
            if !comma {
                return err(".npy header: malformed shape");
            }
            let text = self.0.trim_start_matches(' ');
            let end = text
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(text.len());
            let (digits, rest) = text.split_at(end);
            if digits.len() > 1 && digits.starts_with('0') {
                return err(format!(".npy header: bad dimension {digits:?}"));
            }
            dims.push(
                digits
                    .parse::<usize>()
                    .map_err(|_| NpyError(format!(".npy header: bad dimension {digits:?}")))?,
            );
            self.0 = rest;
            comma = self.take(",");
        }
        // Python reads `(3)` as a number and not as a tuple.
        if dims.len() == 1 && !comma {
            return err(".npy header: shape is not a tuple");
        }
        Ok(dims)
    }
}

/// Checks that an archive is laid out the one way `numpy.savez` lays one
/// out, and returns each array's key with the place of its `.npy` file.
///
/// The file is, from its first byte to its last: each member's own header and
/// its data, one member after another; the directory, with one entry for each
/// member in the same order; a zip64 record and its locator, in an archive
/// that needs them; and the end record. Nothing is compressed, encrypted or
/// commented, no name is there twice, and what a member's own header says is
/// what the directory says.
///
/// A zip reader may start from the end record, from a zip64 record, or from
/// the members' own headers, and may take a name from an extra field. In a
/// file laid out like this they all find the same members. Bytes that belong
/// to nothing are refused too: numpy reads a file that does not begin with a
/// member as something other than an archive.
fn check_layout(bytes: &[u8]) -> Result<Vec<(String, Range<usize>)>, &'static str> {
    const END: &[u8] = b"PK\x05\x06";
    const END_LEN: usize = 22;
    const LOCATOR: &[u8] = b"PK\x06\x07";
    const LOCATOR_LEN: usize = 20;
    const END64: &[u8] = b"PK\x06\x06";
    const END64_LEN: usize = 56;
    const ENTRY: &[u8] = b"PK\x01\x02";
    const ENTRY_LEN: usize = 46;
    const MEMBER: &[u8] = b"PK\x03\x04";
    const MEMBER_LEN: usize = 30;
    const EXTRA_ZIP64: u64 = 1;
    /// What a four-byte field holds when the number is in a zip64 field.
    const WIDE: u64 = 0xffff_ffff;
    /// The newest version of the format a member may need: the one that has
    /// zip64, which numpy asks for.
    const NEWEST: u64 = 45;

    /// A little-endian number of `n` bytes at `at`, if the bytes are there.
    fn number(bytes: &[u8], at: usize, n: usize) -> Option<u64> {
        let field = bytes.get(at..at.checked_add(n)?)?;
        Some(field.iter().rev().fold(0, |acc, &b| acc << 8 | b as u64))
    }
    let get = |at: usize, n: usize| number(bytes, at, n).ok_or("it is cut short");

    let end = bytes.len().checked_sub(END_LEN).ok_or("it is too short")?;
    if !bytes[end..].starts_with(END) || get(end + 20, 2)? != 0 {
        return Err("it does not end with a plain end record");
    }
    let (mut count, mut size, mut start) =
        (get(end + 10, 2)?, get(end + 12, 4)?, get(end + 16, 4)?);
    if get(end + 4, 4)? != 0 || get(end + 8, 2)? != count {
        return Err("its directory is not where it should be");
    }
    let mut directory_end = end;
    let locator = end
        .checked_sub(LOCATOR_LEN)
        .filter(|&at| bytes[at..].starts_with(LOCATOR));
    if let Some(locator) = locator {
        let at = locator.checked_sub(END64_LEN).ok_or("it is too short")?;
        if !bytes[at..].starts_with(END64)
            || get(at + 4, 8)? != END64_LEN as u64 - 12
            || get(locator + 8, 8)? != at as u64
            || (get(locator + 4, 4)?, get(locator + 16, 4)?) != (0, 1)
            || get(at + 16, 8)? != 0
            || get(at + 24, 8)? != get(at + 32, 8)?
        {
            return Err("its zip64 record is out of place");
        }
        // The end record says again what fits in its fields. A reader may go
        // by either, so one that says something else is refused.
        for (short, most, long) in [
            (&mut count, 0xffff, at + 32),
            (&mut size, WIDE, at + 40),
            (&mut start, WIDE, at + 48),
        ] {
            let value = get(long, 8)?;
            if *short != value && *short != most {
                return Err("its end record and its zip64 record disagree");
            }
            *short = value;
        }
        directory_end = at;
    }
    if start.checked_add(size) != Some(directory_end as u64) {
        return Err("its directory is not where it should be");
    }
    let start = start as usize;

    let mut at = start;
    // Where the next member must begin: the first at the file's first byte.
    let mut member = 0;
    let mut names = BTreeSet::new();
    let mut members = Vec::new();
    while at < directory_end {
        if !bytes[at..].starts_with(ENTRY) {
            return Err("its directory is malformed");
        }
        let name_at = at + ENTRY_LEN;
        let extra_at = name_at + get(at + 28, 2)? as usize;
        let next = extra_at + get(at + 30, 2)? as usize;
        if get(at + 32, 2)? != 0 {
            return Err("a member has a comment");
        }
        if next > directory_end {
            return Err("its directory is malformed");
        }
        // Flags say a member is encrypted, or that its name is not in ASCII.
        if get(at + 6, 2)? > NEWEST
            || get(at + 8, 2)? != 0
            || get(at + 10, 2)? != 0
            || get(at + 34, 2)? != 0
        {
            return Err("a member is not stored plainly");
        }
        let name = &bytes[name_at..extra_at];
        let key = name
            .strip_suffix(b".npy")
            .filter(|_| {
                name.iter()
                    .all(|b| b.is_ascii_graphic() && !b"/\\".contains(b))
            })
            .ok_or("a member is not named <key>.npy")?;
        if !names.insert(name) {
            return Err("two members have one name");
        }
        // The member's length, its stored length and its place. One that does
        // not fit in four bytes is in a zip64 field, which is the only extra
        // field numpy writes. Another kind can give the member another name.
        let mut fields = [get(at + 24, 4)?, get(at + 20, 4)?, get(at + 42, 4)?];
        let wide = fields.iter().filter(|&&field| field == WIDE).count();
        let mut extra = extra_at;
        if wide > 0 {
            if get(extra, 2)? != EXTRA_ZIP64 || get(extra + 2, 2)? != 8 * wide as u64 {
                return Err("a member has an unexpected extra field");
            }
            extra += 4;
            for field in fields.iter_mut().filter(|field| **field == WIDE) {
                *field = get(extra, 8)?;
                extra += 8;
            }
        }
        if extra != next {
            return Err("a member has an unexpected extra field");
        }
        let [length, stored, place] = fields;
        if stored != length || place != member as u64 {
            return Err("its members are not one after another");
        }
        // The member's own header, which some readers go by.
        let own_name = member + MEMBER_LEN;
        let own_extra = own_name + name.len();
        if !bytes[member..].starts_with(MEMBER)
            || get(member + 6, 2)? != 0
            || get(member + 8, 2)? != 0
            || get(member + 14, 4)? != get(at + 16, 4)?
            || bytes.get(own_name..own_extra) != Some(name)
            || get(member + 26, 2)? != name.len() as u64
        {
            return Err("a member's own header differs from the directory");
        }
        // Its lengths are there as they are, or in a zip64 field: numpy
        // writes that field for every member, whatever its size.
        let (own_stored, own_length) = (get(member + 18, 4)?, get(member + 22, 4)?);
        let own_extra_len = get(member + 28, 2)? as usize;
        let as_they_are = own_extra_len == 0 && (own_length, own_stored) == (length, stored);
        let in_a_field = own_extra_len == 20
            && (own_length, own_stored) == (WIDE, WIDE)
            && (get(own_extra, 2)?, get(own_extra + 2, 2)?) == (EXTRA_ZIP64, 16)
            && (get(own_extra + 4, 8)?, get(own_extra + 12, 8)?) == (length, stored);
        if !as_they_are && !in_a_field {
            return Err("a member's own header differs from the directory");
        }
        let data = own_extra + own_extra_len;
        let after = usize::try_from(length)
            .ok()
            .and_then(|length| data.checked_add(length))
            .filter(|&after| after <= start)
            .ok_or("its members are not one after another")?;
        let key = String::from_utf8(key.to_vec()).expect("the name is ASCII");
        members.push((key, data..after));
        member = after;
        at = next;
    }
    if names.len() as u64 != count {
        return Err("its directory is malformed");
    }
    if member != start {
        return Err("its members are not one after another");
    }
    Ok(members)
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
            DType::I16 => (
                "<i2",
                values
                    .iter()
                    .flat_map(|&v| (v as i16).to_le_bytes())
                    .collect(),
            ),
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
        let cases: [(DType, &[i64]); 5] = [
            (DType::I8, &[-128, -1, 0, 127]),
            (DType::U8, &[0, 1, 255, 7]),
            (DType::I16, &[i16::MIN as i64, -1, 0, i16::MAX as i64]),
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

    /// A file with this header and two bytes of data.
    fn with_header(header: &str) -> Vec<u8> {
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend((header.len() as u16).to_le_bytes());
        out.extend(header.as_bytes());
        out.extend([1, 253]);
        out
    }

    /// A header numpy would read differently, or one it would not write.
    #[test]
    fn reads_only_the_header_numpy_writes() {
        let good = [
            "{'descr': '|i1', 'fortran_order': False, 'shape': (2,), }   \n",
            "{'descr': '|i1', 'fortran_order': False, 'shape': (2,)}\n",
            "{'shape': (1, 2), 'fortran_order': False, 'descr': '|i1'}",
        ];
        for header in good {
            assert_eq!(
                parse(&with_header(header)).unwrap().data,
                [1, -3],
                "{header}"
            );
        }
        let bad = [
            // numpy takes the last of two, and would show 253 for -3.
            "{'descr': '|i1', 'descr': '|u1', 'fortran_order': False, 'shape': (2,), }",
            "{'descr': '|u1', 'descr': '|i1', 'fortran_order': False, 'shape': (2,), }",
            "{'descr': '|i1', 'fortran_order': False, 'shape': (2,), 'shape': (1, 2), }",
            "{'descr': '|i1', 'fortran_order': False, 'fortran_order': False, 'shape': (2,), }",
            // Another spelling of a key, which Python reads as that key.
            "{'descr': '|i1', 'fortran_order': False, 'shape': (2,), '\\x64escr': '|u1', }",
            "{'descr': '|i1', 'fortran_order': False, 'shape': (2,), \"descr\": '|u1', }",
            "{'descr': '|i1', 'fortran_order': False, 'shape': (2,), 'de' 'scr': '|u1', }",
            // Missing, unknown, or inside another string.
            "{'descr': '|i1', 'fortran_order': False, }",
            "{'descr': '|i1', 'shape': (2,), }",
            "{'fortran_order': False, 'shape': (2,), }",
            "{'descr': '|i1', 'fortran_order': False, 'shape': (2,), 'extra': 1, }",
            "{'note': \"'descr': '|i1'\", 'descr': '|u1', 'fortran_order': False, 'shape': (2,), }",
            // Not the dictionary alone.
            "{'descr': '|i1', 'fortran_order': False, 'shape': (2,), } # more",
            "{'descr': '|i1', 'fortran_order': False, 'shape': (2,), ",
            "'descr': '|i1', 'fortran_order': False, 'shape': (2,), }",
            "{'descr': '|i1' 'fortran_order': False, 'shape': (2,), }",
            "{'descr': '|i1', 'fortran_order': False and True, 'shape': (2,), }",
            "{'descr': '|i1', 'fortran_order': True, 'shape': (2,), }",
            // Not a tuple of plain numbers.
            "{'descr': '|i1', 'fortran_order': False, 'shape': (2), }",
            "{'descr': '|i1', 'fortran_order': False, 'shape': (,2), }",
            "{'descr': '|i1', 'fortran_order': False, 'shape': (2 1,), }",
            "{'descr': '|i1', 'fortran_order': False, 'shape': (+2,), }",
            "{'descr': '|i1', 'fortran_order': False, 'shape': (02,), }",
            "{'descr': '|i1', 'fortran_order': False, 'shape': (2,, ), }",
        ];
        for header in bad {
            assert!(parse(&with_header(header)).is_err(), "{header}");
        }
        // A version numpy does not have.
        let mut bytes = with_header(good[0]);
        bytes[7] = 1;
        assert!(parse(&bytes).is_err());
    }

    /// The parts of an archive: the members' data, the directory, and how
    /// many entries it has.
    fn parts(archive: &[u8]) -> (Vec<u8>, Vec<u8>, u16) {
        let end = archive.len() - 22;
        let long = |at: usize| u32::from_le_bytes(archive[at..at + 4].try_into().unwrap()) as usize;
        let (size, start) = (long(end + 12), long(end + 16));
        let count = u16::from_le_bytes(archive[end + 10..end + 12].try_into().unwrap());
        (
            archive[..start].to_vec(),
            archive[start..start + size].to_vec(),
            count,
        )
    }

    /// The directory with every member `by` bytes further on.
    fn moved(directory: &[u8], by: usize) -> Vec<u8> {
        let mut out = directory.to_vec();
        let mut at = 0;
        while at < out.len() {
            let short = |i: usize| u16::from_le_bytes([out[at + i], out[at + i + 1]]) as usize;
            let next = at + 46 + short(28) + short(30) + short(32);
            let offset = u32::from_le_bytes(out[at + 42..at + 46].try_into().unwrap());
            out[at + 42..at + 46].copy_from_slice(&(offset + by as u32).to_le_bytes());
            at = next;
        }
        out
    }

    fn end_record(count: u16, size: usize, start: usize, comment: &[u8]) -> Vec<u8> {
        let mut out = b"PK\x05\x06\0\0\0\0".to_vec();
        out.extend(count.to_le_bytes());
        out.extend(count.to_le_bytes());
        out.extend((size as u32).to_le_bytes());
        out.extend((start as u32).to_le_bytes());
        out.extend((comment.len() as u16).to_le_bytes());
        out.extend(comment);
        out
    }

    fn zip64_records(count: u16, size: usize, start: usize, at: usize) -> Vec<u8> {
        let mut out = b"PK\x06\x06".to_vec();
        out.extend(44u64.to_le_bytes());
        out.extend([45, 0, 45, 0]);
        out.extend([0; 8]);
        for value in [count as usize, count as usize, size, start] {
            out.extend((value as u64).to_le_bytes());
        }
        out.extend(b"PK\x06\x07\0\0\0\0");
        out.extend((at as u64).to_le_bytes());
        out.extend(1u32.to_le_bytes());
        out
    }

    /// An archive that numpy could read differently, or one it would not write.
    #[test]
    fn reads_only_the_archive_numpy_writes() {
        let stored = zip::CompressionMethod::Stored;
        let array = |value| encode_ints(DType::I8, &[1], &[value]);
        let open = |bytes: Vec<u8>| Npz::from_bytes(bytes, "a.npz".into());
        let first = encode_npz(&[("x", array(1)), ("y", array(2))], stored);
        let second = encode_npz(&[("x", array(1)), ("y", array(3))], stored);
        assert!(open(first.clone()).is_ok());
        assert!(open(encode_npz(&[], stored)).is_ok());

        // Two whole archives in one file, with a directory each.
        let (data, directory, count) = parts(&first);
        let (other_data, other_directory, _) = parts(&second);
        let other_directory = moved(&other_directory, data.len() + directory.len());
        let mut both = [&data[..], &directory].concat();
        let start = data.len();
        both.extend(&other_data);
        let other_start = both.len();
        both.extend(&other_directory);
        let end = both.len();
        let plain = end_record(count, directory.len(), start, b"");
        let other_plain = end_record(count, other_directory.len(), other_start, b"");
        // The end record names the one directory and a zip64 record the
        // other. numpy follows the second, and the zip library here the first.
        let zip64 = zip64_records(count, other_directory.len(), other_start, end);
        assert!(open([&both[..], &zip64, &plain].concat()).is_err());
        assert!(open([&both[..], &zip64, &other_plain].concat()).is_err());
        // One end record in the comment of another, each way round.
        for (outer, inner) in [(&plain, &other_plain), (&other_plain, &plain)] {
            let mut outer = outer.clone();
            outer[20] = 22;
            assert!(open([&both[..], &outer, inner].concat()).is_err());
        }
        // An end record that names the directory which is not at the end.
        assert!(open([&both[..], &plain].concat()).is_err());
        // Naming the one that is, the file is an archive with bytes before
        // it that belong to nothing. A zip reader skips them. numpy does not
        // take a file that begins with them for an archive at all, and asked
        // to allow pickles it reads them as one: of another output, say.
        assert!(open([&both[..], &other_plain].concat()).is_err());
        let pickle = b"\x80\x02}q\0.";
        let mut after_a_pickle = pickle.to_vec();
        after_a_pickle.extend(&data);
        after_a_pickle.extend(moved(&directory, pickle.len()));
        let record = end_record(count, directory.len(), start + pickle.len(), b"");
        after_a_pickle.extend(record);
        assert!(zip::ZipArchive::new(Cursor::new(after_a_pickle.clone())).is_ok());
        assert!(open(after_a_pickle).is_err());

        // A zip64 record is followed, whether the end record says the same
        // or says to look there.
        let large = {
            let mut record = end_record(0xffff, 0, 0, b"");
            record[12..20].fill(0xff);
            record
        };
        let at = data.len() + directory.len();
        let zip64 = zip64_records(count, directory.len(), start, at);
        for end in [&plain, &large] {
            let mut npz = open([&data[..], &directory, &zip64, end].concat()).unwrap();
            assert_eq!(npz.array("y", DType::I8).unwrap().data, [2]);
        }
        assert!(open([&both[..], &large].concat()).is_err());
        let away = zip64_records(count, directory.len(), start, end);
        assert!(open([&both[..], &away, &large].concat()).is_err());

        // numpy shows the member called `y` for that key, and not `y.npy`.
        let named = |names: &[&str]| {
            use std::io::Write;
            let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
            let options = zip::write::SimpleFileOptions::default().compression_method(stored);
            for name in names {
                writer.start_file(*name, options).unwrap();
                writer.write_all(&array(1)).unwrap();
            }
            writer.finish().unwrap().into_inner()
        };
        assert!(open(named(&["x.npy", "y.npy"])).is_ok());
        assert!(open(named(&["x.npy", "y.npy", "y"])).is_err());
        assert!(open(named(&["x.npy", "y"])).is_err());

        // Two members with one name: the writer will not make them, so the
        // second is renamed in the bytes, in both places it is written.
        let mut twice = named(&["x.npy", "y.npy"]);
        for at in 0..twice.len() - 5 {
            if &twice[at..at + 5] == b"y.npy" {
                twice[at] = b'x';
            }
        }
        assert!(open(twice).is_err());

        // A comment on the archive, and bytes after it.
        let comment = [
            &data[..],
            &directory,
            &end_record(count, directory.len(), start, b"hi"),
        ];
        assert!(open(comment.concat()).is_err());
        assert!(open([&first[..], b"\0"].concat()).is_err());

        // An extra field that gives the last member another name.
        let mut rename = b"\x75\x70\x0a\0\x01\0\0\0\0x.npy".to_vec();
        let entry = directory.len() - 46 - "y.npy".len();
        let mut directory = directory;
        assert_eq!(directory[entry + 30..entry + 34], [0; 4]);
        directory[entry + 30] = rename.len() as u8;
        directory.append(&mut rename);
        let record = end_record(count, directory.len(), start, b"");
        let bytes = [&data[..], &directory, &record].concat();
        assert!(check_layout(&bytes).unwrap_err().contains("extra field"));
        assert!(open(bytes).is_err());
        // Cut anywhere, it is an error and not a panic.
        for len in 0..first.len() {
            assert!(open(first[..len].to_vec()).is_err(), "{len}");
        }
    }

    /// Each condition on the layout by itself: files in which everything else
    /// is as it should be.
    #[test]
    fn each_condition_on_an_archives_layout_is_needed() {
        let stored = zip::CompressionMethod::Stored;
        let array = encode_ints(DType::I8, &[1], &[1]);
        let good = encode_npz(&[("x", array.clone()), ("y", array.clone())], stored);
        let long = |bytes: &[u8], at: usize| {
            u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize
        };
        let put = |bytes: &mut [u8], at: usize, value: usize| {
            bytes[at..at + 4].copy_from_slice(&(value as u32).to_le_bytes())
        };
        let (data, directory, count) = parts(&good);
        let (start, end) = (data.len(), good.len() - 22);
        // The directory's two entries, and the members' own headers.
        let (entry_x, entry_y) = (start, start + 46 + "x.npy".len());
        let (own_x, own_y) = (0, long(&good, entry_y + 42));
        let length = array.len();
        assert_eq!(
            check_layout(&good).unwrap(),
            [
                ("x".to_string(), own_x + 35..own_x + 35 + length),
                ("y".to_string(), own_y + 35..own_y + 35 + length)
            ]
        );
        let why = |bytes: &[u8]| check_layout(bytes).unwrap_err();
        let changed = |at: usize, to: u8| {
            let mut bytes = good.clone();
            assert_ne!(bytes[at], to);
            bytes[at] = to;
            bytes
        };
        // The end record promises a comment.
        assert!(why(&changed(end + 20, 5)).contains("plain end record"));
        // The directory's size is another, and a reader that counts back from
        // the end record finds another start. So are its counts and disks.
        let size = good[end + 12];
        assert!(why(&changed(end + 12, size - 1)).contains("where it should be"));
        assert!(why(&changed(end + 8, 1)).contains("where it should be"));
        assert!(why(&changed(end + 4, 1)).contains("where it should be"));

        // One name twice, and an end record that counts names and not entries.
        let mut twice = good.clone();
        for at in 0..twice.len() - 5 {
            if &twice[at..at + 5] == b"y.npy" {
                twice[at] = b'x';
            }
        }
        assert!(why(&twice).contains("one name"));
        twice[end + 8] = 1;
        twice[end + 10] = 1;
        assert!(why(&twice).contains("one name"));

        // An end record that counts another number of entries, and entries
        // that are not entries, run past the directory, or promise a comment.
        let mut bytes = good.clone();
        (bytes[end + 8], bytes[end + 10]) = (3, 3);
        assert!(why(&bytes).contains("malformed"));
        assert!(why(&changed(entry_y, b'Q')).contains("malformed"));
        assert!(why(&changed(entry_y + 30, 1)).contains("malformed"));
        assert!(why(&changed(entry_x + 32, 1)).contains("comment"));

        // A name that readers spell differently, or that is no array's.
        for letter in [b' ', 0xff, b'/', b'\\', 0x7f] {
            let mut bytes = changed(entry_x + 46, letter);
            bytes[own_x + 30] = letter;
            assert!(why(&bytes).contains("<key>.npy"), "{letter}");
        }
        let mut bytes = changed(entry_x + 46 + 4, b'z');
        bytes[own_x + 30 + 4] = b'z';
        assert!(why(&bytes).contains("<key>.npy"));

        // What the directory says of a member: the version of the format it
        // needs, its flags, how it is compressed, and the disk it is on.
        for (field, to) in [(6, 46), (7, 1), (8, 1), (9, 8), (10, 8), (34, 1)] {
            let said = why(&changed(entry_y + field, to));
            assert!(said.contains("stored plainly"), "{field}: {said}");
        }
        // The place it gives, when the member is where it should be: a
        // reader that goes by the directory reads the other member.
        assert!(why(&changed(entry_y + 42, 0)).contains("one after another"));
        // The member's own header, when the directory is as it should be:
        // its signature, flags, compression, checksum, the length of its
        // name, its name, and its two lengths.
        for (field, to) in [
            (0, b'Q'),
            (6, 8),
            (8, 8),
            (14, good[own_y + 14] ^ 1),
            (18, length as u8 + 1),
            (22, length as u8 + 1),
            (26, 4),
            (28, 1),
            (30, b'z'),
        ] {
            let said = why(&changed(own_y + field, to));
            assert!(said.contains("own header"), "{field}: {said}");
        }
        // A stored length that is not the length, said in both places.
        let mut bytes = changed(entry_y + 20, length as u8 + 1);
        bytes[own_y + 18] = length as u8 + 1;
        assert!(why(&bytes).contains("one after another"));

        // Bytes that belong to nothing: before the first member, and between
        // the last member and the directory.
        let mut before = vec![0];
        before.extend(&data);
        before.extend(moved(&directory, 1));
        before.extend(end_record(count, directory.len(), start + 1, b""));
        assert!(zip::ZipArchive::new(Cursor::new(before.clone())).is_ok());
        assert!(why(&before).contains("one after another"));
        let record = end_record(count, directory.len(), start + 1, b"");
        let between = [&data[..], &[0], &directory, &record].concat();
        assert!(zip::ZipArchive::new(Cursor::new(between.clone())).is_ok());
        assert!(why(&between).contains("one after another"));
        // A member that says it runs past the directory is refused, and the
        // members after it are not looked for beyond the file.
        let mut bytes = good.clone();
        for at in [entry_x + 20, entry_x + 24, own_x + 18, own_x + 22] {
            put(&mut bytes, at, 0x7fff_ffff);
        }
        assert!(why(&bytes).contains("one after another"));
        // So is one that says so with the next member's place to match.
        put(&mut bytes, entry_y + 42, own_x + 35 + 0x7fff_ffff);
        assert!(why(&bytes).contains("one after another"));

        // The last member's own header with an extra field after its name,
        // and its lengths there or in the header. numpy writes them there.
        let with_own = |extra: &[u8], there: bool| {
            let mut bytes = good.clone();
            let at = own_y + 30 + "y.npy".len();
            bytes.splice(at..at, extra.iter().copied());
            bytes[own_y + 28] = extra.len() as u8;
            if there {
                bytes[own_y + 18..own_y + 26].fill(0xff);
            }
            let end = bytes.len() - 22;
            put(&mut bytes, end + 16, start + extra.len());
            bytes
        };
        let field = |id: u16, values: &[usize]| {
            let mut out = id.to_le_bytes().to_vec();
            out.extend((8 * values.len() as u16).to_le_bytes());
            for &value in values {
                out.extend((value as u64).to_le_bytes());
            }
            out
        };
        let as_numpy = with_own(&field(1, &[length, length]), true);
        assert_eq!(check_layout(&as_numpy).unwrap()[1].0, "y");
        assert_eq!(
            Npz::from_bytes(as_numpy, "a.npz".into())
                .unwrap()
                .array("y", DType::I8)
                .unwrap()
                .data,
            [1]
        );
        for (extra, there) in [
            // The lengths in both places, or in neither.
            (field(1, &[length, length]), false),
            (vec![0xfe, 0xca, 0, 0], false),
            (vec![0xfe, 0xca, 0, 0], true),
            // Another kind of field, other lengths, one length, and more
            // after the field.
            (field(2, &[length, length]), true),
            (field(1, &[length + 1, length]), true),
            (field(1, &[length, length + 1]), true),
            (field(1, &[length]), true),
            (
                [field(1, &[length, length]), vec![0xfe, 0xca, 0, 0]].concat(),
                true,
            ),
            // A field that says it is shorter than it is.
            (
                [&[1, 0, 8, 0][..], &field(1, &[length, length])[4..]].concat(),
                true,
            ),
        ] {
            let said = why(&with_own(&extra, there));
            assert!(said.contains("own header"), "{extra:?} {there}: {said}");
        }

        // The last entry of the directory with an extra field, and the
        // fields at `wide` saying that their numbers are in it.
        let with_entry = |extra: &[u8], wide: &[usize]| {
            let mut bytes = good.clone();
            bytes.splice(end..end, extra.iter().copied());
            for &at in wide {
                bytes[entry_y + at..entry_y + at + 4].fill(0xff);
            }
            bytes[entry_y + 30] = extra.len() as u8;
            let end = bytes.len() - 22;
            put(&mut bytes, end + 12, directory.len() + extra.len());
            bytes
        };
        let (lengths, place) = ([24, 20], 42);
        for (extra, wide) in [
            (field(1, &[own_y]), vec![place]),
            (field(1, &[length, length]), lengths.to_vec()),
            (field(1, &[length, length, own_y]), vec![24, 20, place]),
        ] {
            let bytes = with_entry(&extra, &wide);
            assert_eq!(check_layout(&bytes), check_layout(&good), "{wide:?}");
            let mut npz = Npz::from_bytes(bytes, "a.npz".into()).unwrap();
            assert_eq!(npz.array("y", DType::I8).unwrap().data, [1]);
        }
        for (extra, wide) in [
            // A field nothing calls for, none where one is called for,
            // another kind, too many numbers, too few, and more after it.
            (field(1, &[own_y]), vec![]),
            (vec![], vec![place]),
            (field(2, &[own_y]), vec![place]),
            (field(1, &[own_y, 0]), vec![place]),
            (field(1, &[length]), lengths.to_vec()),
            (
                [field(1, &[own_y]), vec![0xfe, 0xca, 0, 0]].concat(),
                vec![place],
            ),
            // A field that says it is longer than it is.
            (
                [&[1, 0, 16, 0][..], &field(1, &[own_y])[4..]].concat(),
                vec![place],
            ),
            // The name another member has, as a field that renames this one.
            (b"\x75\x70\x0a\0\x01\0\0\0\0x.npy".to_vec(), vec![]),
        ] {
            let said = why(&with_entry(&extra, &wide));
            assert!(said.contains("extra field"), "{extra:?} {wide:?}: {said}");
        }
        // Two fields that give the member two places: readers differ on
        // which one counts.
        let two = [field(1, &[own_y]), field(1, &[own_x])].concat();
        assert!(why(&with_entry(&two, &[place])).contains("extra field"));
        // A field that gives another place or another length.
        assert!(why(&with_entry(&field(1, &[own_x]), &[place])).contains("one after another"));
        let other = field(1, &[length, length + 1]);
        assert!(why(&with_entry(&other, &lengths)).contains("one after another"));

        // A whole second directory, with a zip64 record of it, inside the
        // extra field of the last member. The first directory is where the
        // end record says, so nothing is out of place, and numpy looks for a
        // zip64 record first and reads the second.
        let mut hidden = directory.clone();
        let entry = hidden.len() - 46 - "y.npy".len();
        let second = data.len() + directory.len() + 4;
        let zip64 = zip64_records(count, directory.len(), second, second + directory.len());
        let length = directory.len() + zip64.len();
        hidden[entry + 30] = 4 + length as u8;
        hidden.extend([1, 0, length as u8, 0]);
        hidden.extend([&directory[..], &zip64].concat());
        let record = end_record(count, hidden.len(), data.len(), b"");
        assert!(why(&[&data[..], &hidden, &record].concat()).contains("zip64"));

        // A zip64 record and an end record that says the same, or that says
        // to look in the zip64 record.
        let mut large = end_record(0xffff, 0, 0, b"");
        large[12..20].fill(0xff);
        let plain = end_record(count, directory.len(), start, b"");
        let at = data.len() + directory.len();
        let zip64 = zip64_records(count, directory.len(), start, at);
        for end in [&plain, &large] {
            let bytes = [&data[..], &directory, &zip64, end].concat();
            assert_eq!(check_layout(&bytes), check_layout(&good));
        }
        // An end record that says something else: of the count, the size or
        // the start. Readers differ on which of the two they go by.
        for (count, size, start) in [
            (count + 1, directory.len(), start),
            (count, directory.len() - 1, start),
            (count, directory.len(), start + 1),
        ] {
            let end = end_record(count, size, start, b"");
            let said = why(&[&data[..], &directory, &zip64, &end].concat());
            assert!(said.contains("disagree"), "{said}");
        }
        // A zip64 record whose length is another, a locator that says the
        // record is somewhere else, one on another disk or of two disks, and
        // a record on another disk or with two counts.
        let (signature, length) = ((0, b'Q'), (4, 45));
        let (elsewhere, disk, disks) = (56 + 8, (56 + 4, 1), (56 + 16, 2));
        let (record_disk, here) = ((16, 1), (24, count as u8 + 1));
        let elsewhere = (elsewhere, zip64[elsewhere] + 1);
        for (field, to) in [signature, length, elsewhere, disk, disks, record_disk, here] {
            let mut zip64 = zip64.clone();
            assert_ne!(zip64[field], to);
            zip64[field] = to;
            for end in [&plain, &large] {
                let said = why(&[&data[..], &directory, &zip64, end].concat());
                assert!(said.contains("out of place"), "{field}: {said}");
            }
        }
    }

    /// The zip library is asked for a member's bytes, and they are held to
    /// what this reader found by walking the archive.
    #[test]
    fn the_two_readings_of_an_archive_must_agree() {
        let array = |value| encode_ints(DType::I8, &[1], &[value]);
        let bytes = encode_npz(
            &[("x", array(1)), ("y", array(2))],
            zip::CompressionMethod::Stored,
        );
        let mut npz = Npz::from_bytes(bytes, "a.npz".into()).unwrap();
        assert_eq!(npz.array("y", DType::I8).unwrap().data, [2]);
        let place = npz.members["x"].clone();
        npz.members.insert("y".into(), place);
        let said = npz.array("y", DType::I8).unwrap_err().0;
        assert!(said.contains("two ways"), "{said}");
        npz.members.remove("y");
        assert!(npz
            .array("y", DType::I8)
            .unwrap_err()
            .0
            .contains("two ways"));
    }

    /// An archive of more than 2 GiB has a zip64 record, and members past
    /// that have zip64 fields, which no file small enough for the other tests
    /// has as numpy writes them. This reads one that numpy wrote:
    ///
    /// ```text
    /// a = np.zeros(n, np.int64); a[-1] = 7
    /// np.savez(path, a=a, b=np.array([1, 2, 3], np.int8))
    /// STARK_TINYGRAD_BIG_NPZ=path cargo test --release -- --ignored real_archive
    /// ```
    ///
    /// With `n` of 300 million the end record still holds the directory's
    /// place, and with 600 million it does not.
    #[test]
    #[ignore = "needs an archive of several gigabytes, named in STARK_TINYGRAD_BIG_NPZ"]
    fn reads_a_real_archive_too_large_for_the_short_fields() {
        let path = std::env::var("STARK_TINYGRAD_BIG_NPZ").expect("STARK_TINYGRAD_BIG_NPZ");
        let mut npz = Npz::open(Path::new(&path)).unwrap();
        npz.require_keys(&["a".to_string(), "b".to_string()])
            .unwrap();
        assert_eq!(npz.array("b", DType::I8).unwrap().data, [1, 2, 3]);
        let a = npz.array("a", DType::I64).unwrap();
        assert!(a.data.len() as u64 * 8 > 1 << 31);
        assert_eq!((a.data.iter().sum::<i64>(), a.data.last()), (7, Some(&7)));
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
