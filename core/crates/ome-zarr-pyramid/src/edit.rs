//! Editing a stored image's metadata in place (Workplan MG2, metadata edits): its pixel
//! sizes, units, channels and display windows. The pixels are never touched.
//!
//! The rules follow ozp's Python `IO().update_metadata`, so both give the same result:
//!
//! - Scales: level 0 takes the new sizes, and every coarser level keeps its factor to
//!   level 0. A coarser level's translation moves with the new size around level 0's
//!   translation (`t' = t0 + (t - t0) * new / old`); level 0's own translation stays.
//! - Units: set per axis; a channel axis takes none. A unit on an axis named `c` (old
//!   writers put one there) is removed by every edit.
//! - Channels: overrides by index or by current label; a colour is stored as `RRGGBB`; a
//!   window is merged into the existing one; a field given as null is removed. An image
//!   without omero channels first gets ozp's defaults, one per channel.
//! - Windows: kept, set to the data type's full range, removed, or measured from the
//!   pixels: "data" sets each channel's start / end to its minimum and maximum on level
//!   0, "auto" to its 0.1 and 99.9 percentiles on the coarsest level (NumPy's linear
//!   percentile; the data type's range stays when that level is over 64 MB). A caller
//!   that measured itself gives the values ([`Windows::Measured`]).
//! - A multiscale without `type` gets "unknown" and one without `metadata` an empty one,
//!   as ozp's writer fills them.
//! - A stray `OME` group under an image root (ozp 0.3.0 wrote one beside the OME-XML)
//!   loses its group metadata; `OME/METADATA.ome.xml` stays.
//! - After a scale or unit edit, the sizes in `OME/METADATA.ome.xml` are refreshed to the
//!   new level 0 (only that document's one Pixels element's size attributes change),
//!   unless the caller writes the document itself ([`OmeXml`]).
//!
//! Where this differs from the Python on purpose: the JSON is changed in place, so every
//! key the edit does not concern stays as the file has it, and a unit edit changes the
//! unit only (the Python rewrites the axes list, giving `custom` to any axis not named t,
//! c, z, y or x). "data" skips NaN as "auto" does (the Python's minimum and maximum of a
//! channel holding a NaN are NaN, written as JSON's invalid `NaN`), and a channel whose
//! measured start or end is not finite keeps the data type's range.
//!
//! The edited attributes are parsed back by [`Image::from_attributes`] before anything is
//! written; nothing is written when they do not parse. Only images in a local folder are
//! edited: a zip cannot be changed in place, and an NGFF RFC 8 store is refused by the
//! reader.

use std::path::{Path, PathBuf};

use dyna_zarr_arrays::{DType, Source};
use serde_json::{json, Map, Number, Value};

use crate::{Image, Location, OmeError};

/// A channel named by its index or by its current label.
#[derive(Debug, Clone, PartialEq)]
pub enum ChannelKey {
    Index(usize),
    Label(String),
}

/// What an edit does to the channels' display windows.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Windows {
    /// Left as they are.
    #[default]
    Keep,
    /// `min` / `max` and `start` / `end` set to the data type's full range.
    Dtype,
    /// Removed, so viewers choose their own.
    Remove,
    /// The data type's full range, then each channel's `start` / `end` set to its
    /// minimum and maximum on level 0 (ozp's "data"). Read by [`edit_image`].
    Data,
    /// The data type's full range, then each channel's `start` / `end` set to its
    /// [`AUTO_WINDOW_PERCENTILES`] on the coarsest level, or left at the full range when
    /// that level is over [`AUTO_WINDOW_MAX_MB`] (ozp's "auto"). Read by [`edit_image`].
    Auto,
    /// The data type's full range first, then `start` / `end` of each channel from the
    /// values given (one per channel; None leaves that channel at the full range). For
    /// ozp's "data" (each channel's minimum and maximum of level 0) and "auto" (the 0.1
    /// and 99.9 percentiles of the coarsest level) modes, measured by the caller.
    Measured(Vec<Option<(Value, Value)>>),
}

/// The percentiles of the coarsest level that "auto" sets start / end to (ozp's
/// `AUTO_WINDOW_PERCENTILES`).
pub const AUTO_WINDOW_PERCENTILES: (f64, f64) = (0.1, 99.9);
/// "auto" measures the coarsest level only up to this size; a larger one keeps the data
/// type's range (ozp's `AUTO_WINDOW_MAX_MB`).
pub const AUTO_WINDOW_MAX_MB: f64 = 64.0;
/// "data" reads level 0 in blocks of at most this many bytes (ozp's `_STATS_BLOCK_BYTES`).
const STATS_BLOCK_BYTES: u64 = 64 << 20;

/// What happens to `OME/METADATA.ome.xml`.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum OmeXml {
    /// After a scale or unit edit, its sizes are set to the new level 0 (when there is
    /// one document describing one image).
    #[default]
    Refresh,
    /// This document is written in its place.
    Write(String),
}

/// One edit of an image's metadata. Empty fields change nothing.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Edit {
    /// Level 0's new pixel size per axis name.
    pub scales: Vec<(String, f64)>,
    /// The new unit per axis name.
    pub units: Vec<(String, String)>,
    /// Overrides of channel fields (a null value removes the field).
    pub channels: Vec<(ChannelKey, Map<String, Value>)>,
    pub windows: Windows,
    pub ome_xml: OmeXml,
}

impl Edit {
    /// The edit a JSON object describes, as ozp's Python `update_metadata` takes it:
    /// `scales` and `units` are `{axis: value}`, `channels` `{key: {field: value}}` (a key
    /// of digits is an index, any other a label), `windows` one of "keep", "dtype",
    /// "data", "auto" or "none", and `ome_xml` the document to write. Absent or null
    /// members change nothing; unknown members are refused.
    pub fn from_json(spec: &Value) -> Result<Edit, OmeError> {
        let bad = |what: String| OmeError::new(format!("the edit: {what}"));
        let spec = spec
            .as_object()
            .ok_or_else(|| bad("a JSON object is needed".into()))?;
        let mut edit = Edit::default();
        for (key, value) in spec {
            if value.is_null() {
                continue;
            }
            let object = || {
                value
                    .as_object()
                    .ok_or_else(|| bad(format!("{key} is an object {{axis or channel: ...}}")))
            };
            match key.as_str() {
                "scales" => {
                    for (axis, v) in object()? {
                        let size = v.as_f64().ok_or_else(|| {
                            bad(format!("the scale of {axis} is a number, not {v}"))
                        })?;
                        edit.scales.push((axis.clone(), size));
                    }
                }
                "units" => {
                    for (axis, v) in object()? {
                        let unit = v.as_str().ok_or_else(|| {
                            bad(format!("the unit of {axis} is a string, not {v}"))
                        })?;
                        edit.units.push((axis.clone(), unit.to_string()));
                    }
                }
                "channels" => {
                    for (k, v) in object()? {
                        let fields = v.as_object().ok_or_else(|| {
                            bad(format!("channel {k}: an object of fields, not {v}"))
                        })?;
                        let channel = if !k.is_empty() && k.bytes().all(|b| b.is_ascii_digit()) {
                            ChannelKey::Index(k.parse().map_err(|_| bad(format!("channel {k}")))?)
                        } else {
                            ChannelKey::Label(k.clone())
                        };
                        edit.channels.push((channel, fields.clone()));
                    }
                }
                "windows" => {
                    edit.windows = match value.as_str() {
                        Some("keep") => Windows::Keep,
                        Some("dtype") => Windows::Dtype,
                        Some("data") => Windows::Data,
                        Some("auto") => Windows::Auto,
                        Some("none") => Windows::Remove,
                        _ => {
                            return Err(bad(format!(
                                "windows {value}: keep, dtype, data, auto or none"
                            )))
                        }
                    }
                }
                "ome_xml" => {
                    let xml = value
                        .as_str()
                        .ok_or_else(|| bad("ome_xml is the document, a string".into()))?;
                    edit.ome_xml = OmeXml::Write(xml.to_string());
                }
                other => {
                    return Err(bad(format!(
                        "unknown member {other:?} (scales, units, channels, windows, ome_xml)"
                    )))
                }
            }
        }
        Ok(edit)
    }
}

/// What an edit did.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Edited {
    /// The image's attributes as written.
    pub attributes: Map<String, Value>,
    /// Things done or left that the caller should report (a stray OME group removed, an
    /// OME-XML left as it was).
    pub warnings: Vec<String>,
}

/// NGFF's units, with the symbols OME-XML uses for them (UnitsLength, UnitsTime).
const SPACE_UNITS: [(&str, &str); 26] = [
    ("angstrom", "Å"),
    ("attometer", "am"),
    ("centimeter", "cm"),
    ("decimeter", "dm"),
    ("exameter", "Em"),
    ("femtometer", "fm"),
    ("foot", "ft"),
    ("gigameter", "Gm"),
    ("hectometer", "hm"),
    ("inch", "in"),
    ("kilometer", "km"),
    ("megameter", "Mm"),
    ("meter", "m"),
    ("micrometer", "µm"),
    ("mile", "mi"),
    ("millimeter", "mm"),
    ("nanometer", "nm"),
    ("parsec", "pc"),
    ("petameter", "Pm"),
    ("picometer", "pm"),
    ("terameter", "Tm"),
    ("yard", "yd"),
    ("yoctometer", "ym"),
    ("yottameter", "Ym"),
    ("zeptometer", "zm"),
    ("zettameter", "Zm"),
];
const TIME_UNITS: [(&str, &str); 23] = [
    ("attosecond", "as"),
    ("centisecond", "cs"),
    ("day", "d"),
    ("decisecond", "ds"),
    ("exasecond", "Es"),
    ("femtosecond", "fs"),
    ("gigasecond", "Gs"),
    ("hectosecond", "hs"),
    ("hour", "h"),
    ("kilosecond", "ks"),
    ("megasecond", "Ms"),
    ("microsecond", "µs"),
    ("millisecond", "ms"),
    ("minute", "min"),
    ("nanosecond", "ns"),
    ("petasecond", "Ps"),
    ("picosecond", "ps"),
    ("second", "s"),
    ("terasecond", "Ts"),
    ("yoctosecond", "ys"),
    ("yottasecond", "Ys"),
    ("zeptosecond", "zs"),
    ("zettasecond", "Zs"),
];

fn unit_symbol(unit: &str) -> Option<&'static str> {
    SPACE_UNITS
        .iter()
        .chain(TIME_UNITS.iter())
        .find(|(name, _)| *name == unit)
        .map(|(_, symbol)| *symbol)
}

/// ozp's first channel colours, then golden-angle hues (`auto_channel_color`).
const DEFAULT_COLORS: [&str; 7] = [
    "FF0000", "00FF00", "0000FF", "FF00FF", "00FFFF", "FFFF00", "FFFFFF",
];

/// The `RRGGBB` colour ozp gives channel `index` by default.
pub fn default_color(index: usize) -> String {
    if let Some(c) = DEFAULT_COLORS.get(index) {
        return (*c).to_string();
    }
    let n = index - DEFAULT_COLORS.len();
    let hue = (0.625 + n as f64 * 0.618_033_988_749_895) % 1.0;
    let s = [0.85, 0.60][n % 2];
    let v = [1.0, 1.0, 0.75][n % 3];
    let (r, g, b) = hsv_to_rgb(hue, s, v);
    let byte = |x: f64| (x * 255.0) as u8; // Python's int(): truncation
    format!("{:02X}{:02X}{:02X}", byte(r), byte(g), byte(b))
}

/// Python's `colorsys.hsv_to_rgb`.
fn hsv_to_rgb(h: f64, s: f64, v: f64) -> (f64, f64, f64) {
    if s == 0.0 {
        return (v, v, v);
    }
    let i = (h * 6.0) as i64; // int() of a value in [0, 6)
    let f = h * 6.0 - i as f64;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match i % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

/// CSS basic colours and the usual microscopy channel colours, as ozp names them.
const COLOR_NAMES: [(&str, &str); 26] = [
    ("red", "FF0000"),
    ("green", "00FF00"),
    ("lime", "00FF00"),
    ("blue", "0000FF"),
    ("cyan", "00FFFF"),
    ("aqua", "00FFFF"),
    ("magenta", "FF00FF"),
    ("fuchsia", "FF00FF"),
    ("yellow", "FFFF00"),
    ("white", "FFFFFF"),
    ("black", "000000"),
    ("gray", "808080"),
    ("grey", "808080"),
    ("silver", "C0C0C0"),
    ("orange", "FFA500"),
    ("purple", "800080"),
    ("violet", "EE82EE"),
    ("indigo", "4B0082"),
    ("pink", "FFC0CB"),
    ("brown", "A52A2A"),
    ("maroon", "800000"),
    ("navy", "000080"),
    ("teal", "008080"),
    ("olive", "808000"),
    ("gold", "FFD700"),
    ("turquoise", "40E0D0"),
];

/// A colour as OME stores it, `RRGGBB` in capitals, from a name, a hex string (6 or 3
/// digits, with or without `#`) or `[r, g, b]` (0-255): ozp's `normalize_color`.
pub fn normalize_color(value: &Value) -> Result<String, OmeError> {
    if let Some(rgb) = value.as_array() {
        let parts: Option<Vec<f64>> = rgb.iter().map(Value::as_f64).collect();
        let parts = parts
            .filter(|p| p.len() == 3)
            .ok_or_else(|| OmeError::new(format!("colour: RGB needs 3 numbers, got {value}")))?;
        let rounded: Vec<i64> = parts.iter().map(|c| round_half_even(*c) as i64).collect();
        if rounded.iter().any(|c| !(0..=255).contains(c)) {
            return Err(OmeError::new(format!(
                "colour: RGB components must be 0-255, got {value}"
            )));
        }
        return Ok(format!(
            "{:02X}{:02X}{:02X}",
            rounded[0], rounded[1], rounded[2]
        ));
    }
    let s = value.as_str().ok_or_else(|| {
        OmeError::new(format!(
            "colour must be a name, a hex string or [r, g, b], got {value}"
        ))
    })?;
    let s = s.trim();
    let lower = s.to_lowercase();
    if let Some((_, hex)) = COLOR_NAMES.iter().find(|(n, _)| *n == lower) {
        return Ok((*hex).to_string());
    }
    let h = s.strip_prefix('#').unwrap_or(s);
    let is_hex = |t: &str| t.chars().all(|c| c.is_ascii_hexdigit());
    let h = if h.len() == 3 && is_hex(h) {
        h.chars().flat_map(|c| [c, c]).collect::<String>()
    } else {
        h.to_string()
    };
    if h.len() == 6 && is_hex(&h) {
        return Ok(h.to_uppercase());
    }
    Err(OmeError::new(format!(
        "colour: unrecognised {value}; use a standard name (e.g. 'red'), a 6-digit hex \
         ('FF0000' or '#FF0000'), 3-digit shorthand ('F00') or [r, g, b]"
    )))
}

/// Python's `round()`: halves to even.
fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// The full range of a data type, as ozp's windows give it: integers as JSON integers,
/// floats as the type's finite extremes.
fn dtype_range(dtype: DType) -> (Value, Value) {
    let int = |lo: i64, hi: i64| (json!(lo), json!(hi));
    let float = |hi: f64| (json!(-hi), json!(hi));
    match dtype {
        DType::Bool => int(0, 1),
        DType::Int8 => int(i8::MIN.into(), i8::MAX.into()),
        DType::Int16 => int(i16::MIN.into(), i16::MAX.into()),
        DType::Int32 => int(i32::MIN.into(), i32::MAX.into()),
        DType::Int64 => int(i64::MIN, i64::MAX),
        DType::UInt8 => int(0, u8::MAX.into()),
        DType::UInt16 => int(0, u16::MAX.into()),
        DType::UInt32 => int(0, u32::MAX.into()),
        DType::UInt64 => (json!(0), json!(u64::MAX)),
        DType::Float16 => float(65504.0),
        DType::Float32 | DType::Complex64 => float(f32::MAX as f64),
        DType::Float64 | DType::Complex128 => float(f64::MAX),
    }
}

/// ozp's default channels (`generate_channel_metadata`): `count` channels with distinct
/// colours, labels "Channel i" and the data type's full range as their window. ozp gives
/// them for integer and float types only.
fn default_omero(count: usize, dtype: DType) -> Result<Value, OmeError> {
    if matches!(dtype, DType::Bool | DType::Complex64 | DType::Complex128) {
        return Err(OmeError::new(format!(
            "no default channels for data type {dtype:?}: give each channel's fields"
        )));
    }
    let (lo, hi) = dtype_range(dtype);
    let channels: Vec<Value> = (0..count)
        .map(|i| {
            json!({
                "color": default_color(i),
                "coefficient": 1,
                "active": true,
                "label": format!("Channel {i}"),
                "window": {"min": lo, "max": hi, "start": lo, "end": hi},
                "family": "linear",
                "inverted": false,
            })
        })
        .collect();
    Ok(json!({
        "channels": channels,
        "rdefs": {"defaultT": 0, "model": "greyscale", "defaultZ": 0},
    }))
}

/// A finite float as JSON.
fn number(x: f64) -> Result<Value, OmeError> {
    Number::from_f64(x)
        .map(Value::Number)
        .ok_or_else(|| OmeError::new(format!("{x} is not a number JSON can hold")))
}

/// The transformation of `kind` ("scale", "translation") among a level's own, also inside
/// a `sequence`.
fn find_transform<'a>(list: &'a mut [Value], kind: &str) -> Option<&'a mut Map<String, Value>> {
    for t in list.iter_mut() {
        let Some(obj) = t.as_object_mut() else {
            continue;
        };
        match obj.get("type").and_then(Value::as_str) {
            Some(k) if k == kind => return Some(obj),
            Some("sequence") => {
                if let Some(inner) = obj.get_mut("transformations").and_then(Value::as_array_mut) {
                    if let Some(found) = find_transform(inner, kind) {
                        return Some(found);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn floats(v: &Value) -> Option<Vec<f64>> {
    v.as_array()?.iter().map(Value::as_f64).collect()
}

/// Each level's scale vector, and its translation when it has one.
type LevelScales = (Vec<Vec<f64>>, Vec<Option<Vec<f64>>>);

/// The scale vectors and translations of a multiscale's levels, each level's scale entry
/// made explicit (an `identity` becomes a scale of ones, as ozp reads it).
fn level_scales(datasets: &mut [Value], n: usize, at: &str) -> Result<LevelScales, OmeError> {
    let mut scales = Vec::new();
    let mut translations = Vec::new();
    for d in datasets.iter_mut() {
        let path = d
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or("?")
            .to_string();
        let here = format!("{at}, level {path:?}");
        let list = d
            .get_mut("coordinateTransformations")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| OmeError::new(format!("{here}: no coordinateTransformations")))?;
        if find_transform(list, "scale").is_none() {
            // an identity reads as a scale of ones; it is written back as that scale
            let identity = list
                .iter_mut()
                .find(|t| t.get("type").and_then(Value::as_str) == Some("identity"));
            match identity {
                Some(t) => {
                    let obj = t.as_object_mut().expect("a transformation is an object");
                    obj.insert("type".into(), json!("scale"));
                    obj.insert("scale".into(), json!(vec![1.0; n]));
                }
                None => {
                    return Err(OmeError::new(format!(
                        "{here}: its transformation is no scale (an affine, a rotation, ...): \
                         its pixel sizes cannot be edited"
                    )))
                }
            }
        }
        let scale = find_transform(list, "scale")
            .and_then(|t| t.get("scale"))
            .and_then(floats)
            .filter(|s| s.len() == n)
            .ok_or_else(|| OmeError::new(format!("{here}: a scale without {n} numbers")))?;
        let translation = find_transform(list, "translation")
            .and_then(|t| t.get("translation"))
            .and_then(floats)
            .filter(|t| t.len() == n);
        scales.push(scale);
        translations.push(translation);
    }
    Ok((scales, translations))
}

/// Level 0's new pixel sizes on every level (each keeps its factor) and the coarser
/// levels' translations moved with them: ozp's `Pyramid.update_scales`.
fn apply_scales(
    ms: &mut Map<String, Value>,
    names: &[String],
    given: &[(String, f64)],
    at: &str,
) -> Result<(), OmeError> {
    let n = names.len();
    for (axis, v) in given {
        if !names.contains(axis) {
            return Err(OmeError::new(format!(
                "{at}: no axis {axis:?} (axes {names:?})"
            )));
        }
        if !(v.is_finite() && *v > 0.0) {
            return Err(OmeError::new(format!(
                "{at}: the pixel size of {axis:?} must be a number above 0, got {v}"
            )));
        }
    }
    let datasets = ms
        .get_mut("datasets")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| OmeError::new(format!("{at}: no datasets")))?;
    let (scales, translations) = level_scales(datasets, n, at)?;
    let base = scales[0].clone();
    let new_base: Vec<f64> = names
        .iter()
        .zip(&base)
        .map(|(ax, b)| {
            given
                .iter()
                .rev()
                .find(|(a, _)| a == ax)
                .map_or(*b, |(_, v)| *v)
        })
        .collect();
    let ratio: Vec<f64> = new_base
        .iter()
        .zip(&base)
        .map(|(n, b)| if *b != 0.0 { n / b } else { 1.0 })
        .collect();
    let origin = translations[0].clone().unwrap_or_else(|| vec![0.0; n]);
    for (i, d) in datasets.iter_mut().enumerate() {
        let list = d
            .get_mut("coordinateTransformations")
            .and_then(Value::as_array_mut)
            .expect("checked above");
        let new_scale: Vec<f64> = scales[i]
            .iter()
            .zip(&base)
            .zip(&new_base)
            .map(|((s, b), nb)| (if *b != 0.0 { s / b } else { 1.0 }) * nb)
            .collect();
        let entry = find_transform(list, "scale").expect("made explicit above");
        entry.insert(
            "scale".into(),
            Value::Array(
                new_scale
                    .into_iter()
                    .map(number)
                    .collect::<Result<_, _>>()?,
            ),
        );
        if i == 0 || ratio.iter().all(|k| *k == 1.0) {
            continue;
        }
        if let Some(old) = &translations[i] {
            let moved: Vec<f64> = old
                .iter()
                .zip(&origin)
                .zip(&ratio)
                .map(|((t, o), k)| o + (t - o) * k)
                .collect();
            let entry = find_transform(list, "translation").expect("read above");
            entry.insert(
                "translation".into(),
                Value::Array(moved.into_iter().map(number).collect::<Result<_, _>>()?),
            );
        }
    }
    Ok(())
}

/// The units of the named axes: a unit NGFF knows, of the axis' kind (a length for a
/// space axis, a time for a time axis); a channel axis takes none.
fn apply_units(axes: &mut [Value], given: &[(String, String)], at: &str) -> Result<(), OmeError> {
    for (axis, unit) in given {
        let a = axes
            .iter_mut()
            .find(|a| a.get("name").and_then(Value::as_str) == Some(axis.as_str()))
            .ok_or_else(|| OmeError::new(format!("{at}: no axis {axis:?}")))?;
        let kind = a.get("type").and_then(Value::as_str).map(str::to_string);
        let known = match kind.as_deref() {
            Some("space") => SPACE_UNITS.iter().any(|(n, _)| n == unit),
            Some("time") => TIME_UNITS.iter().any(|(n, _)| n == unit),
            Some("channel") => continue, // NGFF gives a channel axis no unit
            _ => true,                   // a custom axis: any unit
        };
        if !known {
            return Err(OmeError::new(format!(
                "{at}: {unit:?} is not a {} unit NGFF knows (axis {axis:?})",
                if kind.as_deref() == Some("space") {
                    "length"
                } else {
                    "time"
                }
            )));
        }
        a.as_object_mut()
            .expect("an axis is an object")
            .insert("unit".into(), json!(unit));
    }
    Ok(())
}

/// The channels' overrides and windows applied to `omero` (created with ozp's defaults
/// when it has no channels and anything is to be changed).
fn apply_channels(
    block: &mut Map<String, Value>,
    edit: &Edit,
    count: usize,
    dtype: DType,
    at: &str,
) -> Result<(), OmeError> {
    if edit.channels.is_empty() && edit.windows == Windows::Keep {
        return Ok(());
    }
    let has_channels = block
        .get("omero")
        .and_then(|o| o.get("channels"))
        .and_then(Value::as_array)
        .is_some_and(|c| !c.is_empty());
    if !has_channels {
        block.insert("omero".into(), default_omero(count, dtype)?);
    }
    let channels = block
        .get_mut("omero")
        .and_then(Value::as_object_mut)
        .and_then(|o| o.get_mut("channels"))
        .and_then(Value::as_array_mut)
        .ok_or_else(|| OmeError::new(format!("{at}: omero.channels is not a list")))?;
    for (key, fields) in &edit.channels {
        let idx = match key {
            ChannelKey::Index(i) => *i,
            ChannelKey::Label(label) => channels
                .iter()
                .rposition(|c| c.get("label").and_then(Value::as_str) == Some(label.as_str()))
                .ok_or_else(|| OmeError::new(format!("{at}: no channel with label {label:?}")))?,
        };
        let len = channels.len();
        let ch = channels
            .get_mut(idx)
            .and_then(Value::as_object_mut)
            .ok_or_else(|| {
                OmeError::new(format!(
                    "{at}: channel index {idx} out of range (0..{})",
                    len.saturating_sub(1)
                ))
            })?;
        for (field, value) in fields {
            match (field.as_str(), value) {
                (_, Value::Null) => {
                    ch.remove(field);
                }
                ("color", v) => {
                    ch.insert("color".into(), json!(normalize_color(v)?));
                }
                ("window", Value::Object(w)) => merge_window(ch, w),
                (_, v) => {
                    ch.insert(field.clone(), v.clone());
                }
            }
        }
    }
    match &edit.windows {
        Windows::Keep => {}
        Windows::Remove => {
            for c in channels.iter_mut().filter_map(Value::as_object_mut) {
                c.remove("window");
            }
        }
        Windows::Data | Windows::Auto => {
            return Err(OmeError::new(format!(
                "{at}: windows {:?} are measured from the pixels: edit_image measures them, \
                 or give Windows::Measured",
                edit.windows
            )))
        }
        Windows::Dtype | Windows::Measured(_) => {
            let (lo, hi) = dtype_range(dtype);
            let full = Map::from_iter([
                ("min".to_string(), lo.clone()),
                ("max".to_string(), hi.clone()),
                ("start".to_string(), lo),
                ("end".to_string(), hi),
            ]);
            for c in channels.iter_mut().filter_map(Value::as_object_mut) {
                merge_window(c, &full);
            }
            if let Windows::Measured(found) = &edit.windows {
                for (c, f) in channels.iter_mut().zip(found) {
                    if let (Some(c), Some((start, end))) = (c.as_object_mut(), f) {
                        let w = Map::from_iter([
                            ("start".to_string(), start.clone()),
                            ("end".to_string(), end.clone()),
                        ]);
                        merge_window(c, &w);
                    }
                }
            }
        }
    }
    Ok(())
}

/// `fields` merged into a channel's window (a missing or non-object window replaced).
fn merge_window(ch: &mut Map<String, Value>, fields: &Map<String, Value>) {
    let window = ch.entry("window").or_insert_with(|| json!({}));
    if !window.is_object() {
        *window = json!({});
    }
    let w = window.as_object_mut().expect("made an object above");
    for (k, v) in fields {
        w.insert(k.clone(), v.clone());
    }
}

/// The attributes after `edit`, for an image whose level 0 has `count` channels of
/// `dtype`; checked by reading them back. `location` names the image in messages.
pub fn edited_attributes(
    location: &Location,
    attrs: &Map<String, Value>,
    edit: &Edit,
    count: usize,
    dtype: DType,
) -> Result<Map<String, Value>, OmeError> {
    let image = Image::from_attributes(location.clone(), attrs)?;
    let at = location.label();
    let mut out = attrs.clone();
    let block: &mut Map<String, Value> = if out.contains_key("ome") {
        out.get_mut("ome")
            .and_then(Value::as_object_mut)
            .expect("checked by the reader")
    } else {
        &mut out
    };
    {
        let ms = block
            .get_mut("multiscales")
            .and_then(Value::as_array_mut)
            .and_then(|l| l.first_mut())
            .and_then(Value::as_object_mut)
            .ok_or_else(|| OmeError::new(format!("{at}: no multiscales")))?;
        let names: Vec<String> = image.multiscales[0]
            .axes
            .iter()
            .map(|a| a.name.clone())
            .collect();
        if !edit.scales.is_empty() {
            apply_scales(ms, &names, &edit.scales, &at)?;
        }
        // the axes: the multiscale's (0.4, 0.5) or its own coordinate system's (0.6)
        let axes: &mut Vec<Value> = match &image.multiscales[0].system {
            None => ms.get_mut("axes").and_then(Value::as_array_mut),
            Some(system) => ms
                .get_mut("coordinateSystems")
                .and_then(Value::as_array_mut)
                .and_then(|l| {
                    l.iter_mut()
                        .find(|s| s.get("name").and_then(Value::as_str) == Some(system.as_str()))
                })
                .and_then(|s| s.get_mut("axes"))
                .and_then(Value::as_array_mut),
        }
        .ok_or_else(|| OmeError::new(format!("{at}: no axes")))?;
        // NGFF gives a channel axis no unit, and some viewers reject the whole image over
        // one: every edit removes it
        for a in axes.iter_mut() {
            if a.get("name").and_then(Value::as_str) == Some("c") {
                if let Some(obj) = a.as_object_mut() {
                    obj.remove("unit");
                }
            }
        }
        apply_units(axes, &edit.units, &at)?;
        // what ozp's writer fills where a multiscale lacks it
        ms.entry("type").or_insert_with(|| json!("unknown"));
        ms.entry("metadata").or_insert_with(|| json!({}));
    }
    apply_channels(block, edit, count, dtype, &at)?;
    Image::from_attributes(location.clone(), &out)
        .map_err(|e| OmeError::new(format!("the edit would leave invalid metadata: {e}")))?;
    Ok(out)
}

/// Python's `repr()` of a float, as ozp writes sizes into an OME-XML: the shortest
/// digits that read back, positional from 1e-4 up to 1e16, else with a signed exponent
/// of at least two digits.
fn python_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    let sci = format!("{x:e}"); // shortest digits: "1.5e-7", "1e16"
    let (mantissa, exp) = sci.split_once('e').expect("an exponent");
    let exp: i32 = exp.parse().expect("a whole exponent");
    if x == 0.0 || (-4..16).contains(&exp) {
        format!("{x:?}") // positional, with ".0" for whole numbers
    } else {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exp.abs())
    }
}

/// The Pixels element's size attribute of each axis in an OME-XML.
fn size_attribute(axis: &str) -> Option<&'static str> {
    match axis {
        "x" => Some("PhysicalSizeX"),
        "y" => Some("PhysicalSizeY"),
        "z" => Some("PhysicalSizeZ"),
        "t" => Some("TimeIncrement"),
        _ => None,
    }
}

/// The start and end of every `<Pixels ...>` tag (any namespace prefix) in `xml`.
fn pixels_tags(xml: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(off) = xml[i..].find('<') {
        let start = i + off;
        let name_end = xml[start + 1..]
            .find(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | ':')))
            .map_or(xml.len(), |k| start + 1 + k);
        let name = &xml[start + 1..name_end];
        let local = name.rsplit(':').next().unwrap_or(name);
        if local == "Pixels" {
            if let Some(close) = xml[name_end..].find('>') {
                out.push((start, name_end + close + 1));
            }
        }
        i = start + 1;
    }
    out
}

/// `tag` without the attribute `name` and the one whitespace character before it (the
/// Python's `\sname="[^"]*"`).
fn drop_attribute(tag: &str, name: &str) -> String {
    let needle = format!("{name}=\"");
    let mut out = tag.to_string();
    let mut from = 0;
    while let Some(k) = out[from..].find(&needle) {
        let at = from + k;
        let Some((ws_start, c)) = out[..at].char_indices().next_back() else {
            from = at + needle.len();
            continue;
        };
        if !c.is_whitespace() {
            from = at + needle.len();
            continue;
        }
        let value_end = out[at + needle.len()..]
            .find('"')
            .map_or(out.len(), |e| at + needle.len() + e + 1);
        out.replace_range(ws_start..value_end, "");
        from = ws_start;
    }
    out
}

/// After an edit of `axes`' scales or units: the image's OME-XML with level 0's sizes and
/// units on its one Pixels element (ozp's `_refresh_ome_xml_sizes`). None when nothing
/// changes; an error message when the document describes several images.
fn refreshed_xml(
    xml: &str,
    axes: &[String],
    names: &[String],
    scale: &[f64],
    units: &[Option<String>],
) -> Result<Option<String>, String> {
    let tags = pixels_tags(xml);
    if tags.len() != 1 {
        return Err(format!(
            "its OME-XML (OME/METADATA.ome.xml) describes {} images and was left as it was: \
             it now gives other sizes than the image's metadata",
            tags.len()
        ));
    }
    let (s, e) = tags[0];
    let tag = &xml[s..e];
    let mut edited = tag.to_string();
    let mut sorted: Vec<&String> = axes.iter().collect();
    sorted.sort();
    sorted.dedup();
    for axis in sorted {
        let (Some(attribute), Some(k)) =
            (size_attribute(axis), names.iter().position(|n| n == axis))
        else {
            continue;
        };
        edited = drop_attribute(&edited, attribute);
        edited = drop_attribute(&edited, &format!("{attribute}Unit"));
        let Some(symbol) = units[k].as_deref().and_then(unit_symbol) else {
            continue;
        };
        let added = format!(
            " {attribute}=\"{}\" {attribute}Unit=\"{symbol}\"",
            python_repr(scale[k])
        );
        // before the tag's end ("/>" or ">") and the whitespace before it
        let close = if edited.ends_with("/>") { 2 } else { 1 };
        let body = edited[..edited.len() - close].trim_end().len();
        edited.insert_str(body, &added);
    }
    if edited == tag {
        return Ok(None);
    }
    Ok(Some(format!("{}{}{}", &xml[..s], edited, &xml[e..])))
}

/// Every element of `bytes` (native order, `dtype`) given to `f` as an f64, as NumPy's
/// `float()` of it: bool as 0 / 1, float16 exactly, 64-bit integers rounded past 2^53.
fn each_value(bytes: &[u8], dtype: DType, mut f: impl FnMut(f64)) -> Result<(), OmeError> {
    macro_rules! each {
        ($t:ty) => {
            for c in bytes.chunks_exact(std::mem::size_of::<$t>()) {
                f(<$t>::from_ne_bytes(c.try_into().expect("chunk of the size")) as f64)
            }
        };
    }
    match dtype {
        DType::Bool => bytes.iter().for_each(|&b| f(f64::from(u8::from(b != 0)))),
        DType::UInt8 => each!(u8),
        DType::Int8 => each!(i8),
        DType::UInt16 => each!(u16),
        DType::Int16 => each!(i16),
        DType::UInt32 => each!(u32),
        DType::Int32 => each!(i32),
        DType::UInt64 => each!(u64),
        DType::Int64 => each!(i64),
        DType::Float32 => each!(f32),
        DType::Float64 => each!(f64),
        DType::Float16 => {
            let half = dyna_zarr_arrays::converter(DType::Float16, DType::Float64)
                .map_err(|e| OmeError::new(e.to_string()))?;
            let mut out = [0u8; 8];
            for c in bytes.as_chunks::<2>().0 {
                half(c, &mut out);
                f(f64::from_ne_bytes(out))
            }
        }
        DType::Complex64 | DType::Complex128 => {
            return Err(OmeError::new(format!(
                "windows from the data: {} images have none",
                dtype.name()
            )))
        }
    }
    Ok(())
}

/// `b - a` as NumPy's percentile takes it: in the data's own type (float32 and float16
/// round there), then as f64.
fn difference(a: f64, b: f64, dtype: DType) -> Result<f64, OmeError> {
    Ok(match dtype {
        DType::Float32 => f64::from(b as f32 - a as f32),
        DType::Float16 => {
            let to = dyna_zarr_arrays::converter(DType::Float64, DType::Float16)
                .map_err(|e| OmeError::new(e.to_string()))?;
            let back = dyna_zarr_arrays::converter(DType::Float16, DType::Float64)
                .map_err(|e| OmeError::new(e.to_string()))?;
            let (mut h, mut out) = ([0u8; 2], [0u8; 8]);
            to(&(b - a).to_ne_bytes(), &mut h); // a float16's difference is exact in f64
            back(&h, &mut out);
            f64::from_ne_bytes(out)
        }
        _ => b - a,
    })
}

/// The `p` percentile of the sorted-order statistics `at(k)` of `n` values, as NumPy's
/// default ("linear") `percentile`: the two neighbours of rank `(n - 1) * p / 100`, and
/// the interpolation NumPy's `_lerp` does (from below under 0.5, from above from 0.5).
fn percentile(
    n: usize,
    p: f64,
    dtype: DType,
    mut at: impl FnMut(usize) -> f64,
) -> Result<f64, OmeError> {
    let rank = (n - 1) as f64 * (p / 100.0);
    if rank >= (n - 1) as f64 {
        return Ok(at(n - 1));
    }
    let below = rank.floor();
    let t = rank - below;
    let (a, b) = (at(below as usize), at(below as usize + 1));
    let d = difference(a, b, dtype)?;
    Ok(if t >= 0.5 {
        b - d * (1.0 - t)
    } else {
        a + d * t
    })
}

/// One channel's (start, end) as ozp gives them: integers for an integer type (the
/// percentiles floored and ceiled), floats otherwise; None when either is not finite.
fn window_values(lo: f64, hi: f64, dtype: DType, round: bool) -> Option<(Value, Value)> {
    if !(lo.is_finite() && hi.is_finite()) {
        return None;
    }
    let integer = !matches!(
        dtype,
        DType::Bool | DType::Float16 | DType::Float32 | DType::Float64
    );
    if integer {
        let (lo, hi) = if round {
            (lo.floor(), hi.ceil())
        } else {
            (lo, hi)
        };
        let int = |x: f64| {
            if x < 0.0 {
                json!(x as i64)
            } else {
                json!(x as u64)
            }
        };
        Some((int(lo), int(hi)))
    } else {
        Some((number(lo).ok()?, number(hi).ok()?))
    }
}

/// The region of channel `k` (all of the level when it has no channel axis).
fn channel_region(shape: &[u64], c: Option<usize>, k: u64) -> (Vec<u64>, Vec<u64>) {
    let mut start = vec![0; shape.len()];
    let mut stop = shape.to_vec();
    if let Some(c) = c {
        start[c] = k;
        stop[c] = k + 1;
    }
    (start, stop)
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

fn read_region(
    level: &dyn Source,
    start: &[u64],
    stop: &[u64],
    at: &str,
) -> Result<Vec<u8>, OmeError> {
    dyna_zarr_arrays::read(level, start, stop, threads())
        .map_err(|e| OmeError::new(format!("{at}: {e}")))
}

/// Each channel's minimum and maximum on `level` (NaN skipped), read in blocks of at
/// most [`STATS_BLOCK_BYTES`] along the first axis that is not the channel axis.
fn data_windows(
    level: &dyn Source,
    c: Option<usize>,
    at: &str,
) -> Result<Vec<Option<(Value, Value)>>, OmeError> {
    let shape = level.shape().to_vec();
    let dtype = level.dtype();
    let count = c.map_or(1, |c| shape[c]);
    let along = (0..shape.len()).find(|&i| Some(i) != c);
    let mut found = Vec::new();
    for k in 0..count {
        let (start, stop) = channel_region(&shape, c, k);
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut any = false;
        let mut take = |bytes: &[u8]| {
            each_value(bytes, dtype, |v| {
                if !v.is_nan() {
                    any = true;
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            })
        };
        match along {
            None => take(&read_region(level, &start, &stop, at)?)?,
            Some(a) => {
                let row: u64 = (0..shape.len())
                    .filter(|&i| i != a)
                    .map(|i| stop[i] - start[i])
                    .product::<u64>()
                    * dtype.size() as u64;
                let step = (STATS_BLOCK_BYTES / row.max(1)).max(1);
                let mut i = 0;
                while i < shape[a] {
                    let (mut s, mut e) = (start.clone(), stop.clone());
                    s[a] = i;
                    e[a] = (i + step).min(shape[a]);
                    take(&read_region(level, &s, &e, at)?)?;
                    i += step;
                }
            }
        }
        found.push(if any {
            window_values(lo, hi, dtype, false)
        } else {
            None
        });
    }
    Ok(found)
}

/// Each channel's [`AUTO_WINDOW_PERCENTILES`] on `level` (NaN skipped, as NumPy's
/// `nanpercentile`), one channel in memory at a time; None for a channel without a
/// finite value. Types of up to 16 bits are counted, wider ones sorted.
fn auto_windows(
    level: &dyn Source,
    c: Option<usize>,
    at: &str,
) -> Result<Vec<Option<(Value, Value)>>, OmeError> {
    let shape = level.shape().to_vec();
    let dtype = level.dtype();
    let count = c.map_or(1, |c| shape[c]);
    let (p_lo, p_hi) = AUTO_WINDOW_PERCENTILES;
    let mut found = Vec::new();
    for k in 0..count {
        let (start, stop) = channel_region(&shape, c, k);
        let bytes = read_region(level, &start, &stop, at)?;
        let counted = match dtype {
            DType::Bool | DType::UInt8 => Some((0i64, 256usize)),
            DType::Int8 => Some((-128, 256)),
            DType::UInt16 => Some((0, 65536)),
            DType::Int16 => Some((-32768, 65536)),
            _ => None,
        };
        let limits = if let Some((offset, size)) = counted {
            let mut counts = vec![0u64; size];
            each_value(&bytes, dtype, |v| counts[(v as i64 - offset) as usize] += 1)?;
            let n = counts.iter().sum::<u64>() as usize;
            if n == 0 {
                None
            } else {
                // the value of sorted position j: the first whose running count passes j
                let at_rank = |j: usize| {
                    let mut seen = 0u64;
                    for (i, &cnt) in counts.iter().enumerate() {
                        seen += cnt;
                        if seen > j as u64 {
                            return (i as i64 + offset) as f64;
                        }
                    }
                    unreachable!("j is under the count")
                };
                Some((
                    percentile(n, p_lo, dtype, at_rank)?,
                    percentile(n, p_hi, dtype, at_rank)?,
                ))
            }
        } else {
            let mut values = Vec::with_capacity(bytes.len() / dtype.size());
            each_value(&bytes, dtype, |v| {
                if !v.is_nan() {
                    values.push(v)
                }
            })?;
            drop(bytes);
            if !values.iter().any(|v| v.is_finite()) {
                None
            } else {
                let n = values.len();
                let mut nth = |j: usize| *values.select_nth_unstable_by(j, |a, b| a.total_cmp(b)).1;
                Some((
                    percentile(n, p_lo, dtype, &mut nth)?,
                    percentile(n, p_hi, dtype, &mut nth)?,
                ))
            }
        };
        found.push(limits.and_then(|(lo, hi)| window_values(lo, hi, dtype, true)));
    }
    Ok(found)
}

/// The windows of "data" or "auto" measured on `image`'s pixels, as
/// [`Windows::Measured`] (or [`Windows::Dtype`] when "auto"'s level is over
/// [`AUTO_WINDOW_MAX_MB`], with a note why). Other modes are returned as given.
pub fn measure_windows(
    image: &Image,
    windows: &Windows,
) -> Result<(Windows, Option<String>), OmeError> {
    let auto = match windows {
        Windows::Data => false,
        Windows::Auto => true,
        other => return Ok((other.clone(), None)),
    };
    let at = image.location.label();
    let ms = &image.multiscales[0];
    let c = ms.axes.iter().position(|a| a.name == "c");
    let index = if auto { ms.levels.len() - 1 } else { 0 };
    let level = image.level_array(0, index)?;
    if level.dtype().is_complex() {
        return Err(OmeError::new(format!(
            "{at}: windows from the data: {} images have none",
            level.dtype().name()
        )));
    }
    if auto {
        let mb = level.shape().iter().product::<u64>() as f64 * level.dtype().size() as f64
            / f64::from(1u32 << 20);
        if mb > AUTO_WINDOW_MAX_MB {
            return Ok((
                Windows::Dtype,
                Some(format!(
                    "{at}: windows \"auto\": the coarsest level is {mb:.0} MB (over \
                     {AUTO_WINDOW_MAX_MB:.0} MB): windows from the data type"
                )),
            ));
        }
        Ok((Windows::Measured(auto_windows(&level, c, &at)?), None))
    } else {
        Ok((Windows::Measured(data_windows(&level, c, &at)?), None))
    }
}

/// The image folder of a location, or an error for one that cannot be edited in place.
fn folder(location: &Location) -> Result<&Path, OmeError> {
    match location {
        Location::Folder(p) => Ok(p),
        Location::Zip { zip, .. } => Err(OmeError::new(format!(
            "{} is a zipped OME-Zarr, which cannot be changed in place",
            zip.display()
        ))),
    }
}

/// Write `doc` as `file`, as JSON with two-space indents.
fn write_json(file: &Path, doc: &Value) -> Result<(), OmeError> {
    let text = serde_json::to_string_pretty(doc)
        .map_err(|e| OmeError::new(format!("{}: {e}", file.display())))?;
    std::fs::write(file, text).map_err(|e| OmeError::new(format!("{}: {e}", file.display())))
}

/// Remove the group metadata of a stray `OME` group under the image root `root` (not a
/// bioformats2raw layout or a plate), keeping its `METADATA.ome.xml`. The files removed.
fn drop_stray_ome_group(root: &Path, attrs: &Map<String, Value>) -> Vec<PathBuf> {
    let block = attrs.get("ome").and_then(Value::as_object).unwrap_or(attrs);
    if block.contains_key("bioformats2raw.layout") || block.contains_key("plate") {
        return Vec::new();
    }
    let mut removed = Vec::new();
    for name in ["zarr.json", ".zgroup", ".zattrs"] {
        let f = root.join("OME").join(name);
        if f.is_file() && std::fs::remove_file(&f).is_ok() {
            removed.push(f);
        }
    }
    removed
}

/// Level 0's scale vector as stored in `attrs` (its scale transformation's numbers).
fn level0_scale(attrs: &Map<String, Value>, image: &Image) -> Result<Vec<f64>, OmeError> {
    let block = attrs.get("ome").and_then(Value::as_object).unwrap_or(attrs);
    let n = image.multiscales[0].axes.len();
    let mut first: Vec<Value> = block
        .get("multiscales")
        .and_then(Value::as_array)
        .and_then(|l| l.first())
        .and_then(|m| m.get("datasets"))
        .and_then(Value::as_array)
        .and_then(|d| d.first())
        .cloned()
        .into_iter()
        .collect();
    let (scales, _) = level_scales(&mut first, n, &image.location.label())?;
    Ok(scales[0].clone())
}

/// Edit the metadata of the image at `location` (a local folder) in place: see the
/// module's rules. Returns the attributes written and what the caller should report.
pub fn edit_image(location: &Location, edit: &Edit) -> Result<Edited, OmeError> {
    let root = folder(location)?;
    let attrs = location.attributes()?;
    let image = Image::from_attributes(location.clone(), &attrs)?;
    let base = image.level_array(0, 0)?;
    let names: Vec<String> = image.multiscales[0]
        .axes
        .iter()
        .map(|a| a.name.clone())
        .collect();
    let count = names
        .iter()
        .position(|n| n == "c")
        .map_or(1, |c| base.shape()[c] as usize);
    let mut warnings = Vec::new();
    let measured;
    let edit = match &edit.windows {
        Windows::Data | Windows::Auto => {
            let (windows, note) = measure_windows(&image, &edit.windows)?;
            warnings.extend(note);
            measured = Edit {
                windows,
                ..edit.clone()
            };
            &measured
        }
        _ => edit,
    };
    let out = edited_attributes(location, &attrs, edit, count, base.dtype())?;

    // the group's metadata document, with its attributes replaced
    let v3 = root.join("zarr.json");
    if v3.is_file() {
        let mut doc = location
            .json("zarr.json")?
            .ok_or_else(|| OmeError::new(format!("{}: no zarr.json", location.label())))?;
        doc.as_object_mut()
            .ok_or_else(|| {
                OmeError::new(format!("{}: zarr.json is not an object", location.label()))
            })?
            .insert("attributes".into(), Value::Object(out.clone()));
        write_json(&v3, &doc)?;
    } else {
        write_json(&root.join(".zattrs"), &Value::Object(out.clone()))?;
    }

    let removed = drop_stray_ome_group(root, &out);
    if !removed.is_empty() {
        warnings.push(format!(
            "{}: removed the OME group's metadata ({}): an image root that is no \
             bioformats2raw layout holds its OME-XML as a plain file, OME/METADATA.ome.xml",
            location.label(),
            removed
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let xml_file = root.join("OME").join("METADATA.ome.xml");
    match &edit.ome_xml {
        OmeXml::Write(xml) => {
            if xml.trim().is_empty() {
                return Err(OmeError::new(
                    "ome_xml: an OME-XML document (a non-empty string) is needed",
                ));
            }
            std::fs::create_dir_all(root.join("OME"))
                .and_then(|_| std::fs::write(&xml_file, xml.as_bytes()))
                .map_err(|e| OmeError::new(format!("{}: {e}", xml_file.display())))?;
        }
        OmeXml::Refresh if !(edit.scales.is_empty() && edit.units.is_empty()) => {
            if let Ok(xml) = std::fs::read_to_string(&xml_file) {
                let after = Image::from_attributes(location.clone(), &out)?;
                let scale = level0_scale(&out, &after)?;
                let units: Vec<Option<String>> = after.multiscales[0]
                    .axes
                    .iter()
                    .map(|a| a.unit.clone())
                    .collect();
                let edited: Vec<String> = edit
                    .scales
                    .iter()
                    .map(|(a, _)| a.clone())
                    .chain(edit.units.iter().map(|(a, _)| a.clone()))
                    .collect();
                match refreshed_xml(&xml, &edited, &names, &scale, &units) {
                    Ok(Some(new)) => std::fs::write(&xml_file, new.as_bytes())
                        .map_err(|e| OmeError::new(format!("{}: {e}", xml_file.display())))?,
                    Ok(None) => {}
                    Err(why) => warnings.push(format!(
                        "{}: the scales changed, but {why}",
                        location.label()
                    )),
                }
            }
        }
        OmeXml::Refresh => {}
    }
    Ok(Edited {
        attributes: out,
        warnings,
    })
}

/// Edit the image at `location`, or every field of every well when it is a plate (in
/// the plate's order of wells, each well's order of fields, as eubi edits a plate). A
/// plate stops at the first field that fails, the fields before it edited; the error
/// names the field. Returns what each image's edit did, in that order.
pub fn edit_store(location: &Location, edit: &Edit) -> Result<Vec<Edited>, OmeError> {
    let Some(plate) = crate::Plate::read(location) else {
        return Ok(vec![edit_image(location, edit)?]);
    };
    let mut done = Vec::new();
    for well in &plate.wells {
        if well.fields.is_empty() {
            return Err(OmeError::new(format!(
                "{}: well {} lists no fields (or its metadata cannot be read)",
                location.label(),
                well.path
            )));
        }
        for field in &well.fields {
            let at = location.child(&well.path).child(&field.path);
            done.push(
                edit_image(&at, edit).map_err(|e| {
                    OmeError::new(format!("field {}/{}: {e}", well.path, field.path))
                })?,
            );
        }
    }
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_as_ozp_names_them() {
        assert_eq!(normalize_color(&json!("red")).unwrap(), "FF0000");
        assert_eq!(normalize_color(&json!("#f00")).unwrap(), "FF0000");
        assert_eq!(normalize_color(&json!(" 00ff7f ")).unwrap(), "00FF7F");
        assert_eq!(normalize_color(&json!([255, 0, 127.5])).unwrap(), "FF0080");
        assert!(normalize_color(&json!("nope")).is_err());
        assert!(normalize_color(&json!([256, 0, 0])).is_err());
        // ozp's defaults: the fixed seven, then generated hues
        assert_eq!(default_color(0), "FF0000");
        assert_eq!(default_color(6), "FFFFFF");
        assert_eq!(default_color(7).len(), 6);
    }

    #[test]
    fn percentiles_as_numpy_gives_them() {
        // np.percentile(values, [0.1, 99.9]) of the sorted values, per data type
        let check = |sorted: &[f64], dtype: DType, want: (f64, f64)| {
            let at = |j: usize| sorted[j];
            let got = (
                percentile(sorted.len(), 0.1, dtype, at).unwrap(),
                percentile(sorted.len(), 99.9, dtype, at).unwrap(),
            );
            assert_eq!(got, want, "{dtype:?} {sorted:?}");
        };
        check(
            &[1., 2., 3., 4., 7., 100.],
            DType::UInt16,
            (1.005, 99.5350000000001),
        );
        let f32s: Vec<f64> = [0.001f32, 0.1, 0.7, 2.2, 3.3]
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        check(
            &f32s,
            DType::Float32,
            (0.001396000045351684, 3.295599952697754),
        );
        check(
            &[0.001, 0.1, 0.7, 2.2, 3.3],
            DType::Float64,
            (0.001396, 3.2956000000000003),
        );
        check(&[5.0], DType::Float64, (5.0, 5.0));
    }

    #[test]
    fn an_edit_from_json() {
        let edit = Edit::from_json(&json!({
            "scales": {"z": 2, "x": 0.25}, "units": {"x": "nanometer"},
            "channels": {"0": {"label": "a"}, "GFP": {"color": null}, "0x": {}},
            "windows": "auto", "ome_xml": "<OME/>"
        }))
        .unwrap();
        assert_eq!(edit.scales, [("z".into(), 2.0), ("x".into(), 0.25)]);
        assert_eq!(edit.units, [("x".into(), "nanometer".into())]);
        let keys: Vec<_> = edit.channels.iter().map(|(k, _)| k.clone()).collect();
        assert_eq!(
            keys,
            [
                ChannelKey::Index(0),
                ChannelKey::Label("GFP".into()),
                ChannelKey::Label("0x".into())
            ]
        );
        assert_eq!(edit.windows, Windows::Auto);
        assert_eq!(edit.ome_xml, OmeXml::Write("<OME/>".into()));
        assert_eq!(
            Edit::from_json(&json!({"windows": null})).unwrap(),
            Edit::default()
        );
        for bad in [
            json!([]),
            json!({"scales": {"x": "1"}}),
            json!({"windows": "minmax"}),
            json!({"scale": {}}),
            json!({"channels": {"0": 1}}),
        ] {
            assert!(Edit::from_json(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn floats_as_python_writes_them() {
        assert_eq!(python_repr(1.0), "1.0");
        assert_eq!(python_repr(0.1), "0.1");
        assert_eq!(python_repr(0.30000000000000004), "0.30000000000000004");
        assert_eq!(python_repr(1e-7), "1e-07");
        assert_eq!(python_repr(1.5e-5), "1.5e-05");
        assert_eq!(python_repr(0.0001), "0.0001");
        assert_eq!(python_repr(1e16), "1e+16");
        assert_eq!(python_repr(123456789012345.0), "123456789012345.0");
    }

    #[test]
    fn only_the_sizes_of_the_one_pixels_element_change() {
        let xml = r#"<OME><Image ID="Image:0"><Pixels ID="Pixels:0" PhysicalSizeX="1.0" PhysicalSizeXUnit="µm" SizeX="4"><Channel/></Pixels></Image></OME>"#;
        let names: Vec<String> = ["y", "x"].iter().map(|s| s.to_string()).collect();
        let out = refreshed_xml(
            xml,
            &["x".into()],
            &names,
            &[0.5, 0.25],
            &[Some("micrometer".into()), Some("nanometer".into())],
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            out,
            r#"<OME><Image ID="Image:0"><Pixels ID="Pixels:0" SizeX="4" PhysicalSizeX="0.25" PhysicalSizeXUnit="nm"><Channel/></Pixels></Image></OME>"#
        );
        // an axis without a unit loses its size there
        let out = refreshed_xml(xml, &["x".into()], &names, &[0.5, 0.25], &[None, None])
            .unwrap()
            .unwrap();
        assert!(!out.contains("PhysicalSizeX"));
        // two images: left as it was
        let two = format!("<OME>{xml}<ome:Pixels/></OME>");
        assert!(refreshed_xml(&two, &["x".into()], &names, &[1.0, 1.0], &[None, None]).is_err());
    }
}
