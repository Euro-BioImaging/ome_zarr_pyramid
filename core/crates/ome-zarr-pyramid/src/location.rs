//! Where a Zarr node is: a local folder, or a path inside a zip file; the nodes above
//! and beside it; its attributes and its array's decode unit.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use dyna_zarr_arrays::ZarrArray;
use serde_json::{Map, Value};
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::{ReadableStorage, StoreKey};
use zarrs_zip::ZipStorageAdapter;

use crate::OmeError;

/// Where an image (or any Zarr node) is: a local folder, or a path inside a finished zip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Location {
    Folder(PathBuf),
    Zip { zip: PathBuf, inner: String },
}

impl Location {
    /// The node at `rel` (a path with `/`) below this one.
    pub fn child(&self, rel: &str) -> Location {
        let rel = rel.trim_matches('/');
        match self {
            Location::Folder(p) => {
                let mut q = p.clone();
                for part in rel.split('/').filter(|s| !s.is_empty()) {
                    q.push(part);
                }
                Location::Folder(q)
            }
            Location::Zip { zip, inner } => {
                let inner = inner.trim_matches('/');
                let joined = match (inner.is_empty(), rel.is_empty()) {
                    (true, _) => rel.to_string(),
                    (false, true) => inner.to_string(),
                    (false, false) => format!("{inner}/{rel}"),
                };
                Location::Zip {
                    zip: zip.clone(),
                    inner: joined,
                }
            }
        }
    }

    /// How errors name it.
    pub fn label(&self) -> String {
        match self {
            Location::Folder(p) => p.display().to_string(),
            Location::Zip { zip, inner } => format!("{}::{inner}", zip.display()),
        }
    }

    /// The array stored here, opened by the arrays crate.
    pub fn open_array(&self) -> Result<ZarrArray, OmeError> {
        match self {
            Location::Folder(p) => ZarrArray::open(p),
            Location::Zip { zip, inner } => ZarrArray::open_zip(zip, inner),
        }
        .map_err(|e| OmeError::new(e.message))
    }

    /// The store and the key prefix of this node in it.
    fn storage(&self) -> Result<(ReadableStorage, String), OmeError> {
        match self {
            Location::Folder(p) => {
                let store = FilesystemStore::new(p)
                    .map_err(|e| OmeError::new(format!("cannot open {}: {e}", p.display())))?;
                Ok((Arc::new(store), String::new()))
            }
            Location::Zip { zip, inner } => {
                let dir = zip
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new("."));
                let name = zip
                    .file_name()
                    .and_then(|n| n.to_str())
                    .ok_or_else(|| OmeError::new(format!("{}: not a file name", zip.display())))?;
                let store = FilesystemStore::new(dir)
                    .map_err(|e| OmeError::new(format!("cannot open {}: {e}", dir.display())))?;
                let key = StoreKey::new(name)
                    .map_err(|e| OmeError::new(format!("{}: {e}", zip.display())))?;
                let adapter = ZipStorageAdapter::new(Arc::new(store), key).map_err(|e| {
                    OmeError::new(format!(
                        "{} is not a zip zarrs can read: {e}",
                        zip.display()
                    ))
                })?;
                let inner = inner.trim_matches('/');
                let prefix = if inner.is_empty() {
                    String::new()
                } else {
                    format!("{inner}/")
                };
                Ok((Arc::new(adapter), prefix))
            }
        }
    }

    /// The JSON document stored under `name` in this node (`zarr.json`, `.zattrs`), if
    /// any.
    pub(crate) fn json(&self, name: &str) -> Result<Option<Value>, OmeError> {
        let (storage, prefix) = self.storage()?;
        let key = StoreKey::new(format!("{prefix}{name}"))
            .map_err(|e| OmeError::new(format!("{}: {e}", self.label())))?;
        let bytes = storage
            .get(&key)
            .map_err(|e| OmeError::new(format!("{}: reading {name}: {e}", self.label())))?;
        match bytes {
            None => Ok(None),
            Some(b) => serde_json::from_slice(&b)
                .map(Some)
                .map_err(|e| OmeError::new(format!("{}: {name} is not JSON: {e}", self.label()))),
        }
    }

    /// The node's attributes: `zarr.json`'s `attributes` (Zarr v3) or `.zattrs` (v2).
    pub fn attributes(&self) -> Result<Map<String, Value>, OmeError> {
        if let Some(doc) = self.json("zarr.json")? {
            return Ok(doc
                .get("attributes")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default());
        }
        match self.json(".zattrs")? {
            Some(Value::Object(m)) => Ok(m),
            Some(other) => Err(OmeError::new(format!(
                "{}: .zattrs is not an object: {other}",
                self.label()
            ))),
            None => Err(OmeError::new(format!(
                "{}: no zarr.json or .zattrs: not a Zarr group",
                self.label()
            ))),
        }
    }
}

impl Location {
    /// The location of `path`: a folder, or a place inside a zip file (`.zip`, `.ozx`) on
    /// the path (`plate.ozx/labels/cells`: the zip and "labels/cells").
    pub fn of(path: &Path) -> Location {
        for a in path.ancestors() {
            let zipped = a
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("zip") || e.eq_ignore_ascii_case("ozx"));
            if zipped && a.is_file() {
                let inner = path
                    .strip_prefix(a)
                    .map(|r| {
                        r.components()
                            .map(|c| c.as_os_str().to_string_lossy().into_owned())
                            .collect::<Vec<_>>()
                            .join("/")
                    })
                    .unwrap_or_default();
                return Location::Zip {
                    zip: a.to_path_buf(),
                    inner,
                };
            }
        }
        Location::Folder(path.to_path_buf())
    }

    /// The groups above this node, nearest first, with this node's path below each ("0",
    /// "1/0"), at most `depth` of them. A folder's parents are taken while they are Zarr
    /// groups; in a zip, up to its root.
    pub fn ancestors(&self, depth: usize) -> Vec<(Location, String)> {
        let mut out = Vec::new();
        match self {
            Location::Folder(p) => {
                let mut rel: Vec<String> = Vec::new();
                let mut here = p.clone();
                while out.len() < depth {
                    let Some(name) = here.file_name().map(|n| n.to_string_lossy().into_owned())
                    else {
                        break;
                    };
                    let Some(up) = here.parent().map(|u| u.to_path_buf()) else {
                        break;
                    };
                    rel.insert(0, name);
                    let up_loc = Location::Folder(up.clone());
                    if up_loc.attributes().is_err() {
                        break; // not a Zarr group: the store ends here
                    }
                    out.push((up_loc, rel.join("/")));
                    here = up;
                }
            }
            Location::Zip { zip, inner } => {
                let parts: Vec<&str> = inner.split('/').filter(|s| !s.is_empty()).collect();
                for k in (0..parts.len()).rev() {
                    if out.len() >= depth {
                        break;
                    }
                    out.push((
                        Location::Zip {
                            zip: zip.clone(),
                            inner: parts[..k].join("/"),
                        },
                        parts[k..].join("/"),
                    ));
                }
            }
        }
        out
    }

    /// The node at the relative path `rel` ("..", "../..", "0/labels") from this one, if
    /// it stays in the store (a zip's root is as far up as it goes).
    pub fn resolve(&self, rel: &str) -> Option<Location> {
        let mut parts: Vec<String> = match self {
            Location::Folder(_) => Vec::new(),
            Location::Zip { inner, .. } => inner
                .split('/')
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect(),
        };
        let mut folder = match self {
            Location::Folder(p) => Some(p.clone()),
            Location::Zip { .. } => None,
        };
        for part in rel.split('/').filter(|s| !s.is_empty() && *s != ".") {
            if part == ".." {
                match &mut folder {
                    Some(p) => {
                        if !p.pop() {
                            return None;
                        }
                    }
                    None => {
                        parts.pop()?;
                    }
                }
            } else {
                match &mut folder {
                    Some(p) => p.push(part),
                    None => parts.push(part.to_string()),
                }
            }
        }
        Some(match (self, folder) {
            (_, Some(p)) => Location::Folder(p),
            (Location::Zip { zip, .. }, None) => Location::Zip {
                zip: zip.clone(),
                inner: parts.join("/"),
            },
            _ => return None,
        })
    }

    /// What the array here decodes at once, if it has `n` axes: the inner chunk of a
    /// sharding codec, else its chunk (Zarr v3 `chunk_grid`, v2 `chunks`). None when no
    /// array is here or its metadata does not say.
    pub fn decode_unit(&self, n: usize) -> Option<Vec<u64>> {
        let as_shape = |v: &Value| -> Option<Vec<u64>> {
            let s: Vec<u64> = v.as_array()?.iter().filter_map(|x| x.as_u64()).collect();
            (s.len() == n && !s.contains(&0)).then_some(s)
        };
        if let Some(doc) = self.json("zarr.json").ok()? {
            if let Some(codecs) = doc.get("codecs").and_then(Value::as_array) {
                for c in codecs {
                    if c.get("name").and_then(Value::as_str) == Some("sharding_indexed") {
                        return as_shape(c.get("configuration")?.get("chunk_shape")?);
                    }
                }
            }
            return as_shape(
                doc.get("chunk_grid")?
                    .get("configuration")?
                    .get("chunk_shape")?,
            );
        }
        let doc = self.json(".zarray").ok()??;
        as_shape(doc.get("chunks")?)
    }
}

/// The NGFF object `key` of a node's attributes: under "ome" (0.5, 0.6) or at the top
/// (0.4).
pub fn ngff<'a>(attrs: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    attrs
        .get("ome")
        .and_then(|o| o.get(key))
        .or_else(|| attrs.get(key))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_locations() {
        let f = Location::Folder(PathBuf::from("a"));
        assert_eq!(
            f.child("labels/cells/0"),
            Location::Folder(PathBuf::from("a").join("labels").join("cells").join("0"))
        );
        let z = Location::Zip {
            zip: PathBuf::from("x.zip"),
            inner: "".into(),
        };
        assert_eq!(
            z.child("0"),
            Location::Zip {
                zip: PathBuf::from("x.zip"),
                inner: "0".into()
            }
        );
        let z = Location::Zip {
            zip: PathBuf::from("x.zip"),
            inner: "img/".into(),
        };
        assert_eq!(
            z.child("/0"),
            Location::Zip {
                zip: PathBuf::from("x.zip"),
                inner: "img/0".into()
            }
        );
    }

    #[test]
    fn relative_paths_resolve_in_folders_and_zips() {
        let z = Location::Zip {
            zip: "p.ozx".into(),
            inner: "A/1/0".into(),
        };
        assert_eq!(
            z.resolve(".."),
            Some(Location::Zip {
                zip: "p.ozx".into(),
                inner: "A/1".into()
            })
        );
        assert_eq!(z.resolve("../../../.."), None);
        let a = z.ancestors(8);
        assert_eq!(a[0].1, "0");
        assert_eq!(a[1].1, "1/0");
        assert_eq!(a.len(), 3);
        let f = Location::Folder(PathBuf::from("a").join("b"));
        assert_eq!(
            f.resolve("../c"),
            Some(Location::Folder(PathBuf::from("a").join("c")))
        );
    }

    #[test]
    fn a_path_through_a_zip_is_a_place_in_it() {
        let dir = std::env::temp_dir().join(format!("ozp-loc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let zip = dir.join("plate.ozx");
        std::fs::write(&zip, b"PK").unwrap();
        assert_eq!(
            Location::of(&zip.join("labels").join("cells")),
            Location::Zip {
                zip: zip.clone(),
                inner: "labels/cells".into()
            }
        );
        assert_eq!(Location::of(&dir), Location::Folder(dir.clone()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn decode_units_of_v2_v3_and_sharded_arrays() {
        let dir = std::env::temp_dir().join(format!("ozp-unit-{}", std::process::id()));
        let write = |name: &str, file: &str, doc: Value| {
            let p = dir.join(name);
            std::fs::create_dir_all(&p).unwrap();
            std::fs::write(p.join(file), doc.to_string()).unwrap();
            Location::Folder(p)
        };
        let v2 = write("v2", ".zarray", serde_json::json!({"chunks": [1, 64, 64]}));
        assert_eq!(v2.decode_unit(3), Some(vec![1, 64, 64]));
        assert_eq!(v2.decode_unit(2), None);
        let v3 = write(
            "v3",
            "zarr.json",
            serde_json::json!({"node_type": "array",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [32, 32]}},
            "codecs": [{"name": "bytes"}]}),
        );
        assert_eq!(v3.decode_unit(2), Some(vec![32, 32]));
        let sharded = write(
            "sh",
            "zarr.json",
            serde_json::json!({"node_type": "array",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [256, 256]}},
            "codecs": [{"name": "sharding_indexed",
                        "configuration": {"chunk_shape": [16, 16]}}]}),
        );
        assert_eq!(sharded.decode_unit(2), Some(vec![16, 16]));
        assert_eq!(Location::Folder(dir.join("none")).decode_unit(2), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
