//! What a node of an OME-Zarr store is (a plate, a well, an image, a label image, a
//! bioformats2raw collection, or a plain group), what it holds (a well's fields, an
//! image's label images, a collection's series), and the store's navigation tree.

use serde_json::{json, Map, Value};

use crate::location::ngff;
use crate::plate::{well_fields, Plate};
use crate::{Location, OmeError};

/// What a node is, by its NGFF metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeKind {
    /// `plate` metadata.
    Plate,
    /// `well` metadata without an image of its own.
    Well,
    /// `multiscales` metadata.
    Image,
    /// `multiscales` and `image-label` metadata.
    Label,
    /// A bioformats2raw collection (`bioformats2raw.layout`): its series "0", "1", ...
    Collection,
    /// A Zarr group with none of these.
    Group,
}

impl NodeKind {
    /// The kind of the node whose attributes are `attrs`.
    pub fn of(attrs: &Map<String, Value>) -> NodeKind {
        if ngff(attrs, "plate").is_some() {
            NodeKind::Plate
        } else if ngff(attrs, "multiscales").is_some() {
            if ngff(attrs, "image-label").is_some() {
                NodeKind::Label
            } else {
                NodeKind::Image
            }
        } else if ngff(attrs, "well").is_some() {
            NodeKind::Well
        } else if ngff(attrs, "bioformats2raw.layout").is_some() {
            NodeKind::Collection
        } else {
            NodeKind::Group
        }
    }

    /// The kind of the node at `loc`.
    pub fn at(loc: &Location) -> Result<NodeKind, OmeError> {
        Ok(Self::of(&loc.attributes()?))
    }

    /// How the navigation tree names it.
    pub fn name(self) -> &'static str {
        match self {
            NodeKind::Plate => "plate",
            NodeKind::Well => "well",
            NodeKind::Image => "image",
            NodeKind::Label => "label",
            NodeKind::Collection => "collection",
            NodeKind::Group => "group",
        }
    }
}

/// The label images of the image at `loc`: the names its `labels` group lists (each at
/// `labels/<name>`), in order; none without that group.
pub fn labels(loc: &Location) -> Vec<String> {
    loc.child("labels")
        .attributes()
        .ok()
        .and_then(|a| ngff(&a, "labels").cloned())
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default()
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect()
}

/// The series of the bioformats2raw collection at `loc`: "0", "1", ... while each is an
/// image (a folder and a zip alike: no listing needed).
pub fn series(loc: &Location) -> Vec<String> {
    let mut out = Vec::new();
    for k in 0..100_000usize {
        let rel = k.to_string();
        let is_image = loc
            .child(&rel)
            .attributes()
            .ok()
            .is_some_and(|a| ngff(&a, "multiscales").is_some());
        if !is_image {
            break;
        }
        out.push(rel);
    }
    out
}

/// The images of the group at `loc` that belong together, as (path, name): a well's
/// fields ("field 0", ...), a bioformats2raw collection's series ("series 0", ...);
/// None for an image, a plate or any other node, or a group that holds none.
pub fn members(loc: &Location) -> Option<Vec<(String, String)>> {
    let attrs = loc.attributes().ok()?;
    let found: Vec<(String, String)> = match NodeKind::of(&attrs) {
        NodeKind::Well => well_fields(&attrs)
            .into_iter()
            .map(|f| (f.path.clone(), format!("field {}", f.path)))
            .collect(),
        NodeKind::Collection => series(loc)
            .into_iter()
            .map(|s| (s.clone(), format!("series {s}")))
            .collect(),
        _ => return None,
    };
    (!found.is_empty()).then_some(found)
}

/// The navigation tree of the store at `loc`, named `name`, its path given as `path`
/// (children's paths are `path` joined with theirs). Every node is
/// `{"kind", "name", "path", "children"}`, `kind` one of [`NodeKind::name`]'s: a plate
/// lists its wells (with "row" and "column"; "rows", "columns", "grid" [rows, columns]
/// and "fields", the most fields of a well, on the plate) and each well its fields (kind
/// "image", with "field" and "well"); an image lists its label images (kind "label"); a
/// bioformats2raw collection its series. A field's label images are not read here (ask
/// for the field's own tree); a well on its own lists its fields.
pub fn tree(loc: &Location, name: &str, path: &str) -> Result<Value, OmeError> {
    let attrs = loc.attributes()?;
    let join = |rel: &str| format!("{}/{}", path.trim_end_matches(['/', '\\']), rel);
    match NodeKind::of(&attrs) {
        NodeKind::Plate => {
            let info = Plate::read(loc).ok_or_else(|| {
                OmeError::new(format!("{}: unreadable plate metadata", loc.label()))
            })?;
            let mut wells = info.wells.clone();
            wells.sort_by_key(|w| (w.row, w.column));
            let children: Vec<Value> = wells
                .iter()
                .map(|w| {
                    let fields: Vec<Value> = w
                        .fields
                        .iter()
                        .enumerate()
                        .map(|(k, f)| {
                            json!({"kind": "image", "name": format!("field {}", f.path),
                                   "path": join(&format!("{}/{}", w.path, f.path)), "field": k,
                                   "well": w.name, "children": []})
                        })
                        .collect();
                    json!({"kind": "well", "name": w.name, "path": join(&w.path),
                           "row": w.row, "column": w.column, "children": fields})
                })
                .collect();
            let (rows, columns) = info.grid();
            Ok(
                json!({"kind": "plate", "name": info.name.clone().unwrap_or(name.to_string()),
                      "path": path, "rows": info.rows, "columns": info.columns,
                      "grid": [rows, columns], "fields": info.field_count(),
                      "children": children}),
            )
        }
        NodeKind::Well => {
            let children: Vec<Value> = well_fields(&attrs)
                .iter()
                .enumerate()
                .map(|(k, f)| {
                    json!({"kind": "image", "name": format!("field {}", f.path),
                           "path": join(&f.path), "field": k, "children": []})
                })
                .collect();
            Ok(json!({"kind": "well", "name": name, "path": path, "children": children}))
        }
        kind @ (NodeKind::Image | NodeKind::Label) => {
            let children: Vec<Value> = labels(loc)
                .iter()
                .map(|l| {
                    json!({"kind": "label", "name": l, "path": join(&format!("labels/{l}")),
                           "children": []})
                })
                .collect();
            Ok(json!({"kind": kind.name(), "name": name, "path": path, "children": children}))
        }
        NodeKind::Collection => {
            let mut children = Vec::new();
            for k in 0..=10_000usize {
                let child = loc.child(&k.to_string());
                match tree(&child, &format!("series {k}"), &join(&k.to_string())) {
                    Ok(t) => children.push(t),
                    Err(_) => break,
                }
            }
            Ok(json!({"kind": "collection", "name": name, "path": path,
                      "children": children}))
        }
        NodeKind::Group => Ok(json!({"kind": "group", "name": name, "path": path, "children": []})),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    fn group(dir: &Path, rel: &str, attrs: Value) {
        let p = dir.join(rel);
        std::fs::create_dir_all(&p).unwrap();
        std::fs::write(
            p.join("zarr.json"),
            json!({"zarr_format": 3, "node_type": "group", "attributes": attrs}).to_string(),
        )
        .unwrap();
    }

    fn image(version: &str) -> Value {
        json!({"ome": {"version": version, "multiscales": [{"axes": [{"name": "y"}, {"name": "x"}],
               "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0]}]}]}]}})
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ozp-node-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn kinds_by_metadata() {
        let of = |v: Value| NodeKind::of(v.as_object().unwrap());
        assert_eq!(of(json!({"ome": {"plate": {}}})), NodeKind::Plate);
        assert_eq!(of(json!({"well": {"images": []}})), NodeKind::Well);
        assert_eq!(of(image("0.5")), NodeKind::Image);
        assert_eq!(
            of(json!({"multiscales": [], "image-label": {}})),
            NodeKind::Label
        );
        assert_eq!(
            of(json!({"bioformats2raw.layout": 3})),
            NodeKind::Collection
        );
        assert_eq!(
            of(json!({"ome": {"bioformats2raw.layout": 3}})),
            NodeKind::Collection
        );
        assert_eq!(of(json!({})), NodeKind::Group);
    }

    #[test]
    fn a_plate_store_its_tree_labels_and_members() {
        let d = scratch("plate");
        group(
            &d,
            "",
            json!({"ome": {"version": "0.5", "plate": {
            "rows": [{"name": "A"}], "columns": [{"name": "1"}, {"name": "2"}],
            "wells": [{"path": "A/2", "rowIndex": 0, "columnIndex": 1},
                      {"path": "A/1", "rowIndex": 0, "columnIndex": 0}]}}}),
        );
        group(&d, "A", json!({}));
        group(
            &d,
            "A/1",
            json!({"ome": {"version": "0.5", "well": {"images": [{"path": "0"}, {"path": "1"}]}}}),
        );
        group(
            &d,
            "A/2",
            json!({"ome": {"version": "0.5", "well": {"images": [{"path": "0"}]}}}),
        );
        group(&d, "A/1/0", image("0.5"));
        group(
            &d,
            "A/1/0/labels",
            json!({"ome": {"version": "0.5", "labels": ["cells", "nuclei"]}}),
        );
        let root = Location::Folder(d.clone());
        let t = tree(&root, "p", "p").unwrap();
        assert_eq!(t["kind"], "plate");
        assert_eq!(t["grid"], json!([1, 2]));
        assert_eq!(t["fields"], 2);
        // wells in grid order, whatever order the plate lists them in
        assert_eq!(t["children"][0]["name"], "A1");
        assert_eq!(t["children"][0]["children"][1]["path"], "p/A/1/1");
        assert_eq!(t["children"][1]["name"], "A2");
        let field = root.child("A/1/0");
        assert_eq!(labels(&field), vec!["cells", "nuclei"]);
        let ft = tree(&field, "field 0", "f").unwrap();
        assert_eq!(
            ft["children"][1],
            json!({"kind": "label", "name": "nuclei",
            "path": "f/labels/nuclei", "children": []})
        );
        assert_eq!(
            members(&root.child("A/1")),
            Some(vec![
                ("0".into(), "field 0".into()),
                ("1".into(), "field 1".into())
            ])
        );
        assert_eq!(members(&root), None);
        assert_eq!(members(&field), None);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_bioformats2raw_collection_lists_its_series() {
        let d = scratch("b2r");
        group(&d, "", json!({"bioformats2raw.layout": 3}));
        group(&d, "0", image("0.4"));
        group(&d, "1", image("0.4"));
        group(&d, "OME", json!({"series": ["0", "1"]}));
        let root = Location::Folder(d.clone());
        assert_eq!(series(&root), vec!["0", "1"]);
        assert_eq!(
            members(&root).unwrap()[1],
            ("1".to_string(), "series 1".to_string())
        );
        let t = tree(&root, "c", "c").unwrap();
        assert_eq!(t["kind"], "collection");
        assert_eq!(t["children"].as_array().unwrap().len(), 2);
        assert_eq!(t["children"][1]["name"], "series 1");
        std::fs::remove_dir_all(&d).unwrap();
    }
}
