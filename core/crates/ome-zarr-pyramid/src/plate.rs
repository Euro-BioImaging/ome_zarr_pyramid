//! HCS plates as NGFF describes them: a plate's rows, columns, wells and acquisitions
//! (`plate`), and each well's images, its fields (`well`).

use serde_json::{Map, Value};

use crate::location::ngff;
use crate::Location;

/// One image of a well (a field): its path below the well ("0", "1", ...) and the
/// acquisition it belongs to, where the well says.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    pub path: String,
    pub acquisition: Option<i64>,
}

/// One well: its path in the plate ("A/1"), its row and column indices, its name (the
/// row's name then the column's: "A1") and its fields in the order the well lists them.
#[derive(Debug, Clone, PartialEq)]
pub struct Well {
    pub path: String,
    pub name: String,
    pub row: usize,
    pub column: usize,
    pub fields: Vec<Field>,
}

impl Well {
    /// The fields' paths.
    pub fn field_paths(&self) -> Vec<String> {
        self.fields.iter().map(|f| f.path.clone()).collect()
    }
}

/// An acquisition as the plate lists it.
#[derive(Debug, Clone, PartialEq)]
pub struct Acquisition {
    pub id: i64,
    pub name: Option<String>,
}

/// A plate as its metadata describes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Plate {
    pub name: Option<String>,
    pub rows: Vec<String>,
    pub columns: Vec<String>,
    pub wells: Vec<Well>,
    pub acquisitions: Vec<Acquisition>,
}

fn names(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .enumerate()
                .map(|(i, e)| {
                    e.get("name")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| i.to_string())
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The fields a well's attributes list (`well.images`), in order.
pub fn well_fields(attrs: &Map<String, Value>) -> Vec<Field> {
    ngff(attrs, "well")
        .and_then(|w| w.get("images"))
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|i| {
                    Some(Field {
                        path: i.get("path").and_then(Value::as_str)?.to_string(),
                        acquisition: i.get("acquisition").and_then(Value::as_i64),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// `f` over `items` on up to 8 threads, in order.
fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8)
        .min(items.len().max(1));
    if threads <= 1 {
        return items.iter().map(&f).collect();
    }
    let per = items.len().div_ceil(threads);
    std::thread::scope(|s| {
        let handles: Vec<_> = items
            .chunks(per)
            .map(|chunk| s.spawn(|| chunk.iter().map(&f).collect::<Vec<R>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a plate reader thread panicked"))
            .collect()
    })
}

impl Plate {
    /// The plate at `loc`, or None when `loc` is not a plate. Reads every well's
    /// metadata (for its fields), on several threads; a well whose metadata cannot be
    /// read has no fields.
    pub fn read(loc: &Location) -> Option<Plate> {
        let attrs = loc.attributes().ok()?;
        Self::from_attributes(&attrs, |path| {
            loc.child(path)
                .attributes()
                .map(|a| well_fields(&a))
                .unwrap_or_default()
        })
    }

    /// The plate whose group attributes are `attrs`, each well's fields from
    /// `fields(path)`; None when `attrs` describe no plate.
    pub fn from_attributes(
        attrs: &Map<String, Value>,
        fields: impl Fn(&str) -> Vec<Field> + Sync,
    ) -> Option<Plate> {
        let plate = ngff(attrs, "plate")?;
        let rows = names(plate.get("rows"));
        let columns = names(plate.get("columns"));
        let listed: Vec<(String, usize, usize)> = plate
            .get("wells")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|w| {
                        let path = w.get("path").and_then(Value::as_str)?.to_string();
                        let index = |k: &str, pos: usize, names: &[String]| {
                            w.get(k)
                                .and_then(Value::as_u64)
                                .map(|i| i as usize)
                                .or_else(|| {
                                    // NGFF 0.4 before rowIndex: the path's parts by name
                                    let part = path.split('/').nth(pos)?;
                                    names.iter().position(|n| n == part)
                                })
                        };
                        let row = index("rowIndex", 0, &rows)?;
                        let column = index("columnIndex", 1, &columns)?;
                        Some((path, row, column))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let found = par_map(&listed, |(path, _, _)| fields(path));
        let wells = listed
            .into_iter()
            .zip(found)
            .map(|((path, row, column), fields)| Well {
                name: format!(
                    "{}{}",
                    rows.get(row).cloned().unwrap_or_else(|| row.to_string()),
                    columns
                        .get(column)
                        .cloned()
                        .unwrap_or_else(|| column.to_string())
                ),
                path,
                row,
                column,
                fields,
            })
            .collect();
        let acquisitions = plate
            .get("acquisitions")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|q| {
                        Some(Acquisition {
                            id: q.get("id").and_then(Value::as_i64)?,
                            name: q.get("name").and_then(Value::as_str).map(str::to_string),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Some(Plate {
            name: plate
                .get("name")
                .and_then(Value::as_str)
                .map(str::to_string),
            rows,
            columns,
            wells,
            acquisitions,
        })
    }

    /// The grid's size: (rows, columns), at least as large as every well's indices.
    pub fn grid(&self) -> (usize, usize) {
        let r = self.wells.iter().map(|w| w.row + 1).max().unwrap_or(0);
        let c = self.wells.iter().map(|w| w.column + 1).max().unwrap_or(0);
        (self.rows.len().max(r), self.columns.len().max(c))
    }

    /// The most fields any well has.
    pub fn field_count(&self) -> usize {
        self.wells.iter().map(|w| w.fields.len()).max().unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn attrs(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn wells_by_index_or_by_name_and_their_fields() {
        let a = attrs(json!({"ome": {"version": "0.5", "plate": {
        "name": "screen 1",
        "rows": [{"name": "A"}, {"name": "B"}],
        "columns": [{"name": "1"}, {"name": "2"}, {"name": "3"}],
        "acquisitions": [{"id": 0, "name": "first"}, {"id": 1}, {"name": "no id"}],
        "wells": [
            {"path": "A/1", "rowIndex": 0, "columnIndex": 0},
            {"path": "B/3"},
            {"path": "C/9"},
            {"rowIndex": 0, "columnIndex": 1}
        ]}}}));
        let p = Plate::from_attributes(&a, |path| match path {
            "A/1" => vec![
                Field {
                    path: "0".into(),
                    acquisition: Some(0),
                },
                Field {
                    path: "1".into(),
                    acquisition: Some(1),
                },
            ],
            _ => vec![Field {
                path: "0".into(),
                acquisition: None,
            }],
        })
        .unwrap();
        assert_eq!(p.name.as_deref(), Some("screen 1"));
        // C/9 names no listed row or column, and a well without a path is no well
        assert_eq!(p.wells.len(), 2);
        assert_eq!(
            (p.wells[0].name.as_str(), p.wells[0].row, p.wells[0].column),
            ("A1", 0, 0)
        );
        assert_eq!(
            (p.wells[1].name.as_str(), p.wells[1].row, p.wells[1].column),
            ("B3", 1, 2)
        );
        assert_eq!(p.wells[0].field_paths(), vec!["0", "1"]);
        assert_eq!(p.acquisitions.len(), 2);
        assert_eq!(p.acquisitions[0].name.as_deref(), Some("first"));
        assert_eq!(p.grid(), (2, 3));
        assert_eq!(p.field_count(), 2);
        assert!(Plate::from_attributes(&attrs(json!({"multiscales": []})), |_| vec![]).is_none());
    }

    #[test]
    fn a_wells_fields_at_the_top_or_under_ome() {
        let v04 = attrs(
            json!({"well": {"images": [{"path": "0", "acquisition": 2}, {"path": "1"}, {}]}}),
        );
        let f = well_fields(&v04);
        assert_eq!(f.len(), 2);
        assert_eq!(f[0].acquisition, Some(2));
        assert_eq!(f[1].acquisition, None);
        let v05 = attrs(json!({"ome": {"well": {"images": [{"path": "3"}]}}}));
        assert_eq!(well_fields(&v05)[0].path, "3");
    }
}
