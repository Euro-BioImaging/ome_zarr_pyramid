//! Edit an image's metadata in place, for comparisons with ozp's Python
//! (`IO().update_metadata`):
//!
//! ```text
//! cargo run --example edit -- STORE '{"scales": {"z": 2.0}, "units": {"x": "nanometer"},
//!     "channels": {"0": {"label": "DAPI"}, "GFP": {"color": "green"}},
//!     "windows": "dtype", "ome_xml": "<OME>...</OME>"}'
//! ```
//!
//! `channels` keys: a number is an index, anything else a label. `windows`: "keep",
//! "dtype", "data", "auto" or "none". Prints the warnings, one a line.

use std::path::Path;

use ome_zarr_pyramid::edit::{edit_store, Edit};
use ome_zarr_pyramid::Location;
use serde_json::Value;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: edit STORE EDIT_JSON (an image, or a plate: every field)");
        std::process::exit(2);
    }
    let spec: Value = match serde_json::from_str(&args[2]) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("the edit is not JSON: {e}");
            std::process::exit(2);
        }
    };
    let edit = match Edit::from_json(&spec) {
        Ok(edit) => edit,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    match edit_store(&Location::of(Path::new(&args[1])), &edit) {
        Ok(done) => {
            for w in done.into_iter().flat_map(|d| d.warnings) {
                println!("{w}");
            }
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
