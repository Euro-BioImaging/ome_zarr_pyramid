//! An image's `omero` block (NGFF's transitional rendering metadata): its channels'
//! labels, colours, windows and whether they show, the rendering model and the planes it
//! opens on. Values are kept as the image stores them; nothing is filled in. A reader
//! that needs a colour or a label for every channel chooses its own defaults.

use serde_json::Value;

/// A channel's window: the range shown (start, end) and the range of the data (min, max),
/// each where given.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Window {
    pub start: Option<f64>,
    pub end: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

impl Window {
    /// (start, end) when both are given and end is above start.
    pub fn shown(&self) -> Option<(f64, f64)> {
        match (self.start, self.end) {
            (Some(a), Some(b)) if b > a => Some((a, b)),
            _ => None,
        }
    }
}

/// One channel as `omero.channels` lists it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Channel {
    pub label: Option<String>,
    /// The colour as stored ("RRGGBB", sometimes with a leading '#').
    pub color: Option<String>,
    pub window: Option<Window>,
    pub active: Option<bool>,
}

impl Channel {
    /// The colour as (red, green, blue), when it is a readable "RRGGBB".
    pub fn rgb(&self) -> Option<[u8; 3]> {
        let s = self.color.as_deref()?.trim_start_matches('#');
        if s.len() < 6 {
            return None;
        }
        let c = |i: usize| u8::from_str_radix(s.get(i..i + 2)?, 16).ok();
        Some([c(0)?, c(2)?, c(4)?])
    }
}

/// The `omero` block as read.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Omero {
    pub channels: Vec<Channel>,
    /// `rdefs.model`: "color" or "greyscale".
    pub model: Option<String>,
    /// `rdefs.defaultZ` and `rdefs.defaultT`: the planes the image opens on.
    pub default_z: Option<f64>,
    pub default_t: Option<f64>,
}

impl Omero {
    /// The block `v` (the value of `omero`); a part that is not as NGFF describes it is
    /// left out, never an error.
    pub fn from_json(v: &Value) -> Omero {
        let num = |c: &Value, p: &str| c.pointer(p).and_then(Value::as_f64);
        let channels = v
            .get("channels")
            .and_then(Value::as_array)
            .map(|list| {
                list.iter()
                    .map(|c| {
                        let text = |k: &str| c.get(k).and_then(Value::as_str).map(str::to_string);
                        let window = c.get("window").filter(|w| w.is_object()).map(|_| Window {
                            start: num(c, "/window/start"),
                            end: num(c, "/window/end"),
                            min: num(c, "/window/min"),
                            max: num(c, "/window/max"),
                        });
                        Channel {
                            label: text("label"),
                            color: text("color"),
                            window,
                            active: c.get("active").and_then(Value::as_bool),
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        Omero {
            channels,
            model: v
                .pointer("/rdefs/model")
                .and_then(Value::as_str)
                .map(str::to_string),
            default_z: num(v, "/rdefs/defaultZ"),
            default_t: num(v, "/rdefs/defaultT"),
        }
    }

    /// Whether the image asks to be shown in grey (`rdefs.model` "greyscale").
    pub fn greyscale(&self) -> bool {
        self.model.as_deref() == Some("greyscale")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn channels_and_rdefs_as_stored() {
        let o = Omero::from_json(&json!({
            "channels": [
                {"label": "DAPI", "color": "0000FF", "active": true,
                 "window": {"start": 10, "end": 200.5, "min": 0, "max": 255}},
                {"color": "#ff8000", "window": {"start": 5, "end": 5}},
                {"color": "nonsense", "active": false},
                "not a channel"
            ],
            "rdefs": {"model": "greyscale", "defaultZ": 3, "defaultT": 1.0}
        }));
        assert_eq!(o.channels.len(), 4);
        let c = &o.channels[0];
        assert_eq!(c.label.as_deref(), Some("DAPI"));
        assert_eq!(c.rgb(), Some([0, 0, 255]));
        assert_eq!(c.window.unwrap().shown(), Some((10.0, 200.5)));
        assert_eq!(c.window.unwrap().max, Some(255.0));
        assert_eq!(c.active, Some(true));
        assert_eq!(o.channels[1].rgb(), Some([255, 128, 0]));
        // an empty window shows nothing of its own
        assert_eq!(o.channels[1].window.unwrap().shown(), None);
        assert_eq!(o.channels[2].rgb(), None);
        assert_eq!(o.channels[2].active, Some(false));
        assert_eq!(o.channels[3], Channel::default());
        assert!(o.greyscale());
        assert_eq!((o.default_z, o.default_t), (Some(3.0), Some(1.0)));
        assert_eq!(Omero::from_json(&json!({})), Omero::default());
    }
}
