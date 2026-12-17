"""Metadata edits in Rust (ome-zarr-pyramid-core's edit_store, Workplan MG2) give what
ozp's Python IO().update_metadata gives.

Each case writes a store with ozp's writer and copies it. One copy is edited by the
Python, the other by the Rust crate, and every metadata document of the two trees
(zarr.json, .zattrs, .zgroup, .zarray) and every OME-XML is compared. JSON is compared
by value, but an integer and a float count as different, because they are written
differently. A plate is edited field by field in the Python, as eubi-bridge's
write_metadata does, and from its root in Rust.

One difference is on purpose and is not tested: "data" windows skip NaN in Rust (the
Python's minimum of a channel holding a NaN is NaN, written as JSON's invalid NaN).
"""
import json
import os
import shutil
import warnings

import numpy as np
import pytest

from ome_zarr_pyramid import IO, Pyramid

core = pytest.importorskip("ome_zarr_pyramid_core")
if not hasattr(core, "edit_store"):
    pytest.skip("ome-zarr-pyramid-core without edit_store", allow_module_level=True)

UM = "micrometer"
WELLS = {"A/1": 2, "B/2": 1}

XML = ('<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/'
       'Schemas/OME/2016-06"><Image ID="Image:0" Name="x"><Pixels ID="Pixels:0" '
       'DimensionOrder="XYZCT" Type="uint16" SizeX="32" SizeY="32" SizeZ="4" SizeC="2" '
       'SizeT="1" PhysicalSizeX="0.1" PhysicalSizeXUnit="µm" PhysicalSizeY="0.1" '
       'PhysicalSizeYUnit="µm" PhysicalSizeZ="0.3" PhysicalSizeZUnit="µm"><Channel '
       'ID="Channel:0:0"/></Pixels></Image></OME>')


def _pixels(dtype, shape):
    """Values of `dtype` with a spread the percentiles see (NaN in a float32 image)."""
    rng = np.random.default_rng(7)
    dt = np.dtype(dtype)
    if dt.kind == "f":
        a = rng.normal(100.0, 30.0, shape).astype(dt) / dt.type(7)
        if dt == np.float32:
            a.reshape(-1)[::97] = np.nan
        return a
    info = np.iinfo(dt)
    lo, hi = max(info.min, -5000), min(info.max, 70000)
    return rng.integers(lo, hi, shape, endpoint=True).astype(dt)


def _attrs_file(path, version):
    return os.path.join(path, ".zattrs" if version == "0.4" else "zarr.json")


def _make(path, version, *, omero=True, xml=None, c_unit=False, translations=False,
          dtype=None, shape=(2, 4, 32, 32), n_layers=3):
    """An image written by ozp, then changed by hand where a case needs it."""
    data = _pixels(dtype, shape) if dtype else (
        np.arange(2 * 4 * 32 * 32) % 3000).astype("u2").reshape(2, 4, 32, 32)
    nd = data.ndim
    pyr = Pyramid().from_arrays(
        [data], axis_order="czyx"[4 - nd:], version=version,
        unit_list=[None, UM, UM, UM][4 - nd:], base_scale=[1, 0.3, 0.1, 0.1][4 - nd:])
    if omero:
        pyr = pyr.set_channels({0: {"label": "DAPI", "color": "0000FF"},
                                1: {"label": "GFP", "color": "00FF00"}})
    pyr = pyr.downscale(n_layers=n_layers, defer=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        IO().write_pyramid(pyr, path, **({"ome_xml": xml} if xml else {}))
    if c_unit or not omero or translations:
        f = _attrs_file(path, version)
        doc = json.load(open(f, encoding="utf-8"))
        a = doc.get("attributes", doc) if version != "0.4" else doc
        block = a.get("ome", a)
        if c_unit:
            ms = block["multiscales"][0]
            axes = ms["axes"] if "axes" in ms else ms["coordinateSystems"][0]["axes"]
            axes[0]["unit"] = UM
        if not omero:
            block.pop("omero", None)
        if translations:
            # a stage position on level 0, and the coarser levels half a pixel off it
            for i, d in enumerate(block["multiscales"][0]["datasets"]):
                cts = d["coordinateTransformations"]
                t = [0.0, 7.0, 3.0 + 0.05 * (2 ** i - 1), -2.5 + 0.05 * (2 ** i - 1)]
                if version == "0.6":
                    ends = {k: cts[0].pop(k) for k in ("input", "output")}
                    d["coordinateTransformations"] = [dict(
                        type="sequence", **ends,
                        transformations=[cts[0], {"type": "translation", "translation": t}])]
                else:
                    cts.append({"type": "translation", "translation": t})
        json.dump(doc, open(f, "w", encoding="utf-8"), indent=2)
    return path


def _group(folder, version, attrs):
    """A group's metadata document holding `attrs` (NGFF 0.4: .zgroup and .zattrs)."""
    os.makedirs(folder, exist_ok=True)
    if version == "0.4":
        json.dump({"zarr_format": 2}, open(os.path.join(folder, ".zgroup"), "w"))
        json.dump(attrs, open(os.path.join(folder, ".zattrs"), "w"))
    else:
        doc = {"zarr_format": 3, "node_type": "group",
               "attributes": {"ome": dict(version=version, **attrs)} if attrs else {}}
        json.dump(doc, open(os.path.join(folder, "zarr.json"), "w"))


def _make_plate(path, version, **kw):
    """A plate of three fields in two wells, each field written by ozp's writer."""
    for well, n in WELLS.items():
        for f in range(n):
            _make(os.path.join(path, *well.split("/"), str(f)), version, **kw)
        attrs = {"well": {"images": [{"path": str(f)} for f in range(n)]}}
        if version == "0.4":
            attrs["well"]["version"] = version
        _group(os.path.join(path, *well.split("/")), version, attrs)
    for row in ("A", "B"):
        _group(os.path.join(path, row), version, {})
    plate = {"rows": [{"name": "A"}, {"name": "B"}],
             "columns": [{"name": "1"}, {"name": "2"}],
             "wells": [{"path": w, "rowIndex": "AB".index(w[0]), "columnIndex": int(w[2]) - 1}
                       for w in WELLS]}
    if version == "0.4":
        plate["version"] = version
    _group(path, version, {"plate": plate})
    return path


def _fields(plate):
    """Every field of a plate, in eubi-bridge's order (metadata_path._plate_fields)."""
    return [os.path.join(plate, *w.split("/"), str(f)) for w, n in WELLS.items()
            for f in range(n)]


def _documents(root):
    """{relative path: content} of every metadata document and OME-XML under root."""
    out = {}
    for folder, _dirs, files in os.walk(root):
        for n in files:
            if n in ("zarr.json", ".zattrs", ".zgroup", ".zarray") or n.endswith(".xml"):
                f = os.path.join(folder, n)
                text = open(f, encoding="utf-8").read()
                out[os.path.relpath(f, root).replace(os.sep, "/")] = (
                    text if n.endswith(".xml") else json.loads(text))
    return out


def _diff(a, b, where=""):
    """The places where two JSON values differ (1 and 1.0 differ)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{where}/{k}: only in {'rust' if k not in a else 'python'}")
            else:
                out += _diff(a[k], b[k], f"{where}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{where}: lengths {len(a)} != {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _diff(x, y, f"{where}[{i}]")]
    if type(a) is not type(b) or a != b:
        return [f"{where}: python {a!r} vs rust {b!r}"]
    return []


def test_the_comparison_sees_differences():
    assert _diff({"a": [1, 2]}, {"a": [1, 3]}) and _diff({"a": 1}, {"a": 1.0})
    assert _diff({"a": 1}, {}) and not _diff({"a": [True, "x"]}, {"a": [True, "x"]})


# (case, store, the edit as update_metadata takes it; the JSON for Rust is the same,
# with channel keys as strings)
CASES = []
for v in ("0.4", "0.5", "0.6"):
    CASES += [
        (f"scales-units-{v}", dict(version=v),
         dict(scales={"z": 2.0, "x": 0.25}, units={"x": "nanometer", "z": "nanometer"})),
        (f"translations-{v}", dict(version=v, translations=True),
         dict(scales={"y": 0.5, "x": 0.5})),
        (f"channels-{v}", dict(version=v),
         dict(channels={0: {"label": "Hoechst", "color": "cyan", "active": False},
                        "GFP": {"window": {"start": 10, "end": 2000}}})),
        (f"windows-dtype-{v}", dict(version=v), dict(windows="dtype")),
        (f"windows-none-{v}", dict(version=v), dict(windows="none")),
        (f"no-omero-defaults-{v}", dict(version=v, omero=False),
         dict(channels={1: {"label": "second"}})),
        (f"c-unit-repair-{v}", dict(version=v, c_unit=True),
         dict(channels={0: {"active": True}})),
        (f"xml-refresh-{v}", dict(version=v, xml=XML),
         dict(scales={"x": 0.2, "z": 1.5}, units={"x": "nanometer"})),
        (f"xml-write-{v}", dict(version=v, xml=XML),
         dict(scales={"y": 0.7}, ome_xml="<OME>new</OME>")),
    ]
for dt in ("u1", "i1", "u2", "i2", "i4", "u4", "f4", "f8"):
    CASES += [(f"windows-auto-{dt}", dict(version="0.5", dtype=dt), dict(windows="auto"))]
    if dt != "f4":                                   # NaN: see the module's docstring
        CASES += [(f"windows-data-{dt}", dict(version="0.5", dtype=dt), dict(windows="data"))]
CASES += [
    ("windows-data-channels", dict(version="0.4", dtype="f8", shape=(3, 2, 20, 24)),
     dict(windows="data", channels={0: {"label": "a"}})),
    ("windows-auto-no-c", dict(version="0.6", dtype="u2", shape=(4, 50, 40), omero=False),
     dict(windows="auto")),
    # a coarsest level over 64 MB: the dtype's range stays
    ("windows-auto-over-64mb", dict(version="0.5", dtype="u1", shape=(1, 1, 8400, 8400),
                                    omero=False, n_layers=1), dict(windows="auto")),
]
for v in ("0.4", "0.5"):
    CASES += [
        (f"plate-{v}", dict(version=v, plate=True),
         dict(scales={"z": 2.0, "x": 0.25}, units={"x": "nanometer"},
              channels={0: {"label": "Hoechst"}}, windows="dtype")),
        (f"plate-auto-{v}", dict(version=v, plate=True, dtype="u2"), dict(windows="auto")),
    ]


@pytest.mark.parametrize("store, edit", [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_rust_edits_as_python(tmp_path, store, edit):
    store = dict(store)
    plate = store.pop("plate", False)
    py = str(tmp_path / "py.ome.zarr")
    (_make_plate if plate else _make)(py, **store)
    rust = str(tmp_path / "rust.ome.zarr")
    shutil.copytree(py, rust)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for target in (_fields(py) if plate else [py]):
            IO().update_metadata(target, **edit)
    spec = dict(edit)
    if "channels" in spec:
        spec["channels"] = {str(k): f for k, f in spec["channels"].items()}
    core.edit_store(rust, json.dumps(spec))

    a, b = _documents(py), _documents(rust)
    assert sorted(a) == sorted(b)
    problems = [f"{rel}{d}" for rel in sorted(a) if not rel.endswith(".xml")
                for d in _diff(a[rel], b[rel])]
    problems += [f"{rel}: the XML differs" for rel in sorted(a)
                 if rel.endswith(".xml") and a[rel] != b[rel]]
    assert not problems, "\n".join(problems)


def test_the_edit_reaches_every_field_of_a_plate(tmp_path):
    plate = _make_plate(str(tmp_path / "p.ome.zarr"), "0.5")
    core.edit_store(plate, json.dumps({"scales": {"z": 2.0}}))
    for f in _fields(plate):
        doc = json.load(open(os.path.join(f, "zarr.json"), encoding="utf-8"))
        cts = doc["attributes"]["ome"]["multiscales"][0]["datasets"][0]["coordinateTransformations"]
        assert cts[0]["scale"][1] == 2.0, f


def test_measured_windows_are_the_data(tmp_path):
    """"auto" and "data" set start / end from the pixels, not the dtype's range."""
    path = _make(str(tmp_path / "a.ome.zarr"), "0.5", dtype="u2")
    core.edit_store(path, json.dumps({"windows": "data"}))
    doc = json.load(open(os.path.join(path, "zarr.json"), encoding="utf-8"))
    w = doc["attributes"]["ome"]["omero"]["channels"][0]["window"]
    data = _pixels("u2", (2, 4, 32, 32))[0]
    assert (w["min"], w["max"], w["start"], w["end"]) == (0, 65535, int(data.min()),
                                                          int(data.max()))


@pytest.mark.parametrize("spec, message", [
    ({"windows": "minmax"}, "keep, dtype, data, auto or none"),
    ({"scale": {"x": 1}}, "unknown member"),
    ({"units": {"x": "furlong"}}, "furlong"),
])
def test_a_bad_edit_is_refused_and_nothing_written(tmp_path, spec, message):
    path = _make(str(tmp_path / "a.ome.zarr"), "0.5")
    before = _documents(path)
    with pytest.raises(core.OmeError, match=message):
        core.edit_store(path, json.dumps(spec))
    assert _documents(path) == before


def test_a_zip_is_refused(tmp_path):
    path = _make(str(tmp_path / "a.ome.zarr"), "0.5")
    zipped = shutil.make_archive(str(tmp_path / "a.ome.zarr"), "zip", path)
    with pytest.raises(core.OmeError):
        core.edit_store(zipped, json.dumps({"scales": {"x": 1.0}}))
