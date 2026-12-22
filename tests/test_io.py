"""Contract tests for enginir.io readers and writers."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
from loguru import logger

from tests._eiff import build_stnrd, chunk, compress_envelope, eiff_bytes, group, pad10
from tests._project_payloads import roi_provenance


def test_load_csv_rejects_unknown_sample_column(tmp_path):
    from enginir.io import load_csv

    path = tmp_path / "spectra.csv"
    path.write_text("sample_id,1000,1001\na,1,2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="sample_col 'missing' is not a column"):
        load_csv(path, sample_col="missing")


def test_load_spectra_rejects_unknown_extension(tmp_path):
    from enginir.io import load_spectra

    with pytest.raises(ValueError, match="Unsupported file extension"):
        load_spectra(str(tmp_path / "data.xyz"))


def test_project_store_round_trip_keeps_v3_workspace_objects(tmp_path):
    from enginir.io import (
        create_project,
        load_project_store,
        load_roi_spectra,
        save_reference_correction,
        save_dataset_ref,
        save_training_roi,
    )

    path = tmp_path / "project.h5"
    wavelengths = np.linspace(900.0, 1700.0, 6, dtype=np.float32)
    spectra = np.arange(24, dtype=np.uint16).reshape(4, 6)
    create_project(str(path))
    save_dataset_ref(
        str(path),
        "dataset_1",
        {
            "source_path": "/tmp/sample.eiff",
            "source_format": "eiff",
            "source_modality": "nir_hsi",
            "cube_shape": (2, 2, 6),
            "n_bands": 6,
            "wavelengths": wavelengths,
            "loader_metadata": {"instrument": "alpha"},
            "import_timestamp": "2026-01-01T00:00:00+00:00",
        },
    )
    save_reference_correction(
        str(path),
        "dataset_1",
        "cal_1",
        {
            "mode": "raw_dn",
            "dark_ref_source": None,
            "white_ref_source": None,
            "dark_ref_data": None,
            "white_ref_data": None,
            "black_level": None,
            "white_level": None,
            "output_signal_unit": "DN",
            "created_at": "2026-01-01T00:00:00+00:00",
        },
    )
    save_training_roi(
        str(path),
        "roi_a",
        {
            "dataset_id": "dataset_1",
            "reference_correction_id": "cal_1",
            "name": "roi_a",
            "wavelengths": wavelengths,
            "source_file": "/tmp/sample.eiff",
            "job": "calibration",
            "spatial_bounds": (0, 1, 0, 1),
            "n_pixels": 4,
            "created_at": "2026-01-01T00:00:00+00:00",
            "provenance": roi_provenance(),
        },
        spectra,
    )

    store = load_project_store(str(path))
    loaded_spectra = load_roi_spectra(str(path), "/rois/roi_a/spectra")

    assert store["project_meta"]["FileSchemaVersion"] == "enginir-1.7"
    assert set(store["datasets"]) == {"dataset_1"}
    assert set(store["rois"]) == {"roi_a"}
    assert "spectra" not in store["rois"]["roi_a"]
    np.testing.assert_array_equal(loaded_spectra, spectra)


@pytest.fixture()
def synthetic_eiff(tmp_path):
    rng = np.random.default_rng(42)
    width, height, n_frames = 8, 4, 3
    frames = [rng.integers(0, 4096, size=(height, width), dtype=np.uint16) for _ in range(n_frames)]
    wavelengths = np.linspace(1000, 1700, width)
    path = tmp_path / "test.eiff"
    path.write_bytes(eiff_bytes(width, height, frames, wavelengths))
    return path, frames, wavelengths


def test_parallel_frame_workers_read_and_report_like_one_worker(synthetic_eiff, monkeypatch):
    import enginir.io.eiff_io as eiff_io

    path, frames, _ = synthetic_eiff
    monkeypatch.setattr(eiff_io, "_PARALLEL_FRAME_THRESHOLD", 1)
    progress: dict[int, list[tuple[int, int]]] = {1: [], 2: []}
    loaded = {workers: eiff_io.load_eiff(path, frame_workers=workers,
                                         progress_callback=lambda *p, w=workers:
                                         progress[w].append(p))
              for workers in (1, 2)}
    np.testing.assert_array_equal(loaded[2].X, loaded[1].X)
    np.testing.assert_array_equal(loaded[2].X[-1], frames[-1])
    assert progress[1] == progress[2] == [(0, 3), (1, 3), (2, 3), (3, 3)]


@pytest.mark.parametrize(
    ("filename", "payload", "error_text"),
    [
        ("tiny.eiff", b"\x00" * 10, "at least"),
        (
            "not_eiff.eiff",
            pad10("RIFF") + struct.pack(">Q", 200) + b"\x00" * 200,
            "not an EVK HELIOS EIFF file",
        ),
    ],
)
def test_load_eiff_rejects_invalid_files(tmp_path, filename, payload, error_text):
    from enginir.io.eiff_io import EIFFError, load_eiff

    path = tmp_path / filename
    path.write_bytes(payload)
    with pytest.raises(EIFFError, match=error_text):
        load_eiff(path)


def test_load_eiff_enforces_memory_limit(synthetic_eiff):
    from enginir.io.eiff_io import EIFFMemoryError, load_eiff

    path, _, _ = synthetic_eiff
    with pytest.raises(EIFFMemoryError, match="max_bytes"):
        load_eiff(path, max_bytes=10)


def _build_spc_header(
    fnpts: int,
    ffirst: float,
    flast: float,
    fnsub: int = 1,
    ftflgs: int = 0,
    fexp: int = 0x80,
    fxtype: int = 3,
    fytype: int = 2,
) -> bytes:
    buf = bytearray(512)
    buf[0] = ftflgs
    buf[1] = 0x4B
    buf[3] = fexp
    struct.pack_into("<I", buf, 4, fnpts)
    struct.pack_into("<d", buf, 8, ffirst)
    struct.pack_into("<d", buf, 16, flast)
    struct.pack_into("<I", buf, 24, fnsub)
    buf[28] = fxtype
    buf[29] = fytype
    return bytes(buf)


def _build_spc_sub_header(index: int = 0, subnpts: int = 0, subexp: int = 0) -> bytes:
    buf = bytearray(32)
    buf[0] = 0x80
    struct.pack_into("b", buf, 1, subexp)
    struct.pack_into("<H", buf, 2, index)
    struct.pack_into("<I", buf, 16, subnpts)
    return bytes(buf)


def _build_spc_file(wavelengths: np.ndarray, spectra: np.ndarray) -> bytes:
    n_spectra, n_points = spectra.shape
    header = _build_spc_header(
        fnpts=n_points,
        ffirst=float(wavelengths[0]),
        flast=float(wavelengths[-1]),
        fnsub=n_spectra,
        ftflgs=0x04 if n_spectra > 1 else 0x00,
    )
    body = b""
    for index in range(n_spectra):
        body += _build_spc_sub_header(index) + spectra[index].astype("<f4").tobytes()
    return header + body


@pytest.fixture()
def synthetic_spc(tmp_path):
    wavelengths = np.linspace(1000, 2000, 128)
    spectra = np.vstack([np.sin(wavelengths / 100), np.cos(wavelengths / 90)]).astype(np.float32)
    path = tmp_path / "test.spc"
    path.write_bytes(_build_spc_file(wavelengths, spectra))
    return path, wavelengths, spectra


def test_load_spc_rejects_subspectrum_length_mismatch(tmp_path):
    from enginir.io.spc_io import SPCError, load_spc

    header = _build_spc_header(100, 1000.0, 2000.0, fnsub=2, ftflgs=0x04)
    y = np.ones(100, dtype="<f4")
    body = _build_spc_sub_header(0, subnpts=100) + y.tobytes()
    body += _build_spc_sub_header(1, subnpts=50) + y.tobytes()
    path = tmp_path / "bad.spc"
    path.write_bytes(header + body)

    with pytest.raises(SPCError, match="50 points"):
        load_spc(path)


def _build_spa_file(
    npts: int,
    x_first: float,
    x_last: float,
    y_values: np.ndarray,
    title: str = "Test Spectrum",
    data_type_code: int = 17,
    x_unit_code: int = 1,
) -> bytes:
    """An SPA file in the layout the open OMNIC readers document: a key directory at 304
    (key 2: the header at 560, key 3: the data), as OMNIC places them."""
    header_at, data_at = 560, 2048
    buf = bytearray(data_at)
    buf[30:30 + len(title)] = title.encode("latin-1")
    struct.pack_into("<I", buf, 296, 3_976_000_000)  # 2025-12-28, seconds since 1899-12-31
    for index, (key, values) in enumerate(((2, (header_at,)), (3, (data_at, 4 * npts)),
                                           (27, (1800, 10)), (1, ()))):
        entry = 304 + 16 * index
        buf[entry] = key
        if values:
            struct.pack_into(f"<{len(values)}I", buf, entry + 2, *values)
    struct.pack_into("<I", buf, header_at + 4, npts)
    buf[header_at + 8] = x_unit_code
    buf[header_at + 12] = data_type_code
    struct.pack_into("<ff", buf, header_at + 16, x_first, x_last)
    return bytes(buf) + y_values.astype("<f4").tobytes()


@pytest.fixture()
def synthetic_spa(tmp_path):
    npts = 200
    x_first, x_last = 4000.0, 400.0
    rng = np.random.default_rng(5)
    y = rng.random(npts).astype(np.float32)
    path = tmp_path / "test.spa"
    path.write_bytes(_build_spa_file(npts, x_first, x_last, y, title="NIR Test"))
    return path, x_first, x_last, y


def test_load_spa_rejects_truncated_file(tmp_path):
    from enginir.io.spa_io import SPAError, load_spa

    path = tmp_path / "tiny.spa"
    path.write_bytes(b"\x00" * 100)
    with pytest.raises(SPAError, match="at least"):
        load_spa(str(path))


def _build_jcamp_xpluspy(
    x_values: np.ndarray,
    y_values: np.ndarray,
    *,
    title: str = "Test",
    yfactor: float = 1.0,
) -> str:
    lines = [
        f"##TITLE= {title}",
        "##JCAMP-DX= 4.24",
        "##DATA TYPE= INFRARED SPECTRUM",
        "##XUNITS= 1/CM",
        "##YUNITS= ABSORBANCE",
        f"##NPOINTS= {len(x_values)}",
        f"##FIRSTX= {x_values[0]:.4f}",
        f"##LASTX= {x_values[-1]:.4f}",
        f"##FIRSTY= {y_values[0]:.6f}",
        f"##YFACTOR= {yfactor}",
        "##XYDATA= (X++(Y..Y))",
    ]
    for start in range(0, len(x_values), 10):
        chunk_y = y_values[start : start + 10]
        row = f"{x_values[start]:.4f}  " + "  ".join(f"{value / yfactor:.6f}" for value in chunk_y)
        lines.append(row)
    lines.append("##END=")
    return "\n".join(lines) + "\n"


def _build_jcamp_xyxy(x_values: np.ndarray, y_values: np.ndarray, *, title: str = "XY Test") -> str:
    lines = [
        f"##TITLE= {title}",
        "##JCAMP-DX= 5.01",
        "##DATA TYPE= INFRARED SPECTRUM",
        "##XUNITS= NANOMETERS",
        "##YUNITS= ABSORBANCE",
        f"##NPOINTS= {len(x_values)}",
        f"##FIRSTX= {x_values[0]:.4f}",
        f"##LASTX= {x_values[-1]:.4f}",
        "##XYPOINTS= (XY..XY)",
    ]
    for xi, yi in zip(x_values, y_values):
        lines.append(f"{xi:.4f}  {yi:.6f}")
    lines.append("##END=")
    return "\n".join(lines) + "\n"


def _write_envi_pair(
    tmp_path, X: np.ndarray, wavelengths: np.ndarray | None = None, *, name: str = "cube"
):
    from enginir.io.envi_io import save_envi

    base = str(tmp_path / name)
    save_envi(base, X, wavelengths if wavelengths is not None else np.array([]))
    return base + ".hdr", base + ".img"


def test_envi_round_trip_flatten_and_binary_path_variants(tmp_path):
    from enginir.io import load_spectra
    from enginir.io.envi_io import load_envi

    rng = np.random.default_rng(30)
    cube = rng.random((4, 5, 6)).astype(np.float32)
    wavelengths = np.linspace(1000, 1500, 6)
    hdr, img = _write_envi_pair(tmp_path, cube, wavelengths)

    data = load_envi(hdr)
    flat = load_envi(hdr, flatten=True)
    np.testing.assert_allclose(data.X, cube, rtol=1e-5)
    np.testing.assert_allclose(data.wavelengths, wavelengths, rtol=1e-5)
    assert flat.X.shape == (4 * 5, 6)

    dat = tmp_path / "cube.dat"
    (tmp_path / "cube.img").rename(dat)
    from_dat = load_envi(str(dat))
    from_dispatch = load_spectra(str(dat))
    np.testing.assert_allclose(from_dat.X, cube, rtol=1e-5)
    np.testing.assert_allclose(from_dispatch.X, cube, rtol=1e-5)
    assert img.endswith(".img")


def test_envi_rejects_missing_companion_and_wavelength_mismatch(tmp_path):
    from enginir.io.envi_io import load_envi, save_envi

    with pytest.raises(ValueError, match="X must be 2-D or 3-D"):
        save_envi(str(tmp_path / "bad_shape"), np.ones(10), np.linspace(1000, 2000, 10))

    with pytest.raises(ValueError, match="wavelengths"):
        save_envi(str(tmp_path / "bad_cube"), np.ones((4, 6, 10)), np.linspace(1000, 2000, 7))

    hdr = tmp_path / "orphan.hdr"
    hdr.write_text(
        "ENVI\nsamples = 4\nlines = 3\nbands = 2\ndata type = 4\ninterleave = bsq\nbyte order = 0\n"
    )
    with pytest.raises(FileNotFoundError):
        load_envi(str(hdr))


# ---------------------------------------------------------------------------
# Shared reader API
# ---------------------------------------------------------------------------


def test_all_format_errors_share_one_value_error_base():
    from enginir.io import (
        EIFFError,
        EIFFMemoryError,
        EIFFTruncatedError,
        ENVIError,
        EnginirIOError,
        JCAMPError,
        SPAError,
        SPCError,
    )

    for error in (EIFFError, EIFFMemoryError, EIFFTruncatedError, ENVIError, JCAMPError,
                  SPAError, SPCError):
        assert issubclass(error, EnginirIOError) and issubclass(error, ValueError)


def test_every_loader_reports_source_format_and_x_units(tmp_path, synthetic_eiff, synthetic_spc,
                                                        synthetic_spa):
    from enginir.io import load_spectra

    csv_path = tmp_path / "spectra.csv"
    csv_path.write_text("sample,1000,1001\na,1,2\n")
    jcamp_path = tmp_path / "spectrum.jdx"
    jcamp_path.write_text(_build_jcamp_xyxy(np.linspace(1000, 1100, 5), np.ones(5)))
    hdr, _ = _write_envi_pair(tmp_path, np.ones((2, 2, 3), np.float32), np.array([1.0, 2, 3]))
    paths = {
        "csv": (csv_path, "nm"),
        "jcamp": (jcamp_path, "nm"),
        "envi": (hdr, "nm"),
        "eiff": (synthetic_eiff[0], "nm"),
        "spc": (synthetic_spc[0], "nm"),
        "spa": (synthetic_spa[0], "cm-1"),
    }
    for file_format, (path, x_units) in paths.items():
        meta = load_spectra(path).meta
        assert meta["format"] == file_format
        assert meta["x_units"] == x_units
        assert meta["source_path"] == str(Path(path).resolve())


def test_load_csv_rejects_non_numeric_cells_and_save_accepts_paths(tmp_path):
    from enginir.io import load_csv, save_csv

    path = tmp_path / "spectra.csv"
    save_csv(path, np.array([[1.0, 2.0]]), np.array([1000.0, 1001.0]), ["a"])
    assert load_csv(path).meta["sample_names"] == ["a"]

    path.write_text("sample,1000,1001\na,1,oops\n")
    with pytest.raises(ValueError, match="non-numeric spectral values"):
        load_csv(path)


# ---------------------------------------------------------------------------
# JCAMP-DX
# ---------------------------------------------------------------------------


def test_jcamp_rejects_blocks_with_different_axes_or_lengths(tmp_path):
    from enginir.io import JCAMPError, load_jcamp

    y = np.ones(10)
    shifted = _build_jcamp_xpluspy(np.linspace(1000, 1009, 10), y) + _build_jcamp_xpluspy(
        np.linspace(2000, 2009, 10), y
    )
    shorter = _build_jcamp_xpluspy(np.linspace(1000, 1009, 10), y) + _build_jcamp_xpluspy(
        np.linspace(1000, 1008, 9), y[:9]
    )
    for name, text in (("shifted.dx", shifted), ("shorter.dx", shorter)):
        path = tmp_path / name
        path.write_text(text)
        with pytest.raises(JCAMPError, match="different X axis"):
            load_jcamp(path)


def test_jcamp_reports_compressed_tables_as_unsupported(tmp_path):
    from enginir.io import JCAMPError, load_jcamp

    text = _build_jcamp_xpluspy(np.linspace(1000, 1009, 10), np.ones(10))
    text = text.replace("##END=", "1010 A0J1\n##END=")
    path = tmp_path / "compressed.dx"
    path.write_text(text)

    with pytest.raises(JCAMPError, match="compressed"):
        load_jcamp(path)


@pytest.mark.parametrize("table", [
    "1000 1.5E+01-20.5+30\n1003+4e1 -5;60",            # packed, an exponent, mixed separators
    "1000, 15; -20.5; 30\n1003; 40; -5, 60",
])
def test_jcamp_numbers_may_be_separated_by_signs_and_semicolons(tmp_path, table):
    from enginir.io import load_jcamp

    path = tmp_path / "packed.dx"
    path.write_text("##TITLE= t\n##JCAMP-DX= 4.24\n##XUNITS= 1/CM\n##NPOINTS= 6\n"
                    f"##FIRSTX= 1000\n##LASTX= 1005\n##XYDATA= (X++(Y..Y))\n{table}\n##END=\n")
    data = load_jcamp(path)
    np.testing.assert_allclose(data.X, [[15, -20.5, 30, 40, -5, 60]])

    pairs = tmp_path / "pairs.dx"
    pairs.write_text("##TITLE= t\n##JCAMP-DX= 5.01\n##XUNITS= NANOMETERS\n"
                     "##XYPOINTS= (XY..XY)\n1000, 1.5; 1001, 2.5;\n1002, 3.5;\n##END=\n")
    data = load_jcamp(pairs)
    np.testing.assert_allclose(data.wavelengths, [1000, 1001, 1002])
    np.testing.assert_allclose(data.X, [[1.5, 2.5, 3.5]])


# ---------------------------------------------------------------------------
# SPC
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("flags", "exponent", "dtype", "scale"),
    [(0x00, 32, "<i4", 1.0), (0x00, 30, "<i4", 0.25), (0x01, 16, "<i2", 1.0),
     (0x01, 18, "<i2", 4.0)],
)
def test_spc_decodes_scaled_integer_y_values(tmp_path, flags, exponent, dtype, scale):
    from enginir.io import load_spc

    values = np.array([1, -2, 300, 4000], dtype=dtype)
    header = _build_spc_header(4, 1000.0, 1003.0, ftflgs=flags, fexp=exponent)
    path = tmp_path / "integer.spc"
    path.write_bytes(header + _build_spc_sub_header() + values.tobytes())

    np.testing.assert_allclose(load_spc(path).X[0], values * scale)


def test_spc_scales_each_spectrum_of_a_multi_file_by_its_own_exponent(tmp_path):
    """spc.h: a multi-spectrum file's sub-headers carry each spectrum's exponent; the main
    exponent is the fallback for a sub-header left at 0. Float32 with 16-bit is refused."""
    from enginir.io import SPCError, load_spc

    values = np.full(4, 2 ** 22, dtype="<i4")
    header = _build_spc_header(4, 1000.0, 1003.0, fnsub=3, ftflgs=0x04, fexp=10)
    body = b"".join(_build_spc_sub_header(i, subexp=subexp) + values.tobytes()
                    for i, subexp in enumerate((10, 12, 0)))
    path = tmp_path / "multi.spc"
    path.write_bytes(header + body)
    np.testing.assert_allclose(load_spc(path).X[:, 0], [1.0, 4.0, 1.0])

    odd = tmp_path / "odd.spc"
    odd.write_bytes(_build_spc_header(4, 1000.0, 1003.0, ftflgs=0x01, fexp=0x80)
                    + _build_spc_sub_header() + np.ones(4, "<i2").tobytes())
    with pytest.raises(SPCError, match="float32 and as 16-bit"):
        load_spc(odd)


def test_spc_reports_raman_shift_axis_and_rejects_per_spectrum_x_arrays(tmp_path):
    from enginir.io import SPCError, load_spc

    y = np.ones(4, dtype="<f4").tobytes()
    raman = tmp_path / "raman.spc"
    raman.write_bytes(_build_spc_header(4, 100.0, 400.0, fxtype=13) + _build_spc_sub_header() + y)
    data = load_spc(raman)
    meta = data.meta
    # A Raman shift is relative to the laser line: kept as it is, never 1e7 / x in nm.
    assert (meta["x_label"], meta["x_units"]) == ("raman shift", "raman_shift")
    assert meta["timestamp"] is None
    from enginir.prediction import spectral_axis_in_nm

    np.testing.assert_allclose(spectral_axis_in_nm(data.wavelengths, meta)[0], [100, 200, 300, 400])

    xyxy = tmp_path / "xyxy.spc"
    xyxy.write_bytes(_build_spc_header(4, 1.0, 4.0, ftflgs=0x40 | 0x04) + _build_spc_sub_header()
                     + y)
    with pytest.raises(SPCError, match="TXYXYS"):
        load_spc(xyxy)


# ---------------------------------------------------------------------------
# ENVI
# ---------------------------------------------------------------------------


def _write_envi_raw(tmp_path, data: bytes, **fields) -> Path:
    header = {"samples": 3, "lines": 2, "bands": 4, "data type": 12, "interleave": "bsq",
              "byte order": 0, "header offset": 0, **fields}
    hdr = tmp_path / "raw.hdr"
    hdr.write_text("ENVI\n" + "\n".join(f"{key} = {value}" for key, value in header.items()))
    (tmp_path / "raw.img").write_bytes(data)
    return hdr


@pytest.mark.parametrize("interleave", ["bsq", "bil", "bip"])
@pytest.mark.parametrize("byte_order", [0, 1])
def test_envi_reads_every_interleave_byte_order_and_header_offset(tmp_path, interleave,
                                                                  byte_order):
    from enginir.io import load_envi

    cube = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)  # (lines, samples, bands)
    layout = {"bsq": (2, 0, 1), "bil": (0, 2, 1), "bip": (0, 1, 2)}[interleave]
    stored = cube.transpose(layout).astype(">u2" if byte_order else "<u2")
    hdr = _write_envi_raw(tmp_path, b"\x00" * 16 + stored.tobytes(), interleave=interleave,
                          **{"byte order": byte_order, "header offset": 16})

    X = load_envi(hdr).X
    np.testing.assert_array_equal(X, cube)
    assert X.dtype.isnative and X.flags.c_contiguous  # big-endian files are converted


def test_envi_converts_micrometers_and_validates_wavelengths(tmp_path):
    from enginir.io import ENVIError, load_envi

    data = np.zeros(24, "<u2").tobytes()
    hdr = _write_envi_raw(tmp_path, data, wavelength="{1.0, 1.1, 1.2, 1.3}",
                          **{"wavelength units": "Micrometers"})
    np.testing.assert_allclose(load_envi(hdr).wavelengths, [1000.0, 1100.0, 1200.0, 1300.0])

    hdr = _write_envi_raw(tmp_path, data, wavelength="{1000, 1100}")
    with pytest.raises(ENVIError, match="2 wavelengths for 4 bands"):
        load_envi(hdr)



@pytest.mark.parametrize(("units", "values", "x_units", "warned"), [
    ("Millimeters", [0.001, 0.0011, 0.0012, 0.0013], "nm", False),
    ("Index", [0.0, 1.0, 2.0, 3.0], "band_index", False),
    ("Wavenumber", [10000.0, 9090.9, 8333.3, 7692.3], "cm-1", False),
    ("Furlongs", [1.0, 2.0, 3.0, 4.0], "unknown", True),
])
def test_envi_files_in_other_wavelength_units_load(tmp_path, units, values, x_units, warned):
    """Review of 1.9.1: ``wavelength units = Index`` (or Wavenumber) made the file
    unloadable; lengths are converted to nm, Index gives band numbers, Wavenumber is cm-1,
    the rest is kept."""
    from enginir.io import load_envi
    from tests._scans import warnings_during

    listed = "{" + ", ".join(f"{value:g}" for value in (
        [1, 2, 3, 4] if units == "Index" else values)) + "}"
    hdr = _write_envi_raw(tmp_path, np.zeros(24, "<u2").tobytes(), wavelength=listed,
                          **{"wavelength units": units})
    data, logged = warnings_during(lambda: load_envi(hdr))
    expected = np.asarray(values) * (1e6 if units == "Millimeters" else 1.0)
    np.testing.assert_allclose(data.wavelengths, expected, rtol=1e-6)
    assert data.meta["x_units"] == x_units
    assert any(f"{units.lower()!r}" in line for line in logged) == warned


def test_envi_checks_header_values_and_data_size(tmp_path):
    from enginir.io import ENVIError, load_envi

    with pytest.raises(ENVIError, match="not an integer"):
        load_envi(_write_envi_raw(tmp_path, np.zeros(24, "<u2").tobytes(), samples="abc"))
    with pytest.raises(ENVIError, match="holds 23 values"):
        load_envi(_write_envi_raw(tmp_path, np.zeros(23, "<u2").tobytes()))

    records: list = []
    sink_id = logger.add(lambda msg: records.append(msg.record), level="WARNING")
    try:
        cube = load_envi(_write_envi_raw(tmp_path, np.zeros(30, "<u2").tobytes())).X
    finally:
        logger.remove(sink_id)
    assert cube.shape == (2, 3, 4)
    assert any("ignoring 6 values" in record["message"] for record in records)


def test_save_envi_keeps_dotted_base_names_and_writes_lists_in_braces(tmp_path):
    from enginir.io import load_envi, save_envi

    save_envi(tmp_path / "scan_v1.5", np.ones((2, 2, 3), np.float32), np.array([1.0, 2.0, 3.0]),
              meta={"fwhm": [5.0, 5.0, 5.0]})

    assert (tmp_path / "scan_v1.5.hdr").is_file() and (tmp_path / "scan_v1.5.img").is_file()
    assert load_envi(tmp_path / "scan_v1.5.hdr").meta["fwhm"] == "5.0, 5.0, 5.0"


# ---------------------------------------------------------------------------
# EIFF
# ---------------------------------------------------------------------------


def test_eiff_truncated_file_returns_complete_frames_with_flag(tmp_path):
    from enginir.io import load_eiff

    rng = np.random.default_rng(2)
    cube = rng.integers(0, 4096, size=(3, 4, 8), dtype=np.uint16)
    path = tmp_path / "truncated.eiff"
    path.write_bytes(eiff_bytes(8, 4, list(cube), np.linspace(1000, 1700, 8))[:-10])

    records: list = []
    sink_id = logger.add(lambda msg: records.append(msg.record), level="WARNING")
    try:
        data = load_eiff(path)
    finally:
        logger.remove(sink_id)

    np.testing.assert_array_equal(data.X, cube[:2])
    assert data.meta["truncated"] is True and data.meta["frames_loaded"] == 2
    assert any("truncated" in record["message"] for record in records)


def test_an_eiff_scan_with_more_frames_than_its_16_bit_count_is_refused(tmp_path):
    """Review of 1.9.1: the header counts frames in 16 bits, so a scan of more than 65 535
    frames loaded short without an error; frames past the count are now refused."""
    from enginir.io import EIFFError, iter_eiff_frame_chunks, load_eiff

    cube = np.random.default_rng(3).integers(0, 4096, size=(3, 4, 8), dtype=np.uint16)
    wrapped = tmp_path / "wrapped.eiff"
    wrapped.write_bytes(eiff_bytes(8, 4, list(cube), np.linspace(1000, 1700, 8), count=2))
    with pytest.raises(EIFFError, match="more frames than its header counts"):
        load_eiff(wrapped)
    with pytest.raises(EIFFError, match="more frames than its header counts"):
        list(iter_eiff_frame_chunks(wrapped, chunk_size=1))
    np.testing.assert_array_equal(load_eiff(wrapped, frames=slice(0, 1)).X, cube[:1])
    whole = tmp_path / "whole.eiff"
    whole.write_bytes(eiff_bytes(8, 4, list(cube), np.linspace(1000, 1700, 8)))
    np.testing.assert_array_equal(load_eiff(whole).X, cube)
    assert sum(len(block) for _offset, block in iter_eiff_frame_chunks(whole, chunk_size=2)) == 3


def test_eiff_keeps_the_full_wavelength_table_and_warns_on_band_mismatch(tmp_path):
    from enginir.io import load_eiff

    frames = [np.zeros((4, 8), np.uint16)]
    path = tmp_path / "wavelengths.eiff"
    path.write_bytes(eiff_bytes(8, 4, frames, np.linspace(1000, 1700, 6)))

    records: list = []
    sink_id = logger.add(lambda msg: records.append(msg.record), level="WARNING")
    try:
        data = load_eiff(path, header_only=True)
    finally:
        logger.remove(sink_id)
    assert data.wavelengths.size == 6
    assert any("6 entries for 8 bands" in record["message"] for record in records)


def test_load_csv_reads_xlsx_workbooks_and_selects_sheets(tmp_path):
    import openpyxl

    from enginir.io import load_spectra

    path = tmp_path / "spectra.xlsx"
    workbook = openpyxl.Workbook()
    first_sheet = workbook.active
    assert first_sheet is not None
    first_sheet.title = "first"
    for row in (["sample", 1000.0, 1001.0], ["a", 1.0, 2.0]):
        first_sheet.append(row)
    calibration = workbook.create_sheet("Cal set")
    for row in (["sample", 1000.0, 1001.0], ["b", 3.0, 4.0], ["c", 5.0, 6.0]):
        calibration.append(row)
    workbook.save(path)

    first = load_spectra(path)
    reference_correction = load_spectra(path, sheet_name="Cal set")

    np.testing.assert_array_equal(first.X, [[1.0, 2.0]])
    np.testing.assert_array_equal(reference_correction.X, [[3.0, 4.0], [5.0, 6.0]])
    np.testing.assert_array_equal(reference_correction.wavelengths, [1000.0, 1001.0])
    assert reference_correction.meta["sample_names"] == ["b", "c"]


def test_eiff_frame_chunks_raise_on_truncation(tmp_path):
    from enginir.io import EIFFTruncatedError, iter_eiff_frame_chunks

    cube = np.ones((3, 4, 8), dtype=np.uint16)
    path = tmp_path / "truncated.eiff"
    path.write_bytes(eiff_bytes(8, 4, list(cube), np.linspace(1000, 1700, 8))[:-10])

    with pytest.raises(EIFFTruncatedError, match="frame 2 is missing"):
        list(iter_eiff_frame_chunks(path, chunk_size=2))


def test_eiff_frame_without_body_is_an_error_not_a_skipped_frame(tmp_path):
    from enginir.io import EIFFError, load_eiff

    width, height = 8, 4
    frame = np.ones((height, width), dtype=np.uint16)
    good = group("FORM", "SPEHLIOS", chunk("BODY", compress_envelope(frame.tobytes())))
    bad = group("FORM", "SPEHLIOS", chunk("NOBODY", b"0" * 8))
    props = group("PROP", "EVKSTNRD", chunk("EVKSTNRD", build_stnrd(width, height, 3)))
    path = tmp_path / "missing_body.eiff"
    path.write_bytes(group("LIST", "SPEHLIOS", props + good + bad + good))

    with pytest.raises(EIFFError, match="frame 1 has no valid BODY"):
        load_eiff(path)


def test_envi_without_wavelength_units_keeps_values_as_unknown(tmp_path):
    from enginir.io import load_envi

    cube = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    cube.transpose(2, 0, 1).tofile(tmp_path / "cube.raw")
    (tmp_path / "cube.raw.hdr").write_text(
        "ENVI\nsamples = 3\nlines = 2\nbands = 4\ndata type = 4\ninterleave = bsq\n"
        "byte order = 0\nwavelength units = Unknown\nwavelength = {1.0, 1.1, 1.2, 1.3}\n"
    )

    data = load_envi(tmp_path / "cube.raw")
    np.testing.assert_array_equal(data.X, cube)
    np.testing.assert_allclose(data.wavelengths, [1.0, 1.1, 1.2, 1.3])
    assert data.meta["x_units"] == "unknown"


def test_hdf5_reads_negative_frame_steps_and_keeps_its_own_identity(tmp_path):
    from enginir.io import load_hdf5, save_hdf5

    cube = np.arange(5 * 2 * 3, dtype=np.uint16).reshape(5, 2, 3)
    path = tmp_path / "cube.h5"
    save_hdf5(path, cube, np.array([1000.0, 1100.0, 1200.0]),
              meta={"source_path": "/elsewhere/cube.eiff", "format": "eiff", "timestamp": None,
                    "device": {"serial": "A1"}, "labels": ["a", None]})

    data = load_hdf5(path, frames=slice(None, None, -2))
    np.testing.assert_array_equal(data.X, cube[::-2])
    assert data.meta["format"] == "hdf5"
    assert data.meta["source_path"] == str(path.resolve())
    assert data.meta["device"] == {"serial": "A1"}
    assert data.meta["labels"] == ["a", None]
    assert "timestamp" not in data.meta


def test_save_hdf5_leaves_an_existing_file_intact_on_failure(tmp_path):
    from enginir.io import load_hdf5, save_hdf5

    path = tmp_path / "cube.h5"
    save_hdf5(path, np.ones((2, 3)), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(TypeError):
        save_hdf5(path, np.zeros((2, 3)), np.array([1.0, 2.0, 3.0]), meta={"mixed": [1.0, None]})

    np.testing.assert_array_equal(load_hdf5(path).X, 1.0)
    assert [item.name for item in tmp_path.iterdir()] == ["cube.h5"]


def test_eiff_device_info_reads_nul_terminated_utf16_fields_at_fixed_offsets():
    from enginir.io.eiff_io import _parse_device_info

    payload = bytearray(600)
    payload[54:54 + 10] = "SN-42".encode("utf-16le")  # followed by NULs
    payload[120:120 + 24] = "AlphaVision\x00junk".encode("utf-16le")[:24]  # text after a NUL
    payload[460:460 + 6] = "EVK".encode("utf-16le")
    assert _parse_device_info(bytes(payload)) == {
        "serial": "SN-42", "camera_model": "AlphaVision", "manufacturer": "EVK"
    }
    assert _parse_device_info(bytes(100)) == {}  # short payload: absent fields are omitted


def test_csv_files_read_and_write_as_pandas_did(tmp_path):
    """load_csv and save_csv no longer use pandas (plan cold-start, phase 1); files and
    sample names stay as pandas wrote and read them: numbers in each dtype's shortest form,
    NaN as an empty cell, numeric ids normalised, missing cells NaN."""
    pd = pytest.importorskip("pandas")
    from enginir.io import load_csv, save_csv

    rng = np.random.default_rng(0)
    for X in (rng.normal(size=(3, 4)), rng.normal(size=(2, 4)).astype(np.float32),
              np.array([[3100, 128, 0, 7]], np.uint16), np.array([[np.nan, np.inf, -1e-12, 1]])):
        wavelengths = np.array([1000.0, 1000.5, 1001.25, 2500.0])
        names = [f"s,{index}" for index in range(len(X))]
        ours, theirs = tmp_path / "ours.csv", tmp_path / "theirs.csv"
        save_csv(ours, X, wavelengths, sample_names=names, columns={"note": ['q"'] * len(X)})
        table = pd.DataFrame(X, columns=[str(w) for w in wavelengths])
        table.insert(0, "note", ['q"'] * len(X))
        table.insert(0, "sample_id", names)
        table.to_csv(theirs, index=False)
        assert ours.read_bytes() == theirs.read_bytes(), X.dtype

    path = tmp_path / "odd.csv"
    path.write_text("\ufeffid,roi,1000, 1001 \n\n001,R1,1,NA\n7,,,2\n8,R3,3\n", encoding="utf-8")
    data = load_csv(path)
    table = pd.read_csv(path)
    assert data.meta["sample_names"] == [str(value) for value in table["id"]] == ["1", "7", "8"]
    assert data.meta["sample_columns"] == {"roi": [str(value) for value in table["roi"]]}
    np.testing.assert_array_equal(data.X, table.iloc[:, 2:].to_numpy(dtype=np.float64))


def test_csv_text_columns_round_trip_next_to_the_sample_id(tmp_path):
    from enginir.io import load_csv, save_csv

    X = np.arange(6.0).reshape(2, 3)
    path = tmp_path / "rois.csv"
    save_csv(path, X, np.array([1000.0, 1100.0, 1200.0]), sample_names=["id1", "id2"],
             columns={"roi_name": ["A1", "A1"], "data_file": ["a.h5", "b.h5"]})
    data = load_csv(path)
    np.testing.assert_array_equal(data.X, X)
    assert data.meta["sample_names"] == ["id1", "id2"]
    assert data.meta["sample_columns"] == {"roi_name": ["A1", "A1"],
                                           "data_file": ["a.h5", "b.h5"]}
    with pytest.raises(ValueError, match="non-numeric header"):
        save_csv(path, X, np.array([1000.0, 1100.0, 1200.0]), columns={"1300": ["x", "y"]})


def test_an_envi_header_is_read_without_its_pixels(tmp_path):
    # Model.predict and Project.add_dataset read the header of a new ENVI
    # cube; the pixels are streamed later, never loaded whole for the header.
    from enginir._workflow import read_header
    from enginir.io import envi_io

    cube = np.arange(3 * 4 * 5, dtype=np.uint16).reshape(3, 4, 5)
    envi_io.save_envi(str(tmp_path / "cube"), cube, np.linspace(1000, 1400, 5))
    header = read_header(str(tmp_path / "cube.hdr"))
    assert header.X.shape == (0, 4, 5) and header.X.dtype == np.uint16
    assert header.cube_shape == (3, 4, 5)
    assert np.allclose(header.wavelengths, np.linspace(1000, 1400, 5))
    flat = envi_io.load_envi(str(tmp_path / "cube.hdr"), flatten=True, header_only=True)
    assert flat.cube_shape == (12, 1, 5)


def test_a_wavenumber_axis_enters_a_project_in_nm(tmp_path):
    # A project's wavelengths are in nm: a JCAMP axis of 5000 .. 4000 cm-1 is
    # 2000 .. 2500 nm, in the file's band order (external review, 1.6.0).
    from enginir import Project
    from enginir.io import load_spectra
    from enginir.prediction import spectral_axis_in_nm
    from enginir.viewer._state import ViewerState

    x = np.linspace(5000.0, 4000.0, 11)
    path = tmp_path / "spectrum.jdx"
    path.write_text(_build_jcamp_xpluspy(x, np.linspace(0.1, 0.2, 11)), encoding="utf-8")
    assert load_spectra(str(path)).meta["x_units"] == "cm-1"

    project = Project.create(tmp_path / "project.h5")
    dataset = project.add_dataset(str(path))
    assert np.allclose(dataset.record.wavelengths, 1e7 / x, atol=1e-3)
    assert dataset.record.loader_metadata["x_units_in_file"] == "cm-1"
    assert Project.open(project.path).dataset(str(path)).record.cube_shape == (1, 1, 11)

    data = load_spectra(str(path))
    state = ViewerState(np.asarray(data.X)[:, None, :], data.wavelengths, data.meta)
    assert np.allclose(state.wavelengths, 1e7 / x, atol=1e-3)
    # Converting again changes nothing; micrometers become nm.
    axis, meta = spectral_axis_in_nm(state.wavelengths, state.meta)
    assert np.allclose(axis, state.wavelengths) and meta["x_units"] == "nm"
    assert np.allclose(spectral_axis_in_nm([1.0, 2.5], {"x_units": "um"})[0], [1000, 2500])


def test_hdf5_round_trip_and_metadata(tmp_path):
    from enginir.io import SpectralData, load_hdf5, save_hdf5

    X = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    wavelengths = np.linspace(900.0, 1200.0, 4)
    path = tmp_path / "spectra.h5"

    save_hdf5(str(path), X, wavelengths, meta={"instrument": "alpha", "ids": ["a", "b"]})
    data = load_hdf5(str(path))

    assert isinstance(data, SpectralData)
    np.testing.assert_allclose(data.X, X)
    np.testing.assert_allclose(data.wavelengths, wavelengths)
    assert data.meta["instrument"] == "alpha"
    assert list(data.meta["ids"]) == ["a", "b"]
    assert data.meta["hdf5_schema"] == "enginir_simple_spectral_hdf5"
    assert data.meta["hdf5_spectra_key"] == "spectra"
    assert data.meta["x_units"] == "nm"


def test_load_hdf5_supports_frame_slices_and_header_only(tmp_path):
    from enginir.io import load_hdf5, save_hdf5

    X = np.arange(60, dtype=np.uint16).reshape(5, 3, 4)
    wavelengths = np.linspace(900.0, 1200.0, 4)
    path = tmp_path / "chunkable.h5"

    save_hdf5(str(path), X, wavelengths)

    sliced = load_hdf5(str(path), frames=slice(1, 4))
    header = load_hdf5(str(path), frames=slice(1, 4), header_only=True)

    np.testing.assert_array_equal(sliced.X, X[1:4])
    assert header.X.shape == (0, 3, 4)
    assert header.meta["source_shape"] == (3, 3, 4)
    assert header.meta["frames_loaded"] == 0
    assert header.meta["frames_total"] == 5


def test_a_scan_is_read_in_blocks_of_whole_chunks_with_its_progress(tmp_path, monkeypatch):
    """h5py runs one call at a time per process: a scan read in one call kept every other
    h5py call (a save of the window) waiting for the whole read, 98 s on a network drive
    (plan network-speed, P1)."""
    import h5py

    from enginir.io import _blocks, load_hdf5, load_spectra

    cube = np.arange(20 * 4 * 5, dtype=np.uint16).reshape(20, 4, 5)
    path = tmp_path / "stream_hsi.h5"
    with h5py.File(path, "w") as f:  # a KestrelEye layout: 'data', chunks of 3 frames
        f.create_dataset("data", data=cube, chunks=(3, 4, 5))
    frame_bytes = 4 * 5 * 2
    monkeypatch.setattr(_blocks, "BLOCK_BYTES", 7 * frame_bytes)  # 7 frames: blocks of 6

    reads: list[int] = []
    real_getitem = h5py.Dataset.__getitem__

    def counting(self, key, *args, **kwargs):
        block = real_getitem(self, key, *args, **kwargs)
        if self.ndim == 3:
            reads.append(int(np.shape(block)[0]))
        return block

    monkeypatch.setattr(h5py.Dataset, "__getitem__", counting)
    for frames in (None, slice(1, 20, 2), slice(None, None, -2), slice(17, 3, -1)):
        reads.clear()
        expected = cube if frames is None else cube[frames]
        np.testing.assert_array_equal(load_hdf5(path, frames=frames).X, expected)
        assert len(reads) > 1 and max(reads) <= 6, (frames, reads)

    progress: list[tuple[int, int]] = []
    load_spectra(path, progress=lambda done, total: progress.append((done, total)))
    assert progress[-1] == (20, 20) and [done for done, _ in progress] == sorted(
        done for done, _ in progress)
    load_spectra(_csv_file(tmp_path), progress=lambda *_: pytest.fail("csv reports none"))


def _csv_file(tmp_path: Path) -> Path:
    path = tmp_path / "source.csv"
    path.write_text("sample,1000,1100\na,1.0,2.0\nb,3.0,4.0\n", encoding="utf-8")
    return path


def test_load_hdf5_supports_blosc_compressed_data_dataset(tmp_path):
    import h5py
    import hdf5plugin

    from enginir.io import load_spectra

    cube = np.arange(5 * 10 * 20, dtype=np.uint16).reshape(5, 10, 20)
    path = tmp_path / "kestreleye_like.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset(
            "data",
            data=cube,
            chunks=(1, 10, 20),
            **hdf5plugin.Blosc(),
        )

    data = load_spectra(str(path), frames=slice(1, 3))

    np.testing.assert_array_equal(data.X, cube[1:3])
    np.testing.assert_array_equal(data.wavelengths, np.arange(20, dtype=float))
    assert data.meta["hdf5_schema"] == "kestreleye_raw_hdf5"
    assert data.meta["hdf5_spectra_key"] == "data"
    assert data.meta["x_units"] == "band_index"


def test_load_eiff_supports_header_only_and_full_cube(synthetic_eiff):
    from enginir.io.eiff_io import load_eiff

    path, frames, wavelengths = synthetic_eiff
    header_only = load_eiff(path, header_only=True)
    full = load_eiff(path)

    assert header_only.X.shape == (0, 4, 8)
    assert header_only.meta["count"] == 3
    assert header_only.meta["source_shape"] == (3, 4, 8)
    np.testing.assert_allclose(header_only.wavelengths, wavelengths, atol=0.03)
    np.testing.assert_array_equal(full.X[0], frames[0])


def test_load_spc_reads_multi_spectrum_payload(synthetic_spc):
    from enginir.io.spc_io import load_spc

    path, wavelengths, spectra = synthetic_spc
    data = load_spc(path)

    np.testing.assert_allclose(data.X, spectra, atol=1e-6)
    np.testing.assert_allclose(data.wavelengths, wavelengths, atol=0.01)
    assert data.meta["n_spectra"] == 2


def test_load_spa_reads_values_wavelengths_and_metadata(synthetic_spa):
    from enginir.io.spa_io import load_spa

    path, x_first, x_last, y = synthetic_spa
    data = load_spa(str(path))

    assert data.X.shape == (1, y.shape[0])
    assert data.wavelengths[0] == pytest.approx(x_first, rel=1e-4)
    assert data.wavelengths[-1] == pytest.approx(x_last, rel=1e-4)
    np.testing.assert_allclose(data.X[0], y, atol=1e-6)
    assert data.meta["title"] == "NIR Test"
    assert data.meta["date"].startswith("2025-12-28")
    assert data.meta["data_type"] == "absorbance" and data.meta["x_units"] == "cm-1"


def test_load_spa_keeps_a_raman_shift_and_refuses_what_it_cannot_read(tmp_path):
    """A Raman shift is relative to the laser line: kept, never converted to nm. A file
    without the directory's header or data, or cut short, is refused saying why."""
    from enginir.io.spa_io import SPAError, load_spa
    from enginir.prediction import spectral_axis_in_nm

    y = np.linspace(0.0, 1.0, 50).astype(np.float32)
    raman = tmp_path / "raman.spa"
    raman.write_bytes(_build_spa_file(50, 500.0, 1500.0, y, data_type_code=31, x_unit_code=32))
    data = load_spa(str(raman))
    assert data.meta["x_units"] == "raman_shift" and data.meta["data_type"] == "raman_intensity"
    np.testing.assert_allclose(spectral_axis_in_nm(data.wavelengths, data.meta)[0],
                               data.wavelengths)

    no_directory = tmp_path / "old.spa"
    no_directory.write_bytes(bytes(600) + y.tobytes())
    with pytest.raises(SPAError, match="no spectrum header .* and no intensities"):
        load_spa(str(no_directory))
    cut = tmp_path / "cut.spa"
    cut.write_bytes(_build_spa_file(50, 4000.0, 400.0, y)[:-40])
    with pytest.raises(SPAError, match="truncated: 50 points need 200 bytes"):
        load_spa(str(cut))


def test_load_jcamp_reads_xy_variants_multiblock_and_yfactor(tmp_path):
    from enginir.io.jcamp_io import load_jcamp

    x = np.linspace(4000, 400, 40)
    y1 = np.linspace(0.1, 0.9, 40)
    y2 = np.linspace(0.9, 0.1, 40)
    compound = (
        _build_jcamp_xpluspy(x, y1, title="Block 1")
        + "\n"
        + _build_jcamp_xpluspy(x, y2, title="Block 2")
    )
    compound_path = tmp_path / "compound.dx"
    compound_path.write_text(compound, encoding="latin-1")
    compound_data = load_jcamp(str(compound_path))

    assert compound_data.X.shape == (2, 40)
    np.testing.assert_allclose(compound_data.X[0], y1, atol=1e-5)
    np.testing.assert_allclose(compound_data.X[1], y2, atol=1e-5)

    xyxy_path = tmp_path / "xyxy.jdx"
    xyxy_path.write_text(
        _build_jcamp_xyxy(np.linspace(1000, 2500, 20), np.linspace(0.2, 0.8, 20)),
        encoding="latin-1",
    )
    xyxy_data = load_jcamp(str(xyxy_path))
    assert xyxy_data.X.shape == (1, 20)

    yfactor_path = tmp_path / "yfactor.dx"
    yfactor_path.write_text(_build_jcamp_xpluspy(x, y1, yfactor=0.001), encoding="latin-1")
    yfactor_data = load_jcamp(str(yfactor_path))
    np.testing.assert_allclose(yfactor_data.X[0], y1, atol=1e-5)


def test_roi_storage_rejects_integers_outside_uint16():
    from enginir.io.project_store import as_roi_storage_array

    assert as_roi_storage_array(np.array([[0, 65535]], dtype=np.int32)).dtype == np.uint16
    with pytest.raises(ValueError, match="fit into uint16"):
        as_roi_storage_array(np.array([[1, 70000]], dtype=np.int32))
    # Not raw counts, whatever they are: say so, and what to do.
    with pytest.raises(ValueError, match=r"from -35 to 9800\), so they are not raw counts"):
        as_roi_storage_array(np.array([[-35, 9800]], dtype=np.int16))


def test_an_envi_file_without_wavelengths_has_band_numbers_like_an_hdf5_file(tmp_path):
    """The reader, the registered dataset and the unchanged file agree: band numbers."""
    from enginir import Project
    from enginir._workflow import _header_mismatch, read_header
    from enginir.io.envi_io import load_envi

    hdr, _img = _write_envi_pair(tmp_path, np.full((3, 2, 5), 1000, np.uint16))
    data = load_envi(hdr)
    np.testing.assert_array_equal(data.wavelengths, np.arange(5))
    assert data.meta["x_units"] == "band_index"
    np.testing.assert_array_equal(read_header(hdr).wavelengths, np.arange(5))
    project = Project.create(tmp_path / "p.h5")
    dataset = project.add_dataset(hdr)
    np.testing.assert_array_equal(dataset.record.wavelengths, np.arange(5))
    assert _header_mismatch(dataset.record, hdr) is None, "the unchanged file is its dataset"


@pytest.mark.parametrize(("text", "wavelengths", "spectra"), [
    ("id;1000,5;1002,5;1004,5\na;0,42;0,41;0,40\n", [1000.5, 1002.5, 1004.5], [.42, .41, .40]),
    ("id;1000.5;1002.5\na;0.4;0.5\n", [1000.5, 1002.5], [.4, .5]),
    ("id\t1000,5\t1002,5\na\t0,4\t0,5\n", [1000.5, 1002.5], [.4, .5]),
    ("id;1000;1002\na;0,4;0,5\n", [1000, 1002], [.4, .5]),
    ("id;1000,5\na;0,42\n", [1000.5], [.42]),
    ('id,"1000,5","1002,5"\na,"0,4","0,5"\n', [1000.5, 1002.5], [.4, .5]),
    ('"name; lot",1000,1002\na,1,2\n', [1000, 1002], [1, 2]),
])
def test_csv_separator_and_decimal_mark_are_found(tmp_path, text, wavelengths, spectra):
    """Up to 1.9.6 the first file loaded without a word as one band at 5 nm with value 40."""
    from enginir.io import load_csv

    path = tmp_path / "table.csv"
    path.write_text(text, encoding="utf-8")
    X, axis, meta = load_csv(path)
    np.testing.assert_allclose(axis, wavelengths)
    np.testing.assert_allclose(X, [spectra])
    assert load_csv(path, delimiter=meta["delimiter"], decimal=meta["decimal"]).X.shape == X.shape


def test_csv_that_reads_as_no_table_is_refused_with_the_reason(tmp_path):
    from enginir.io import load_csv
    from tests._scans import warnings_during

    path = tmp_path / "table.csv"
    path.write_text("id;1.000,5;1.002,5\na;0,4;0,5\n", encoding="utf-8")  # thousands
    with pytest.raises(ValueError, match="no column header reads as a wavelength.*1.000,5"):
        load_csv(path)
    path.write_text("id;1000;1002\na;0,4;1.234\n", encoding="utf-8")  # 1.234 or 1234?
    with pytest.raises(ValueError, match="non-numeric spectral values"):
        load_csv(path, decimal=",")
    path.write_text("id,1000,1002,API\na,1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'API'.*before the first wavelength"):
        load_csv(path)
    with pytest.raises(ValueError, match="decimal must be"):
        load_csv(path, decimal=";")
    path.write_bytes("Prüfling;1000,5\nä;0,4\n".encode("cp1252"))  # Excel on Windows
    data, logged = warnings_during(lambda: load_csv(path))
    assert data.meta["sample_names"] == ["ä"] and any("Windows-1252" in line for line in logged)


@pytest.mark.parametrize("suffix", [".bil", ".bsq", ".bip"])
def test_envi_data_files_open_by_every_extension(tmp_path, suffix):
    hdr, img = _write_envi_pair(tmp_path, np.arange(24, dtype=np.uint16).reshape(2, 3, 4))
    path = Path(img).rename(tmp_path / f"cube{suffix}")
    from enginir.io import file_format, load_spectra

    np.testing.assert_array_equal(load_spectra(path).X, load_spectra(hdr).X)
    assert file_format(path) == "envi"


def test_envi_scale_factor_gives_levels_and_leaves_the_pixels(tmp_path):
    from enginir.io import load_envi, save_envi
    from tests._scans import warnings_during

    cube = np.arange(24, dtype=np.int16).reshape(2, 3, 4)

    def levels(factor, pixels=cube, **kwargs):
        save_envi(tmp_path / "c", pixels, np.arange(4.0), {"reflectance scale factor": factor})
        data = load_envi(tmp_path / "c.hdr", **kwargs)
        if not kwargs:
            np.testing.assert_array_equal(data.X, pixels)
        return data.meta.get("black_level"), data.meta.get("white_level")

    assert levels("10000") == levels("10000.0", header_only=True) == (0.0, 10000.0)
    assert levels("1") == levels("100", cube.astype(np.float32)) == (None, None)
    for wrong in ("0", "-5", "none"):
        found, logged = warnings_during(lambda wrong=wrong: levels(wrong))
        assert found == (None, None) and any("not a positive number" in line for line in logged)


@pytest.mark.parametrize(("x_units", "in_envi"), [
    ("nm", "nm"), ("cm-1", "cm-1"), ("raman_shift", "unknown"), ("unknown", "unknown")])
def test_a_saved_axis_keeps_its_unit(tmp_path, x_units, in_envi):
    """Before 1.9.7 every saved axis read back as nm: 10000 cm-1 became 10000 nm."""
    from enginir.io import load_spectra, save_csv, save_envi, save_hdf5

    axis = np.linspace(10000.0, 4000.0, 6)
    X = np.arange(1, 25, dtype=np.uint16).reshape(4, 6)
    save_hdf5(tmp_path / "a.h5", X, axis, {"x_units": x_units})
    save_envi(tmp_path / "a", X, axis, {"x_units": x_units})
    save_csv(tmp_path / "names.csv", X, axis, list("abcd"), {"site": list("wxyz")},
             x_units=x_units)
    save_csv(tmp_path / "plain.csv", X, axis, x_units=x_units)
    for name, expected in (("a.h5", x_units), ("a.hdr", in_envi), ("names.csv", x_units),
                           ("plain.csv", x_units)):
        data = load_spectra(tmp_path / name)
        assert data.meta["x_units"] == expected, name
        np.testing.assert_allclose(data.wavelengths, axis)
        np.testing.assert_array_equal(np.asarray(data.X).reshape(4, 6), X)
    named, plain = (load_spectra(tmp_path / f"{name}.csv").meta for name in ("names", "plain"))
    assert named["sample_names"] == list("abcd")
    assert named["sample_columns"] == {"site": list("wxyz")}, "the unit is no sample column"
    assert plain["sample_names"] == ["0", "1", "2", "3"] and not plain["sample_columns"]


def test_the_unit_column_of_a_csv_file_is_checked(tmp_path):
    from enginir.io import load_csv, save_csv

    path = tmp_path / "mixed.csv"
    path.write_text("sample_id,x_units,5000,4000\na,cm-1,1,2\nb,nm,3,4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="more than one unit: cm-1, nm"):
        load_csv(path)
    assert load_csv(path, x_units="cm-1").meta["x_units"] == "cm-1", "a given unit decides"
    with pytest.raises(ValueError, match="x_units="):
        save_csv(path, np.ones((1, 2)), np.array([1.0, 2.0]), columns={"x_units": ["cm-1"]})


def test_an_older_hdf5_file_with_a_unit_in_its_metadata_only_warns(tmp_path):
    """The unit may be that of the data before their axis was converted: it is not trusted."""
    import h5py

    from enginir.io import load_hdf5, save_hdf5
    from tests._scans import warnings_during

    path = tmp_path / "old.h5"
    save_hdf5(path, np.ones((2, 3)), np.array([5000.0, 4500.0, 4000.0]), {"x_units": "cm-1"})
    with h5py.File(path, "r+") as file:
        del file["wavelengths"].attrs["x_units"]  # as engiNIR before 1.9.7 wrote it
    data, logged = warnings_during(lambda: load_hdf5(path))
    assert data.meta["x_units"] == "nm"
    assert any("read as nm" in line and "cm-1" in line for line in logged)


def test_an_envi_dataset_registered_with_its_wavenumbers_keeps_them(tmp_path):
    """Added before 1.9.7, when Wavenumber was no known unit: still the same file, shown on
    its stored axis; a newly added file is stored in nm."""
    from dataclasses import replace

    from enginir import Project
    from enginir._workflow import _header_mismatch, file_wavelengths
    from enginir.io import load_spectra
    from enginir.prediction import spectral_axis_in_nm
    from enginir.viewer._viewer import _shown_axis

    numbers = np.array([10000.0, 9090.9, 8333.3, 7692.3])
    hdr = _write_envi_raw(tmp_path, np.ones(24, "<u2").tobytes(),
                          wavelength="{" + ", ".join(map(str, numbers)) + "}",
                          **{"wavelength units": "Wavenumber"})
    new = Project.create(tmp_path / "p.h5").add_dataset(hdr).record
    np.testing.assert_allclose(new.wavelengths, 1e7 / numbers, rtol=1e-6)
    assert _header_mismatch(new, str(hdr)) is None

    old = replace(new, wavelengths=numbers.astype(np.float32), loader_metadata={
        **{key: value for key, value in new.loader_metadata.items() if key != "x_units_in_file"},
        "x_units": "unknown"})
    assert _header_mismatch(old, str(hdr)) is None
    data = load_spectra(hdr)
    in_nm = spectral_axis_in_nm(data.wavelengths, data.meta)[0].astype(np.float32)
    np.testing.assert_array_equal(file_wavelengths(old), in_nm)
    axis, meta = spectral_axis_in_nm(*_shown_axis(old, data))
    np.testing.assert_array_equal(axis, old.wavelengths)
    assert meta["x_units"] == "unknown"
