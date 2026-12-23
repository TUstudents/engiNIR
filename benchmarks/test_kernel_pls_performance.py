"""Timing benchmark of a fit on statistics (the kernel PLS engine).

Skipped unless ``ENGINIR_PERF=1``; run it with output shown::

    ENGINIR_PERF=1 QT_QPA_PLATFORM=offscreen uv run pytest benchmarks/test_kernel_pls_performance.py -s

24 ROIs of up to 4800 pixels (40 bands, 7 folds): the fit takes seconds, not minutes.
"""

from __future__ import annotations

import os
import time
import tracemalloc

import pytest

from enginir import PreprocessingRecipe
from enginir.modeling import fit_model
from tests._scans import kernel_project

pytestmark = pytest.mark.skipif(os.environ.get("ENGINIR_PERF") != "1",
                                reason="timing benchmark; set ENGINIR_PERF=1")


def test_a_fit_on_statistics_is_fast(tmp_path):
    project = kernel_project(tmp_path, n_rois=12, frames=(780, 820), seed=4)
    start = time.perf_counter()
    model = project.fit("API", recipe=PreprocessingRecipe(snv=True), n_components="auto")
    seconds = time.perf_counter() - start
    print(f"fit on statistics: {seconds:.1f} s")
    assert model.metrics["n_pixels"] > 100_000
    assert seconds < 30, f"{seconds:.1f} s"


def test_peak_memory_of_full_and_sampled_fits(tmp_path):
    """Track Python and NumPy allocations during fitting, excluding setup and storage."""
    project = kernel_project(tmp_path, n_rois=12, frames=(3200, 3240), seed=4)
    run = project.fit("API", recipe=PreprocessingRecipe(snv=True), n_components=3).record
    workspace = project.workspace

    def peak(per_roi):
        spec = None if per_roi is None else {"pixels": {"per_roi": per_roi, "seed": 2}}
        tracemalloc.start()
        try:
            result = fit_model(
                project_path=project.path, calibration_set=workspace.calibration_sets[run.calibration_set_id],
                datasets=workspace.datasets, reference_corrections=workspace.reference_corrections,
                rois=workspace.rois, target_assignments=workspace.target_assignments,
                recipes=workspace.recipes, input_contracts=workspace.input_contracts,
                input_contract_id=run.input_contract_id, model_type="PLS",
                hyperparameters={"n_components": 3}, fit_spec=spec,
            )
            size = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        print(f"{result.pixel_y_true.size:,} pixels, peak allocation {size / 1024**2:.2f} MiB")
        return size

    full = peak(None)
    sampled = peak(50)
    # Stacking every raw spectrum would cost over 35 MiB even for the 1200-pixel fit.
    assert sampled < full / 4
