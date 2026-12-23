"""O-PLS, PCA and PLS-DA as models of a project (sample-set-model-run contract §7 to §9)."""

from __future__ import annotations

import numpy as np
import pytest

from enginir import PreprocessingRecipe, Project
from enginir.io import save_hdf5
from enginir.models import OPLSRegression, PLSRegression

AXIS = np.linspace(1000, 1580, 30)


def test_o_pls_is_the_published_algorithm_and_predicts_as_pls():
    rng = np.random.default_rng(1)
    latent = rng.normal(size=(200, 5))
    X = latent @ rng.normal(size=(5, 40)) + 0.05 * rng.normal(size=(200, 40))
    y = latent[:, 0] + 0.4 * latent[:, 1] + 0.05 * rng.normal(size=200)
    ours, pls = OPLSRegression(4).fit(X, y), PLSRegression(4).fit(X, y)
    np.testing.assert_allclose(ours.predict(X), pls.predict(X), atol=1e-10)

    # Trygg and Wold (2002) on the rows, with the sign of our first weight.
    residual = X - X.mean(axis=0)
    w = residual.T @ (y - y.mean())
    w *= np.sign(w[np.abs(w).argmax()]) / np.linalg.norm(w)
    for a in range(1, 4):
        t = residual @ w
        p = residual.T @ t / (t @ t)
        w_orth = p - (w @ p) * w
        w_orth /= np.linalg.norm(w_orth)
        t_orth = residual @ w_orth
        p_orth = residual.T @ t_orth / (t_orth @ t_orth)
        residual = residual - np.outer(t_orth, p_orth)
        np.testing.assert_allclose(ours.x_scores_[:, a], t_orth, atol=1e-9)
        np.testing.assert_allclose(ours.x_loadings_[:, a], p_orth, atol=1e-10)
        assert abs(np.corrcoef(t_orth, y)[0, 1]) < 1e-9
    np.testing.assert_allclose(ours.x_scores_[:, 0], residual @ w, atol=1e-9)

    def t2(model):
        return (model.transform(X) ** 2 / model.x_score_ss_).sum(axis=1)

    np.testing.assert_allclose(t2(ours), t2(pls), rtol=1e-9)
    assert np.mean(ours.vip_scores() ** 2) == pytest.approx(1.0)
    np.testing.assert_allclose(2 * ours.vip_scores() ** 2,
                               ours.vip_predictive() ** 2 + ours.vip_orthogonal() ** 2)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """18 tablets of three suppliers (a peak of their own each) with an API content, then one
    of a supplier nobody knows, a prediction ROI."""
    rng = np.random.default_rng(8)
    folder = tmp_path_factory.mktemp("models")
    peaks = [np.exp(-((np.arange(30) - center) / 2.5) ** 2) for center in (5, 12, 19, 26)]
    api = np.append(rng.uniform(1, 5, 18), 3.0)
    supplier = np.append(np.tile([0, 1, 2], 6), 3)
    absorbance = (0.5 + 0.03 * np.outer(api, peaks[3])
                  + 0.04 * np.array([peaks[s] if s < 3 else -3 * peaks[0] for s in supplier]))
    cube = np.repeat(absorbance, 3, axis=0)[:, None, :].repeat(5, axis=1)
    counts = 128 + 2972 * 10 ** -(cube + rng.normal(0, 1e-3, cube.shape))
    save_hdf5(str(folder / "scan.h5"), counts.round().astype(np.uint16), AXIS)
    project = Project.create(folder / "p.h5")
    project.add_target("API", unit="%")
    project.add_target("Supplier", classes=["A", "B"])
    project.add_class("Supplier", "C")
    scan = project.add_dataset(folder / "scan.h5")
    for index in range(19):
        scan.add_roi(f"T{index}", frames=(3 * index, 3 * index + 2), rows=(0, 4),
                     values={"API": float(api[index]),
                             **({"Supplier": "ABC"[supplier[index]]} if index < 18 else {})},
                     job="calibration" if index < 18 else "prediction")
    return project


def test_o_pls_as_a_project_model_equals_pls_in_all_that_predicts(project):
    recipe = PreprocessingRecipe(snv=True)
    opls = project.fit("API", model="O-PLS", recipe=recipe, n_components=4)
    pls = project.fit("API", model="PLS", recipe=recipe, n_components=4)
    assert opls.name == "O-PLS 1 + 3 LV, SNV"
    for key in ("rmsecv", "r2", "rmsee", "bias"):
        assert opls.metrics[key] == pytest.approx(pls.metrics[key], rel=1e-9), key
    ours, theirs = opls.diagnostics, pls.diagnostics
    np.testing.assert_allclose(ours["t2"], theirs["t2"], rtol=1e-4)
    np.testing.assert_allclose(ours["dmodx"], theirs["dmodx"], rtol=1e-4)
    scores = ours["roi_scores"]
    content = [project.workspace.target_assignments[(roi_id, project.target("API").target_id)]
               .value for roi_id in project.workspace.sample_sets[
                   opls.record.sample_set_id].roi_ids]
    assert abs(np.corrcoef(scores[:, 0], content)[0, 1]) > 0.95
    assert np.abs(np.corrcoef(scores[:, 1:].T, content)[-1, :-1]).max() < 0.05
    path = next(iter(project.datasets))
    np.testing.assert_allclose(opls.predict(path).map, pls.predict(path).map, rtol=1e-5)
    assert opls.refit().metrics["rmsecv"] == pytest.approx(opls.metrics["rmsecv"], rel=1e-9)


@pytest.mark.parametrize("recipe", [PreprocessingRecipe(), PreprocessingRecipe(msc=True)],
                         ids=["raw", "msc"])
def test_a_pca_is_that_of_scikit_learn_and_maps_its_scores(project, recipe):
    from sklearn.decomposition import PCA

    model = project.fit(recipe=recipe, n_components=3)
    assert model.record.model_type == "PCA" and model.target.name == "Scores"
    assert model.verdict() is None and model.calibration_range is None
    rois = [project.workspace.rois[i] for i in project.workspace.sample_sets[
        model.record.sample_set_id].roi_ids]
    assert len(rois) == 18, "every calibration ROI, whatever its values"
    X = np.concatenate([pixels.X for pixels in model._model_pixels(rois, {})]).astype(float)
    reference = PCA(3, svd_solver="full").fit(X)
    assert model.metrics["r2x"] == pytest.approx(reference.explained_variance_ratio_.sum(),
                                                 rel=1e-5)
    signs = np.sign((model.diagnostics["loadings_"] * reference.components_.T).sum(axis=0))
    np.testing.assert_allclose(model.diagnostics["scores_"] * signs, reference.transform(X),
                               atol=2e-5)
    predicted = model.predict(next(iter(project.datasets)))
    assert predicted.map.shape == (57, 5, 3)
    np.testing.assert_allclose(predicted.map[:54].reshape(-1, 3), model.diagnostics["scores_"],
                               atol=2e-4)
    if not recipe.msc:  # MSC spreads the odd peak over all bands
        assert predicted.dmodx_map[54:].min() > 2 * np.median(predicted.dmodx_map[:54])
    assert Project.open(project.path).workspace.model_runs[model.id].model_type == "PCA"
    assert model.refit().metrics["r2x"] == pytest.approx(model.metrics["r2x"], rel=1e-9)
    assert "model.validation" not in "".join(check.check_id for check in model.checks())


def test_pca_takes_the_components_that_explain_something(project):
    auto = project.fit(n_components="auto")
    gains = np.diff(np.concatenate([[0], auto.component_curve["r2x_cum"]]))
    assert auto.record.hyperparameters["n_components"] == int(np.argmin(gains >= 0.01))


@pytest.mark.parametrize("recipe", [PreprocessingRecipe(), PreprocessingRecipe(msc=True)],
                         ids=["raw", "msc"])
def test_pls_da_tells_the_suppliers_apart_and_gives_no_class_outside_the_model(project, recipe):
    assert project.fit("Supplier", recipe=recipe).record.hyperparameters["n_components"] == 2
    model = project.fit("Supplier", recipe=recipe, n_components=4)
    assert model.record.model_type == "PLS-DA" and model.classes == ("A", "B", "C")
    report = model.class_report()
    assert report.table.tolist() == (6 * np.eye(3, dtype=int)).tolist()
    assert report.balanced_accuracy == 1 and set(report.specificity) == {1.0}
    verdict = model.verdict()
    assert verdict is not None and "Balanced accuracy 100 %" in verdict.summary
    predicted = model.predict(next(iter(project.datasets)))
    classes = predicted.class_map()
    assert (classes[:3] == 0).mean() > 0.8 and (classes[3:6] == 1).mean() > 0.8
    assert (classes[54:] == -1).all(), "the unknown supplier lies outside the model"
    (tablet,) = model.predict_rois().rois
    assert tablet.assigned_class is None and tablet.share_outside == 1.0
    known = model.predict_rois(["T1"]).rois[0]
    assert known.assigned_class == "B" and known.reference_class == "B"
    assert model.refit().metrics["n_wrong_rois"] == 0


def test_the_confusion_table_counts_rois(project):
    from enginir.modeling import class_report

    report = class_report(["a", "b", "c"], np.array([0, 0, 0, 1, 1, 2]),
                          np.array([0, 0, 1, 1, 0, 2]))
    assert report.table.tolist() == [[2, 1, 0], [1, 1, 0], [0, 0, 1]]
    np.testing.assert_allclose(report.sensitivity, [2 / 3, 1 / 2, 1])
    np.testing.assert_allclose(report.specificity, [2 / 3, 3 / 4, 1])
    assert report.accuracy == pytest.approx(4 / 6)
    assert report.balanced_accuracy == pytest.approx((2 / 3 + 1 / 2 + 1) / 3)


def test_a_model_type_must_fit_its_target(project):
    for arguments, message in ((dict(target="Supplier", model="PLS"), "has classes: fit PLS-DA"),
                               (dict(target="API", model="PLS-DA"), "has numbers"),
                               (dict(target="API", model="PCA"), "has numbers"),
                               (dict(model="PLS"), "needs a target"),
                               (dict(target="API", model="SIMCA"), "Unknown model type")):
        with pytest.raises(ValueError, match=message):
            project.fit(**arguments)
    with pytest.raises(ValueError, match="no class 'D'"):
        project.set_value("T0", "Supplier", "D")
    with pytest.raises(ValueError, match="are numbers"):
        project.set_value("T0", "API", "A")


# -- Evidence: permutation test, CV-ANOVA, jack-knife (contract §10) ------------------------


@pytest.mark.parametrize("recipe", [PreprocessingRecipe(snv=True), PreprocessingRecipe(msc=True)],
                         ids=["snv", "msc"])
def test_a_permutation_refits_every_fold_as_a_fit_of_the_exchanged_values_would(project, recipe):
    from enginir.modeling import _evidence

    model = project.fit("API", recipe=recipe, n_components=2)
    inputs = _evidence._inputs(**model._evidence_inputs())
    r2, q2 = _evidence._r2_q2(inputs, inputs.values)
    assert q2 == pytest.approx(model.metrics["r2"], abs=1e-5), "the real values: the model's Q²"
    rng = np.random.default_rng(3)
    exchanged = inputs.values[rng.permutation(len(inputs.values))]
    ids = project.workspace.sample_sets[model.record.sample_set_id].roi_ids
    target = project.add_target(f"exchanged {recipe.msc}", unit="%")
    for roi_id, value in zip(ids, exchanged[:, 0], strict=True):
        project.set_value(project.roi(roi_id=roi_id), target, float(value))
    refitted = project.fit(target, recipe=recipe, n_components=2)
    found = _evidence._r2_q2(inputs, exchanged)
    assert found[1] == pytest.approx(refitted.metrics["r2"], abs=1e-5)
    assert found[0] == pytest.approx(refitted.component_curve["r2y_cum_roi"][1], abs=1e-5)
    assert r2 > 0.8


def test_chance_is_told_from_a_real_relation(project):
    real = project.fit("API", recipe=PreprocessingRecipe(snv=True), n_components=3)
    found = real.permutation_test(40, seed=1)
    assert found.p == pytest.approx(1 / 41) and found.q2 > found.permuted_q2.max()
    assert found.q2_intercept < 0.05
    again = real.permutation_test(40, seed=1)
    np.testing.assert_array_equal(found.permuted_q2, again.permuted_q2)
    assert real.cv_anova().p < 0.01
    noise = project.fit("exchanged False", recipe=PreprocessingRecipe(snv=True), n_components=2)
    assert noise.permutation_test(40).p > 0.05
    assert not noise.cv_anova().p < 0.05
    supplier = project.fit("Supplier").permutation_test(20)
    assert supplier.p == pytest.approx(1 / 21)


def test_cv_anova_counts_samples_with_two_degrees_of_freedom_per_component():
    from scipy.stats import f

    from enginir.modeling._evidence import cv_anova

    y = np.repeat(np.arange(1.0, 11.0), 2)
    predicted = y + np.tile([0.3, -0.1], 10) + np.repeat(np.tile([0.2, -0.2], 5), 2)
    found = cv_anova(y, predicted, np.repeat(np.arange(10), 2), 2)
    residual = np.tile([0.3, -0.1], 5)  # the means of the pairs
    press, total = float((residual ** 2).sum()), 82.5
    assert (found.n_samples, found.df_regression, found.df_residual) == (10, 4, 5)
    assert found.ss_residual == pytest.approx(press) and found.ss_total == pytest.approx(total)
    expected = (total - press) / 4 / (press / 5)
    assert found.f == pytest.approx(expected) and found.p == pytest.approx(f.sf(expected, 4, 5))


@pytest.mark.parametrize("kind", ["PLS", "O-PLS", "PCR"])
def test_the_jack_knife_is_that_of_the_models_without_each_fold(project, kind):
    model = project.fit("API", model=kind, recipe=PreprocessingRecipe(snv=True), n_components=2,
                        cv="logo")
    found = model.jack_knife()
    ws = project.workspace
    ids = ws.sample_sets[model.record.sample_set_id].roi_ids
    rows = [pixels.X for pixels in model._model_pixels([ws.rois[i] for i in ids], {})]
    y = model._stored_cv_outputs()["y_true_roi"]
    coefs = []
    for left_out in range(len(rows)):
        kept = [i for i in range(len(rows)) if i != left_out]
        X = np.concatenate([rows[i] for i in kept]).astype(float)
        Y = np.repeat(np.asarray(y, float)[kept], len(rows[0]))
        from enginir.models import PCR
        fold = (PCR if kind == "PCR" else PLSRegression)(n_components=2).fit(X, Y)
        coefs.append(fold.coef_ / Y.std(ddof=1))
    coefs = np.stack(coefs)
    expected = np.sqrt(17 / 18 * ((coefs - coefs.mean(axis=0)) ** 2).sum(axis=0))
    np.testing.assert_allclose(found.coef_se, expected, rtol=1e-3)
    assert found.n_folds == 18 and (found.vip is None) == (kind == "PCR")
    peak = np.abs(found.coef_cs).argmax()
    if kind != "PCR":  # two principal components follow the suppliers, not the API
        assert found.coef_half[peak] < abs(found.coef_cs[peak]), "the API band is proven"
