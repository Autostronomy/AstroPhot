"""Every PSF model type: initialize, sample, jacobian and fit.

One parametrized test builds each model type listed by
`ap.models.PSFModel.List_Models` (astrophot/models/*psf*.py, airy.py) on the
same mock PSF image.
"""

import astrophot as ap
import numpy as np
import pytest


@pytest.mark.parametrize("model_type", ap.models.PSFModel.List_Models(usable=True, types=True))
def test_all_psfmodel_sample(model_type, psf_target):
    if model_type == "airy psf model" and ap.backend.backend == "jax":
        pytest.skip("Skipping airy psf model, JAX can't use airy.")
    if any(t in model_type for t in ["warp", "fourier"]) and not "gaussian" in model_type:
        pytest.skip("Skipping warp and fourier psf models, which are slow")

    MODEL = ap.Model(
        name="test_model",
        model_type=model_type,
        target=psf_target,
    )
    MODEL.initialize()
    for p in MODEL.all_params:
        if p.units == "pix" and not p.name == "center":
            p.to_dynamic(p.value + 0.5)
    print(MODEL)
    for P in MODEL.dynamic_params:
        assert P.value is not None, (
            f"Model type {model_type} parameter {P} should not be None after initialization",
        )
    img = MODEL()

    assert ap.backend.all(
        ap.backend.isfinite(img.data)
    ), "Model should evaluate a real number for the full image"

    if model_type == "pixelated psf model":
        psf = ap.utils.initialize.gaussian_psf(3 * 0.8, 25, 0.8)
        MODEL.pixels = psf / np.sum(psf)

    assert ap.backend.all(
        ap.backend.isfinite(MODEL.jacobian().data)
    ), "Model should evaluate a real number for the jacobian"

    res = ap.fit.LM(MODEL, max_iter=3).fit()

    if model_type == "airy psf model":
        return  # Airy gradients dont work, so just run the code to make sure no crashes
    assert len(res.loss_history) >= 2, "Optimizer must be able to find steps to improve the model"

    if res.message == "success" or model_type in ["nuker psf model"]:
        # Be less strict if fit succeeded quickly
        assert res.loss_history[-1] < res.loss_history[0], (
            f"Model {model_type} should fit to the target image, but did not. "
            f"Initial loss: {res.loss_history[0]}, Final loss: {res.loss_history[-1]}"
        )
    else:
        assert ((res.loss_history[0] - 1) > (2 * (res.loss_history[-1] - 1))) or (
            res.loss_history[-1] < 1.0
        ), (
            f"Model {model_type} should fit to the target image, but did not. "
            f"Initial loss: {res.loss_history[0]}, Final loss: {res.loss_history[-1]}"
        )


@pytest.mark.parametrize("model_type", ["pixelated psf model", "basis psf model"])
@pytest.mark.parametrize("sampling_mode", ["midpoint", "simpsons", "upsample:3"])
def test_image_psf_grid_sampling(model_type, sampling_mode):
    """PSF models that interpolate an image sample it with one matrix per axis
    when the sample points are a grid. That gives the image of point by point
    interpolation."""
    rng = np.random.default_rng(3)
    target = ap.PSFImage(data=np.zeros((15, 17)), upsample=3)
    if model_type == "basis psf model":
        kwargs = {"basis": rng.uniform(0.5, 1.5, (3, 21, 19)), "weights": (1.0, 0.4, -0.2)}
    else:
        kwargs = {"pixels": rng.uniform(0.5, 1.5, (21, 19))}
    model = ap.Model(
        name="psf",
        model_type=model_type,
        target=target,
        sampling_mode=sampling_mode,
        integrate_mode="none",
        **kwargs,
    )
    model.initialize()
    assert model._on_grid(ap.backend.zeros((2, 2)))
    image = ap.backend.to_numpy(model().data)

    model._weight_integrator = None  # the same model sampled point by point
    by_points = ap.backend.to_numpy(model().data)
    assert image.shape == by_points.shape
    assert np.all(np.isfinite(image))
    assert np.allclose(image, by_points, rtol=1e-10, atol=1e-12 * image.max())
