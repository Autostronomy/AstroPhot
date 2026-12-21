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
@pytest.mark.parametrize("interpolation", ["bilinear", "bicubic", "lanczos:3"])
def test_image_psf_grid_sampling(model_type, sampling_mode, interpolation):
    """PSF models that interpolate an image sample it with one matrix per axis
    when the sample points are a grid, with every interpolation kernel. That
    gives the image of point by point interpolation."""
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
        interpolation=interpolation,
        **kwargs,
    )
    model.initialize()
    assert model._on_grid(ap.backend.zeros((2, 2)))
    image = ap.backend.to_numpy(model().data)
    jacobian = ap.backend.to_numpy(model.jacobian().data)
    assert np.all(np.isfinite(jacobian)), "jacobian should be finite"

    model._weight_integrator = None  # the same model sampled point by point
    by_points = ap.backend.to_numpy(model().data)
    assert image.shape == by_points.shape
    assert np.all(np.isfinite(image))
    assert np.allclose(image, by_points, rtol=1e-10, atol=1e-12 * image.max())
    by_points = ap.backend.to_numpy(model.jacobian().data)
    assert np.allclose(jacobian, by_points, rtol=1e-10, atol=1e-12 * np.abs(jacobian).max())


@pytest.mark.parametrize("model_type", ["pixelated psf model", "basis psf model"])
def test_image_psf_interpolation(model_type):
    """The smooth kernels shift a narrow PSF by part of a pixel more accurately
    than bilinear interpolation, both on the grid of pixel centers (matrix form)
    and with quad sampling, where the points are interpolated one by one."""

    def moffat(i, j):  # FWHM of 2.3 pixels
        return (1 + (i**2 + j**2) / 2.0**2) ** -2.5

    g = np.arange(21) - 10.0
    data = moffat(*np.meshgrid(g, g, indexing="ij"))
    if model_type == "basis psf model":
        # stored as (image, j, i), the model is their weighted sum
        kwargs = {"basis": np.stack([0.5 * data.T, 0.25 * data.T]), "weights": (1.0, 2.0)}
    else:
        kwargs = {"pixels": data}
    target = ap.PSFImage(data=np.zeros((13, 13)))
    shift = (0.3, -0.4)
    g = np.arange(13) - 6.0
    Y, X = np.meshgrid(g, g, indexing="ij")  # the image data is indexed (y, x)
    sub = (np.arange(15) + 0.5) / 15 - 0.5
    truth = {
        # the profile at the pixel centers, and its average over each pixel
        "midpoint": moffat(X - shift[0], Y - shift[1]),
        "quad:3": np.mean(
            [[moffat(X + a - shift[0], Y + b - shift[1]) for a in sub] for b in sub], axis=(0, 1)
        ),
    }

    errors = {}
    for interpolation in ("bilinear", "bicubic", "lanczos:3"):
        for sampling_mode in ("midpoint", "quad:3"):
            model = ap.Model(
                name="psf",
                model_type=model_type,
                target=target,
                center=shift,
                sampling_mode=sampling_mode,
                integrate_mode="none",
                interpolation=interpolation,
                **kwargs,
            )
            model.initialize()
            assert model._on_grid(ap.backend.zeros((2, 2))) == (sampling_mode == "midpoint")
            image = ap.backend.to_numpy(model(normalize_psf=False).data)
            assert np.all(np.isfinite(image))
            errors[interpolation, sampling_mode] = np.abs(image - truth[sampling_mode]).max()
    for sampling_mode in ("midpoint", "quad:3"):
        bilinear = errors["bilinear", sampling_mode]
        assert bilinear > 1e-2, "the test should be hard for bilinear interpolation"
        assert errors["bicubic", sampling_mode] < 0.4 * bilinear, errors
        assert errors["lanczos:3", sampling_mode] < 0.4 * bilinear, errors
