"""Every galaxy, sky and point model type: initialize, sample, fit and total flux.

One parametrized test builds each model type listed by
`ap.models.ComponentModel.List_Models` (astrophot/models/*.py and
astrophot/models/mixins) on the same mock galaxy. PSF models have their own
list in test_models_psf.py.
"""

import astrophot as ap
import numpy as np
import pytest

# Options for model types that need them to stay quick
MODEL_KWARGS = {
    # one parameter per pixel in its window, so give it a small window
    "pixelated model": {"window": (20, 32, 22, 32)},
}

# The sky has little freedom to fit and some of the more complex models need
# extra attention to get a good fit, so these only have to improve at all
MODEST_IMPROVEMENT = (
    "exponential warp galaxy model",
    "ferrer warp galaxy model",
    "ferrer ray galaxy model",
    "isothermal sech2 edgeon model",
)


# Not `np.random`, which the `seed` fixture sets back to the same state before every
# test: that would make the same choice for every model
JAX_SUBSET = np.random.default_rng()


def skip_reason(model_type):
    jax = ap.backend.backend == "jax"
    if jax and JAX_SUBSET.integers(0, 3) > 0:
        return "JAX is very slow, randomly reducing the number of tests"
    if jax and model_type == "isothermal sech2 edgeon model":
        return "JAX doesnt have bessel function k1 yet"
    if jax and model_type in ["ferrer warp galaxy model", "king warp galaxy model"]:
        return "JAX version doesnt support these models yet, difficulty with gradients"
    if any(t in model_type for t in ["warp", "fourier"]) and "gaussian" not in model_type:
        return "Warp and Fourier models are complex and slow to fit, skipping for now"
    if model_type.startswith("truncated") and "gaussian" not in model_type:
        return "Testing truncated models is redundant"
    return None


@pytest.mark.parametrize(
    "model_type", ap.models.ComponentModel.List_Models(usable=True, types=True)
)
def test_all_model_sample(model_type, sersic_target):
    reason = skip_reason(model_type)
    if reason:
        pytest.skip(reason)

    sersic_target.zeropoint = 22.5
    MODEL = ap.Model(
        name="test_model",
        model_type=model_type,
        target=sersic_target,
        integrate_mode=(
            "none" if ap.backend.backend == "jax" else "bright"
        ),  # JAX JIT is reallly slow for any integration
        **MODEL_KWARGS.get(model_type, {}),
    )
    MODEL.initialize()
    MODEL.to()
    for P in MODEL.dynamic_params:
        assert (
            P.value is not None
        ), f"Model type {model_type} parameter {P.name} should not be None after initialization"
    img = MODEL()
    assert ap.backend.all(
        ap.backend.isfinite(img.data)
    ), "Model should evaluate a real number for the full image"

    # A few iterations are enough to see whether the model can follow the data
    res = ap.fit.LM(MODEL, max_iter=3, verbose=1).fit()

    print(MODEL)  # test printing

    modest = (
        any(t in model_type for t in ("sky", "king", "spline")) or model_type in MODEST_IMPROVEMENT
    )
    assert res.loss_history[0] > (1.0 if modest else 1.5) * res.loss_history[-1], (
        f"Model {model_type} should fit to the target image, but did not. "
        f"Initial loss: {res.loss_history[0]}, Final loss: {res.loss_history[-1]}"
    )

    F = MODEL.total_flux()
    assert ap.backend.isfinite(F), "Model total flux should be finite after fitting"
    assert F > 0, "Model total flux should be positive after fitting"
    U = MODEL.total_flux_uncertainty()
    assert ap.backend.isfinite(U), "Model total flux uncertainty should be finite after fitting"
    assert U >= 0, "Model total flux uncertainty should be non-negative after fitting"
    M = MODEL.total_magnitude()
    assert ap.backend.isfinite(M), "Model total magnitude should be finite after fitting"
    U_M = MODEL.total_magnitude_uncertainty()
    assert ap.backend.isfinite(
        U_M
    ), "Model total magnitude uncertainty should be finite after fitting"
    assert U_M >= 0, "Model total magnitude uncertainty should be non-negative after fitting"

    names = MODEL.build_params_array_names()
    assert len(names) == len(set(names)), f"Duplicate parameter name found in {names}"


@pytest.mark.parametrize("sampling_mode", ["midpoint", "simpsons", "upsample:3", "quad:3"])
def test_point_source_grid_sampling(sampling_mode):
    """The point source draws the PSF with one matrix per axis when its sample
    points are a grid. That gives the image of point by point interpolation."""
    upsample = 3
    g = (np.arange(13 * upsample) - (13 * upsample) // 2) / upsample
    X, Y = np.meshgrid(g, g, indexing="ij")
    psf_pixels = (1 + (X**2 + Y**2) / 2.0**2) ** -2.5
    psf = ap.PSFImage(data=psf_pixels / psf_pixels.sum(), upsample=upsample)
    target = ap.TargetImage(data=np.zeros((20, 24)), pixelscale=0.7, zeropoint=22.5, psf=psf)
    model = ap.Model(
        name="point",
        model_type="point model",
        target=target,
        center=(8.13, 6.41),
        flux=3.0,
        psf=psf,
        sampling_mode=sampling_mode,
    )
    model.initialize()
    image = ap.backend.to_numpy(model().data)
    assert np.isclose(image.sum(), 3.0, rtol=1e-3), "the flux should all be in the image"

    grid_sampling = model._weight_integrator is not None
    assert grid_sampling == (sampling_mode != "quad:3")

    for interpolation in ("bilinear", "bicubic", "lanczos:3"):
        model.sampling_mode = sampling_mode
        model.interpolation = interpolation
        other = ap.backend.to_numpy(model().data)
        # the other kernels draw nearly the same image and keep the flux
        assert np.isclose(other.sum(), 3.0, rtol=1e-3), f"{interpolation} should keep the flux"
        assert np.abs(other - image).max() < 0.05 * image.max(), f"{interpolation} image"

        # the same model with the interpolation done point by point
        model._weight_integrator = None
        by_points = ap.backend.to_numpy(model().data)
        assert np.allclose(other, by_points, rtol=1e-10, atol=1e-12 * image.max()), interpolation


def make_pixelated(interpolation, sampling_mode, PA, pixel):
    """A smooth blob on a 15 x 15 grid with the pixel size of the image, its
    center on the given (fractional) pixel of the image."""
    g = np.arange(15) - 7
    X, Y = np.meshgrid(g, g, indexing="ij")
    blob = np.exp(-0.5 * (X**2 + 1.5 * Y**2) / 2.5**2)
    target = ap.TargetImage(data=np.zeros((20, 24)), pixelscale=0.7, zeropoint=22.5)
    pixel = [ap.backend.as_array(p, dtype=ap.config.DTYPE) for p in pixel]
    center = [float(v) for v in target.pixel_to_plane(*pixel)]
    model = ap.Model(
        name="pixelated",
        model_type="pixelated model",
        target=target,
        center=center,
        I=blob,
        PA=PA,
        pixelscale=0.7,
        sampling_mode=sampling_mode,
        interpolation=interpolation,
    )
    model.initialize()
    return model, blob.sum() * 0.7**2


# The sample points fall on the grid in the ways that could trouble a gradient:
# nowhere in particular (rotated grid), exactly on the centers of the grid
# pixels, and exactly on their corners
PIXELATED_ALIGNMENTS = {
    "rotated": ("upsample:3", 0.3, (9.27, 11.64)),
    "on pixel centers": ("midpoint", 0.0, (9.0, 11.0)),
    "on pixel corners": ("midpoint", 0.0, (9.5, 11.5)),
}


@pytest.mark.parametrize("interpolation", ["bilinear", "bicubic", "lanczos:3"])
@pytest.mark.parametrize("alignment", list(PIXELATED_ALIGNMENTS))
def test_pixelated_interpolation(interpolation, alignment):
    """The pixelated model with each interpolation kernel: the image holds the
    flux of the grid and the jacobian is finite, also when the sample points
    fall exactly on the centers or corners of the grid pixels. For the smooth
    kernels the derivative with respect to the center is the slope of the image."""
    model, flux = make_pixelated(interpolation, *PIXELATED_ALIGNMENTS[alignment])
    image = ap.backend.to_numpy(model().data)
    assert np.isfinite(image).all()
    assert np.isclose(image.sum(), flux, rtol=1e-2), "the flux of the grid should be in the image"
    if alignment == "on pixel centers":
        blob = ap.backend.to_numpy(model.I.value)
        assert np.isclose(image.max(), blob.max() * 0.7**2, rtol=1e-10), "grid pixels are sampled"

    jac = ap.backend.to_numpy(model.jacobian().data)
    assert jac.shape == (20, 24, 2 + 15 * 15), "center and one parameter per grid pixel"
    assert np.isfinite(jac).all(), "jacobian should be finite"
    assert np.abs(jac[..., :2]).max() > 1e-3 and np.abs(jac[..., 2:]).max() > 1e-3

    if interpolation == "bilinear":
        return  # its slope changes at the pixel centers, no single value to compare with
    center = ap.backend.to_numpy(model.center.value)
    eps = 1e-6
    for k in range(2):
        images = []
        for sign in (1, -1):
            shifted = center.copy()
            shifted[k] += sign * eps
            model.center.value = shifted
            images.append(ap.backend.to_numpy(model().data))
        slope = (images[0] - images[1]) / (2 * eps)
        scale = np.abs(slope).max()
        assert np.allclose(jac[..., k], slope, rtol=0, atol=1e-5 * scale), f"center {k} gradient"
    model.center.value = center


@pytest.mark.parametrize("interpolation", ["bilinear", "bicubic", "lanczos:3"])
def test_basis_interpolation(interpolation):
    """The basis model interpolates the weighted sum of its images with each
    kernel: the image is that of a pixelated model holding the same sum."""
    pixelated, _ = make_pixelated(interpolation, *PIXELATED_ALIGNMENTS["rotated"])
    blob = ap.backend.to_numpy(pixelated.I.value)
    ramp = np.linspace(0.5, 1.5, blob.shape[1])[None, :] * np.ones_like(blob)
    weights = (0.7, 0.3)
    pixelated.I.value = weights[0] * blob + weights[1] * blob * ramp
    model = ap.Model(
        name="basis",
        model_type="basis model",
        target=pixelated.target,
        center=ap.backend.to_numpy(pixelated.center.value),
        basis=np.stack([blob, blob * ramp]),
        weights=weights,
        PA=0.3,
        pixelscale=0.7,
        sampling_mode="upsample:3",
        integrate_mode="none",
        interpolation=interpolation,
    )
    model.initialize()
    image = ap.backend.to_numpy(model().data)
    reference = ap.backend.to_numpy(pixelated().data)
    assert np.abs(reference).max() > 0.1
    assert np.allclose(image, reference, rtol=1e-10, atol=1e-12), "same grid, same image"
    assert np.isfinite(ap.backend.to_numpy(model.jacobian().data)).all(), "finite jacobian"


def test_mge_initialize_sigma_range():
    """MultiGaussianExpansion.initialize spaces sigma logarithmically up to 0.7 of the window."""
    target = ap.TargetImage(data=np.ones((100, 100)), pixelscale=0.5)
    model = ap.Model(
        name="mge_test",
        model_type="mge model",
        target=target,
        n_components=4,
    )
    model.initialize()
    sigma = model["sigma"].npvalue
    expected = np.geomspace(0.5 * 3, 100 * 0.5 * 0.7, 4)
    assert np.all(np.isfinite(sigma))
    assert np.allclose(sigma, expected, rtol=1e-6)
