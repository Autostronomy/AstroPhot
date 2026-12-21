from .psf_model_object import PSFModel
from ..utils.decorators import ignore_numpy_warnings, combine_docstrings
from ..utils.interpolate import interp2d
from ..param import forward
from ..backend_obj import backend, ArrayLike

__all__ = ["PixelatedPSF"]


@combine_docstrings
class PixelatedPSF(PSFModel):
    """point source model which uses an image of the PSF as its
    representation for point sources. Using interpolation (bilinear by
    default) it will shift the PSF within a pixel to accurately represent
    the center location of a point source. There is no functional form for
    this object type as any image can be supplied. The image pixels
    will be optimized as individual parameters. This can very quickly
    result in a large number of parameters and a near impossible
    fitting task, ideally this should be restricted to a very small
    area likely at the center of the PSF.

    To initialize the PSF image will by default be set to the target
    PSF_Image values, thus one can use an empirical PSF as a starting
    point. With bilinear interpolation it is recommended to provide the
    PSF at a higher resolution than the image if it is near the nyquist
    sampling limit. Bilinear interpolation is very fast and accurate for
    smooth models, so this way it is possible to do the expensive
    interpolation before optimization and save time. The ``bicubic`` and
    ``lanczos:x`` kernels need less extra resolution. Note that if you do this you must
    provide the PSF as a PSF_Image object with the correct pixelscale
    (essentially just divide the pixelscale by the upsampling factor
    you used).

    :param pixels: the flux density at the center of each PSF pixel, in units of flux/pix^2.
    :param interpolation: How the PSF image is interpolated. ``bilinear``
        (default), ``bicubic`` or ``lanczos:x`` (Lanczos kernel of order x). The
        higher order kernels are more accurate, so the image can be given at a
        lower resolution for the same accuracy. With ``midpoint``, ``simpsons``
        or ``upsample:x`` sampling the sample points are a grid aligned with
        the image pixels and every kernel is applied as one small matrix per
        axis, at nearly the same cost. With ``quad:x`` sampling the points are
        interpolated one by one, where the wider kernels take more time.

    """

    _model_type = "pixelated"
    _parameter_specs = {
        "pixels": {
            "units": "flux/pix^2",
            "shape": (None, None),
            "dynamic": True,
            "description": "the flux density at the center of each PSF pixel, in units of flux/pix^2",
        }
    }
    interpolation = "bilinear"
    _options = ("interpolation",)
    usable = True
    # one parameter per pixel, so larger chunks of the jacobian to keep the number of passes down
    jacobian_maxparams = 128

    @ignore_numpy_warnings
    def initialize(self):
        super().initialize()
        if self.pixels.initialized:
            return
        target_area = self.target[self.window]
        self.pixels.value = backend.copy(target_area._data) / target_area.pixel_area

    @forward
    def brightness(self, x: ArrayLike, y: ArrayLike, pixels: ArrayLike) -> ArrayLike:
        x, y = self.transform_coordinates(x, y)
        u = self.target.upsample
        return interp2d(
            pixels,
            x * u + pixels.shape[0] // 2,
            y * u + pixels.shape[1] // 2,
            method=self.interpolation,
        )

    @forward
    def sample_pixels(self, i: ArrayLike, j: ArrayLike, pixels: ArrayLike) -> ArrayLike:
        if self._on_grid(i):
            return self._sample_image_on_grid(pixels, i, j)
        return super().sample_pixels(i, j)
