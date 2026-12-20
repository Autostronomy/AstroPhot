import numpy as np

from .base import Model
from .model_object import ComponentModel
from ..utils.decorators import ignore_numpy_warnings, combine_docstrings
from ..utils.interpolate import interp2d, interp_weights
from ..image import PSFImage
from ..errors import SpecificationConflict
from ..param import forward
from ..backend_obj import backend, ArrayLike
from .. import config
from . import func

__all__ = ("PointSource",)


@combine_docstrings
class PointSource(ComponentModel):
    """Describes a point source in the image, this is a delta function at
    some position in the sky. This is typically used to describe stars,
    supernovae, quasars, asteroids or any other object which can essentially be
    entirely described by a position and total flux (no structure).

    The point source is drawn by interpolating the PSF image at the position
    of the source. With ``midpoint``, ``simpsons`` or ``upsample:x`` sampling
    the sample points are a grid aligned with the PSF pixels, so the
    interpolation, the integration over each pixel and the downsampling are
    done as one small matrix per axis, which is fast and needs little memory.

    :param flux: The total flux of the point source
    :param interpolation: How the PSF image is interpolated. ``bilinear``
        (default), ``bicubic`` or ``lanczos:x`` (Lanczos kernel of order x). The
        higher order kernels are more accurate, so the PSF image can be given
        at a lower resolution for the same accuracy. They are not available
        with ``quad:x`` sampling.

    """

    _model_type = "point"
    _parameter_specs = {
        "flux": {
            "units": "flux",
            "valid": (0, None),
            "shape": (),
            "dynamic": True,
            "description": "The total flux of the point source",
        },
    }
    interpolation = "bilinear"
    _options = ("interpolation",)
    internal_psf = True
    usable = True

    def __init__(self, *args, integrate_mode="none", **kwargs):
        super().__init__(*args, integrate_mode=integrate_mode, **kwargs)

    @ignore_numpy_warnings
    def initialize(self):
        super().initialize()
        if self.psf is None:
            raise SpecificationConflict("PointSource needs a psf!")

        if self.flux.initialized:
            return
        target_area = self.target[self.window]
        dat = backend.to_numpy(target_area._data).copy()
        mask = backend.to_numpy(target_area._mask)
        dat[mask] = np.median(dat[~mask])

        edge = np.concatenate((dat[:, 0], dat[:, -1], dat[0, :], dat[-1, :]))
        edge_average = np.median(edge)
        self.flux.value = np.abs(np.sum(dat - edge_average))

    @property
    def integrate_mode(self):
        return "none"

    @integrate_mode.setter
    def integrate_mode(self, value):
        if value != "none":
            config.logger.warning(
                "PointSource models are restricted to integrate mode of 'none', ignoring integrate_mode setting."
            )

    # Psf convolution should be on by default since this is a delta function
    @property
    def psf_convolve(self):
        return True

    @psf_convolve.setter
    def psf_convolve(self, value):
        pass

    def _prep_psf(self):
        psf = self.psf

        if isinstance(psf, PSFImage):
            return psf._data, psf.upsample, 0
        if isinstance(psf, Model):
            return psf, psf.upsample, 0
        return None, 1, 0

    @forward
    def sample(
        self,
        I_: ArrayLike,
        J_: ArrayLike,
        psf: ArrayLike = None,
        crop: int = 0,
        downsample: int = 1,
        center=None,
        flux=None,
        _CD=None,
        _crtan=None,
        _crpix=None,
    ):
        if isinstance(psf, Model):
            psf = psf()._data
        if _CD is None:
            i0, j0 = self.target.plane_to_pixel(*center)
        else:
            i0, j0 = self.target.plane_to_pixel(*center, CD=_CD, crtan=_crtan, _crpix=_crpix)
        if len(I_.shape) == 2 and self._weight_integrator is not None:
            # The sample points are meshgrid(I_[:, 0], J_[0, :]): a grid aligned
            # with the PSF pixels. Interpolation, pixel integration and
            # downsampling are then each a matrix per axis.
            ci = (I_[:, 0] - i0) * downsample + (psf.shape[0] // 2)
            cj = (J_[0, :] - j0) * downsample + (psf.shape[1] // 2)
            Wi = self._weight_integrator(interp_weights(ci, psf.shape[0], self.interpolation))
            Wj = self._weight_integrator(interp_weights(cj, psf.shape[1], self.interpolation))
            Wi = func.downsample_rows(Wi, downsample)
            Wj = func.downsample_rows(Wj, downsample)
            return (Wi @ psf @ Wj.T) * flux
        if self.interpolation != "bilinear":
            raise SpecificationConflict(
                f"PointSource interpolation '{self.interpolation}' needs midpoint, simpsons or "
                f"upsample:x sampling, not {self.sampling_mode} (model {self.name})"
            )
        Z = interp2d(
            psf,
            (I_ - i0) * downsample + (psf.shape[0] // 2),
            (J_ - j0) * downsample + (psf.shape[1] // 2),
        )
        Z = self._pixel_integrator(Z)
        Z = Z * flux
        Z = func.downsample(Z, downsample)
        return Z
