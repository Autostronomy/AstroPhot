import numpy as np

from ..backend_obj import backend, ArrayLike
from .. import config

__all__ = ("default_prof", "interp2d", "interp2d_grid", "interp_weights")


def default_prof(
    shape: tuple[int, int], pixelscale: float, min_pixels: int = 2, scale: float = 0.2
) -> np.ndarray:
    prof = [0, min_pixels * pixelscale]
    imagescale = max(shape)  # np.sqrt(np.sum(np.array(shape) ** 2))
    while prof[-1] < (imagescale * pixelscale / 2):
        prof.append(prof[-1] + max(min_pixels * pixelscale, prof[-1] * scale))
    return np.array(prof)


def interp2d(
    im: ArrayLike,
    i: ArrayLike,
    j: ArrayLike,
    padding_mode: str = "zeros",
    method: str = "bilinear",
) -> ArrayLike:
    """
    Interpolates a 2D image at specified coordinates.
    Similar to `torch.nn.functional.grid_sample` with `align_corners=False`.

    Args:
        im (Tensor): A 2D tensor representing the image.
        i (Tensor): A tensor of i coordinates (in pixel space) at which to interpolate.
        j (Tensor): A tensor of j coordinates (in pixel space) at which to interpolate.
        padding_mode (str): What the image is outside its pixels. ``zeros``
            (default): zero, where for ``bilinear`` the image first continues
            linearly over the half pixel around it. ``border``: for
            ``bilinear`` the image continues linearly without limit, for the
            other methods the pixels on its edge are repeated.
        method (str): ``bilinear`` (default) is linear between the pixel
            centers and uses the 4 pixels around each point. ``bicubic`` is the
            cubic convolution kernel of Keys (1981) on 16 pixels. ``lanczos:x``
            is the Lanczos kernel of order ``x`` on ``4 x^2`` pixels, with the
            weights of each point scaled to sum to one. The last two are smooth
            (continuous gradient with respect to the coordinates) and more
            accurate, at a cost in time and memory that grows with the number
            of pixels used. On a grid of points aligned with the pixels
            `interp2d_grid` gives the same values far faster.

    Returns:
        Tensor: Tensor with the same shape as `i` and `j` containing the interpolated values.
    """

    # Convert coordinates to pixel indices
    h, w = im.shape

    # reshape for indexing purposes
    start_shape = i.shape
    i = i.flatten()
    j = j.flatten()

    if method != "bilinear":
        if padding_mode not in ("zeros", "border"):
            raise ValueError(f"Unsupported padding mode: {padding_mode}")
        ii, Wi = _axis_taps(i, h, method, padding_mode)
        jj, Wj = _axis_taps(j, w, method, padding_mode)
        # (points, pixels along i, pixels along j)
        values = im[ii[:, :, None], jj[:, None, :]]
        result = backend.sum(backend.sum(values * Wj[:, None, :], dim=2) * Wi, dim=1)
        return result.reshape(start_shape)

    # valid
    valid = (i >= -0.5) & (i <= (h - 0.5)) & (j >= -0.5) & (j <= (w - 0.5))

    i0 = backend.long(backend.floor(i))
    j0 = backend.long(backend.floor(j))
    i0 = backend.clamp(i0, 0, h - 2)
    i1 = i0 + 1
    j0 = backend.clamp(j0, 0, w - 2)
    j1 = j0 + 1

    fa = im[i0, j0]
    fb = im[i0, j1]
    fc = im[i1, j0]
    fd = im[i1, j1]

    wa = (i1 - i) * (j1 - j)
    wb = (i1 - i) * (j - j0)
    wc = (i - i0) * (j1 - j)
    wd = (i - i0) * (j - j0)

    result = fa * wa + fb * wb + fc * wc + fd * wd

    if padding_mode == "zeros":
        return (result * valid).reshape(start_shape)
    elif padding_mode == "border":
        return result.reshape(start_shape)
    raise ValueError(f"Unsupported padding mode: {padding_mode}")


def _keys_kernel(x: ArrayLike, a: float = -0.5) -> ArrayLike:
    """Cubic convolution kernel (Keys 1981), non-zero for |x| < 2."""
    x = backend.abs(x)
    inner = ((a + 2) * x - (a + 3)) * x * x + 1
    outer = a * (((x - 5) * x + 8) * x - 4)
    return backend.where(x <= 1, inner, backend.where(x < 2, outer, backend.zeros_like(x)))


def _lanczos_kernel(x: ArrayLike, order: int) -> ArrayLike:
    """Lanczos kernel sinc(x) sinc(x / order), non-zero for |x| < order."""
    k = backend.sinc(x) * backend.sinc(x / order)
    return backend.where(backend.abs(x) < order, k, backend.zeros_like(x))


def _kernel(method: str):
    """The reach in pixels and the function of the ``bicubic`` or ``lanczos:x``
    kernel, and whether its weights need scaling to sum to one."""
    if method == "bicubic":
        return 2, _keys_kernel, False
    if method.startswith("lanczos:"):
        order = int(method.split(":")[1])
        return order, lambda x: _lanczos_kernel(x, order), True
    raise ValueError(f"Unsupported interpolation method: {method}")


def _taps(c: ArrayLike, order: int, kernel) -> ArrayLike:
    """Kernel values at the ``2 * order`` pixels within reach of each
    coordinate, on the axis or not: pixels ``floor(c) + 1 - order`` to
    ``floor(c) + order``. Shape ``(len(c), 2 * order)``."""
    offsets = backend.arange(1 - order, order + 1, dtype=c.dtype, device=config.DEVICE)
    return kernel((c - backend.floor(c))[:, None] - offsets)


def _axis_taps(c: ArrayLike, n: int, method: str, padding_mode: str):
    """The pixels of an axis of length ``n`` that the kernel uses at each
    coordinate and their weights, both of shape ``(len(c), 2 * order)``."""
    order, kernel, normalize = _kernel(method)
    c = backend.floating(c)
    W = _taps(c, order, kernel)
    if normalize:
        W = W / backend.sum(W, dim=1)[:, None]
    pixels = backend.long(backend.floor(c))[:, None] + backend.arange(
        1 - order, order + 1, device=config.DEVICE
    )
    if padding_mode == "zeros":
        W = W * ((pixels >= 0) & (pixels < n))
    return backend.clamp(pixels, 0, n - 1), W


def interp_weights(c: ArrayLike, n: int, method: str = "bilinear") -> ArrayLike:
    """
    Interpolation along one axis, written as a matrix.

    For samples ``f`` at the pixel positions ``0, 1, ..., n - 1``, ``W @ f`` is
    the interpolation of ``f`` at the coordinates ``c``. Every element of ``W``
    is a smooth function of ``c``, so nothing is looked up by index.

    Args:
        c (Tensor): 1D tensor of coordinates (in pixel space).
        n (int): Number of pixels along the axis.
        method (str): ``bilinear`` gives the same values as `interp2d` (linear
            between pixel centers, extended over the half pixel outside the
            first and last, zero beyond that). ``bicubic`` is the cubic
            convolution kernel of Keys (1981), four pixels wide. ``lanczos:x``
            is the Lanczos kernel of order ``x`` (``2 x`` pixels wide) with the
            weights of each coordinate scaled to sum to one. For ``bicubic`` and
            ``lanczos:x`` pixels outside the axis count as zero.

    Returns:
        Tensor: The weights, shape ``(len(c), n)``, in the floating point type
        of ``c`` (the default one if ``c`` holds integers).
    """
    c = backend.floating(c)
    m = backend.arange(n, dtype=c.dtype, device=config.DEVICE)
    if method == "bilinear":
        valid = (c >= -0.5) & (c <= (n - 0.5))
        if n == 1:
            # a single pixel has no neighbor to interpolate to, it is constant
            # over its own extent (interp2d gives the same)
            return backend.ones_like(c)[:, None] * valid[:, None]
        c0 = backend.clamp(backend.floor(c), 0, n - 2)
        d = m - c0[:, None]
        zero = backend.zeros_like(d)
        W = backend.where(d == 0, (c0 + 1 - c)[:, None], zero)
        W = W + backend.where(d == 1, (c - c0)[:, None], zero)
        return W * valid[:, None]
    order, kernel, normalize = _kernel(method)
    W = kernel(c[:, None] - m)
    if normalize:
        # Sum of the kernel over every pixel it reaches, on the axis or not
        W = W / backend.sum(_taps(c, order, kernel), dim=1)[:, None]
    return W


def interp2d_grid(
    im: ArrayLike,
    i: ArrayLike,
    j: ArrayLike,
    method: str = "bilinear",
) -> ArrayLike:
    """
    Interpolates a 2D image on a grid of points aligned with its pixels.

    The points are every pair ``(i[a], j[b])``, as in
    ``meshgrid(i, j, indexing="ij")``. On such a grid the interpolation splits
    into one matrix per axis, ``W_i @ im @ W_j.T`` (see `interp_weights`), which
    needs far less memory and time than `interp2d` on the same points, and the
    same holds for its gradient.

    Args:
        im (Tensor): A 2D tensor representing the image.
        i (Tensor): 1D tensor of i coordinates (in pixel space).
        j (Tensor): 1D tensor of j coordinates (in pixel space).
        method (str): ``bilinear``, ``bicubic`` or ``lanczos:x``, see `interp_weights`.

    Returns:
        Tensor: The interpolated values, shape ``(len(i), len(j))``. Points
        outside the image give zero. The image and the coordinates may differ
        in type, the result has the floating point type they promote to.
    """
    # A matrix product needs one type, where the elementwise arithmetic of
    # interp2d promotes as it goes
    dtype = backend.promote_types(backend.promote_types(i.dtype, j.dtype), im.dtype)
    im, i, j = (backend.floating(backend.to(x, dtype=dtype)) for x in (im, i, j))
    Wi = interp_weights(i, im.shape[0], method)
    Wj = interp_weights(j, im.shape[1], method)
    return Wi @ im @ Wj.T
