__author__ = "giacomo_queirolo"
import warnings
import numpy as np
from copy import deepcopy
from scipy.ndimage import map_coordinates
from lenstronomy.LensModel.Profiles.base_profile import LensProfileBase


from python_tools.conversion import find_index

try:
    from nazgul.Translator.translator import Gal2MXYZ
    from nazgul.MountDoom.generate_gal_lens import GalLens
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        str(e)
        + "\nPlease first install nazgul (https://github.com/GiacomoQueirolo/nazgul)"
    )

__all__ = ["Part_Gal"]


def _bound_mask(extents, x, y):
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    y = np.atleast_1d(np.asarray(y, dtype=np.float64))
    mask = np.where(
        (x < extents[0]) | (x > extents[1]) | (y < extents[2]) | (y > extents[3])
    )
    return mask

def check_bounds(extents, x, y):
    mask = _bound_mask(extents, x, y)
    if len(mask[0]) != 0:
        return False
    return True

def get_xy_indexes(in_x,in_y, out_x, out_y):
    """
    in_x,in_y  : coordinates of the input pixel grid
    out_x,out_y: coordinates of the output pixel grid
    """
    x = np.atleast_1d(np.asarray(out_x, dtype=np.float64))
    y = np.atleast_1d(np.asarray(out_y, dtype=np.float64))

    index_x = find_index(x.ravel(), in_x[0])
    index_y = find_index(y.ravel(), in_y[:, 0])
    xy_indexes = np.stack([index_y, index_x], -1).T
    return xy_indexes

class Part_Gal(LensProfileBase):
    """Lens profile obtained from particles of a galaxy obtained by simulation."""

    param_names = ["kwargs_lenspart", "compute", "z_lens", "z_source", "lenspart"]
    lower_limit_default = {}
    upper_limit_default = {}

    def __init__(
        self,
        kwargs_lenspart=None,
        compute=False,
        z_lens=None,
        z_source=None,
        lenspart=None,
        verbose=False
    ):
        """
        kwargs_lenspart: input parameter of the LensPart class
        compute: boolean flag, if True and precomputed results are not available,
            it will compute the lensing properties of the galaxy
        """
        if kwargs_lenspart is None and lenspart is None:
            # maybe this error is superflous, just don't define a default value for it...
            raise RuntimeError(
                "The Part_Gal has to be initialised with the LensPart keywords or has to be given an instance of GalLens"
            )
        if lenspart is None:
            _kw_lenspart = deepcopy(kwargs_lenspart)
            if not compute:
                _kw_lenspart["reload"] = True
            self.lenspart = GalLens(**_kw_lenspart)
            if not compute and not self.lenspart.is_precomputed():
                raise RuntimeError(
                    "This galaxy was not precomputed. Either run it and store it 'a priori', or set compute=True."
                )
        else:
            self.lenspart = lenspart
        self.lenspart.run()

        if z_lens is None:
            z_lens = self.lenspart.z_lens
            if verbose:
                print(f"Considering z_lens = z_galaxy = {z_lens}")

        if z_source is None:
            z_source = self.lenspart.z_source
            if verbose:
                print(f"Considering z_source = z_source(sampled) = {z_source}")
        self.z_lens = z_lens
        self.z_source = z_source
        # useful for bound_errors
        self.kw_extents_padd = self.lenspart.kw_extents_padd
        super(Part_Gal, self).__init__()


    def _interp_map(self, x, y, map):
        """Interpolate a given map at the given coordinates.

        (doesn't check bounds)
        """
        # verify we don't have nans
        assert np.isfinite(map).all() 
        ra, dec = self.lenspart.get_RADEC_padd()
        xy_indexes = get_xy_indexes(in_x=ra,in_y=dec,out_x=x,out_y=y)
        int_map = map_coordinates(map, xy_indexes, order=5)
        return int_map

    def interp_map_rescale_zlzs(self, x, y, map,kind):
        """Interpolate a given map at the given coordinates and rescale it for the given
        redshifts."""
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        shape = x.shape
        x, y = x.ravel(), y.ravel()
        if (
            self.z_lens == self.lenspart.z_lens
            and self.z_source == self.lenspart.z_source
        ):
            return self.interp_map_bounds(x, y, map).reshape(shape)
        Ds_prime = self.lenspart.cosmo.angular_diameter_distance(self.z_source)
        Dd_prime = self.lenspart.cosmo.angular_diameter_distance(self.z_lens)
        Dds_prime = self.lenspart.cosmo.angular_diameter_distance_z1z2(
            self.z_lens, self.z_source
        )

        Ds = self.lenspart.cosmo.angular_diameter_distance(self.lenspart.z_source)
        Dd = self.lenspart.cosmo.angular_diameter_distance(self.lenspart.z_lens)
        Dds = self.lenspart.cosmo.angular_diameter_distance_z1z2(
            self.lenspart.z_lens, self.lenspart.z_source
        )
        scale_d  = float(Dd_prime/Dd)
        x_scaled, y_scaled = x * scale_d, y *scale_d
        # I believe the bounds should be checked on the unscaled coordinates
        int_map = self.interp_map_bounds(x_scaled, y_scaled, map)
        scale_sds = float((Dds_prime / Ds_prime) / (Dds / Ds) )

        scale_map = scale_sds * {"psi": 1/scale_d, "alpha": 1., "hessian": scale_d}[kind]

        int_map_scaled = scale_map*int_map
        return int_map_scaled.reshape(shape)

    def interp_map_bounds(self, x, y, map,_threshold_OoB=3):
        extents = self.kw_extents_padd["extent_arcsec"] # consider the padded region
        # intepolate the map at the requested coordinates
        map_interpolated = self._interp_map(x, y, map)
        if not check_bounds(extents, x, y):
            # mask "out of bound" pixels - those should be very few
            mask_OoB = _bound_mask(extents, x, y)
            nOoB = len(mask_OoB[0])
            perc_nOoB = nOoB*100/len(x)
            if  perc_nOoB>_threshold_OoB :
                raise RuntimeError(
                    f"These pixels n={nOoB}, are more in percentage ({np.round(perc_nOoB,1)}%)  than threshold of {_threshold_OoB}%, we cannot set them to nan"
                )
            map_interpolated[mask_OoB] = np.nan
        return map_interpolated

    def function(self, x, y,**kwargs):
        """
        :param x: x-coord (in angles)
        :param y: y-coord (in angles)
        :return: lensing potential
        """
        psi_map = self.lenspart.psi_map_padd
        psi = self.interp_map_rescale_zlzs(x, y, psi_map,kind="psi")
        return psi

    def derivatives(self, x, y,**kwargs):
        """
        :param x: x-coord (in angles)
        :param y: y-coord (in angles)
        :return: deflection angle (in angles)
        """
        alpha_x_map, alpha_y_map = self.lenspart.alpha_map_padd

        alpha_x = self.interp_map_rescale_zlzs(x, y, alpha_x_map, kind="alpha")
        alpha_y = self.interp_map_rescale_zlzs(x, y, alpha_y_map, kind="alpha")
        return alpha_x, alpha_y
    
    def _get_hessian_maps(self):
        if getattr(self, "_hess_maps", None) is None:
            X, Y = self.lenspart.get_RADEC_padd()
            ra1, dec1 = X[0], Y[:, 0]
            ax, ay = self.lenspart.alpha_map_padd
            ax, ay = ax.reshape(X.shape), ay.reshape(X.shape)
            axy, axx = np.gradient(ax, dec1, ra1)   # [d/dy, d/dx]
            ayy, ayx = np.gradient(ay, dec1, ra1)
            self._hess_maps = (axx, 0.5 * (axy + ayx), ayy)
        return self._hess_maps

    def hessian(self, x, y, **kwargs):
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        shape = x.shape
        xr, yr = x.ravel(), y.ravel()
        axx, axy, ayy = self._get_hessian_maps()
        f_xx = self.interp_map_rescale_zlzs(xr, yr, axx, kind="hessian").reshape(shape)
        f_xy = self.interp_map_rescale_zlzs(xr, yr, axy, kind="hessian").reshape(shape)
        f_yy = self.interp_map_rescale_zlzs(xr, yr, ayy, kind="hessian").reshape(shape)
        return f_xx, f_xy, f_xy, f_yy
#####

#    def mass_3d_lens(self, r):
"""
    Mass enclosed within a 3d sphere of radius r (in angular units).

        :param r: radius in arcsec
        :type r: float
        :return: mass in angular units.
        :rtype: float
"""

"""        m, x, y, z = Gal2MXYZ(self.lenspart.Gal)
        arcXkpc = self.lenspart.arcXkpc
        R = np.linalg.norm([x.value, y.value, z.value],axis=0) * x.unit
        R_arcsec = R * arcXkpc
        m_ = m[np.where(R_arcsec.value<r)]
        m3d = np.sum(m_)
        m3d_kpc2 = m3d / self.lenspart.SigCrit
        m3d_arc2 = m3d_kpc2 * (arcXkpc**2)
        mass_3d  = m3d_arc2.value
        return mass_3d

    def density_lens(self, r):
"""
"""
        Calculates the 3D density.

        The integral is projected in units of angles (i.e. arc seconds) results in the
        convergence quantity.

        :param r: radius
        :returns: 3D density
"""
"""
        m3d_arc2 = self.mass_3d_lens(r)
        dens = m3d_arc2 / (np.pi * r * r)
        return dens
"""
