__author__ = "pierrefleury"

import numpy as np
from lenstronomy.LensModel.Profiles.base_profile import LensProfileBase

__all__ = ["GEP"]

_supported_ellipticity_models = ['exponential']
_supported_pointing_angle_models = ['arctan']
_supported_drift_models = ['linear']
_supported_radial_models = ['cored_PL']


class GEP(LensProfileBase):
    """
    Generalised elliptical potential. Docstring to be written.
    """


    # To be completed?
    param_names = []
    lower_limit_default = {}
    upper_limit_default = {}


    def __init__(self, ellipticity_model, pointing_angle_model, drift_model, radial_model, N_iter=3):

        super(GEP, self).__init__()

        self.ellipticity_model    = ellipticity_model
        self.pointing_angle_model = pointing_angle_model
        self.drift_model          = drift_model
        self.radial_model         = radial_model

        # number of iterations for numerical determination of the elliptical radius
        self.N_iter = N_iter

        # define the functions giving ellipticity, pointing angle and central position
        # as a function of elliptical radius
        self.ellipticity, self.pointing_angle, self.position = self._set_ellipse_fields()

        #I forgot to include the radial model, perhaps would it be clearer to separate the 3 models


    def _set_ellipse_fields(self):
        """
        Determines the functions giving the ellipticity, pointing angle, and central position
        as a function of the elliptical radius of the iso-potential contours.
        """

        # 1. Ellipticity as a function of elliptical radius

        if self.ellipticity_model == 'exponential':

            def ellipticity(self, zeta, e_inf, e_0, Dzeta_e):

                e    = e_inf + (e_0 - e_inf) * np.exp(-zeta / Dzeta_e)
                e_z  = - (e_0 - e_inf) / Dzeta_e * np.exp(-zeta / Dzeta_e)
                e_zz = - e_z / Dzeta_e

                return e, e_z, e_zz

        else:
            raise ValueError(
                """The ellipticity model {} is not valid.
                Choose amongst:
                {}""".format(self.ellipticity_model, _supported_ellipticity_models))


        # 2. Pointing angle as a function of elliptical radius

        if self.pointing_angle_model == 'arctan':
        
                    def pointing_angle(self, zeta, phi_0, Dphi, zeta_0, Dzeta_phi):
                    
                        phi    = phi_0 + 4 * Dphi / np.pi * np.arctan((zeta - zeta_0) / Dzeta_phi)
                        phi_z  = 4 * Dphi / np.pi / Dzeta_phi / (1 + (zeta - zeta_0)**2 / Dzeta_phi**2)
                        phi_zz = - np.pi * (zeta - zeta_0) * phi_z**2 / 2 / Dphi / Dzeta_phi
                    
                        return phi, phi_z, phi_zz
        
                else:
                    raise ValueError(
                        """The pointing-angle model {} is not valid.
                        Choose amongst:
                        {}""".format(self.pointing_angle_model, _supported_pointing_angle_models))


        # 3. Position of the centre of the ellipses as a function of elliptical radius

            if self.drift_model == 'linear':
        
                def position(self, zeta, center_x, center_y, v_x, v_y):
        
                    xc    = center_x + v_x * zeta
                    xc_z  = v_x
                    xc_zz = 0
                            
                    yc    = center_y + v_y * zeta
                    yc_z  = v_y
                    yc_zz = 0
        
                    return (xc, yc), (xc_z, yc_z), (xc_zz, yc_zz)
        
            else:
                raise ValueError(
                """The pointing-angle model {} is not valid.
                Choose amongst:
                {}""".format(self.drift_model, _supported_drift_models))


        return ellipticity, pointing_angle, position


    def elliptical_radius_function(self, x, y, zeta, kwargs_ellipticity, kwargs_pointing_angle, kwargs_drift, second_derivatives=True):
        """
        Define F such that zeta = F(zeta; x, y)
        Returns F and its first and second derivatives with respect to zeta, x and y
        """

        # properties of the ellipse at zeta

        e, e_z, e_zz       = self.ellipticity(zeta, **kwargs_ellipticity)
        phi, phi_z, phi_zz = self.pointing_angle(zeta, **kwargs_pointing_angle)
        (xc, yc), (xc_z, yc_z), (xc_zz, yc_zz) = self.position(zeta, **kwargs_drift)

        
        # F
        
        x1 = x - xc
        y1 = y - yc

        c2 = np.cos(2*phi)
        s2 = np.sin(2*phi)

        e1 = e * c2
        e2 = e * s2
        
        E_xx = (1 + e**2)**0.5 - e1
        E_xy = - e2
        E_yx = - e2
        E_yy = (1 + e**2)**0.5 + e1

        EX1_x = E_xx * x1 + E_xy * y1
        EX1_y = E_yx * x1 + E_yy * y1
            
        F2 = EX1_x * x1 + EX1_y * y1
        F = F2**0.5

    
        # dF / d zeta

        # E'
        E_xx_e = e / (1 + e**2)**0.5 - np.cos(2*phi)
        E_xy_e = - np.sin(2*phi)
        #E_yx_e = E_xy_e
        E_yy_e = e / (1 + e**2)**0.5 + np.cos(2*phi)

        E_xx_phi = 2 * e2
        E_xy_phi = - 2 * e1
        #E_yx_phi = E_xy_phi
        E_yy_phi = - 2 * e2

        E_xx_z = e_z * E_xx_e + phi_z * E_xx_phi
        E_xy_z = e_z * E_xy_e + phi_z * E_xy_phi
        E_yx_z = E_xy_z
        E_yy_z = e_z * E_yy_e + phi_z * E_yy_phi

        # E' X1
        E_zX1_x = (E_xx_z * x1 + E_xy_z * y1)
        E_zX1_y = (E_yx_z * x1 + E_yy_z * y1)

        # E Xc'
        EXc_z_x = E_xx * xc_z + E_xy * yc_z
        EXc_z_y = E_yx * xc_z + E_yy * yc_z

        # Xc' E X1
        Xc_zEX1 = xc_z * EX1_x + yc_z * EX1_y

        # X1 E' X1
        X1E_zX1 = x1 * E_zX1_x + y1 * E_zX1_y
        
        F_z = (X1E_zX1 / 2 - Xc_zEX1) / F


        # Spatial gradients

        F_x = EX1_x / F
        F_y = EX1_y / F

    
        if second_derivatives:
            
            # d^2F / d zeta^2
        
            # E''
            E_xx_ee = (1 + e**2)**(-0.5) - e * (1 + e**2)**(-1.5)
            E_xy_ee = 0
            #E_yx_ee = 0
            E_yy_ee = E_xx_ee
        
            E_xx_ephi = 2 * s2
            E_xy_ephi = - 2 * c2
            #E_yx_ephi = E_xy_ephi
            E_yy_ephi = - 2 * s2
    
            E_xx_phiphi = 4 * e1
            E_xy_phiphi = 4 * e2
            #E_yx_phiphi = E_xy_phiphi
            E_yy_phiphi = - 4 * e1
            
            E_xx_zz = e_zz * E_xx_e + e_z**2 * E_xx_ee + 2 * e_z * phi_z * E_xx_ephi + phi_zz * E_xx_phi + phi_z**2 * E_xx_phiphi
            E_xy_zz = e_zz * E_xy_e + e_z**2 * E_xy_ee + 2 * e_z * phi_z * E_xy_ephi + phi_zz * E_xy_phi + phi_z**2 * E_xy_phiphi
            E_yx_zz = E_xy_zz
            E_yy_zz = e_zz * E_yy_e + e_z**2 * E_yy_ee + 2 * e_z * phi_z * E_yy_ephi + phi_zz * E_yy_phi + phi_z**2 * E_yy_phiphi
        
            # E'' X1
            E_zzX1_x = E_xx_zz * x1 + E_xy_zz * y1
            E_zzX1_y = E_yx_zz * x1 + E_yy_zz * y1
            
            Xc_zzEX1  = xc_zz * EX1_x  + yc_zz * EX1_y
            Xc_zE_zX1 = xc_z * E_zX1_x + yc_z * E_zX1_y
            Xc_zEXc_z = xc_z * EXc_z_x + yc_z * EXc_z_y
            X1E_zzX1  = x1 * E_zzX1_x  + y1 * E_zzX1_y
            
            F_zz = (-Xc_zzEX1 - 2 * Xc_zE_zX1 + Xc_zEXc_z + 0.5 * X1E_zzX1 - F_z**2) / F

        
            # rest of the Hessian
        
            F_xx = (E_xx - F_x * F_x) / F
            F_xy = (E_xy - F_x * F_y) / F
            F_yy = (E_yy - F_y * F_y) / F
            
            F_xz = (E_zX1_x -  EXc_z_x - F_x * F_z) / F
            F_yz = (E_zX1_y -  EXc_z_y - F_y * F_z) / F

        else:
            F_xx = F_xy = F_xz = F_yy = F_yz = F_zz = 0

        
        return F, (F_x, F_y, F_z), (F_xx, F_xy, F_xz, F_yy, F_yz, F_zz)


    def find_elliptical_radius(self, x, y, kwargs_ellipticity, kwargs_pointing_angle, kwargs_drift, N_iter=3, second_derivatives=True):
            """
            Iteratively solve zeta = F(x, zeta) for zeta.
            """
            
            zeta = (x**2 + y**2)**0.5 # first guess
            
            # get zeta iteratively
            for i in range(N_iter):
    
                (F,
                 (F_x, F_y, F_z),
                 (F_xx, F_xy, F_xz, F_yy, F_yz, F_zz)
                 ) = self.elliptical_radius_function(x, y, zeta,
                                                     kwargs_ellipticity,
                                                     kwargs_pointing_angle,
                                                     kwargs_drift,
                                                     second_derivatives)
                
                zeta1 = (F - zeta) / (1 - F_z)
                zeta2 = F_zz / 2 / (1 - F_z) * zeta1**2
                zeta += zeta1 + zeta2
    
            
            # gradient of zeta
            zeta_x = F_x / (1 - F_z)
            zeta_y = F_y / (1 - F_z)
    
            
            # Hessian of zeta
            if second_derivatives:
                zeta_xx = (F_xx + F_xz * zeta_x + F_xz * zeta_x + F_zz * zeta_x * zeta_x) / (1 - F_z)
                zeta_xy = (F_xy + F_xz * zeta_y + F_yz * zeta_x + F_zz * zeta_x * zeta_y) / (1 - F_z)
                zeta_yy = (F_yy + F_yz * zeta_y + F_yz * zeta_y + F_zz * zeta_y * zeta_y) / (1 - F_z)
            else:
                zeta_xx = zeta_xy = zeta_yy = 0
    
            
            return zeta, (zeta_x, zeta_y), (zeta_xx, zeta_xy, zeta_yy)


    def function(self, x, y, kwargs_ellipses, kwargs_radial):
        """

        :param x: x-coordinate in image plane
        :param y: y-coordinate in image plane
        :return: lensing potential
        """

        zeta, _, _ = self.get_elliptical_radius(x=x, y=y, N_iter=N_iter, second_derivatives=False, kwargs_ellipses)
        psi, _, _ = self.radial_functions(zeta)

        

    def derivatives(self, x, y, theta_E, gamma, e1, e2, center_x=0, center_y=0):
        """

        :param x: x-coordinate in image plane
        :param y: y-coordinate in image plane
        :param theta_E: Einstein radius
        :param gamma: power law slope
        :param e1: eccentricity component
        :param e2: eccentricity component
        :param center_x: profile center
        :param center_y: profile center
        :return: alpha_x, alpha_y
        """
        b, t, q, phi_G = self.param_conv(theta_E, gamma, e1, e2)
        # shift
        x_ = x - center_x
        y_ = y - center_y
        # rotate
        x__, y__ = util.rotate(x_, y_, phi_G)
        # evaluate
        f__x, f__y = self.epl_major_axis.derivatives(x__, y__, b, t, q)
        # rotate back
        f_x, f_y = util.rotate(f__x, f__y, -phi_G)
        return f_x, f_y

    def hessian(self, x, y, theta_E, gamma, e1, e2, center_x=0, center_y=0):
        """

        :param x: x-coordinate in image plane
        :param y: y-coordinate in image plane
        :param theta_E: Einstein radius
        :param gamma: power law slope
        :param e1: eccentricity component
        :param e2: eccentricity component
        :param center_x: profile center
        :param center_y: profile center
        :return: f_xx, f_xy, f_yx, f_yy
        """

        b, t, q, phi_G = self.param_conv(theta_E, gamma, e1, e2)
        # shift
        x_ = x - center_x
        y_ = y - center_y
        # rotate
        x__, y__ = util.rotate(x_, y_, phi_G)
        # evaluate
        f__xx, f__xy, f__yx, f__yy = self.epl_major_axis.hessian(x__, y__, b, t, q)
        # rotate back
        kappa = 1.0 / 2 * (f__xx + f__yy)
        gamma1__ = 1.0 / 2 * (f__xx - f__yy)
        gamma2__ = f__xy
        gamma1 = np.cos(2 * phi_G) * gamma1__ - np.sin(2 * phi_G) * gamma2__
        gamma2 = +np.sin(2 * phi_G) * gamma1__ + np.cos(2 * phi_G) * gamma2__
        f_xx = kappa + gamma1
        f_yy = kappa - gamma1
        f_xy = gamma2
        return f_xx, f_xy, f_xy, f_yy

    def mass_3d_lens(self, r, theta_E, gamma, e1=None, e2=None):
        """Computes the spherical power-law mass enclosed (with SPP routine)

        :param r: radius within the mass is computed
        :param theta_E: Einstein radius
        :param gamma: power-law slope
        :param e1: eccentricity component (not used)
        :param e2: eccentricity component (not used)
        :return: mass enclosed a 3D radius r.
        """
        return self.spp.mass_3d_lens(r, theta_E, gamma)

    def density_lens(self, r, theta_E, gamma, e1=None, e2=None):
        """Computes the density at 3d radius r given lens model parameterization. The
        integral in the LOS projection of this quantity results in the convergence
        quantity.

        :param r: radius within the mass is computed
        :param theta_E: Einstein radius
        :param gamma: power-law slope
        :param e1: eccentricity component (not used)
        :param e2: eccentricity component (not used)
        :return: mass enclosed a 3D radius r
        """
        return self.spp.density_lens(r, theta_E, gamma)


class EPLMajorAxis(LensProfileBase):
    """This class contains the function and the derivatives of the elliptical power law.

    .. math::
        \\kappa = (2-t)/2 * \\left[\\frac{b}{\\sqrt{q^2 x^2 + y^2}}\\right]^t

    where with :math:`t = \\gamma - 1` (from EPL class) being the projected power-law slope of the convergence profile,
    critical radius b, axis ratio q.

    Tessore & Metcalf (2015), https://arxiv.org/abs/1507.01819
    """

    param_names = ["b", "t", "q", "center_x", "center_y"]

    def __init__(self):
        super(EPLMajorAxis, self).__init__()

    def function(self, x, y, b, t, q):
        """Returns the lensing potential.

        :param x: x-coordinate in image plane relative to center (major axis)
        :param y: y-coordinate in image plane relative to center (minor axis)
        :param b: critical radius
        :param t: projected power-law slope
        :param q: axis ratio
        :return: lensing potential
        """
        # deflection from method
        alpha_x, alpha_y = self.derivatives(x, y, b, t, q)

        # deflection potential, eq. (15)
        psi = (x * alpha_x + y * alpha_y) / (2 - t)

        return psi

    def derivatives(self, x, y, b, t, q):
        """Returns the deflection angles.

        :param x: x-coordinate in image plane relative to center (major axis)
        :param y: y-coordinate in image plane relative to center (minor axis)
        :param b: critical radius
        :param t: projected power-law slope
        :param q: axis ratio
        :return: f_x, f_y
        """
        # elliptical radius, eq. (5)
        Z = np.empty(np.shape(x), dtype=complex)
        Z.real = q * x
        Z.imag = y
        R = np.abs(Z)
        R = np.maximum(R, 0.000000001)

        # angular dependency with extra factor of R, eq. (23)
        R_omega = Z * hyp2f1(1, t / 2, 2 - t / 2, -(1 - q) / (1 + q) * (Z / Z.conj()))

        # deflection, eq. (22)
        alpha = 2 / (1 + q) * (b / R) ** t * R_omega

        # return real and imaginary part
        alpha_real = np.nan_to_num(alpha.real, posinf=10**10, neginf=-(10**10))
        alpha_imag = np.nan_to_num(alpha.imag, posinf=10**10, neginf=-(10**10))

        return alpha_real, alpha_imag

    def hessian(self, x, y, b, t, q):
        """Hessian matrix of the lensing potential.

        :param x: x-coordinate in image plane relative to center (major axis)
        :param y: y-coordinate in image plane relative to center (minor axis)
        :param b: critical radius
        :param t: projected power-law slope
        :param q: axis ratio
        :return: f_xx, f_yy, f_xy
        """
        R = np.hypot(q * x, y)
        R = np.maximum(R, 0.00000001)
        r = np.hypot(x, y)

        cos, sin = x / r, y / r
        cos2, sin2 = cos * cos * 2 - 1, sin * cos * 2

        # convergence, eq. (2)
        kappa = (2 - t) / 2 * (b / R) ** t
        kappa = np.nan_to_num(kappa, posinf=10**10, neginf=-(10**10))

        # deflection via method
        alpha_x, alpha_y = self.derivatives(x, y, b, t, q)

        # shear, eq. (17), corrected version from arXiv/corrigendum
        gamma_1 = (1 - t) * (alpha_x * cos - alpha_y * sin) / r - kappa * cos2
        gamma_2 = (1 - t) * (alpha_y * cos + alpha_x * sin) / r - kappa * sin2
        gamma_1 = np.nan_to_num(gamma_1, posinf=10**10, neginf=-(10**10))
        gamma_2 = np.nan_to_num(gamma_2, posinf=10**10, neginf=-(10**10))

        # second derivatives from convergence and shear
        f_xx = kappa + gamma_1
        f_yy = kappa - gamma_1
        f_xy = gamma_2

        return f_xx, f_xy, f_xy, f_yy


class EPLQPhi(LensProfileBase):
    """Class to model a EPL sampling over q and phi instead of e1 and e2."""

    param_names = ["theta_E", "gamma", "q", "phi", "center_x", "center_y"]
    lower_limit_default = {
        "theta_E": 0,
        "gamma": 1.5,
        "q": 0,
        "phi": -np.pi,
        "center_x": -100,
        "center_y": -100,
    }
    upper_limit_default = {
        "theta_E": 100,
        "gamma": 2.5,
        "q": 1,
        "phi": np.pi,
        "center_x": 100,
        "center_y": 100,
    }

    def __init__(self):
        self._EPL = EPL()
        super(EPLQPhi, self).__init__()

    def function(self, x, y, theta_E, gamma, q, phi, center_x=0, center_y=0):
        """

        :param x: x-coordinate in image plane
        :param y: y-coordinate in image plane
        :param theta_E: Einstein radius
        :param gamma: power law slope
        :param q: axis ratio
        :param phi: position angle
        :param center_x: profile center
        :param center_y: profile center
        :return: lensing potential
        """
        e1, e2 = param_util.phi_q2_ellipticity(phi, q)
        return self._EPL.function(x, y, theta_E, gamma, e1, e2, center_x, center_y)

    def derivatives(self, x, y, theta_E, gamma, q, phi, center_x=0, center_y=0):
        """

        :param x: x-coordinate in image plane
        :param y: y-coordinate in image plane
        :param theta_E: Einstein radius
        :param gamma: power law slope
        :param q: axis ratio
        :param phi: position angle
        :param center_x: profile center
        :param center_y: profile center
        :return: alpha_x, alpha_y
        """
        e1, e2 = param_util.phi_q2_ellipticity(phi, q)
        return self._EPL.derivatives(x, y, theta_E, gamma, e1, e2, center_x, center_y)

    def hessian(self, x, y, theta_E, gamma, q, phi, center_x=0, center_y=0):
        """

        :param x: x-coordinate in image plane
        :param y: y-coordinate in image plane
        :param theta_E: Einstein radius
        :param gamma: power law slope
        :param q: axis ratio
        :param phi: position angle
        :param center_x: profile center
        :param center_y: profile center
        :return: f_xx, f_xy, f_yx, f_yy
        """
        e1, e2 = param_util.phi_q2_ellipticity(phi, q)
        return self._EPL.hessian(x, y, theta_E, gamma, e1, e2, center_x, center_y)

    def mass_3d_lens(self, r, theta_E, gamma, q=None, phi=None):
        """Computes the spherical power-law mass enclosed (with SPP routine).

        :param r: radius within the mass is computed
        :param theta_E: Einstein radius
        :param gamma: power-law slope
        :param q: axis ratio (not used)
        :param phi: position angle (not used)
        :return: mass enclosed a 3D radius r.
        """
        return self._EPL.mass_3d_lens(r, theta_E, gamma)

    def density_lens(self, r, theta_E, gamma, q=None, phi=None):
        """Computes the density at 3d radius r given lens model parameterization. The
        integral in the LOS projection of this quantity results in the convergence
        quantity.

        :param r: radius within the mass is computed
        :param theta_E: Einstein radius
        :param gamma: power-law slope
        :param q: axis ratio (not used)
        :param phi: position angle (not used)
        :return: mass enclosed a 3D radius r
        """
        return self._EPL.density_lens(r, theta_E, gamma)
