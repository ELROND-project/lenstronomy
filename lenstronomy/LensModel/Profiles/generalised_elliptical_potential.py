__author__ = "pierrefleury"

import numpy as np
from lenstronomy.LensModel.Profiles.base_profile import LensProfileBase
from inspect import signature

__all__ = ["GEP"]

_supported_parameterizations = ['rectangular', 'polar']
_supported_ellipticity_models = ['linear', 'quadratic', 'exponential']
_supported_pointing_angle_models = ['linear', 'exponential', 'arctan']
_supported_position_models = ['linear', 'quadratic']
_supported_radial_profiles = ['power_law', 'cored_power_law']


class GEP(LensProfileBase):
    """
    Generalised elliptical potential. Docstring to be written.
    """

    # To be completed?
    #param_names = []
    #lower_limit_default = {}
    #upper_limit_default = {}


    def __init__(self,
                 parameterization='rectangular',
                 ellipticity_model='linear',
                 pointing_angle_model=None,
                 position_model='linear',
                 radial_potential='power_law',
                 N_iter=3):

        super(GEP, self).__init__()

        self.parameterization     = parameterization
        self.ellipticity_model    = ellipticity_model
        self.pointing_angle_model = pointing_angle_model
        self.position_model       = position_model
        self.radial_potential     = radial_potential

        # number of iterations for numerical determination of the elliptical radius
        self.N_iter = N_iter

        # define the functions giving complex ellipticity and central position of
        # the isopotential contours, and the radial potential profile,
        # as a function of the elliptical radius of the contours
        self.ellipticities    = self._set_ellipticities()
        self.position         = self._set_position()
        self.radial_potential = self._set_radial_potential()

        # get the parameter names and their upper/lower limits
        self.param_names = (self.params_ellipticities
                            + self.params_position
                            + self.params_radial_potential)
        self.lower_limit_default = (self.lower_ellipticities |
                                    self.lower_position |
                                    self.lower_radial_potential)
        self.upper_limit_default = (self.upper_ellipticities |
                                    self.upper_position |
                                    self.upper_radial_potential)


    def _set_ellipticities(self):
        """
        Defines e1(zeta) and e2(zeta), which is the ellipicity of the isopotential contours,
        as a function if their elliptical radius, zeta, given a parameterization ('rectangular' or 'polar')
        and the kwarg 'ellipticity_model' (and 'pointing_angle_model' if the parameterization is 'polar')
        which are given when creating this class.
        """

        if self.parameterization == 'rectangular':


            if self.ellipticity_model == 'linear':

                self.params_ellipticities = ['e1_0', 'e2_0', 'e1_1', 'e2_1']
                self.lower_ellipticities  = {param: -1.0 for param in self.params_ellipticities}
                self.upper_ellipticities  = {param: 1.0 for param in self.params_ellipticities}

                def ellipticities(zeta, e1_0, e2_0, e1_1, e2_1, **other_kwargs):

                    e1    = e1_0 + e1_1 * zeta
                    e2    = e2_0 + e2_1 * zeta

                    e1_z  = e1_1
                    e2_z  = e2_1

                    e1_zz = 0
                    e2_zz = 0
                
                    return (e1, e2), (e1_z, e2_z), (e1_zz, e2_zz)

                
            elif self.ellipticity_model == 'quadratic':
            
                self.params_ellipticities = ['e1_0', 'e2_0', 'e1_1', 'e2_1', 'e1_2', 'e2_2']
                self.lower_ellipticities  = {param: -1.0 for param in self.params_ellipticities}
                self.upper_ellipticities  = {param: 1.0 for param in self.params_ellipticities}

                def ellipticities(zeta, e1_0, e2_0, e1_1, e2_1, e1_2, e2_2, **other_kwargs):

                    e1    = e1_0 + e1_1 * zeta + 0.5 * e1_2 * zeta**2
                    e2    = e2_0 + e2_1 * zeta + 0.5 * e2_2 * zeta**2

                    e1_z  = e1_1 + e1_2 * zeta
                    e2_z  = e2_1 + e2_2 * zeta

                    e1_zz = e1_2
                    e2_zz = e2_2
                
                    return (e1, e2), (e1_z, e2_z), (e1_zz, e2_zz)

    
            elif self.ellipticity_model == 'exponential':

                self.params_ellipticities = ['e1_0', 'e2_0', 'e1_inf', 'e2_inf', 'Dzeta_e1', 'Dzeta_e2']
                self.lower_ellipticities  = {'e1_0': -1.0, 'e2_0': -1.0,
                                             'e1_inf': -1.0, 'e2_inf': -1.0,
                                             'Dzeta_e1': 0.01, 'Dzeta_e2': 0.01}
                self.upper_ellipticities  = {'e1_0': 1.0, 'e2_0': 1.0,
                                             'e1_inf': 1.0, 'e2_inf': 1.0,
                                             'Dzeta_e1': 100, 'Dzeta_e2': 100}
          
                def ellipticities(zeta, e1_0, e2_0, e1_inf, e2_inf, Dzeta_e1, Dzeta_e2, **other_kwargs):

                    e1    = e1_inf + (e1_0 - e1_inf) * np.exp(-zeta / Dzeta_e1)
                    e1_z  = - (e1 - e1_inf) / Dzeta_e1
                    e1_zz = - e1_z / Dzeta_e1

                    e2    = e2_inf + (e2_0 - e2_inf) * np.exp(-zeta / Dzeta_e2)
                    e2_z  = - (e2 - e2_inf) / Dzeta_e2
                    e2_zz = - e2_z / Dzeta_e2

                    return (e1, e2), (e1_z, e2_z), (e1_zz, e2_zz)


            else:
                raise ValueError(
                    """The ellipticity model {} is not valid.
                    Choose amongst:
                    {}""".format(self.ellipticity_model, _supported_ellipticity_models))


        elif self.parameterization == 'polar':

            # first determine the magnitude and pointing angle of the complex ellipticity
            self.ellipticity    = self._set_ellipticity()
            self.pointing_angle = self._set_pointing_angle()

            # then turn them into rectangular components
            self.params_ellipticities = self.params_ellipticity + self.params_pointing_angle
            self.lower_ellipticities  = self.lower_ellipticity | self.lower_pointing_angle
            self.upper_ellipticities  = self.upper_ellipticity | self.upper_pointing_angle

            def ellipticities(zeta, **kwargs):

                e, e_z, e_zz       = self.ellipticity(zeta, **kwargs)
                phi, phi_z, phi_zz = self.pointing_angle(zeta, **kwargs)

                e1 = e * np.cos(2 * phi)
                e2 = e * np.sin(2 * phi)

                e1_z = e_z * np.cos(2 * phi) - 2 * phi_z * e2
                e2_z = e_z * np.sin(2 * phi) + 2 * phi_z * e1

                e1_zz = (e_zz * np.cos(2 * phi)
                        - 4 * e_z * phi_z * np.sin(2 * phi)
                        - 2 * phi_zz * e2
                        - 4 * phi_z**2 * e1
                        )
                e2_zz = (e_zz * np.sin(2 * phi)
                        + 4 * e_z * phi_z * np.cos(2 * phi)
                        + 2 * phi_zz * e1
                        - 4 * phi_z**2 * e2
                        )

                return (e1, e2), (e1_z, e2_z), (e1_zz, e2_zz)


        else:
            raise ValueError(
            """The parameterization {} is invalid, choose amongst {}.
            """.format(self.parameterization, _supported_parameterizations)
            )


        return ellipticities


    def _set_ellipticity(self):
            """
            Defines ellipticity(zeta), which is the magnitude of the ellipticity of the
            isopotential contours, as a function if their elliptical radius, zeta,
            from the kwarg 'ellipticity_model' given when creating this class.

            This is only relevant in the 'polar' parameterization
            """

    
            if self.ellipticity_model == 'linear':
    
                self.params_ellipticity = ['e_0', 'e_1']
                self.lower_ellipticity = {'e_0': 0.0, 'e_1': -1.0}
                self.upper_ellipticity = {'e_0': 1.0, 'e_1': 1.0}

                def ellipticity(zeta, e_0, e_1, **other_kwargs):
                
                    e    = e_0 + e_1 * zeta
                    e_z  = e_1
                    e_zz = 0
                
                    return e, e_z, e_zz


            elif self.ellipticity_model == 'quadratic':
                
                self.params_ellipticity = ['e_0', 'e_1', 'e_2']
                self.lower_ellipticity = {'e_0': 0.0, 'e_1': -1.0, 'e_2': -1.0}
                self.upper_ellipticity = {'e_0': 1.0, 'e_1': 1.0, 'e_2': 1.0}

                def ellipticity(zeta, e_0, e_1, e_2, **other_kwargs):
                
                    e    = e_0 + e_1 * zeta + 0.5 * e_2 * zeta**2
                    e_z  = e_1 + e_2 * zeta
                    e_zz = e_2
                
                    return e, e_z, e_zz

        
            elif self.ellipticity_model == 'exponential':
    
                self.params_ellipticity = ['e_0', 'e_inf', 'Dzeta_e']
                self.lower_ellipticity = {'e_0': 0.0, 'e_inf': -1.0, 'Dzeta_e': 0.01}
                self.upper_ellipticity = {'e_0': 1.0, 'e_inf': 1.0, 'Dzeta_e': 100}

                def ellipticity(zeta, e_0, e_inf, Dzeta_e, **other_kwargs):
    
                    e    = e_inf + (e_0 - e_inf) * np.exp(-zeta / Dzeta_e)
                    e_z  = - (e - e_inf) / Dzeta_e
                    e_zz = - e_z / Dzeta_e
    
                    return e, e_z, e_zz
    
            else:
                raise ValueError(
                    """The ellipticity model {} is not valid.
                    Choose amongst:
                    {}""".format(self.ellipticity_model, _supported_ellipticity_models))  
    
            return ellipticity


    def _set_pointing_angle(self):
        """
        Defines pointing_angle(zeta), i.e. the direction of the semi-major axis of the isopotential contours,
        as a function if their elliptical radius, zeta, from the kwarg 'pointing_angle_model'
        given when creating this class.

        This is only relevant in the 'polar' parameterization.
        """


        if self.pointing_angle_model == 'linear':

            self.params_pointing_angle = ['phi_0', 'phi_z']
            self.lower_pointing_angle = {'phi_0': -np.pi, 'phi_z': -5.0}
            self.upper_pointing_angle = {'phi_0': np.pi, 'phi_z': 5.0}

            def pointing_angle(zeta, phi_0, phi_z, **other_kwargs):

                phi    = phi_0 + phi_z * zeta
                phi_zz = 0
            
                return phi, phi_z, phi_zz


        elif self.pointing_angle_model == 'exponential':

            self.params_pointing_angle = ['phi_inf', 'phi_0', 'Dzeta_phi']
            self.lower_pointing_angle = {'phi_inf': -np.pi, 'phi_0': -np.pi, 'Dzeta_phi': 0.01}
            self.upper_pointing_angle = {'phi_inf': np.pi, 'phi_0': np.pi, 'Dzeta_phi': 100}

            def pointing_angle(zeta, phi_inf, phi_0, Dzeta_phi, **other_kwargs):
            
                phi    = phi_inf + (phi_0 - phi_inf) * np.exp(-zeta / Dzeta_phi)
                phi_z  = - (phi - phi_inf) / Dzeta_phi
                phi_zz = - phi_z / Dzeta_phi
                        
                return phi, phi_z, phi_zz

        
        elif self.pointing_angle_model == 'arctan':

            self.params_pointing_angle = ['phi_0', 'Dphi', 'zeta_0', 'Dzeta_phi']
            self.lower_pointing_angle = {'phi_0': -np.pi, 'Dphi': 0.0, 'zeta_0': -5, 'Dzeta_phi': 0.01}
            self.upper_pointing_angle = {'phi_0': np.pi, 'Dphi': 2*np.pi, 'zeta_0': 5, 'Dzeta_phi': 100}

            def pointing_angle(zeta, phi_0, Dphi, zeta_0, Dzeta_phi, **other_kwargs):
                    
                phi    = phi_0 + 4 * Dphi / np.pi * np.arctan((zeta - zeta_0) / Dzeta_phi)
                phi_z  = 4 * Dphi / np.pi / Dzeta_phi / (1 + (zeta - zeta_0)**2 / Dzeta_phi**2)
                phi_zz = - np.pi * (zeta - zeta_0) * phi_z**2 / 2 / Dphi / Dzeta_phi
                    
                return phi, phi_z, phi_zz

        
        else:
            raise ValueError(
                    """The pointing-angle model {} is not valid.
                    Choose amongst:
                    {}""".format(self.pointing_angle_model, _supported_pointing_angle_models))

        return pointing_angle


    def _set_position(self):
        """
        Defines position(zeta), i.e. the coordinates of the centre of isopotential contours,
        as a function if their elliptical radius, zeta, from the kwarg 'pointing_angle_model'
        given when creating this class.
        """

        if self.position_model == 'linear':

            self.params_position = ['center_x', 'center_y', 'v_x', 'v_y']
            self.lower_position = {'center_x': -100, 'center_y':100, 'v_x': -0.5, 'v_y': -0.5}
            self.upper_position = {'center_x':100, 'center_y':100, 'v_x': 0.5, 'v_y': 0.5}

            def position(zeta, center_x, center_y, v_x, v_y, **other_kwargs):
            
                xc    = center_x + v_x * zeta
                xc_z  = v_x
                xc_zz = 0
                                
                yc    = center_y + v_y * zeta
                yc_z  = v_y
                yc_zz = 0
            
                return (xc, yc), (xc_z, yc_z), (xc_zz, yc_zz)

            
        elif self.position_model == 'quadratic':
        
            self.params_position = ['center_x', 'center_y', 'v_x', 'v_y', 'a_x', 'a_y']
            self.lower_position = {'center_x': -100, 'center_y': 100,
                                   'v_x': -0.5, 'v_y': -0.5,
                                   'a_x': -0.5, 'a_y': -0.5}
            self.upper_position = {'center_x': 100, 'center_y': 100,
                                   'v_x': 0.5, 'v_y': 0.5,
                                   'a_x': 0.5, 'a_y': 0.5}
            
            def position(zeta, center_x, center_y, v_x, v_y, a_x, a_y, **other_kwargs):
            
                xc    = center_x + v_x * zeta + 0.5 * a_x * zeta**2
                xc_z  = v_x + a_x * zeta
                xc_zz = a_x
                                
                yc    = center_y + v_y * zeta + 0.5 * a_y * zeta**2
                yc_z  = v_y + a_y * zeta
                yc_zz = a_y
            
                return (xc, yc), (xc_z, yc_z), (xc_zz, yc_zz)
        
        else:
            raise ValueError(
                """The drift model {} is not valid.
                Choose amongst:
                {}""".format(self.position_model, _supported_position_models))

        return position


    def _set_radial_potential(self):
        """
        Defines potential(zeta), i.e. the lensing potential as a function if their elliptical radius,
        zeta, from the kwarg 'radial_potential' given when creating this class.
        """


        if self.radial_potential == 'power_law':

            self.params_radial_potential = ['theta_E', 'gamma']
            self.lower_radial_potential = {'theta_E': 0.01, 'gamma': 1.5}
            self.upper_radial_potential = {'theta_E': 20, 'gamma': 2.5}

            def radial_potential(zeta, theta_E, gamma, **other_kwargs):
            
                psi    = zeta**(3 - gamma) * theta_E**(gamma-1) / (3 - gamma)
                psi_z  = zeta**(2 - gamma) * theta_E**(gamma-1)
                psi_zz = zeta**(1 - gamma) * theta_E**(gamma-1) * (2 - gamma)
    
                return psi, psi_z, psi_zz


        elif self.radial_potential == 'cored_power_law':

            self.params_radial_potential = ['theta_E', 'theta_core', 'sharpness', 'outer_slope']
            self.lower_radial_potential = {'theta_E': 0.01, 'theta_core': 0.001, 'sharpness': 1,'outer_slope': 1.5}
            self.upper_radial_potential = {'theta_E': 20, 'theta_core': 10, 'sharpness': 4, 'outer_slope': 2.5}

            def radial_potential(zeta, theta_E, theta_core, sharpness, outer_slope, **other_kwargs):
            
                power = (3 - outer_slope) / sharpness
    
                # normalisation to ensure that the Einstein radius is theta_E
                R = theta_core / theta_E
                psi0 = theta_E**2 / (3 - outer_slope) * R**sharpness * (1 + R**(-sharpness))**(1 - power)

                psi    = psi0 * (1 + (zeta/theta_core)**sharpness)**power
    
                psi_z  = theta_E * (zeta/theta_E)**(sharpness-1) * (
                        (theta_core**sharpness + zeta**sharpness)/(theta_core**sharpness + theta_E**sharpness))**(power - 1)
    
                psi_zz = (sharpness - 1 + (3 - outer_slope - sharpness)
                            * zeta**sharpness / (theta_core**sharpness + zeta**sharpness)) * psi_z / zeta

                return psi, psi_z, psi_zz

            
        else:
            raise ValueError(
                """The radial potential model {} is not valid.
                Choose amongst:
                {}""".format(self.radial_potential, _supported_radial_profiles))


        return radial_potential


    def elliptical_radius_function(self, x, y, zeta, second_derivatives=True, **kwargs):
        """
        Define F such that zeta = F(zeta; x, y)
        Returns F and its first and second derivatives with respect to zeta, x and y
        """

        # properties of the ellipse at zeta

        (e1, e2), (e1_z, e2_z), (e1_zz, e2_zz) = self.ellipticities(zeta, **kwargs)
        (xc, yc), (xc_z, yc_z), (xc_zz, yc_zz) = self.position(zeta, **kwargs)

        
        # F
        
        x1 = x - xc
        y1 = y - yc
        esq = e1**2 + e2**2
        
        E_xx = (1 + esq)**0.5 - e1
        E_xy = - e2
        E_yx = - e2
        E_yy = (1 + esq)**0.5 + e1

        EX1_x = E_xx * x1 + E_xy * y1
        EX1_y = E_yx * x1 + E_yy * y1
            
        F2 = EX1_x * x1 + EX1_y * y1
        F = F2**0.5

    
        # dF / d zeta

        # E_ei = dE/dei

        E_xx_e1 = e1 * (1 + esq)**(-0.5) - 1
        E_xy_e1 = 0
        #E_yx_e1 = 0
        E_yy_e1 = e1 * (1 + esq)**(-0.5) + 1

        E_xx_e2 = e2 * (1 + esq)**(-0.5)
        E_xy_e2 = -1
        #E_yx_e2 = -1
        E_yy_e2 = e2 * (1 + esq)**(-0.5)

        # E_z

        E_xx_z = e1_z * E_xx_e1 + e2_z * E_xx_e2
        E_xy_z = e1_z * E_xy_e1 + e2_z * E_xy_e2
        E_yx_z = E_xy_z
        E_yy_z = e1_z * E_yy_e1 + e2_z * E_yy_e2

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

    
        if second_derivatives is True:
            
            # d^2F / d zeta^2
        
            # E''
            E_xx_e1e1 = (1 + e2**2) * (1 + esq)**(-1.5)
            E_xy_e1e1 = 0
            #E_yx_e1e1 = 0
            E_yy_e1e1 = E_xx_e1e1
        
            E_xx_e2e2 = (1 + e1**2) * (1 + esq)**(-1.5)
            E_xy_e2e2 = 0
            #E_yx_e2e2 = 0
            E_yy_e2e2 = E_xx_e2e2

            E_xx_e1e2 = - e1 * e2 * (1 + esq)**(-1.5)
            E_xy_e1e2 = 0
            #E_yx_e1e2 = 0
            E_yy_e1e2 = E_xx_e1e2
            
            E_xx_zz = e1_zz * E_xx_e1 + e2_zz * E_xx_e2 + e1_z**2 * E_xx_e1e1 + 2 * e1_z * e2_z * E_xx_e1e2 + e2_z**2 * E_xx_e2e2
            E_xy_zz = e1_zz * E_xy_e1 + e2_zz * E_xy_e2 + e1_z**2 * E_xy_e1e1 + 2 * e1_z * e2_z * E_xy_e1e2 + e2_z**2 * E_xy_e2e2
            E_yx_zz = E_xy_zz
            E_yy_zz = e1_zz * E_yy_e1 + e2_zz * E_yy_e2 + e1_z**2 * E_yy_e1e1 + 2 * e1_z * e2_z * E_yy_e1e2 + e2_z**2 * E_yy_e2e2
        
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


    def find_elliptical_radius(self, x, y, N_iter=3, second_derivatives=True, **kwargs):
            """
            Iteratively solve zeta = F(x, y; zeta) for zeta.
            """
            
            zeta = (x**2 + y**2)**0.5 # first guess
            
            # get zeta iteratively
            for i in range(N_iter):
    
                (F,
                 (F_x, F_y, F_z),
                 (F_xx, F_xy, F_xz, F_yy, F_yz, F_zz)
                 ) = self.elliptical_radius_function(x=x, y=y, zeta=zeta, second_derivatives=second_derivatives, **kwargs)
                
                zeta1 = (F - zeta) / (1 - F_z)
                zeta2 = F_zz / 2 / (1 - F_z) * zeta1**2
                zeta += zeta1 + zeta2
    
            
            # gradient of zeta
            zeta_x = F_x / (1 - F_z)
            zeta_y = F_y / (1 - F_z)
    
            
            # Hessian of zeta
            if second_derivatives is True:
                zeta_xx = (F_xx + F_xz * zeta_x + F_xz * zeta_x + F_zz * zeta_x * zeta_x) / (1 - F_z)
                zeta_xy = (F_xy + F_xz * zeta_y + F_yz * zeta_x + F_zz * zeta_x * zeta_y) / (1 - F_z)
                zeta_yy = (F_yy + F_yz * zeta_y + F_yz * zeta_y + F_zz * zeta_y * zeta_y) / (1 - F_z)
            else:
                zeta_xx = zeta_xy = zeta_yy = 0
    
            
            return zeta, (zeta_x, zeta_y), (zeta_xx, zeta_xy, zeta_yy)


    def function(self, x, y, **kwargs):
        """

        :param x: x-coordinate in image plane
        :param y: y-coordinate in image plane
        :return: lensing potential
        """

        # sort the kwargs
        #kwargs_ellipticity      = {key: kwargs[key] for key in self.keys_ellipticity}
        #kwargs_pointing_angle   = {key: kwargs[key] for key in self._pointing_angle}
        #kwargs_position         = {key: kwargs[key] for key in self.keys_position}
        #kwargs_radial_potential = {key: kwargs[key] for key in self.keys__radial_potential}

        zeta, _, _ = self.find_elliptical_radius(x=x, y=y, N_iter=3, second_derivatives=False, **kwargs)
        psi, _, _  = self.radial_potential(zeta, **kwargs)

        return psi

        

    def derivatives(self, x, y, **kwargs):
        """

        :param x: x-coordinate in image plane
        :param y: y-coordinate in image plane
        :return: alpha_x, alpha_y
        """

        zeta, (zeta_x, zeta_y), _ = self.find_elliptical_radius(x=x, y=y, N_iter=3, second_derivatives=False, **kwargs)
        _, psi_z, _ = self.radial_potential(zeta, **kwargs)
        
        # displacement
        alpha_x = psi_z * zeta_x
        alpha_y = psi_z * zeta_y
        
        return alpha_x, alpha_y


    def hessian(self, x, y, **kwargs):
        """

        :param x: x-coordinate in image plane
        :param y: y-coordinate in image plane
        :return: f_xx, f_xy, f_yx, f_yy
        """

        (zeta,
         (zeta_x, zeta_y),
         (zeta_xx, zeta_xy, zeta_yy)) = self.find_elliptical_radius(x=x, y=y,
                                            N_iter=3, second_derivatives=True,
                                            **kwargs)
        _, psi_z, psi_zz = self.radial_potential(zeta, **kwargs)

        f_xx = psi_zz * zeta_x * zeta_x + psi_z * zeta_xx
        f_xy = psi_zz * zeta_x * zeta_y + psi_z * zeta_xy
        f_yy = psi_zz * zeta_y * zeta_y + psi_z * zeta_yy     
    
        return f_xx, f_xy, f_xy, f_yy