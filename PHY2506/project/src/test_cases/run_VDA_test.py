# add the src header to pythonpath
############################################################
import sys
sys.path.append(".")

# import standard modules
############################################################
    # full libraries
import numpy as np
import scipy as sp
import pandas as pd
import matplotlib.pyplot as plt
import warnings
    # sublibraries
from scipy.sparse import csr_matrix


# import personal files
############################################################
    # specific functions
from src.data_assimilation.generate_DA_data import generate_data
from src.data_assimilation.transient_data_assimilation import variational_DA_transient
from src.source_functions.source_functions import gaussian_x_multiplied_by_u, linear_u
from src.source_functions.source_function_derivatives import gaussian_x_multiplied_by_u_du, gaussian_x_multiplied_by_u_dk, linear_u_du, linear_u_dk
        # legendre polynomials
from src.source_functions.source_functions import legendre_polynomials, get_legendre_coefficients
from src.source_functions.source_function_derivatives import legendre_du, legendre_dk



############################################################
############################################################
# Generate data
############################################################
############################################################

# direct solver inputs
n_points=200
x = np.linspace(-1,1,n_points)
u = np.zeros(len(x)) # np.append(1*np.ones(int(n_points/2)), -1*np.ones(int(n_points/2)))#100*sp.stats.norm.pdf(x, scale=0.25) #np.zeros(len(x))#-x**2+1

# source function
linear_source=False
if linear_source:
    source_parameters = [-0.5]
    S_fcn = linear_u
    S_fcn_du = linear_u_du
    S_fcn_dk = linear_u_dk
    output_data_files = "data/test_linear"
    t_f=2.8
else:
    source_parameters = [-1,0,0.5]
    S_fcn = gaussian_x_multiplied_by_u
    S_fcn_du = gaussian_x_multiplied_by_u_du
    S_fcn_dk = gaussian_x_multiplied_by_u_dk
    output_data_files = "data/test"
    t_f=2.5

use_legendre_polynomials = True
if use_legendre_polynomials:
    output_data_files += '_legendre'


# system parameters
kin_viscosity = 1e-5
BCs = [1,-1]

# solver parameters
n_iter = 10000
C = 0.2
convergence_threshold = 1e-6

# type of solve (steady or transient)
solve_type='steady'
solve_type='transient'

# measurement locations
num_measurements = 40
measurement_locations = np.linspace(-1,1,num_measurements)

generate_data(  
                solve_type, u, x,                                                           # direct functional inputs
                S_fcn, source_parameters,                                                   # source function and parameters
                kin_viscosity, BCs,                                                         # additional system parameters
                n_iter, C, convergence_threshold,                                           # solver parameters for steady solver
                t_f=t_f, data_save_interval=0.1,                                            # solver parameters for transient solve
                verbose=False, plot_values=True,                                            # midstream outputs
                output_filename=output_data_files,                                          # data locations
                measurement_locations=measurement_locations, random_seed=42, SNR=0.1        # noisy measurement generation
             )



############################################################
############################################################
# VDA test case
############################################################
############################################################

if linear_source:
    source_parameters_initial = [-0.9]
else:
    source_parameters_initial = [-1.5, 0.4, 0.25]

verbose=True


if use_legendre_polynomials:
    num_legendre_coeffs = 6
    num_VDA_iterations = 10

    u_for_leg_fit = S_fcn(1, x, source_parameters_initial)

    leg_coeffs = get_legendre_coefficients(u_for_leg_fit, x, num_legendre_coeffs)

    plt.plot(x, u_for_leg_fit, '--k', label="True Source")
    plt.plot(x, legendre_polynomials(1, x, leg_coeffs), label="Fit")
    plt.legend()
    plt.grid(True, alpha=0.7)
    plt.show()
    plt.close()

    S_fcn = legendre_polynomials
    S_fcn_du = legendre_du
    S_fcn_dk = legendre_dk

    parameter_covariance_matrix = 20*np.eye(len(leg_coeffs))
    obs_cov_function = np.eye(num_measurements)
    
    variational_DA_transient(   
                                output_data_files, S_fcn, leg_coeffs, S_fcn_du, S_fcn_dk,
                                parameter_covariance_matrix, obs_cov_function, C, kin_viscosity, BCs,
                                verbose=verbose,
                                num_VDA_iterations=num_VDA_iterations
                            )
    

else:

    parameter_covariance_matrix = np.eye(len(source_parameters_initial))
    obs_cov_function = np.eye(num_measurements)

    variational_DA_transient(   
                                output_data_files, S_fcn, source_parameters_initial, S_fcn_du, S_fcn_dk,
                                parameter_covariance_matrix, obs_cov_function, C, kin_viscosity, BCs,
                                verbose=verbose
                            )


