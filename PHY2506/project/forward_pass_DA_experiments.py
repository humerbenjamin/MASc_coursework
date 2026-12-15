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
from src.viscous_burgers_solver.transient_solver import transient_solve
from src.postprocessing.plot_forward_model import plot_transient_solve_single_run_forward

from src.source_functions.source_functions import linear_u



############################################################
############################################################
# Generate data
############################################################
############################################################

# change plotting font
plt.rcParams.update({
    'font.family': 'STIXGeneral',
    'mathtext.fontset': 'stix',
})

plt.rcParams.update({
    'font.size': 18,
    'axes.titlesize': 20,
    'axes.labelsize': 20,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'legend.fontsize': 16,
    'figure.titlesize': 22
})

# direct solver inputs
n_points=200
x = np.linspace(-1,1,n_points)
u = np.zeros(len(x)) # np.append(1*np.ones(int(n_points/2)), -1*np.ones(int(n_points/2)))#100*sp.stats.norm.pdf(x, scale=0.25) #np.zeros(len(x))#-x**2+1
t_f_shock = 3.0

# system parameters
kin_viscosity = 0 #1e-5
BCs_shock = [1,-1]

# solver parameters
n_iter = 10000
C = 0.2
convergence_threshold = 1e-6

data_save_interval = 0.2

# type of solve (steady or transient)
solve_type='steady'
solve_type='transient'

# measurement locations
measurement_locations = np.linspace(-1,1,40)

# generate_data(  
#                 solve_type, u, x,                                                           # direct functional inputs
#                 S_fcn, source_parameters,                                                   # source function and parameters
#                 kin_viscosity, BCs,                                                         # additional system parameters
#                 n_iter, C, convergence_threshold,                                           # solver parameters for steady solver
#                 t_f=1.5, data_save_interval=0.1,                                            # solver parameters for transient solve
#                 verbose=False, plot_values=True,                                            # midstream outputs
#                 output_filename=output_data_files,                                          # data locations
#                 measurement_locations=measurement_locations, random_seed=42, SNR=0.1        # noisy measurement generation
#              )


# shock wave with linear u
df, df_ic, df_resid, df_alldata = transient_solve(
        u, x, t_f_shock, linear_u, [-0.5],                         # equation settings
        C, kin_viscosity, BCs_shock,                    # boundary conditions and parameters
        False, data_save_interval, False, 1, False,     # data saving settings
        False
    )

plot_transient_solve_single_run_forward(df, df_ic)


# # rarefaction wave
# u = -1* df.u[df.t == max(df.t)].to_numpy()
# t_f_rarefaction = 4.0
# BCs_rarefaction = [-1,1]


# df, df_ic, df_resid, df_alldata = transient_solve(
#         u, x, t_f_rarefaction, S, [],                           # equation settings
#         C, kin_viscosity, BCs_rarefaction,                      # boundary conditions and parameters
#         False, data_save_interval, False, 1, False,             # data saving settings
#         False
#     )

# plot_transient_solve_single_run_forward(df, df_ic)