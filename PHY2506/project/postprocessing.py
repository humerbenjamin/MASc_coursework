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
from src.postprocessing.plot_parameter_evolution import plot_source_function_evolution, plot_evolution_of_parameters
from src.postprocessing.plot_input_data import make_synthetic_data_plot
from src.postprocessing.plot_forward_model import plot_transient_solve_single_run_forward
from src.postprocessing.plot_errors import plot_error_over_time, plot_parameter_sweep

    # source functions
from src.source_functions.source_functions import gaussian_x_multiplied_by_u, legendre_polynomials, get_legendre_coefficients


# change plotting font
plt.rcParams.update({
    'font.family': 'STIXGeneral',
    'mathtext.fontset': 'stix',
})

plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 20,
    'axes.labelsize': 16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 12,
    'figure.titlesize': 22
})


plot_default_case=False
if plot_default_case:
    output_file = "data/test"
    k_hist_df = pd.read_csv(f"{output_file}_k_history.csv")
    df_ic = pd.read_csv(f"{output_file}_rawdata_IC.csv")
    df = pd.read_csv(f"{output_file}_rawdata.csv")
    df_noisy = pd.read_csv(f"{output_file}_measurements_noisy.csv")
    x = df_ic.x.to_numpy()

    k_exact = [-1,0,0.5]

    s_function = gaussian_x_multiplied_by_u

    plot_source_function_evolution(x, s_function, k_exact, k_hist_df)

    plot_evolution_of_parameters(k_exact, k_hist_df)

    make_synthetic_data_plot(df, df_noisy)

    plot_transient_solve_single_run_forward(df, df_ic)



# for legendre polynomials
plot_legendre_case = True
if plot_legendre_case:
    # load in dataframes
    output_file = "data/test_legendre"
    k_hist_df = pd.read_csv(f"{output_file}_k_history.csv")
    df_ic = pd.read_csv(f"{output_file}_rawdata_IC.csv")
    df = pd.read_csv(f"{output_file}_rawdata.csv")
    df_noisy = pd.read_csv(f"{output_file}_measurements_noisy.csv")
    df_error = pd.read_csv(f"{output_file}_errors.csv")

    # input data
    x = df_ic.x.to_numpy()
    k_exact = [-1,0,0.5]
    s_function = gaussian_x_multiplied_by_u
    s_legendre = legendre_polynomials

    num_iter_to_plot = 20
    plot_source_function_evolution(x, s_function, k_exact, df_parameter_DA_history=k_hist_df, approximate_source_function=s_legendre, num_iter_to_plot=num_iter_to_plot)

    k_legendre = list(get_legendre_coefficients(gaussian_x_multiplied_by_u(1, x, k_exact), x, 6))
    print(k_legendre)

    plot_evolution_of_parameters(k_legendre, k_hist_df, k_general=True)

    # plt.plot(x, legendre_polynomials(1, x, k_legendre))
    # plt.plot(x, s_function(1, x, k_exact), 'k--', zorder=3)
    # plt.show()

    plot_error_over_time(df_error)




plot_errors_with_parameter_sweeps = False
if plot_errors_with_parameter_sweeps:

    # SNR
        # params
    SNR_list = [2.5, 5, 7.5, 10, 12.5, 15, 20, 25, 30, 40]
    primary_string_SNR = "data/sweep_SNR/sweep_"
    secondary_string_SNR = "_errors.csv"
        # plot
    plot_parameter_sweep(primary_string_SNR, SNR_list, secondary_string_SNR)

    # num obs
        # params
    num_obs_list = [5, 6, 10, 15, 20, 25, 30, 35, 40, 50, 65]
    primary_string_obs = "data/sweep_num_obs/sweep_"
    secondary_string_obs = "_errors.csv"
        # plot
    plot_parameter_sweep(primary_string_obs, num_obs_list, secondary_string_obs, x_axis_label="Number of Observations in Domain", color="skyblue")