# import standard modules
############################################################
    # full libraries
import numpy as np
import scipy as sp
import pandas as pd
import matplotlib.pyplot as plt
import warnings
    # sublibraries
from time import time
from scipy.sparse import diags, linalg


# plot the error over time for each VDA iteration
############################################################
def plot_error_over_time(df_error):

    fig, ax = plt.subplots(dpi=200)

    for iteration, df_iter in df_error.groupby("VDA_iter"):
        df_iter = df_iter.sort_values("t")

        ax.plot(
            df_iter["t"],
            df_iter["rms_error"],
            label=f"Iteration {iteration}"
        )

    ax.set_xlabel("Time")
    ax.set_ylabel("RMS Error")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.show()

    return

def plot_parameter_sweep(primary_string, central_strings, secondary_string, x_axis_label="Signal to Noise Ratio", color='lightcoral'):
    total_error_array = []

    for central_string in central_strings:
        df_error = pd.read_csv(primary_string + str(central_string) + secondary_string)
        total_error_array.append(np.sum(df_error.rms_error.to_numpy()))


    fig, ax = plt.subplots(dpi=200)

    plt.scatter(
        central_strings, total_error_array,
        facecolors=color,
        edgecolors='black',
        linewidths=0.7,
        s=80,
        zorder=3
    )
    plt.ylabel("Total RMS Error")
    plt.xlabel(x_axis_label)
    # ax.set_yscale("log")
    plt.grid(True, alpha=0.6)
    plt.tight_layout()
    plt.show()


    return