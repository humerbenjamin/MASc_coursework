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



# plot the transient solve data for a single forward run
############################################################
def plot_transient_solve_single_run_forward(df, df_ic):

    # Get the figure and axes
    fig, ax = plt.subplots(dpi=200)

    # Get data required for the plotting loop
    times = np.unique(df.t)
    cmap = plt.cm.plasma
    norm = plt.Normalize(vmin=times.min(), vmax=times.max())

    # Add plot for each time that data was saved
    for t in times:
        df_t = df[df.t == t]
        ax.plot(df_t.x, df_t.u, color=cmap(norm(t)))

    # Set up axis labels
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$u$")

    # Add colour bar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label=r"$t$")

    # Fix layout and show plot
    fig.tight_layout()
    plt.grid(True, alpha=0.6)
    plt.show()

    return


