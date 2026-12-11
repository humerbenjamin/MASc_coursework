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



# plot for synthetic data
############################################################
def make_synthetic_data_plot(df, df_noisy):

    fig = plt.figure(dpi=200)
    max_t = max(df.t)
    df = df[df.t == max_t]
    df_noisy = df_noisy[df_noisy.t == max_t]

    plt.plot(df.x, df.u, label='Solution', color='k')
    plt.scatter(df_noisy.x, df_noisy.u_noisy, label='Scattered Data With Noise Added', color='r', marker='x', alpha=0.75)
    plt.xlabel(r"$x$")
    plt.ylabel(r"$u$")
    plt.legend()

    # fix layout and show plot
    plt.tight_layout()
    plt.grid(True, alpha=0.6)
    plt.show()

    return


