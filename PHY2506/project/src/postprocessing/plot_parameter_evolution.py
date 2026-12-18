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


############################################################
# plot the transient solve data for a single forward run
############################################################
def plot_source_function_evolution(x, true_source_function, true_parameters, df_parameter_DA_history, approximate_source_function=None, num_iter_to_plot=None):

    # get the figure and the axes
    fig, ax = plt.subplots(dpi=200)

    # get data required for the plotting loop
    cmap = plt.cm.viridis
    norm = plt.Normalize(1, len(df_parameter_DA_history))

    # add plot for each time that data was saved
    for i in range(len(df_parameter_DA_history)):
        print(df_parameter_DA_history.iloc[i].to_numpy()[1:])
        if approximate_source_function == None:
            ax.plot(x, true_source_function(1, x, df_parameter_DA_history.iloc[i].to_numpy()[1:]), color=cmap(norm(i+1)), zorder=3)
        else:
            ax.plot(x, approximate_source_function(1, x, df_parameter_DA_history.iloc[i].to_numpy()[1:]), color=cmap(norm(i+1)), zorder=3)

    # plot truth
    ax.plot(x, true_source_function(1, x, true_parameters), color='k', linestyle='--', linewidth=1.5, zorder=4, label="Source with ground truth parameters.")

    # set up axis labels
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$S(u=1,x;\vec{k})$")
    # ax.set_title(r"$S(u=1,x;\vec{k})$ Coloured by VDA Iteration"+"\n"+"for Inviscid Burger's Equation")

    # Add colour bar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    fig.colorbar(sm, ax=ax, label=r"VDA Iteration")

    # fix layout and show plot
    plt.grid(True, alpha=0.7, zorder=0)
    plt.tight_layout()
    plt.legend()
    plt.show()

    return



def plot_evolution_of_parameters(true_parameters, parameter_df, k_general=True):

    if k_general:
        parameters = []
        labels = []
        for k in range(len(true_parameters)):
            parameters.append(f"k_{k+1}")
            labels.append(f"$k_{{{k+1}}}$")
            
    else:
        parameters = ['k_1', 'k_2', 'k_3']
        labels = [r'$a$', r'$\mu$', r'$\sigma$']



    fig, ax = plt.subplots(dpi=200)

    for i, param in enumerate(parameters):

        errors = np.abs(parameter_df[param] - true_parameters[i])
        normalized_errors = errors / errors.iloc[0]

        ax.semilogy(
            parameter_df['Iteration'],
            normalized_errors,
            marker='o',
            linewidth=2,
            markersize=6,
            label=labels[i]
        )

    ax.set_xlabel('Iteration')
    ax.set_ylabel('Normalized absolute error')
    # ax.set_title('Convergence of model parameters', fontsize=16)

    ax.tick_params(axis='both')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.show()


