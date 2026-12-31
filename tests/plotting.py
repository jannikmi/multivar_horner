import os
import pickle
import time
import timeit
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import NullFormatter
from scipy.special import binom

from multivar_horner import HornerMultivarPolynomial, MultivarPolynomial
from multivar_horner.classes.abstract_poly import AbstractPolynomial
from tests.helpers import (
    NumericalResult,
    interpolate_durations,
    rnd_input_list,
    rnd_settings_list,
)
from tests.references import (
    NUMPY,
    NUMPY_POLYNOMIAL,
    SYMPY,
    SYMPY_EXACT,
    SYMPY_HORNER,
    SYMPY_HORNER_EXACT,
)
from tests.settings import (
    DEGREE_RANGE,
    DENSITY_COMPARISON_PICKLE,
    DIM_RANGE,
    DOCS_FIGURE_DIR,
    EXPORT_RESOLUTION,
    NR_SAMPLES_SPEED_TEST,
    NUMERICAL_COMPARISON_PICKLE,
    PLOTTING_DIR,
    SHOW_PLOTS,
    SPEED_COMPARISON_PICKLE,
    SPEED_RUN_PICKLE,
    TEST_RESULTS_PICKLE,
    TIME_TO_FIRST_RESULT_PICKLE,
)

# similar colors for the classes of this package, in contrast to the other options
METHOD_PALETTE = {
    "multivar_horner": "#f47230",
    "multivar_horner (cached)": "#f47230",
    "MultivarPolynomial": "#ffb866",
    SYMPY: "#257de0",
    SYMPY_EXACT: "#257de0",
    SYMPY_HORNER: "#00b894",
    SYMPY_HORNER_EXACT: "#00b894",
    NUMPY: "#4a2db0",
    NUMPY_POLYNOMIAL: "#b9a6f5",
}
METHOD_MARKERS = dict(zip(METHOD_PALETTE, "oo^XXssPD"))
# both classes belong to the package ``multivar_horner``: show their names instead
METHOD_LABELS = {
    "multivar_horner": "HornerMultivarPolynomial (this package)",
    "multivar_horner (cached)": "HornerMultivarPolynomial, cached (this package)",
    "MultivarPolynomial": "MultivarPolynomial (this package)",
}
# the representations are evaluated by the classes of this package -> same colors and markers
REPR_NAIVE = "canonical form"
REPR_HORNER = "Horner factorisation"
REPRESENTATION_STYLE = {
    "palette": {
        REPR_NAIVE: METHOD_PALETTE["MultivarPolynomial"],
        REPR_HORNER: METHOD_PALETTE["multivar_horner"],
    },
    "markers": {
        REPR_NAIVE: METHOD_MARKERS["MultivarPolynomial"],
        REPR_HORNER: METHOD_MARKERS["multivar_horner"],
    },
}


def get_plot_name(file_name="plot"):
    file_name = file_name.replace(" ", "_")
    Path(PLOTTING_DIR).mkdir(parents=True, exist_ok=True)
    return os.path.abspath(
        os.path.join(PLOTTING_DIR, file_name + "_" + str(time.time())[:-7] + ".png")
    )


def export_plot(fig, plot_title, docs_figure=None, dpi=EXPORT_RESOLUTION):
    """
    :param docs_figure: the name of the figure in the documentation to replace.
        By default, a new file gets created in ``PLOTTING_DIR``
    """
    # fig.set_size_inches(EXPORT_SIZE_X, EXPORT_SIZE_Y, forward=True)
    if docs_figure is None:
        path = get_plot_name(plot_title)
    else:
        path = os.path.join(DOCS_FIGURE_DIR, docs_figure)
    print(f"saving plot in {path}")
    plt.savefig(path, dpi=dpi)
    plt.clf()  # clear last figure


poly_settings_list = []
input_list = []
poly_class_instances: list[AbstractPolynomial] = []


def setup_time_fct(poly_class):
    # store instances globally to directly use them for eval time test
    global poly_class_instances

    poly_class_instances = []
    for settings in poly_settings_list:
        poly_class_instances.append(poly_class(*settings))


def eval_time_fct():
    for instance, input in zip(poly_class_instances, input_list):
        instance.eval(input)


def test_setup_time_naive():
    setup_time_fct(MultivarPolynomial)


def test_setup_time_horner():
    setup_time_fct(HornerMultivarPolynomial)


def get_avg_num_ops():
    num_ops = 0
    for instance in poly_class_instances:
        num_ops += instance.num_ops

    avg_num_ops = round(num_ops / len(poly_class_instances))
    return avg_num_ops


def time_preprocess(time, time_fmt="{:.2e}"):
    # valid_digits = 4
    # zero_digits = abs(min(0, int(log10(time))))
    # digits_to_print = zero_digits + valid_digits
    return time_fmt.format(time)


def difference(quantity1, quantity):
    speedup = round((quantity / quantity1 - 1), 1)
    if speedup < 0:
        speedup = round((quantity1 / quantity - 1), 1)
        if speedup > 10.0:
            speedup = round(speedup)

        return str(speedup) + " x less"
    else:
        if speedup > 10.0:
            speedup = round(speedup)
        return str(speedup) + " x more"


def compute_lucrativity(setup_horner, setup_naive, eval_horner, eval_naive):
    benefit_eval = eval_naive - eval_horner
    loss_setup = setup_horner - setup_naive
    # x * benefit = loss
    return round(loss_setup / benefit_eval)


attr_name_setup_time_naive = "setup_time_naive"
attr_name_eval_time_naive = "eval_time_naive"
attr_name_num_ops_naive = "num_ops_naive"
attr_name_setup_time_horner = "setup_time_horner"
attr_name_eval_time_horner = "eval_time_horner"
attr_name_num_ops_horner = "num_ops_horner"
attr_name_num_coeff = "num_coeffs"


def speed_test_run(dim, degree, nr_samples, template):
    global poly_settings_list, input_list

    # TODO take times

    poly_settings_list = rnd_settings_list(nr_samples, dim, degree)
    input_list = rnd_input_list(nr_samples, dim, max_abs_val=1.0)

    setup_time_naive = timeit.timeit(
        "test_setup_time_naive()", globals=globals(), number=1
    )
    setup_time_naive = setup_time_naive / NR_SAMPLES_SPEED_TEST  # = avg. per sample

    # poly_class_instances is not populated with the naive polynomial class instances
    # print(poly_class_instances[0])
    num_ops_naive = get_avg_num_ops()

    eval_time_naive = timeit.timeit("eval_time_fct()", globals=globals(), number=1)
    eval_time_naive = eval_time_naive / NR_SAMPLES_SPEED_TEST  # = avg. per sample

    setup_time_horner = timeit.timeit(
        "test_setup_time_horner()", globals=globals(), number=1
    )
    setup_time_horner = setup_time_horner / NR_SAMPLES_SPEED_TEST  # = avg. per sample

    # poly_class_instances is not populated with the horner polynomial class instances
    # print(poly_class_instances[0])
    num_ops_horner = get_avg_num_ops()

    eval_time_horner = timeit.timeit("eval_time_fct()", globals=globals(), number=1)
    eval_time_horner = eval_time_horner / NR_SAMPLES_SPEED_TEST  # = avg. per sample

    setup_delta = difference(setup_time_naive, setup_time_horner)
    eval_delta = difference(eval_time_naive, eval_time_horner)
    ops_delta = difference(num_ops_naive, num_ops_horner)
    lucrative_after = compute_lucrativity(
        setup_time_horner, setup_time_naive, eval_time_horner, eval_time_naive
    )
    if lucrative_after < 0:
        lucrative_after = "-"  # never lucrative

    entries = [
        str(dim),
        str(degree),
        time_preprocess(setup_time_naive),
        time_preprocess(setup_time_horner),
        str(setup_delta),
        time_preprocess(eval_time_naive),
        time_preprocess(eval_time_horner),
        str(eval_delta),
        str(num_ops_naive),
        str(num_ops_horner),
        ops_delta,
        str(lucrative_after),
    ]
    print(template.format(*entries))

    result = {
        attr_name_setup_time_naive: setup_time_naive,
        attr_name_eval_time_naive: eval_time_naive,
        attr_name_num_ops_naive: num_ops_naive,
        attr_name_setup_time_horner: setup_time_horner,
        attr_name_eval_time_horner: eval_time_horner,
        attr_name_num_ops_horner: num_ops_horner,
        # attr_name_num_coeff: num_coeffs, # TODO
    }
    return result


# TODO
def run_speed_benchmark():
    if os.path.isfile(SPEED_RUN_PICKLE):
        print(
            f"result file {SPEED_RUN_PICKLE} is already present. skipping data generation."
        )
        return

    # this also fulfills the purpose of testing the robustness of the code
    # (many random polygons are being created and evaluated)

    print("\nSpeed test:")
    print(f"testing {NR_SAMPLES_SPEED_TEST} evenly distributed random polynomials")
    print("average timings per polynomial:\n")

    print(
        " {:11s}  |  {:38s} |  {:35s} |  {:35s} | {:20s}".format(
            "parameters",
            "setup time (s)",
            "eval time (s)",
            "# operations",
            "lucrative after ",
        )
    )
    template = (
        "{0:3s} | {1:7s} | {2:10s} | {3:10s} | {4:13s} | {5:10s} | {6:10s} | {7:10s} | {8:10s} | "
        "{9:10s} | {10:10s} | {11:10s}"
    )

    print(
        template.format(
            "dim",
            "max_deg",
            "canonical",
            "horner",
            "delta",
            "canonical",
            "horner",
            "delta",
            "canonical",
            "horner",
            "delta",
            "   # evals",
        )
    )
    print("=" * 160)

    all_results = []

    for dim in DIM_RANGE:
        dim_run_results = []
        for maximal_degree in DEGREE_RANGE:
            result_single_run = speed_test_run(
                dim, maximal_degree, NR_SAMPLES_SPEED_TEST, template
            )
            dim_run_results.append(result_single_run)

        print()  # empty line
        # dim_run_results = list(zip(dim_run_results))
        all_results.append(dim_run_results)

    print("writing results to file:", SPEED_RUN_PICKLE)
    with open(SPEED_RUN_PICKLE, "wb") as f:
        pickle.dump(all_results, f)
    print("...done.\n")


def plot_speed_results():
    def extract_data(results, data_idx):
        data = []
        for dim_run_res in results:
            y_naive = []
            y_horner = []
            for degree_run_res in dim_run_res:
                y_naive.append(degree_run_res[0][data_idx])
                y_horner.append(degree_run_res[1][data_idx])

            data.append((y_naive, y_horner))

        return data

    def extract_data_diff(results, data_idx):
        data = []
        for dim_run_res in results:
            y_diff = []
            for degree_run_res in dim_run_res:
                y1 = degree_run_res[0][data_idx]
                y2 = degree_run_res[1][data_idx]
                y_diff.append(y1 - y2)

            data.append(y_diff)

        return data

    def extract_data_abs_horner(results, data_idx):
        data = []
        for dim_run_res in results:
            y_abs_horner = []
            for degree_run_res in dim_run_res:
                y = degree_run_res[1][data_idx]
                y_abs_horner.append(y)

            data.append(y_abs_horner)

        return data

    print(f'importing polynomial from file "{SPEED_RUN_PICKLE}"')
    with open(SPEED_RUN_PICKLE, "rb") as f:
        all_results = pickle.load(f)

    print("plotting now...")

    # labels = ['avg. setup time increase / s', 'avg. evaluation time reduction / s', 'avg. #operations reduction']
    labels = ["time [s]", "time [s]", "avg. #operations reduction"]
    file_names = ["setup_time_increase", "eval_time_decrease", "num_ops_decrease"]

    # equal "spaced" colors
    # color_idx = np.linspace(0, 1, MAX_DIMENSION)
    # cm = plt.cm.gist_rainbow
    # use_logarithmic = [True, True, False]

    for run_idx in range(3):
        print(run_idx, file_names[run_idx])

        label = labels[run_idx]

        fig, _ = plt.subplots()

        obj_handles = []
        extra = Rectangle(
            (0, 0), 1, 1, fc="w", fill=False, edgecolor="none", linewidth=0
        )
        obj_handles.append(extra)

        # data = extract_data(all_results, run_idx)
        data = extract_data_diff(all_results, run_idx)
        plt.plot([], [], " ", label="dimension")
        for dim, dim_run_data in zip(reversed(DIM_RANGE), reversed(data)):
            # y_naive, y_horner = dim_run_data

            # plt.plot(x, y, color=c, alpha=alpha, **kwargs)
            # c = cm(color_idx[dim - 1])
            # TODO own plot setting for each, operations save log...
            plt.plot(
                DEGREE_RANGE,
                dim_run_data,
                "x:",
                # color=c,
                label=str(dim),
                linewidth=3,
                markersize=15,
                markeredgewidth=2.5,
            )
            # plt.semilogy(DEGREE_RANGE, dim_run_data, 'x:', color=c, label=str(dim), linewidth=3, markersize=15,
            #              markeredgewidth=2.5)
            # plt.semilogy(DEGREE_RANGE, y_horner, color=c)
            # plt.semilogy(DEGREE_RANGE, y_naive, 'o--', color=c)

        # plt.semilogy(t, np.exp(-t / 5.0))
        plt.xticks(DEGREE_RANGE)
        plt.xlabel("polynomial maximal_degree")
        plt.ylabel(label)
        # plt.title(label)
        plt.legend()
        plt.grid(True)

        export_plot(fig, file_names[run_idx])
        if SHOW_PLOTS:
            plt.show()

    # TODO plot relative time improvement, but relative to naive not horner!

    print("...done.")


def extract_numerical_error_horner(result: NumericalResult):
    return result.error_horner


def extract_numerical_error_naive(result: NumericalResult):
    return result.error_naive


def has_nonzero_err_horner(result):
    return extract_numerical_error_horner(result) != 0.0


def has_nonzero_err_naive(result):
    return extract_numerical_error_naive(result) != 0.0


def extract_numerical_difference(result):
    err_naive = extract_numerical_error_naive(result)
    err_horner = extract_numerical_error_horner(result)
    return err_horner - err_naive


def extract_dimensionality(result: NumericalResult):
    return result.dim


def extract_total_degree(result: NumericalResult):
    return result.total_degree


def extract_maximal_degree(result: NumericalResult):
    return result.maximal_degree


def extract_num_ops_naive(result: NumericalResult):
    return result.num_ops_naive


def extract_num_ops_horner(result: NumericalResult):
    return result.num_ops_horner


def extract_num_ops_benefit(result: NumericalResult):
    return result.num_ops_horner - result.num_ops_naive


def has_nonzero_num_ops_horner(result):
    return extract_num_ops_horner(result) != 0


def extract_nr_coeffs(result: NumericalResult):
    # identical in both polynomial representations!
    return result.num_monomials


def extract_sparsity(result):
    nr_coeffs = extract_nr_coeffs(result)
    dim = extract_dimensionality(result)
    deg = extract_total_degree(result)
    nr_coeffs_max = binom(dim + deg, deg)
    return nr_coeffs / nr_coeffs_max


def remove_zeros(iterable):
    return [x if x != 0.0 else None for x in iterable]


def rmv_zeros(*args):
    out = []
    for entries in zip(*args):
        if 0.0 not in entries:
            out.append(entries)

    return list(zip(*out))


def median_discrete(l1, l2):
    """
    compute the median of the entries of l1 where l2 is identical
    """
    assert len(l1) == len(l2)
    l1 = np.array(l1)
    l2 = np.array(l2)
    unique_entries = np.unique(l2)
    medians = np.array([np.median(l1[l2 == e]) for e in unique_entries])
    assert len(medians) == len(unique_entries)
    return medians, unique_entries


def make_relative(a, b):
    return b / a


# def compute_log(entry):
#     if entry is None:
#         return None
#     return log10(entry)
#
#
# def convert2log(l):
#     return list(map(compute_log, l))


def plot_num_err_heatmap(results):
    dims = list(map(extract_dimensionality, results))
    # degs = list(map(extract_total_degree, results))
    maximal_degs = list(map(extract_maximal_degree, results))
    numerical_err_naive = list(map(extract_numerical_error_naive, results))
    numerical_err_horner = list(map(extract_numerical_error_horner, results))

    attr_name_numerical_err_naive = "numerical error naive"
    attr_name_numerical_err_horner = "numerical error horner"
    attr_name_numerical_err_rel = "relative numerical error"
    attr_name_dim = "dimension"
    attr_name_deg = "maximal degree"

    df = pd.DataFrame(
        {
            attr_name_numerical_err_naive: numerical_err_naive,
            attr_name_numerical_err_horner: numerical_err_horner,
            attr_name_deg: maximal_degs,
            attr_name_dim: dims,
        }
    )

    entries = []

    # NOTE: relative errors have large outliers wherever the exact value is close to 0
    # -> use the median for every dim and degree
    for dim in DIM_RANGE:
        for maximal_deg in DEGREE_RANGE:
            selection_idxs = (df[attr_name_dim] == dim) & (
                df[attr_name_deg] == maximal_deg
            )
            if not selection_idxs.any():
                continue
            df_selected = df[selection_idxs]
            median_num_err_naive = df_selected[attr_name_numerical_err_naive].median()
            median_num_err_horner = df_selected[attr_name_numerical_err_horner].median()
            if median_num_err_naive == median_num_err_horner:
                median_num_err_naive_rel = 1.0
            else:
                median_num_err_naive_rel = median_num_err_naive / median_num_err_horner

            entries.append(
                {
                    attr_name_numerical_err_rel: median_num_err_naive_rel,
                    attr_name_numerical_err_naive: median_num_err_naive,
                    attr_name_numerical_err_horner: median_num_err_horner,
                    attr_name_deg: maximal_deg,
                    attr_name_dim: dim,
                }
            )

    df_median = pd.DataFrame(entries)
    df_median[attr_name_deg] = df_median[attr_name_deg].astype(int)
    df_median[attr_name_dim] = df_median[attr_name_dim].astype(int)

    # sns.relplot(x=attr_name_dim, y=attr_name_deg, data=df_median,
    #             hue=attr_name_numerical_err_rel,
    #             size=attr_name_numerical_err_rel,
    #             sizes=(100,300),
    #             )
    heatmap_data = df_median.pivot(
        index=attr_name_deg,
        columns=attr_name_dim,
        values=attr_name_numerical_err_rel,
    )
    heatmap_data = heatmap_data.iloc[::-1]  # reverse

    plt.figure(layout="constrained")
    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".1f",
        linewidths=3,
        # cmap="YlGnBu",
    )
    plot_title = (
        "median numerical error with canonical form relative to Horner factorisation"
    )
    plt.title(plot_title)
    # plt.xlabel()
    # locs, labels = plt.xticks()  # Get locations and labels
    # plt.xticks(locs, labels=[int(x) for x in labels])  # Set locations and labels
    fig = plt.gcf()
    title = "numerical error heatmap"
    export_plot(fig, plot_title=title, docs_figure="num_err_heatmap.png")


def plot_num_error_growth_comparison(results):
    numerical_err_naive = list(map(extract_numerical_error_naive, results))
    numerical_err_horner = list(map(extract_numerical_error_horner, results))
    num_coeffs = list(map(extract_nr_coeffs, results))

    # compute the median first! before removing zeros
    numerical_err_naive_median, num_coeffs_unique_naive = median_discrete(
        numerical_err_naive, num_coeffs
    )
    numerical_err_horner_median, num_coeffs_unique_horner = median_discrete(
        numerical_err_horner, num_coeffs
    )

    numerical_err_naive_median, num_coeffs_unique_naive = rmv_zeros(
        numerical_err_naive_median, num_coeffs_unique_naive
    )
    numerical_err_horner_median, num_coeffs_unique_horner = rmv_zeros(
        numerical_err_horner_median, num_coeffs_unique_horner
    )

    attr_name_representation = "representation"
    attr_name_num_coeff = "number of coefficients"
    attr_name_numerical_err = "median relative numerical error"

    df_naive = pd.DataFrame(
        {
            attr_name_num_coeff: num_coeffs_unique_naive,
            attr_name_numerical_err: numerical_err_naive_median,
            attr_name_representation: REPR_NAIVE,
        }
    )
    df_naive[attr_name_representation] = REPR_NAIVE

    df_horner = pd.DataFrame(
        {
            attr_name_num_coeff: num_coeffs_unique_horner,
            attr_name_numerical_err: numerical_err_horner_median,
        }
    )
    df_horner[attr_name_representation] = REPR_HORNER

    df = pd.concat([df_naive, df_horner], ignore_index=True)

    plt.figure(layout="constrained")
    sns.scatterplot(
        x=attr_name_num_coeff,
        y=attr_name_numerical_err,
        hue=attr_name_representation,
        style=attr_name_representation,
        data=df,
        **REPRESENTATION_STYLE,
        # alpha=ALPHA
    )
    # plot = sns.relplot(x=attr_name_num_coeff, y=attr_name_numerical_err, hue=attr_name_representation,
    #                    style=attr_name_representation,
    #                    kind="line", data=df,)
    # plt.legend()
    # plot.add_legend(bbox_to_anchor=(1.05, 0), loc=2, borderaxespad=0.)
    title = "median numerical error VS nr coeff"
    plt.xscale("log")
    plt.yscale("log")
    plt.grid(True)
    fig = plt.gcf()
    export_plot(fig, plot_title=title, docs_figure="num_err_growth.png")


def filter_results(filter_fct, results):
    results_filtered = list(filter(filter_fct, results))
    print(
        f"filtering data: out of {len(results)} entries {len(results_filtered)} remain"
    )
    return results_filtered


def plot_num_coeffs2num_ops(results):
    attr_name_num_coeff = "number of coefficients"
    attr_name_num_ops = "number of operations"
    attr_name_representation = "representation"
    attr_name_dimensionality = "dimensionality"

    results = filter_results(has_nonzero_num_ops_horner, results)

    # compare the number of operations to the number of coefficients
    # color by dimensions
    dims = list(map(extract_dimensionality, results))
    num_ops_naive = list(map(extract_num_ops_naive, results))
    num_ops_horner = list(map(extract_num_ops_horner, results))
    num_coeffs = list(map(extract_nr_coeffs, results))

    df_naive = pd.DataFrame(
        {
            attr_name_num_coeff: num_coeffs,
            attr_name_num_ops: num_ops_naive,
            attr_name_dimensionality: dims,
        }
    )
    df_naive[attr_name_representation] = REPR_NAIVE

    df_horner = pd.DataFrame(
        {
            attr_name_num_coeff: num_coeffs,
            attr_name_num_ops: num_ops_horner,
            attr_name_dimensionality: dims,
        }
    )
    df_horner[attr_name_representation] = REPR_HORNER

    df = pd.concat([df_naive, df_horner], ignore_index=True)

    # compare the number of operations to the number of coefficients
    # num_ops_horner, num_coeffs1, dim1 = rmv_zeros(num_ops_horner, num_coeffs, dim)
    plt.figure(layout="constrained")
    sns.scatterplot(
        x=attr_name_num_coeff,
        y=attr_name_num_ops,
        data=df,
        # hue=attr_name_dimensionality,
        hue=attr_name_representation,
        style=attr_name_representation,
        **REPRESENTATION_STYLE,
    )
    title = "opsVS coeffs"
    # plot.set_title(title)
    plt.xscale("log")
    plt.yscale("log")
    plt.grid(True)
    fig = plt.gcf()
    export_plot(fig, plot_title=title, docs_figure="num_ops_growth.png")

    # c = cm(color_idx[dim - 1])
    sns.scatterplot(
        x=attr_name_num_coeff,
        y=attr_name_num_ops,
        hue=attr_name_dimensionality,
        data=df_naive,
    )
    title = "ops naive VS coeffs"
    # plot.set_title(title)
    plt.xscale("log")
    plt.yscale("log")
    plt.grid(True)
    # TODO ticks
    # r'$\mu=100,\ \sigma=15$'
    fig = plt.gcf()
    export_plot(fig, plot_title=title)

    # num_ops_horner, num_coeffs1, dim1 = rmv_zeros(num_ops_horner, num_coeffs, dim)
    sns.scatterplot(
        x=attr_name_num_coeff,
        y=attr_name_num_ops,
        hue=attr_name_dimensionality,
        data=df_horner,
    )
    title = "ops horner VS coeffs"
    plt.xscale("log")
    plt.yscale("log")
    plt.grid(True)
    fig = plt.gcf()
    export_plot(fig, plot_title=title)


def plot_numerical_error():
    print(
        f"generating numerical benchmark plots. reading data from {TEST_RESULTS_PICKLE}..."
    )
    try:
        with open(TEST_RESULTS_PICKLE, "rb") as f:
            results = pickle.load(f)
    except FileNotFoundError:
        print(
            "no data of numerical errors found. "
            "run `python -m scripts.numerical_stability` first"
        )
        return

    # results_filtered_naive = filter_results(has_nonzero_err_naive, results)
    # results_filtered_horner = filter_results(has_nonzero_err_horner, results)

    plot_num_err_heatmap(results)
    plot_num_error_growth_comparison(results)
    plot_num_coeffs2num_ops(results)
    print("plotting numerical benchmarks done.")


def scatterplot_methods(ax, data, attribute, title, ylabel="time [s]"):
    """one marker for every polynomial and evaluation method"""
    sns.scatterplot(
        x="num_monomials",
        y=attribute,
        hue="method",
        style="method",
        palette=METHOD_PALETTE,
        markers=METHOD_MARKERS,
        hue_order=data["method"].unique(),
        style_order=data["method"].unique(),
        data=data,
        ax=ax,
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="number of coefficients",
        ylabel=ylabel,
        title=title,
    )
    ax.grid(True)
    ax.set_axisbelow(True)
    handles, methods = ax.get_legend_handles_labels()
    ax.legend(handles, [METHOD_LABELS.get(m, m) for m in methods])


def plot_numerical_comparison():
    print(
        f"generating numerical comparison plot. reading data from {NUMERICAL_COMPARISON_PICKLE}..."
    )
    try:
        with open(NUMERICAL_COMPARISON_PICKLE, "rb") as f:
            df = pd.DataFrame(pickle.load(f))
    except FileNotFoundError:
        print(
            "no data of the numerical comparison found. "
            "run `python -m scripts.numerical_comparison` first"
        )
        return

    horner, *others = df["method"].unique()
    # NOTE: most errors are similar -> separate plots, the markers would hide each other
    fig, axes = plt.subplots(
        1,
        len(others),
        figsize=(13, 4.4),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    is_horner = df["method"] == horner
    sizes = pd.MultiIndex.from_frame(df[["dim", "num_monomials"]])
    for ax, other in zip(axes, others):
        is_other = df["method"] == other
        # only show the polynomials which the other method has evaluated as well
        data = df[is_other | (is_horner & sizes.isin(sizes[is_other]))]
        ylabel = "median relative numerical error"
        scatterplot_methods(ax, data, "error", other, ylabel)
    # leave space for the legends
    axes[0].set_ylim(top=3 * df["error"].max())
    export_plot(fig, "numerical comparison", docs_figure="num_err_comparison.png")


def plot_speed_comparison():
    print(
        f"generating speed comparison plots. reading data from {SPEED_COMPARISON_PICKLE}..."
    )
    try:
        with open(SPEED_COMPARISON_PICKLE, "rb") as f:
            df = pd.DataFrame(pickle.load(f))
    except FileNotFoundError:
        print(
            "no data of the speed comparison found. "
            "run `python -m scripts.speed_comparison` first"
        )
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    scatterplot_methods(axes[0], df, "single_point", "evaluation of a single point")
    scatterplot_methods(axes[1], df, "many_points", "evaluation of 10,000 points")
    axes[1].get_legend().remove()
    export_plot(fig, "speed evaluation", docs_figure="speed_evaluation.png")

    # the NumPy functions require (almost) no setup
    df_setup = df[~df["method"].str.lower().str.startswith("numpy")]
    fig, ax = plt.subplots()
    scatterplot_methods(ax, df_setup, "setup", "setup")
    export_plot(fig, "speed setup", docs_figure="speed_setup.png")


def get_total_times(df, num_points: np.ndarray, single_call: bool) -> pd.DataFrame:
    """:return: the time for the setup and evaluating the points, for all numbers of coefficients (rows)

    the geometric mean of all polynomials with the same amount of coefficients
    """

    def total_time(result):
        if single_call:
            evaluation = interpolate_durations(result.many_points, num_points)
        else:
            evaluation = num_points * result.single_point
        return np.log(result.setup + evaluation)

    times = pd.DataFrame([total_time(r) for r in df.itertuples()])
    return np.exp(times.groupby(df["num_monomials"].to_numpy()).mean())


def read_total_times():
    print(f"reading data from {TIME_TO_FIRST_RESULT_PICKLE}...")
    try:
        with open(TIME_TO_FIRST_RESULT_PICKLE, "rb") as f:
            return pd.DataFrame(pickle.load(f))
    except FileNotFoundError:
        print(
            "no data of the time to the first result found. "
            "run `python -m scripts.time_to_first_result` first"
        )
        return None


def plot_time_to_first_result():
    df = read_total_times()
    if df is None:
        return
    df = df[(df["dim"] == 3) & ~df["sparse"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained", sharey=True)
    for ax, num_points in zip(axes, (1, 100_000)):
        for method, color in METHOD_PALETTE.items():
            data = df[df["method"] == method]
            if data.empty:
                continue
            times = get_total_times(
                data,
                np.array([num_points]),
                single_call=num_points > 1,
            )
            ax.plot(
                times.index,
                times[0],
                color=color,
                marker=METHOD_MARKERS[method],
                linestyle="--" if "cached" in method else "-",
                label=METHOD_LABELS.get(method, method),
            )
        ax.set(xscale="log", yscale="log", xlabel="number of coefficients")
        ax.grid(True)
        ax.set_axisbelow(True)
    axes[0].set(title="a single point", ylabel="setup and evaluation [s]")
    axes[1].set_title("100,000 points at once")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    export_plot(
        fig, "time to first result", docs_figure="time_to_first_result.png", dpi=200
    )


def plot_density_comparison():
    print(f"reading data from {DENSITY_COMPARISON_PICKLE}...")
    try:
        with open(DENSITY_COMPARISON_PICKLE, "rb") as f:
            df = pd.DataFrame(pickle.load(f))
    except FileNotFoundError:
        print(
            "no data of the density comparison found. "
            "run `python -m scripts.density_comparison` first"
        )
        return

    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for method, color in METHOD_PALETTE.items():
        data = df[df["method"] == method]
        if data.empty:
            continue
        # the geometric mean of all polynomials with the same density, in microseconds
        times = np.exp(
            np.log(data["time_per_point"] * 1e6).groupby(data["density"]).mean()
        )
        label = METHOD_LABELS.get(method, method)
        ax.plot(
            times.index * 100,
            times,
            color=color,
            marker=METHOD_MARKERS[method],
            label=label,
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="share of all possible monomials with a coefficient [%]   (dense to sparse)",
        ylabel="evaluation time per point [µs]",
    )
    ax.invert_xaxis()
    ticks = [100, 30, 10, 3, 1]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.grid(True)
    ax.set_axisbelow(True)
    degrees = df.drop_duplicates("degree")
    top = ax.secondary_xaxis("top")
    top.set_xticks(degrees["density"] * 100, degrees["degree"].astype(str))
    top.set_xlabel("maximal degree of every variable")
    for axis in (ax, top):
        axis.tick_params(axis="x", which="minor", bottom=False, top=False)
        axis.xaxis.set_minor_formatter(NullFormatter())
    fig.legend(loc="outside lower center", ncol=2)
    export_plot(
        fig, "density comparison", docs_figure="density_comparison.png", dpi=200
    )


def plot_fastest_method(ax, df, horner: str, single_call: bool):
    """colors the area where a method has the lowest total time

    :param horner: whether to include the factorisation and compilation or the cached instructions
    """
    num_points = np.logspace(0, 7, 401)
    all_num_monomials = np.unique(df["num_monomials"])
    columns = np.geomspace(all_num_monomials[0], all_num_monomials[-1], 401)

    def get_grid(method):
        times = get_total_times(df[df["method"] == method], num_points, single_call)
        # interpolate between the numbers of coefficients, on a logarithmic scale
        x, x_measured = np.log(columns), np.log(times.index.to_numpy())
        # NOTE: SymPy has not been measured for large polynomials
        return np.array(
            [np.interp(x, x_measured, t, right=np.inf) for t in np.log(times).T.values]
        )

    available = set(df["method"])
    methods = [
        m
        for m in METHOD_PALETTE
        if m in available and (m == horner or not m.startswith("multivar_horner"))
    ]
    fastest = np.array([get_grid(m) for m in methods]).argmin(axis=0)
    ax.pcolormesh(
        columns,
        num_points,
        fastest,
        cmap=ListedColormap([METHOD_PALETTE[m] for m in methods]),
        vmin=-0.5,
        vmax=len(methods) - 0.5,
        rasterized=True,
    )
    ax.set(xscale="log", yscale="log")


def plot_fastest_methods():
    df = read_total_times()
    if df is None:
        return
    rows = {
        "multivar_horner": "first use: with compilation",
        "multivar_horner (cached)": "later uses: compiled code is cached",
    }
    # the number of variables, whether all points are evaluated at once
    columns = [(3, False), (3, True), (5, True)]
    fig, axes = plt.subplots(
        2, 3, figsize=(11, 7), layout="constrained", sharex=True, sharey=True
    )
    for (dim, single_call), column in zip(columns, axes.T):
        data = df[(df["dim"] == dim) & ~df["sparse"]]
        for horner, ax in zip(rows, column):
            plot_fastest_method(ax, data, horner, single_call)
        mode = "all points at once" if single_call else "one point at a time"
        column[0].set_title(f"{dim} variables\n{mode}")
        column[1].set_xlabel("number of coefficients")
    for label, ax in zip(rows.values(), axes[:, 0]):
        ax.set_ylabel(f"{label}\n\nnumber of points")

    available = set(df["method"])
    handles = [
        Patch(color=color, label=METHOD_LABELS.get(method, method))
        for method, color in METHOD_PALETTE.items()
        if "cached" not in method and method in available
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    export_plot(fig, "fastest method", docs_figure="fastest_method.png", dpi=190)


if __name__ == "__main__":
    # TODO plot "lucrative after"

    sns.set_context("paper")
    # plt.rcParams.update({'font.size': 35})

    # TODO do not average results. measure time of a single polynomial.
    # TODO plot with seaborn in the same fashion as numerical test
    # TODO make num tested polynomials dependent on parameters (size, time) (faster runs are more noisy)
    # run_speed_benchmark()  # generate speed test data
    # TODO include plots in documentation
    # plot_speed_results()  # create plots with speed test data

    plot_numerical_error()  # create plots with numerical test data
    plot_numerical_comparison()
    plot_speed_comparison()
    plot_density_comparison()
    plot_time_to_first_result()
    plot_fastest_methods()
