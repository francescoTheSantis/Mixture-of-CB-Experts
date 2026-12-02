import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots
import traceback
import warnings
import os
from plot_utils import *

# I used scienceplots for the style of the plots, but you can use any other style you want.
warnings.filterwarnings("ignore")
plt.style.use(['science', 'ieee', 'no-latex'])

######### Paths #########
output_path = 'output'                                            # where the runs are loaded from
CONCEPT_ABLATION = 'concept_size_ablation'                        # sweep processed separately (conf/c_size_ablation.yaml)
EXCLUDED_FOLDERS = {CONCEPT_ABLATION, 'cached_results'}           # not part of the main results
TEST_DIR = os.path.join('results', 'test_time_performance')       # test-time tables + Pareto plots
INT_DIR = os.path.join('results', 'interventions')                # one subfolder per noise level
CONCEPT_DIR = os.path.join('results', CONCEPT_ABLATION)           # concept-size ablation table + plot

######### Dataset and model styles #########

# Define the custom order
# If the experiment you run does not contain a dataset, just remove it from the list.
custom_order = [
    'awa2',
    'awa2_incomplete',
    'cub',
    'cub_incomplete',
    'cifar10',
    'cifar100',
    'dsprites_simple',
    'pendulum',
    'mnist_arithmetic',
    'mawps',
]

# Regression datasets
# NOTE: update this list if you add new regression datasets
regression_datasets = [
    'mnist_arithmetic',
    'dsprites_simple',
    'dsprites_complex',
    'pendulum',
    'mawps'
]

# Define a dictionary to associate marker, name, and color to each model.
# If the experiment you run does not contain a model, just remove it from the dictionary.
# If you want to add a new model, just add it to the dictionary.
marker_size = 18

# Models whose memory size is a hyperparameter (one memory size is selected for the intervention plots)
MEMORY_MODELS_LIST = ['cmr', 'lin_m_cbe', 'sym_m_cbe', 'prior_m_cbe', 'mlp_m_cbe', 'bool_m_cbe', 'kan_sym_cbe']

COMPLEXITY_METRICS_LIST = ['node_count', 'depth', 'visitation_length', 'total_variables', 'total_operations', 'weighted_node_count']

model_styles = {
    'blackbox': {'marker': 'o', 'name': 'BlackBox', 'color': 'tab:gray', 'size': marker_size, 'fillstyle': 'none'},
    'cem': {'marker': 's', 'name': 'CEM', 'color': 'tab:red', 'size': marker_size, 'fillstyle': 'none'},

    'licem': {'marker': '^', 'name': 'LICEM', 'color': 'mediumpurple', 'size': marker_size, 'fillstyle': 'none'},
    'dcr': {'marker': 'v', 'name': 'DCR', 'color': 'tab:purple', 'size': marker_size, 'fillstyle': 'none'},

    'cbm_linear': {'marker': 'X', 'name': 'CBM', 'color': 'tab:orange', 'size': marker_size, 'fillstyle': 'none'},
    'cmr': {'marker': 'P', 'name': 'CMR', 'color': 'gold', 'size': marker_size, 'fillstyle': 'none'},

    'mlp_m_cbe': {'marker': '*', 'name': 'MLP-M-CBE', 'color': 'tab:blue', 'size': marker_size, 'fillstyle': 'none'},
    'prior_m_cbe': {'marker': '*', 'name': 'Prior-M-CBE', 'color': 'lightcyan', 'size': marker_size, 'fillstyle': 'none'},

    'lin_m_cbe': {'marker': 'h', 'name': 'Lin-M-CBE', 'color': 'limegreen', 'size': marker_size, 'fillstyle': 'none'},
    'sym_m_cbe': {'marker': 'o', 'name': 'Sym-M-CBE', 'color': 'tab:green', 'size': marker_size, 'fillstyle': 'none'},
    'bool_m_cbe': {'marker': 'D', 'name': 'Bool-M-CBE', 'color': 'cyan', 'size': marker_size, 'fillstyle': 'none'},
    'kan_sym_cbe': {'marker': '8', 'name': 'KAN-Sym-CBE', 'color': 'magenta', 'size': marker_size, 'fillstyle': 'none'},
}

models_order = [
    'blackbox',
    'cem',
    'licem',
    'dcr',
    'cbm_linear',
    'cmr',
    'mlp_m_cbe',
    'prior_m_cbe',
    'lin_m_cbe',
    'sym_m_cbe',
    'bool_m_cbe',
    'kan_sym_cbe',
]


# Call the function with the desired metric and font properties
legend_font = {'size': 44}
title_font = {'size': 36, 'weight': 'bold'}
label_font = {'size': 36}
tick_font = {'size': 28}

# Number of mechanisms of each dataset for which those are known
fixed_memory={
    # regression datasets
    'dsprites_simple': 1,
    'mnist_arithmetic': 4,
    'dsprites_complex': 3,
    'pendulum': 1,
    'mawps': 4,
    # classification dataset
    # None
}

COMPLEXITY_COLUMN_NAMES = {
    'node_count': 'nodes',
    'depth': 'depth',
    'visitation_length': 'expr. comp.',
    'total_variables': 'vars.',
    'total_operations': 'ops.',
    'weighted_node_count': 'weighted',
}

######### Tables #########

# source column -> displayed column name
CLS_METRICS = {'task_acc': 'Accuracy', 'task_f1': 'F1 (macro)'}
REG_METRICS = {'task_mae': 'MAE', 'task_mse': 'MSE'}
COMPLEXITY = {f'complexity_{m}': name for m, name in COMPLEXITY_COLUMN_NAMES.items()}
INTERVENTION_METRICS = {'accuracy': 'Accuracy', 'f1': 'F1 (macro)', 'mae': 'MAE', 'mse': 'MSE'}
LATEX_KEYS = {'dataset': 'Dataset', 'model': 'Model', 'memory_size': 'Memory', 'p_int': '$p_{int}$',
              'concept_percentage': 'Concept \\%'}


def mean_ci(values, latex=False):
    """'mean ± 95% CI' over seeds; NaN if there are no values, just the mean with a single seed."""
    v = values.dropna()
    if v.empty:
        return np.nan
    if len(v) == 1:
        return f"{v.mean():.2f}"
    ci = 1.96 * v.std() / np.sqrt(len(v))
    if latex:
        return f"${v.mean():.2f} \\scriptscriptstyle{{\\pm {ci:.2f}}}$"
    return f"{v.mean():.2f} ± {ci:.2f}"


def save_tables(df, keys, metrics, out_dir):
    """
    Save, for each group of `keys` (averaged over seeds):
      - all_results.csv: every metric in `metrics` (NaN when a model/dataset doesn't have it)
      - classification_results.{csv,tex}: without MAE/MSE
      - regression_results.{csv,tex}: without accuracy/F1
    """
    os.makedirs(out_dir, exist_ok=True)
    df = df.assign(_d=df['dataset'].map(custom_order.index), _m=df['model'].map(models_order.index))
    groups = df.sort_values(['_d', '_m'] + keys[2:]).groupby(keys, sort=False)

    def build(latex):
        return pd.DataFrame([{**dict(zip(keys, key)),
                              **{name: mean_ci(g[col], latex) if col in g else np.nan for col, name in metrics.items()}}
                             for key, g in groups])

    csv, tex = build(latex=False), build(latex=True)
    is_reg = csv['dataset'].isin(regression_datasets)
    for table in (csv, tex):
        table['dataset'] = table['dataset'].map(get_df_name)
        table['model'] = table['model'].map(lambda m: model_styles[m]['name'])
    csv.to_csv(os.path.join(out_dir, 'all_results.csv'), index=False)

    for task, mask, drop in [('classification', ~is_reg, REG_METRICS), ('regression', is_reg, CLS_METRICS)]:
        if not mask.any():
            continue
        cols = [c for c in csv.columns if c not in drop.values()]
        csv.loc[mask, cols].to_csv(os.path.join(out_dir, f'{task}_results.csv'), index=False)
        tex.loc[mask, cols].rename(columns=LATEX_KEYS).to_latex(
            os.path.join(out_dir, f'{task}_results.tex'), index=False, na_rep='--', escape=False, float_format='%.1f')
    print(f"Saved tables to {out_dir}")


def main():

    # Every sweep folder in output/, except the ones processed separately
    paths = [os.path.join(output_path, d) for d in sorted(os.listdir(output_path))
             if os.path.isdir(os.path.join(output_path, d)) and d not in EXCLUDED_FOLDERS]
    print(f"Reading results from: {paths}")

    ##################################################
    ##########  Test-time performance ################
    ##################################################

    try:
        perf = get_exp_from_path(paths)
        if perf.empty:
            raise ValueError(f"No runs found in {paths}")
        perf = perf[perf['model'].isin(model_styles) & perf['dataset'].isin(custom_order)]

        # Tables (accuracy and F1 in %)
        table = perf.copy()
        for col in ['task_acc', 'task_f1']:
            if col in table:
                table[col] *= 100
        save_tables(table, ['dataset', 'model', 'memory_size'], {**CLS_METRICS, **REG_METRICS, **COMPLEXITY}, TEST_DIR)

        # Pareto fronts: error vs complexity, one plot per complexity metric
        for metric in COMPLEXITY_METRICS_LIST:
            print(f"\nPlotting Pareto front for complexity metric: {metric}")
            plot_pareto_front(
                perf,
                model_styles,
                title_font,
                label_font,
                tick_font,
                custom_order,
                complexity_metric=metric,
                ranges=[
                    [[2, 5],[61,90]], # awa2
                    [[2, 4.5], [25, 27]], # awa2 incomplete
                    [[17, 38],[76, 101]], # cub
                    [17,50], # cub incomplete
                    [[10,23],[65,101]], # cifar10
                ],
                regression_ranges= [
                    [0.8, 1.25],
                    [0, 3.2],
                    [0.1, 9],
                    [0, 6],
                ],
                out_dir=TEST_DIR,
            )
    except Exception:
        print("Error while producing the test-time results:")
        traceback.print_exc()

    ##################################################
    #############  Intervention results ##############
    ##################################################

    try:
        # All memory sizes for the tables, one selected memory size per model/dataset for the plots
        interventions = get_intervention_from_path(paths)
        if interventions.empty:
            raise ValueError(f"No interventions.csv found in {paths}")
        interventions = interventions[interventions['model'].isin(model_styles) & interventions['dataset'].isin(custom_order)]
        selected = get_intervention_from_path(
            paths,
            model_styles=model_styles,
            custom_order=custom_order,
            apply_filter=True,
            fixed_memory=fixed_memory
        )

        table = interventions.copy()
        table[['accuracy', 'f1']] *= 100  # in %

        for noise in sorted(interventions['noise'].unique()):
            out_dir = os.path.join(INT_DIR, f'noise_{noise:.1f}')
            save_tables(table[table['noise'] == noise], ['dataset', 'model', 'memory_size', 'p_int'],
                        INTERVENTION_METRICS, out_dir)

            plot_intervention_results(
                selected,
                metric='accuracy',
                classification_noise=[noise],
                regression_noise=[noise],
                title_font=title_font,
                label_font=label_font,
                tick_font=tick_font,
                legend_font=legend_font,
                custom_order=custom_order,
                model_styles=model_styles,
                relative_accuracy=False,
                out_file=os.path.join(out_dir, 'interventions.pdf'),
                # NOTE: y-ranges for the classification and regression panels (comment out for auto-scale)
                ranges=[
                    [[0, 5],[55,101]], # awa2
                    [[0,4],[22,27]], # awa2 incomplete
                    [[0,40],[70,101]], # cub
                    [0,45], # cub incomplete
                    [[6,21],[60,101]], # cifar10
                ],
                regression_ranges=[
                    [0, 1.5],
                    [[0,1.7],[2, 3.4]],
                    [[0, 4], [8.2,9]],
                    [0, 6.5],
                ]
            )
    except Exception:
        print("Error while producing the intervention results:")
        traceback.print_exc()

    ##################################################
    ##########  Concept-size ablation ################
    ##################################################

    try:
        concept_runs = get_exp_from_path([os.path.join(output_path, CONCEPT_ABLATION)])
        if concept_runs.empty:
            raise ValueError(f"No runs found in {os.path.join(output_path, CONCEPT_ABLATION)}")
        concept_runs = concept_runs[concept_runs['model'].isin(model_styles) & concept_runs['dataset'].isin(custom_order)]

        table = concept_runs.copy()
        for col in ['task_acc', 'task_f1']:
            if col in table:
                table[col] *= 100
        save_tables(table, ['dataset', 'model', 'concept_percentage'], {**CLS_METRICS, **COMPLEXITY}, CONCEPT_DIR)

        plot_concept_percentage(
            concept_runs,
            model_styles,
            title_font,
            label_font,
            tick_font,
            custom_order,
            out_file=os.path.join(CONCEPT_DIR, 'accuracy_vs_concept_percentage.pdf'),
        )
    except Exception:
        print("Error while producing the concept-size ablation results:")
        traceback.print_exc()

if __name__ == "__main__":
    main()
