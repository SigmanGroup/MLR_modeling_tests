from __future__ import annotations
import statistics
from itertools import chain

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn import metrics
import matplotlib.pyplot as plt

import mlr_utils
import split_utils


def build_group_dict(data_df: pd.DataFrame, group_column: str) -> dict:
    """
    Build a {group_name: [row labels]} dictionary for a catalyst or substrate column,
    in the same format split_utils expects as a class_dict.

    :data_df: Dataframe indexed by reaction label, containing group_column
    :group_column: Name of the column identifying the group (e.g. 'SUBSTRATE' or 'Compound_Name')
    """
    group_dict = {}
    for group_name in data_df[group_column].unique():
        group_dict[group_name] = data_df.index[data_df[group_column] == group_name].to_list()
    return group_dict


def run_loo_analysis(data_df: pd.DataFrame, group_dict: dict, features_selected: list, response_label: str,
                      validation_ratio: float = 0.2, stratified_quantiles: int = 8, randomstate: int = 42,
                      use_scaling: bool = True, k_fold_k: int = 5, k_fold_n: int = 100,
                      validation_r2_method: str = 'out-of-sample', split_method: str = 'stratified',
                      verbose: bool = False) -> tuple[pd.DataFrame, dict]:
    """
    Runs a full leave-one-group-out (LOSO or LOCO) analysis.

    For each group (substrate or catalyst) in group_dict:
      1. Holds out every row belonging to that group as the LOO test set.
      2. Splits the remaining rows into training/validation using the same
         stratified logic as split_utils.train_test_splits (via its `subset` argument).
      3. Scales features (fit on training set only), fits an MLR model with features_selected,
         and evaluates training / validation / LOO-test performance.

    :data_df: Full dataframe indexed by reaction label, with feature + response columns only
              (group ID columns should NOT be in here - pass them via group_dict instead)
    :group_dict: {group_name: [row labels]} - e.g. output of build_group_dict for 'SUBSTRATE' or 'Compound_Name'
    :features_selected: Fixed list of descriptor column names to use in every fold (manual feature selection)
    :response_label: Name of the response column
    :validation_ratio: Fraction of the *remaining* (non-held-out) data used for validation
    :stratified_quantiles: Number of quantile bins used for the stratified split
    :randomstate: Random seed, passed through to split_utils.train_test_splits
    :use_scaling: Whether to standardize features (fit on training set only, matching the existing pipeline)
    :k_fold_k: Number of folds for repeated k-fold (training set internal validation)
    :k_fold_n: Number of repeats for repeated k-fold
    :validation_r2_method: 'out-of-sample' or 'standard', passed to mlr_utils.get_r2
    :split_method: Train/validation split strategy passed to split_utils.train_test_splits -
                   'stratified', 'random', 'ks' (Kennard-Stone), or 'y_equidistant'
    :verbose: If True, prints progress for each group

    :returns: (results_df, predictions_dict)
        results_df: one row per left-out group with all metrics
        predictions_dict: {group_name: {'y_measured': [...], 'y_predicted': [...]}} for pooled parity plots
    """

    rows = []
    predictions_dict = {}

    for group_name, held_out_rows in group_dict.items():
        if verbose:
            print(f'Running LOO fold for: {group_name} ({len(held_out_rows)} points held out)')

        remaining_index = [x for x in data_df.index if x not in held_out_rows]

        # Train/validation split on the remaining data only (held-out group excluded via `subset`)
        training_set, validation_set, _ = split_utils.train_test_splits(
            data_df, split=split_method, validation_ratio=validation_ratio, test_ratio=0,
            feature_names=features_selected, response_label=response_label, class_dict={},
            use_test=False, subset=remaining_index, randomstate=randomstate,
            stratified_quantiles=stratified_quantiles, verbose=False,
        )

        # Scale (fit on training set only), transform everything including the held-out group
        if use_scaling:
            scaler = StandardScaler()
            scaler.fit(data_df.loc[training_set, :])
            scaled = scaler.transform(data_df)
            modeling_data_df = pd.DataFrame(scaled, index=data_df.index, columns=data_df.columns)
            modeling_data_df[response_label] = data_df[response_label]
        else:
            modeling_data_df = data_df

        x_train = modeling_data_df.loc[training_set, features_selected]
        y_train = modeling_data_df.loc[training_set, response_label]
        x_validate = modeling_data_df.loc[validation_set, features_selected]
        y_validate = modeling_data_df.loc[validation_set, response_label]
        x_loo = modeling_data_df.loc[held_out_rows, features_selected]
        y_loo = modeling_data_df.loc[held_out_rows, response_label]

        # Fit MLR on training set only
        lr = LinearRegression().fit(x_train, y_train)
        y_pred_train = lr.predict(x_train)
        y_pred_validate = lr.predict(x_validate)
        y_pred_loo = lr.predict(x_loo)

        # Internal training diagnostics
        q2, loo_train_preds = mlr_utils.calculate_q2(x_train, y_train)
        k_fold_scores = mlr_utils.repeated_k_fold(x_train, y_train, k=k_fold_k, n=k_fold_n)

        row = {
            'Group': group_name,
            'N_held_out': len(held_out_rows),
            'N_train': len(training_set),
            'N_validation': len(validation_set),
            'Training R2': lr.score(x_train, y_train),
            'Training Q2': q2,
            'Training MAE': metrics.mean_absolute_error(y_train, y_pred_train),
            'Training RMSE': np.sqrt(metrics.mean_squared_error(y_train, y_pred_train)),
            'Training K-fold R2': statistics.mean(k_fold_scores),
            'Validation R2': mlr_utils.get_r2(y_validate, y_pred_validate, y_train, validation_r2_method),
            'Validation MAE': metrics.mean_absolute_error(y_validate, y_pred_validate),
            'Validation RMSE': np.sqrt(metrics.mean_squared_error(y_validate, y_pred_validate)),
            'LOO Test R2': mlr_utils.get_r2(y_loo, y_pred_loo, y_train, validation_r2_method),
            'LOO Test MAE': metrics.mean_absolute_error(y_loo, y_pred_loo),
            'LOO Test RMSE': np.sqrt(metrics.mean_squared_error(y_loo, y_pred_loo)),
        }
        rows.append(row)

        predictions_dict[group_name] = {
            'y_measured': list(y_loo.values),
            'y_predicted': list(y_pred_loo),
        }

    results_df = pd.DataFrame(rows).set_index('Group')
    return results_df, predictions_dict

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

MATCHING_CMAP = LinearSegmentedColormap.from_list(
    "coral_teal", ["#C4472B", "#F5D9D0", "#FFFFFF", "#CFE9E1", "#1B7A5B"]
)


def _get_norm(values, center=None, vmin=None, vmax=None):
    vmin = values.min() if vmin is None else vmin
    vmax = values.max() if vmax is None else vmax
    if center is None:
        center = (vmin + vmax) / 2
    if not (vmin < center < vmax):
        center = (vmin + vmax) / 2
    return TwoSlopeNorm(vmin=vmin, vcenter=center, vmax=vmax)


def plot_catalyst_substrate_grid(df_color, df_size, color_response, size_response,
                                  catalyst_col="Catalyst", substrate_col="Substrate",
                                  use_magnitude=True, sort_catalyst_by=None, sort_substrate_by=None,
                                  ascending=False, size_range=(80, 900), cmap=None,
                                  center=None, vmin=None, vmax=None, title=None,
                                  label_all=False, figsize=(11, 6.5)):
    c = df_color[[catalyst_col, substrate_col, color_response]].copy()
    s = df_size[[catalyst_col, substrate_col, size_response]].copy()
    if use_magnitude:
        c[color_response] = c[color_response].abs()
        s[size_response] = s[size_response].abs()

    grid = c.merge(s, on=[catalyst_col, substrate_col], how="inner")

    def _order(axis_col, sort_key):
        if sort_key is None:
            return sorted(grid[axis_col].unique())
        agg_col = color_response if sort_key == "color" else size_response
        means = grid.groupby(axis_col)[agg_col].mean()
        return means.sort_values(ascending=ascending).index.tolist()

    catalyst_order = _order(catalyst_col, sort_catalyst_by)
    substrate_order = _order(substrate_col, sort_substrate_by)

    cat_pos = {name: i for i, name in enumerate(catalyst_order)}
    sub_pos = {name: i for i, name in enumerate(substrate_order)}
    xs = grid[catalyst_col].map(cat_pos)
    ys = grid[substrate_col].map(sub_pos)

    size_vals = grid[size_response].values
    lo, hi = size_vals.min(), size_vals.max()
    scaled_sizes = size_range[0] + (size_vals - lo) / (hi - lo) * (size_range[1] - size_range[0]) if hi > lo \
        else np.full(len(size_vals), np.mean(size_range))

    fig, ax = plt.subplots(figsize=figsize)
    norm = _get_norm(grid[color_response].values, center=center, vmin=vmin, vmax=vmax)
    sc = ax.scatter(xs, ys, c=grid[color_response], s=scaled_sizes, cmap=cmap or MATCHING_CMAP,
                     norm=norm, edgecolors="black", linewidths=0.5, zorder=2)

    ax.set_xticks(range(len(catalyst_order)))
    ax.set_xticklabels(catalyst_order, rotation=90, fontsize=9)
    ax.set_yticks(range(len(substrate_order)))
    ax.set_yticklabels(substrate_order, fontsize=9)
    ax.set_xlim(-0.7, len(catalyst_order) - 0.3)
    ax.set_ylim(-0.7, len(substrate_order) - 0.3)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5, zorder=0)

    if label_all:
        for x, y, v in zip(xs, ys, size_vals):
            ax.annotate(f"{v:.2f}", (x, y), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=6.5, color="dimgray")

    cbar = fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.85)
    cbar.set_label(f"{color_response}  \u2014 color", fontsize=10)
    ax.text(1.02, -0.10, f"bubble size = {size_response}", transform=ax.transAxes, fontsize=9, ha="left")

    if title:
        ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
    ax.set_xlabel(catalyst_col, fontsize=11)
    ax.set_ylabel(substrate_col, fontsize=11)
    fig.tight_layout()

    return fig, ax, grid


def run_single_loo_fold(data_df: pd.DataFrame, group_dict: dict, group_name: str, features_selected: list,
                         response_label: str, validation_ratio: float = 0.2, stratified_quantiles: int = 8,
                         randomstate: int = 42, use_scaling: bool = True, k_fold_k: int = 5, k_fold_n: int = 100,
                         validation_r2_method: str = 'out-of-sample', split_method: str = 'stratified'):
    """
    Re-runs a single LOO fold in full detail (for inspection / plotting a specific held-out substrate or catalyst).
    Mirrors the 'MLR Internal Test Prediction' cell from the original notebook, but for one LOO group.

    :group_name: Key in group_dict identifying which group to hold out and inspect
    :split_method: Train/validation split strategy passed to split_utils.train_test_splits -
                   'stratified', 'random', 'ks' (Kennard-Stone), or 'y_equidistant'

    :returns: dict with the fitted model, all x/y splits, predictions, loo_train (for the LOO-within-training scatter),
              and a printable stats summary.
    """
    held_out_rows = group_dict[group_name]
    remaining_index = [x for x in data_df.index if x not in held_out_rows]

    training_set, validation_set, _ = split_utils.train_test_splits(
        data_df, split=split_method, validation_ratio=validation_ratio, test_ratio=0,
        feature_names=features_selected, response_label=response_label, class_dict={},
        use_test=False, subset=remaining_index, randomstate=randomstate,
        stratified_quantiles=stratified_quantiles, verbose=False,
    )

    if use_scaling:
        scaler = StandardScaler()
        scaler.fit(data_df.loc[training_set, :])
        scaled = scaler.transform(data_df)
        modeling_data_df = pd.DataFrame(scaled, index=data_df.index, columns=data_df.columns)
        modeling_data_df[response_label] = data_df[response_label]
    else:
        modeling_data_df = data_df

    x_train = modeling_data_df.loc[training_set, features_selected]
    y_train = modeling_data_df.loc[training_set, response_label]
    x_validate = modeling_data_df.loc[validation_set, features_selected]
    y_validate = modeling_data_df.loc[validation_set, response_label]
    x_loo = modeling_data_df.loc[held_out_rows, features_selected]
    y_loo = modeling_data_df.loc[held_out_rows, response_label]

    lr = LinearRegression().fit(x_train, y_train)
    y_pred_train = lr.predict(x_train)
    y_pred_validate = lr.predict(x_validate)
    y_pred_loo = lr.predict(x_loo)

    q2, loo_train_preds = mlr_utils.calculate_q2(x_train, y_train)
    k_fold_scores = mlr_utils.repeated_k_fold(x_train, y_train, k=k_fold_k, n=k_fold_n)

    print(f"Held-out group: {group_name}")
    print(f"Held-out rows (original excel labels): {held_out_rows}\n")

    print(f"Parameters:\n{lr.intercept_:10.4f} +")
    for i, parameter in enumerate(features_selected):
        print(f'{lr.coef_[i]:10.4f} * {parameter}')

    print(f"\nTraining R2   = {lr.score(x_train, y_train):.3f}")
    print(f"Training Q2   = {q2:.3f}")
    print(f"Training MAE  = {metrics.mean_absolute_error(y_train, y_pred_train):.3f}")
    print(f"Training RMSE = {np.sqrt(metrics.mean_squared_error(y_train, y_pred_train)):.3f}")
    print(f"Training K-fold R2 = {statistics.mean(k_fold_scores):.3f} (+/- {statistics.stdev(k_fold_scores) ** 2:.3f})")

    print(f"\nValidation R2   = {mlr_utils.get_r2(y_validate, y_pred_validate, y_train, validation_r2_method):.3f}")
    print(f"Validation MAE  = {metrics.mean_absolute_error(y_validate, y_pred_validate):.3f}")
    print(f"Validation RMSE = {np.sqrt(metrics.mean_squared_error(y_validate, y_pred_validate)):.3f}")

    print(f"\nLOO Test ({group_name}) R2   = {mlr_utils.get_r2(y_loo, y_pred_loo, y_train, validation_r2_method):.3f}")
    print(f"LOO Test ({group_name}) MAE  = {metrics.mean_absolute_error(y_loo, y_pred_loo):.3f}")
    print(f"LOO Test ({group_name}) RMSE = {np.sqrt(metrics.mean_squared_error(y_loo, y_pred_loo)):.3f}")

    # Small table of individual held-out predictions vs measured
    inspect_df = pd.DataFrame({
        'Measured': y_loo.values,
        'Predicted': y_pred_loo,
        'Error': y_pred_loo - y_loo.values,
    }, index=y_loo.index)

    return {
        'model': lr,
        'training_set': training_set, 'validation_set': validation_set, 'held_out_rows': held_out_rows,
        'x_train': x_train, 'y_train': y_train, 'y_pred_train': y_pred_train,
        'x_validate': x_validate, 'y_validate': y_validate, 'y_pred_validate': y_pred_validate,
        'x_loo': x_loo, 'y_loo': y_loo, 'y_pred_loo': y_pred_loo,
        'loo_train_preds': loo_train_preds,
        'inspect_df': inspect_df,
    }


def summarize_loo_results(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns mean +/- sample SD (ddof=1) for every numeric metric column in results_df.
    """
    numeric_cols = results_df.select_dtypes(include=[np.number]).columns
    numeric_cols = [c for c in numeric_cols if c not in ('N_held_out', 'N_train', 'N_validation')]

    summary = pd.DataFrame({
        'Mean': results_df[numeric_cols].mean(),
        'SD': results_df[numeric_cols].std(ddof=1),
    })
    return summary


def pooled_loo_predictions(predictions_dict: dict) -> tuple[list, list]:
    """Flattens the per-group predictions dict into two combined lists (measured, predicted) across all groups."""
    y_measured_all = list(chain(*[v['y_measured'] for v in predictions_dict.values()]))
    y_predicted_all = list(chain(*[v['y_predicted'] for v in predictions_dict.values()]))
    return y_measured_all, y_predicted_all


def predict_external_substrates(data_df, new_data_df, features, response_label, use_scaling=True):
    """
    Predicts a genuinely EXTERNAL set of points (never part of the original catalyst x substrate
    grid) using the model already fit on the FULL original dataset - not a LOO fold, not nested
    selection. This is a different question from LOSO: LOSO holds out one of the original 6
    substrates and REFITS on the remaining 5; this uses the already-published, already-fixed model
    (fit once, on all 78/76 points) and applies it to substrates it was never trained OR validated
    on at all - directly extending the paper's own Figure 6 (S7-S11 external test).

    :data_df: the ORIGINAL full training dataset (data_df from earlier in the notebook)
    :new_data_df: new rows with the same feature columns (+ response_label if you have measured
        values to compare against - fully optional, predictions still work without it)
    :features: the fixed, published feature list (e.g. features_selected)
    :returns: dict with y_measured (None if not available), y_predicted, R2/MAE/RMSE (if measured
        values are available), and the fitted model/scaler (for inspection/reuse)
    """
    X_train_raw = data_df[features]
    y_train = data_df[response_label]

    if use_scaling:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
    else:
        scaler = None
        X_train = X_train_raw.values

    model = LinearRegression().fit(X_train, y_train)

    X_new_raw = new_data_df[features]
    X_new = scaler.transform(X_new_raw) if use_scaling else X_new_raw.values
    y_pred = model.predict(X_new)

    y_measured = new_data_df[response_label].values if response_label in new_data_df.columns else None

    result = {
        'model': model, 'scaler': scaler,
        'y_predicted': y_pred, 'y_measured': y_measured,
        'new_data': new_data_df,
    }
    if y_measured is not None:
        result['R2'] = metrics.r2_score(y_measured, y_pred)
        result['MAE'] = metrics.mean_absolute_error(y_measured, y_pred)
        result['RMSE'] = metrics.mean_squared_error(y_measured, y_pred) ** 0.5
    return result


def run_nested_loo_selection(data_df, group_dict, response_label, candidate_features,
                              n_steps, collinearity_cutoff=0.7, n_candidates=10,
                              use_scaling=True, verbose=True):
    """
    True nested LOO: for each group, excludes it entirely BEFORE running descriptor selection,
    so the stepwise search never sees the held-out data - unlike run_loo_analysis, which reuses
    a single fixed feature list (chosen once, on the full dataset) across every fold.

    This directly answers the "nest the descriptor selection inside LOCO/LOSO" reviewer point:
    a fixed-feature LOO test still leaks information through the descriptors themselves, since
    they were chosen using data that includes the point now being held out.

    Computationally expensive: runs the full bidirectional_stepwise_regression search once per
    group (13 + 6 = 19 total reruns for both axes). Each search at a realistic descriptor pool
    size (~500+ candidates) can take several minutes even on a fast machine - test with a small
    candidate_features list first, then scale up to the real pool locally.

    :candidate_features: pool of descriptor columns to search over (NOT a fixed model - the
        actual features used will differ per fold, that's the point)
    :n_steps: model size to search for (max number of parameters) - should match your existing
        fixed-feature model size for a fair comparison (e.g. 4 for enantio, 3 for site)
    :returns: (fold_results_df, predictions_dict, selected_features_per_fold)
        fold_results_df: one row per group, with that fold's own freshly-selected features and
            held-out R2/MAE/RMSE
        predictions_dict: {group_name: {'y_measured':[...], 'y_predicted':[...]}} - plugs directly
            into pooled_loo_predictions(), same as run_loo_analysis's output
        selected_features_per_fold: {group_name: [feature, ...]} - inspect this for selection
            stability across folds (the reviewer's underlying concern: does the "best model" keep
            changing depending on which point is held out?)
    """
    fold_rows = []
    predictions_dict = {}
    selected_features_per_fold = {}

    for group_name, row_ids in group_dict.items():
        remaining_df = data_df.drop(index=row_ids)
        held_out_df = data_df.loc[row_ids]

        if verbose:
            print(f"Nested selection for held-out group: {group_name} ({len(row_ids)} points)")

        results, models, sorted_models, candidates = mlr_utils.bidirectional_stepwise_regression(
            remaining_df[candidate_features + [response_label]], response_label,
            n_steps=n_steps, n_candidates=n_candidates, collinearity_cutoff=collinearity_cutoff,
        )
        best_features = list(results.iloc[0]['Model'])
        selected_features_per_fold[group_name] = best_features

        X_train_raw = remaining_df[best_features]
        y_train = remaining_df[response_label]
        X_held_raw = held_out_df[best_features]
        y_held = held_out_df[response_label]

        if use_scaling:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train_raw)
            X_held = scaler.transform(X_held_raw)
        else:
            X_train, X_held = X_train_raw.values, X_held_raw.values

        model = LinearRegression().fit(X_train, y_train)
        y_pred_held = model.predict(X_held)

        fold_r2 = metrics.r2_score(y_held, y_pred_held) if len(y_held) > 1 else float('nan')
        fold_mae = metrics.mean_absolute_error(y_held, y_pred_held)
        fold_rmse = metrics.mean_squared_error(y_held, y_pred_held) ** 0.5

        fold_rows.append({
            'Group': group_name,
            'Selected features': ', '.join(best_features),
            'Fold Training R2': results.iloc[0]['R^2'],
            'Fold Training Q2': results.iloc[0]['Q^2'],
            'LOO Test R2': fold_r2,
            'LOO Test MAE': fold_mae,
            'LOO Test RMSE': fold_rmse,
        })
        predictions_dict[group_name] = {'y_measured': list(y_held.values), 'y_predicted': list(y_pred_held)}

        if verbose:
            print(f"    selected: {best_features}")
            print(f"    held-out R2={fold_r2:.3f}, MAE={fold_mae:.3f}\n")

    fold_results = pd.DataFrame(fold_rows).set_index('Group')
    return fold_results, predictions_dict, selected_features_per_fold


def plot_metric_discrepancy(results_df: pd.DataFrame, metric: str = 'R2', group_label: str = 'Group',
                             title: str | None = None, figsize: tuple = (9, 6.5),
                             lower_is_better: bool | None = None):
    """
    Line plot comparing Training <metric> vs LOO Test <metric> across all folds, with the gap shaded.
    Generalizes the original R2-only discrepancy plot to work for R2, MAE, or RMSE.

    :results_df: Output of run_loo_analysis - must contain 'Training {metric}' and 'LOO Test {metric}' columns
    :metric: 'R2', 'MAE', or 'RMSE' - looks up 'Training {metric}' / 'LOO Test {metric}' columns
    :lower_is_better: If None, inferred automatically (MAE/RMSE = lower is better, R2 = higher is better).
                       Only affects the axis label note - the plot itself always shows Training vs LOO Test as-is.
    """
    if lower_is_better is None:
        lower_is_better = metric.upper() in ('MAE', 'RMSE')

    train_col = f'Training {metric}'
    test_col = f'LOO Test {metric}'
    if train_col not in results_df.columns or test_col not in results_df.columns:
        raise ValueError(f"results_df must contain '{train_col}' and '{test_col}' columns "
                          f"(found: {list(results_df.columns)})")

    groups = results_df.index.tolist()
    train_vals = results_df[train_col].values
    test_vals = results_df[test_col].values

    train_color = "black"
    test_color = '#1f4e8c'

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(len(groups))
    ax.plot(x, train_vals, marker="o", markersize=8, color=train_color, linewidth=2.2, label=f"Training {metric}")
    ax.plot(x, test_vals, marker="D", markersize=8, color=test_color, linewidth=2.2, label=f"LOO Test {metric} (held-out group)")
    ax.fill_between(x, train_vals, test_vals, color="gray", alpha=0.15, zorder=0)

    for xi, t, v in zip(x, train_vals, test_vals):
        ax.plot([xi, xi], [t, v], color="gray", linewidth=0.8, linestyle=":", zorder=1)
        ax.annotate(f"{t - v:+.2f}", xy=(xi, (t + v) / 2), xytext=(8, 0),
                    textcoords="offset points", fontsize=8, color="dimgray", va="center")

    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=45, ha="right")
    ax.set_xlabel(group_label + " left out")
    ylabel = metric + (" (lower is better)" if lower_is_better else " (higher is better)")
    ax.set_ylabel(ylabel)
    ax.set_title(title or f"Training vs. Leave-One-Group-Out {metric}")
    ax.legend(fontsize=10, loc="best")

    mean_gap = np.mean(train_vals - test_vals)
    ax.text(0.02, 0.02 if not lower_is_better else 0.98,
            f"Mean Training {metric} = {np.mean(train_vals):.3f}\nMean LOO Test {metric} = {np.mean(test_vals):.3f}\nMean gap (train - test) = {mean_gap:.3f}",
            transform=ax.transAxes, fontsize=9, va="bottom" if not lower_is_better else "top", ha="left",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="lightgray"))

    fig.tight_layout()
    return fig


def plot_r2_discrepancy(results_df: pd.DataFrame, baseline_train_r2: float | None = None,
                         baseline_val_r2: float | None = None, group_label: str = 'Group',
                         title: str = 'Training vs. Leave-One-Group-Out R2',
                         figsize: tuple = (9, 6.5)):
    """
    Line plot comparing Training R2 vs LOO Test R2 across all folds, with the gap shaded.
    Thin wrapper around plot_metric_discrepancy(results_df, metric='R2', ...) kept for backward compatibility;
    baseline_train_r2/baseline_val_r2 are accepted but no longer drawn (use plot_metric_discrepancy directly
    for the general MAE/RMSE versions).
    """
    return plot_metric_discrepancy(results_df, metric='R2', group_label=group_label, title=title, figsize=figsize)


def plot_pooled_parity(y_measured_all: list, y_predicted_all: list, y_train_full: list | None = None,
                        output_label: str = "Output", group_label: str = "Group",
                        figsize: tuple = (6, 6)):
    """
    Parity plot (measured vs predicted) pooling every LOO-held-out point across all folds.
    Reports the pooled R2/MAE/RMSE in the corner.
    """
    y_measured_all = np.array(y_measured_all)
    y_predicted_all = np.array(y_predicted_all)

    if y_train_full is not None:
        pooled_r2 = mlr_utils.external_r2(y_predicted_all, y_measured_all, np.array(y_train_full))
    else:
        pooled_r2 = metrics.r2_score(y_measured_all, y_predicted_all)
    pooled_mae = metrics.mean_absolute_error(y_measured_all, y_predicted_all)
    pooled_rmse = np.sqrt(metrics.mean_squared_error(y_measured_all, y_predicted_all))

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(y_measured_all, y_predicted_all, color='#1f4e8c', marker="D", s=50, label=f"Pooled {group_label}-LOO")

    all_vals = np.concatenate([y_measured_all, y_predicted_all])
    lo, hi = all_vals.min(), all_vals.max()
    delta = 0.05 * (hi - lo)
    ax.plot([lo - delta, hi + delta], [lo - delta, hi + delta], color="black", linewidth=1, linestyle="--")
    ax.set_xlim(lo - delta, hi + delta)
    ax.set_ylim(lo - delta, hi + delta)

    ax.set_xlabel(output_label + " Measured", fontweight='bold')
    ax.set_ylabel(output_label + " Predicted", fontweight='bold')
    ax.set_title(f"Pooled {group_label} Leave-One-Out Predictions")
    ax.text(0.03, 0.97, f"R2 = {pooled_r2:.3f}\nMAE = {pooled_mae:.3f}\nRMSE = {pooled_rmse:.3f}",
            transform=ax.transAxes, fontsize=10, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="lightgray"))
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig

def plot_pooled_r2_comparison(values_dict: dict, ylabel: str = 'Pooled LOO R2',
                               title: str | None = None, figsize: tuple = (7, 6),
                               colors: list | None = None):
    """
    Simple bar chart comparing a single pooled metric (e.g. pooled LOO R2 from plot_pooled_parity)
    across different conditions - e.g. LOSO vs LOCO, or full dataset vs. a sensitivity check.

    :values_dict: {condition_label: value}, e.g.
        {'LOSO': 0.747, 'LOCO': 0.743, "LOCO (opCF3 excl.)": 0.741}
    :colors: optional list of bar colors, one per condition (defaults to a consistent palette)
    """
    labels = list(values_dict.keys())
    values = list(values_dict.values())

    if colors is None:
        palette = ['black', '#1f4e8c', '#008064', '#888888', '#d62728']
        colors = [palette[i % len(palette)] for i in range(len(labels))]

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=figsize)

    bars = ax.bar(labels, values, color=colors, width=0.6)
    for bar, val in zip(bars, values):
        ax.annotate(f'{val:.3f}', xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 4),
                    textcoords='offset points', ha='center', fontsize=10)

    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_ylabel(ylabel)
    ax.set_title(title or 'Pooled LOO R2 Comparison')
    ax.set_ylim(min(0, min(values) - 0.1), max(values) + 0.15)
    plt.setp(ax.get_xticklabels(), rotation=20, ha='right')
    fig.tight_layout()
    return fig


def plot_sensitivity_comparison(results_before: pd.DataFrame, results_after: pd.DataFrame,
                                 labels: tuple = ('Full dataset', 'Sensitivity (excluded)'),
                                 metric: str = 'R2', group_label: str = 'Group',
                                 title: str | None = None, figsize: tuple = (9, 6.5)):
    """
    Dumbbell/slope plot comparing per-fold LOO Test <metric> between two conditions
    (e.g. full dataset vs. excluding a specific catalyst/substrate from the whole dataset),
    for the groups common to both result sets.

    :results_before: run_loo_analysis results_df for condition 1 (e.g. full dataset)
    :results_after: run_loo_analysis results_df for condition 2 (e.g. after excluding a group)
    :labels: (label_before, label_after) used in the legend and summary box
    :metric: 'R2', 'MAE', or 'RMSE'
    :group_label: axis label, e.g. 'Catalyst' or 'Substrate'
    """
    test_col = f'LOO Test {metric}'
    common_groups = [g for g in results_before.index if g in results_after.index]
    if not common_groups:
        raise ValueError("No groups in common between results_before and results_after.")

    before_vals = results_before.loc[common_groups, test_col].values
    after_vals = results_after.loc[common_groups, test_col].values

    before_color = '#888888'
    after_color = '#1f4e8c'

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(len(common_groups))
    for xi, b, a in zip(x, before_vals, after_vals):
        ax.plot([xi, xi], [b, a], color='lightgray', linewidth=1.2, zorder=0)

    ax.scatter(x, before_vals, color=before_color, s=70, label=labels[0], zorder=2)
    ax.scatter(x, after_vals, color=after_color, s=70, marker='D', label=labels[1], zorder=2)

    if metric.upper() == 'R2':
        ax.axhline(0, color='black', linewidth=0.8, linestyle=':', zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels(common_groups, rotation=45, ha='right')
    ax.set_ylabel(f'LOO Test {metric}')
    ax.set_xlabel(group_label + ' left out')
    ax.set_title(title or f'LOO Test {metric}: {labels[0]} vs. {labels[1]}')

    mean_before, sd_before = np.mean(before_vals), np.std(before_vals, ddof=1)
    mean_after, sd_after = np.mean(after_vals), np.std(after_vals, ddof=1)
    ax.text(0.02, 0.02,
            f'{labels[0]}: mean={mean_before:.3f}, SD={sd_before:.3f}\n{labels[1]}: mean={mean_after:.3f}, SD={sd_after:.3f}',
            transform=ax.transAxes, fontsize=9, va='bottom', ha='left',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='lightgray'))

    ax.legend(fontsize=10, loc='upper right')
    fig.tight_layout()
    return fig


def plot_MLR_model(y_train, y_predictions_train, y_validate, y_predictions_validate, loo_train,
                    y_test=None, y_predictions_test=None,
                    output_label="RESPONSE_LABEL", plot_xy=True):
    """
    Personalized MLR plot style (adapted from the user's own plot_MLR_model cell).

    Color scheme:
      - Training:   filled black circles
      - Validation: filled green circles     (was teal X's)
      - Test:       dark blue X's            (new - the LOO held-out substrate/catalyst group)
      - LOO:        open grey circles        (leave-one-out within the training set, unchanged)

    Draws a metrics textbox (Training R2/Q2/MAE, Validation R2/MAE, LOO Test R2/MAE if
    y_test is given), computed directly from the arrays already passed in - loo_train
    doubles as the LOO-within-training predictions, so Training Q2 = r2_score(y_train, loo_train).

    Returns the figure - does NOT call plt.show() internally (unlike earlier versions of this
    function). Call plt.show() yourself after, e.g.:
        fig = loo_utils.plot_MLR_model(...)
        all_figures.append(fig)
        plt.show()
    This matters for figure-saving: Jupyter's inline backend auto-closes figures after plt.show(),
    so capturing plt.gcf() *after* an internal plt.show() call returns a blank, empty figure.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(y_train, y_predictions_train, color='black', label='Training')
    ax.scatter(y_validate, y_predictions_validate, color="#008064",
               label='Validation', marker="o", s=50)
    ax.scatter(y_train, loo_train, color='darkgrey', marker=".", facecolor='none', s=150, label='LOO')

    if y_test is not None and y_predictions_test is not None:
        ax.scatter(y_test, y_predictions_test, color='#1f4e8c', marker="x", s=70,
                   linewidths=2, label='Test')

    if plot_xy:
        all_y = list(y_train) + list(y_predictions_train) + list(y_validate) + list(y_predictions_validate)
        if y_test is not None:
            all_y += list(y_test) + list(y_predictions_test)
        lo, hi = min(all_y), max(all_y)
        ax.plot([lo, hi], [lo, hi], color='black', linestyle='--')

    if 'site-selectivity' in output_label.lower():
        title = 'Site-selectivity Model'
    elif 'enantio' in output_label.lower():
        title = 'Enantioselectivity model'
    else:
        title = f'{output_label} Model'

    # Metrics textbox - fulfills what the notebook's "(with metrics)" section header promises
    train_r2 = metrics.r2_score(y_train, y_predictions_train)
    train_q2 = metrics.r2_score(y_train, loo_train)
    train_mae = metrics.mean_absolute_error(y_train, y_predictions_train)
    val_r2 = metrics.r2_score(y_validate, y_predictions_validate)
    val_mae = metrics.mean_absolute_error(y_validate, y_predictions_validate)

    lines = [f"Training R\u00b2 = {train_r2:.3f}", f"Training Q\u00b2 = {train_q2:.3f}",
             f"Training MAE = {train_mae:.3f}", f"Validation R\u00b2 = {val_r2:.3f}",
             f"Validation MAE = {val_mae:.3f}"]
    if y_test is not None and y_predictions_test is not None:
        test_r2 = metrics.r2_score(y_test, y_predictions_test)
        test_mae = metrics.mean_absolute_error(y_test, y_predictions_test)
        lines += [f"LOO Test R\u00b2 = {test_r2:.3f}", f"LOO Test MAE = {test_mae:.3f}"]

    ax.text(0.03, 0.97, "\n".join(lines), transform=ax.transAxes, fontsize=9.5,
            va='top', ha='left', bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='lightgray'))

    ax.set_xlabel(f'{output_label} Experimental', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'{output_label} Predicted', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    fig.tight_layout()
    return fig


def one_hot_loso_loco(raw_df, response_label, group_dict, id_cols, validation_r2_method, group_label='Group'):
    """
    One-hot identity baseline evaluated using the SAME LOSO/LOCO scheme as the chemical model
    (Reviewer 3, point 4: "a one-hot baseline", clarified against the original review text -
    catalyst/substrate IDENTITY as 0/1 dummies, not a binarization of the chemistry descriptors).
    Every physical descriptor is discarded - the model gets nothing but which catalyst/which
    substrate as a label - and is tested on genuinely held-out groups, the same way the real
    chemical model is. A held-out group's own identity column is entirely absent from training
    (all zero, since drop_first + that catalyst/substrate never appears in the training rows),
    so a poor result here isn't just "identity doesn't help much" - it's the model having
    structurally nothing informative for a category it's never seen, the sharpest version of
    this control.

    :raw_df: the full raw dataframe with id_cols and response_label as real columns (i.e. raw_df,
        not data_df - needs the actual catalyst/substrate name columns to build dummies from)
    :id_cols: e.g. [CATALYST_COL, SUBSTRATE_COL] - both encoded together, matching the real
        model's access to both catalyst and substrate information at once
    :returns: (fold_results_df, predictions_dict) - predictions_dict plugs directly into
        pooled_loo_predictions(), same as run_loo_analysis's output
    """
    dummies_all = pd.get_dummies(raw_df[id_cols], columns=id_cols, drop_first=True).astype(float)

    fold_rows = []
    predictions_dict = {}
    for group_name, held_out_ids in group_dict.items():
        train_ids = raw_df.index.difference(held_out_ids)
        X_train, X_test = dummies_all.loc[train_ids], dummies_all.loc[held_out_ids]
        y_train, y_test = raw_df.loc[train_ids, response_label], raw_df.loc[held_out_ids, response_label]

        model = LinearRegression().fit(X_train, y_train)
        y_pred = model.predict(X_test)

        fold_rows.append({
            group_label: group_name, 'N_held_out': len(held_out_ids),
            'OneHot LOO R2': mlr_utils.get_r2(y_test, y_pred, y_train, validation_r2_method),
            'OneHot LOO MAE': float(np.mean(np.abs(y_test.values - y_pred))),
            'OneHot LOO RMSE': float(np.sqrt(np.mean((y_test.values - y_pred) ** 2))),
        })
        predictions_dict[group_name] = {'y_measured': list(y_test.values), 'y_predicted': list(y_pred)}

    return pd.DataFrame(fold_rows).set_index(group_label), predictions_dict


def run_single_nested_loo_fold(data_df, group_dict, group_name, response_label, candidate_features,
                                n_steps, collinearity_cutoff=0.7, n_candidates=10, use_scaling=True):
    """
    Re-runs ONE fold of nested descriptor selection in full detail, for browsing/inspecting
    individual nested models (which features got picked for this specific fold, how well it
    fits). Mirrors run_nested_loo_selection's exact fitting methodology (descriptor selection on
    the remaining data, final model fit on ALL remaining data with no separate validation
    carve-out) so the numbers shown here match what run_nested_loo_selection already reported for
    this fold - not a re-derived, slightly different computation.

    :returns: dict with the fitted model, selected features, x/y_train (all remaining data),
        loo_train_preds (LOO-within-remaining, for the training-set scatter), x/y_test (the held-
        out group), and y_pred_train/y_pred_test
    """
    held_out_rows = group_dict[group_name]
    remaining_df = data_df.drop(index=held_out_rows)
    held_out_df = data_df.loc[held_out_rows]

    results, models, sorted_models, candidates = mlr_utils.bidirectional_stepwise_regression(
        remaining_df[candidate_features + [response_label]], response_label,
        n_steps=n_steps, n_candidates=n_candidates, collinearity_cutoff=collinearity_cutoff,
    )
    selected_features = list(results.iloc[0]['Model'])

    x_train_raw = remaining_df[selected_features]
    y_train = remaining_df[response_label]
    x_test_raw = held_out_df[selected_features]
    y_test = held_out_df[response_label]

    if use_scaling:
        scaler = StandardScaler()
        x_train = pd.DataFrame(scaler.fit_transform(x_train_raw), index=x_train_raw.index, columns=x_train_raw.columns)
        x_test = pd.DataFrame(scaler.transform(x_test_raw), index=x_test_raw.index, columns=x_test_raw.columns)
    else:
        x_train, x_test = x_train_raw, x_test_raw

    model = LinearRegression().fit(x_train, y_train)
    y_pred_train = model.predict(x_train)
    y_pred_test = model.predict(x_test)
    _, loo_train_preds = mlr_utils.calculate_q2(x_train, y_train)

    print(f"Held-out group: {group_name} ({len(held_out_rows)} points)")
    print(f"Selected features: {selected_features}")
    print(f"\nTraining R2 = {results.iloc[0]['R^2']:.3f}, Training Q2 = {results.iloc[0]['Q^2']:.3f}")
    test_r2 = metrics.r2_score(y_test, y_pred_test) if len(y_test) > 1 else float('nan')
    print(f"Held-out R2 = {test_r2:.3f}, MAE = {metrics.mean_absolute_error(y_test, y_pred_test):.3f}")

    return {
        'model': model, 'selected_features': selected_features,
        'x_train': x_train, 'y_train': y_train, 'y_pred_train': y_pred_train, 'loo_train_preds': loo_train_preds,
        'x_test': x_test, 'y_test': y_test, 'y_pred_test': y_pred_test,
    }


def plot_nested_fold_model(fold_detail, group_name, output_label, plot_xy=True):
    """
    Parity plot for a single browsed nested fold (from run_single_nested_loo_fold). Only
    Training/LOO/Test categories - no Validation, since the nested-selection methodology fits
    the final model on all remaining data with no separate validation carve-out (matching what
    run_nested_loo_selection actually computed for this fold).
    """
    y_train, y_pred_train = fold_detail['y_train'], fold_detail['y_pred_train']
    loo_train_preds = fold_detail['loo_train_preds']
    y_test, y_pred_test = fold_detail['y_test'], fold_detail['y_pred_test']

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_train, y_pred_train, color='black', label='Training (all remaining data)')
    ax.scatter(y_train, loo_train_preds, color='darkgrey', marker=".", facecolor='none', s=150, label='LOO (within training)')
    ax.scatter(y_test, y_pred_test, color='#1f4e8c', marker="x", s=70, linewidths=2, label=f'Test ({group_name})')

    if plot_xy:
        all_y = list(y_train) + list(y_pred_train) + list(y_test) + list(y_pred_test)
        lo, hi = min(all_y), max(all_y)
        ax.plot([lo, hi], [lo, hi], color='black', linestyle='--')

    train_r2 = metrics.r2_score(y_train, y_pred_train)
    train_q2 = metrics.r2_score(y_train, loo_train_preds)
    test_r2 = metrics.r2_score(y_test, y_pred_test) if len(y_test) > 1 else float('nan')
    test_mae = metrics.mean_absolute_error(y_test, y_pred_test)
    lines = [f"Training R\u00b2 = {train_r2:.3f}", f"Training Q\u00b2 = {train_q2:.3f}",
             f"Held-out R\u00b2 = {test_r2:.3f}", f"Held-out MAE = {test_mae:.3f}",
             f"Features: {', '.join(fold_detail['selected_features'])}"]
    ax.text(0.03, 0.97, "\n".join(lines), transform=ax.transAxes, fontsize=8.5,
            va='top', ha='left', bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='lightgray'))

    ax.set_xlabel(f'{output_label} Experimental', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'{output_label} Predicted', fontsize=12, fontweight='bold')
    ax.set_title(f'Nested model \u2014 {group_name} held out', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    fig.tight_layout()
    return fig


def plot_descriptor_frequency(selected_features_per_fold, title=None, color='#1f4e8c', top_n=None, figsize=(10, 6)):
    """
    Bar chart of how often each descriptor was selected across nested LOO folds - a concrete,
    empirical answer to "does the model keep picking the same features, or does the 'best' model
    change fold to fold?" (the stability concern underlying Reviewer 3, point 1).

    :selected_features_per_fold: from run_nested_loo_selection's third return value
    :color: bar color - change freely, e.g. to match LOSO ('#1f4e8c') vs LOCO ('#008064') or
        whatever else fits your figure
    :top_n: only show the N most frequently selected descriptors (None = show all)
    """
    from collections import Counter
    counts = Counter(f for feats in selected_features_per_fold.values() for f in feats)
    if not counts:
        raise ValueError("No features found - selected_features_per_fold is empty.")
    items = counts.most_common(top_n)
    names, values = zip(*items)

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(names, values, color=color)
    ax.set_ylabel('Times selected')
    ax.set_xlabel('Descriptor')
    n_folds = len(selected_features_per_fold)
    ax.set_title(title or f'Descriptor selection frequency across {n_folds} folds')
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right')
    ax.set_ylim(0, max(values) * 1.15)
    for i, v in enumerate(values):
        ax.text(i, v, str(v), ha='center', va='bottom')
    fig.tight_layout()
    return fig


def run_controls(y_train, y_validate, pred_validate, X_train, X_validate, raw_df, training_set, validation_set,
                  catalyst_col, substrate_col, n_shuffles=1000, randomstate=None,
                  validation_r2_method='out-of-sample', label='Model'):
    """
    Y-mean, Y-shuffle, and one-hot control tests on the SAME train/validation split as the real
    model (Reviewer 3, point 4). Colors match the palette used throughout the LOSO/LOCO sections
    of this notebook (black/blue/teal/gray) for visual consistency.

    Note: the one-hot test here is a DIFFERENT question from one_hot_loso_loco() elsewhere in
    this module - this one checks train/validation INTERPOLATION (does identity predict as well
    as chemistry on a random split, where every catalyst/substrate has already been seen at least
    once?); one_hot_loso_loco() checks genuine LOSO/LOCO EXTRAPOLATION (does identity predict as
    well as chemistry on a group never seen at all?). Both are useful, different questions - this
    project reports both.

    :returns: (table, shuffled_r2, figs) - figs is (control_tests_fig, y_shuffle_fig), for saving
        with your own savefig() call
    """
    palette = ['black', '#1f4e8c', '#008064', '#888888']
    ytr, yv = y_train, y_validate
    original_r2 = mlr_utils.get_r2(yv, pred_validate, ytr, validation_r2_method)
    original_rmse = metrics.mean_squared_error(yv, pred_validate) ** 0.5

    pred_mean = np.repeat(ytr.mean(), len(yv))
    ymean_r2 = mlr_utils.get_r2(yv, pred_mean, ytr, validation_r2_method)
    ymean_rmse = metrics.mean_squared_error(yv, pred_mean) ** 0.5

    # One-hot test (train/validation interpolation - see docstring for how this differs from
    # one_hot_loso_loco): catalyst + substrate IDENTITY only, no physical descriptor meaning at all
    id_cols = [catalyst_col, substrate_col]
    ids_train = raw_df.loc[training_set, id_cols]
    ids_valid = raw_df.loc[validation_set, id_cols]
    dummies_all = pd.get_dummies(pd.concat([ids_train, ids_valid]), columns=id_cols, drop_first=True).astype(float)
    Xtr_bin, Xv_bin = dummies_all.loc[ids_train.index], dummies_all.loc[ids_valid.index]
    onehot_model = LinearRegression().fit(Xtr_bin, ytr)
    pred_onehot = onehot_model.predict(Xv_bin)
    onehot_r2 = mlr_utils.get_r2(yv, pred_onehot, ytr, validation_r2_method)
    onehot_rmse = metrics.mean_squared_error(yv, pred_onehot) ** 0.5

    rng = np.random.default_rng(randomstate)
    shuffled_r2, shuffled_rmse = [], []
    for _ in range(n_shuffles):
        yshuffle = rng.permutation(ytr.values)
        m = LinearRegression().fit(X_train, yshuffle)
        pred = m.predict(X_validate)
        shuffled_r2.append(mlr_utils.get_r2(yv, pred, ytr, validation_r2_method))
        shuffled_rmse.append(metrics.mean_squared_error(yv, pred) ** 0.5)
    shuffled_r2, shuffled_rmse = np.asarray(shuffled_r2), np.asarray(shuffled_rmse)
    p_r2 = (np.sum(shuffled_r2 >= original_r2) + 1) / (n_shuffles + 1)

    table = pd.DataFrame({
        "Test": ["Original MLR", "Y-mean", "One-hot (interpolation)", "Y-shuffle median"],
        "Validation R2": [original_r2, ymean_r2, onehot_r2, np.median(shuffled_r2)],
        "Validation RMSE": [original_rmse, ymean_rmse, onehot_rmse, np.median(shuffled_rmse)],
    })

    fig1, ax = plt.subplots(figsize=(7, 4.5))
    names = ["Original MLR", "Y-mean", "One-hot", "Y-shuffle\nmedian"]
    values = [original_r2, ymean_r2, onehot_r2, np.median(shuffled_r2)]
    ax.bar(names, values, color=palette)
    ax.axhline(0, linewidth=0.8, color='black')
    ax.set_ylabel("Validation R\u00b2")
    ax.set_title(f"{label}: control tests")
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top")
    fig1.tight_layout()

    fig2, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.hist(shuffled_r2, bins=30, color=palette[3])
    ax.axvline(original_r2, linestyle="--", linewidth=2, color=palette[0], label=f"Original MLR R\u00b2 = {original_r2:.2f}")
    ax.set_xlabel("Validation R\u00b2 after Y-shuffling")
    ax.set_ylabel("Count")
    ax.set_title(f"{label}: Y-shuffle test")
    ax.legend()
    fig2.tight_layout()

    print(f"Y-shuffle empirical p-value = {p_r2:.4f}")
    return table, shuffled_r2, (fig1, fig2)


def two_way_anova(response_df, response_label, catalyst_col, substrate_col, label='Model',
                   n_permutations=2000, randomstate=None):
    """
    Additive two-way variance split: response ~ substrate + catalyst, PLUS a permutation-based
    significance test (Reviewer 3, points 2 & 3: make the "substrate/catalyst dominates" claim
    quantitative and defensible, not just descriptive).

    The permutation test shuffles the response values across rows (breaking any real association
    between catalyst/substrate identity and outcome, while keeping the exact same group sizes and
    structure), recomputes the substrate/catalyst variance split under this null many times, and
    reports an empirical p-value: how often does random labeling alone produce a split at least as
    large as what's actually observed?

    :returns: (out, permutation_results, fig) - out is the variance-split table with a p-value
        column; fig can be saved with your own savefig() call
    """
    palette = ['#1f4e8c', '#008064', '#888888']
    df = response_df[[response_label, substrate_col, catalyst_col]].dropna().copy()

    def _variance_split(d):
        grand = d[response_label].mean()
        ss_total = ((d[response_label] - grand) ** 2).sum()
        ss_sub = sum(len(g) * (g[response_label].mean() - grand) ** 2 for _, g in d.groupby(substrate_col))
        ss_cat = sum(len(g) * (g[response_label].mean() - grand) ** 2 for _, g in d.groupby(catalyst_col))
        return ss_sub, ss_cat, ss_total

    ss_sub, ss_cat, ss_total = _variance_split(df)
    ss_res = ss_total - ss_sub - ss_cat
    obs_sub_pct, obs_cat_pct = 100 * ss_sub / ss_total, 100 * ss_cat / ss_total

    rng = np.random.default_rng(randomstate)
    null_sub_pct = np.empty(n_permutations)
    null_cat_pct = np.empty(n_permutations)
    shuffled = df.copy()
    for i in range(n_permutations):
        shuffled[response_label] = rng.permutation(df[response_label].values)
        s_sub, s_cat, s_total = _variance_split(shuffled)
        null_sub_pct[i] = 100 * s_sub / s_total
        null_cat_pct[i] = 100 * s_cat / s_total

    p_sub = (np.sum(null_sub_pct >= obs_sub_pct) + 1) / (n_permutations + 1)
    p_cat = (np.sum(null_cat_pct >= obs_cat_pct) + 1) / (n_permutations + 1)

    out = pd.DataFrame({
        "Source": ["Substrate", "Catalyst", "Residual"],
        "Sum of squares": [ss_sub, ss_cat, ss_res],
        "Variance (%)": [obs_sub_pct, obs_cat_pct, 100 * ss_res / ss_total],
        "Permutation p-value": [p_sub, p_cat, np.nan],
        "Null mean (%) - random labels": [null_sub_pct.mean(), null_cat_pct.mean(), np.nan],
    })
    print(f"{label}: permutation p-value - substrate={p_sub:.4f}, catalyst={p_cat:.4f} "
          f"(n={n_permutations} shuffles; null mean substrate={null_sub_pct.mean():.1f}%, "
          f"catalyst={null_cat_pct.mean():.1f}%)")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(out["Source"], out["Variance (%)"], color=palette)
    ax.set_ylabel("Variance explained (%)")
    ax.set_title(f"{label}: substrate vs catalyst")
    ax.set_ylim(0, out["Variance (%)"].max() * 1.28)
    for i, v in enumerate(out["Variance (%)"]):
        label_text = f"{v:.1f}%"
        if i < 2:
            label_text += f"\n p={out['Permutation p-value'].iloc[i]:.4f}"
        ax.text(i, v, label_text, ha="center", va="bottom")
    fig.tight_layout()

    permutation_results = {"null_substrate_pct": null_sub_pct, "null_catalyst_pct": null_cat_pct}
    return out, permutation_results, fig


