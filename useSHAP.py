#!/usr/bin/env python
# -*- coding:utf-8 -*-
#
#   Using the SHAP tool
#
#
################################################################################
import sys, time
import pandas as pd
import numpy as np
import shap
from ml_models.decision_tree import DecisionTree

from ml_models.xlr.lrxp import LRExplainer
from ml_models.xlr.dataset import Dataset as XLRDataset
from ml_models.xlr.options import Options as LROptions

from ml_models.xgbooster import XGBooster
from ml_models.xgbooster.options import Options as XGOptions

import warnings
# Ignore FutureWarning
warnings.simplefilter(action='ignore', category=FutureWarning)
################################################################################

np.random.seed(119)


def handle_shap_scores(predictions, vals):
    shap_values_for_preds = []
    for i, pred in enumerate(predictions):
        if shap_sc.values.ndim == 3:
            shap_values_for_preds.append(vals[i, :, pred])
        else:
            shap_values_for_preds.append(vals[i, :])
    return np.array(shap_values_for_preds)


if __name__ == '__main__':
    args = sys.argv[1:]

    if len(args) >= 2 and args[0] == '-bench':
        bench_name = args[1]
        in_md = 'dt'
        if len(args) == 3:
            in_md = args[2]

        with open(bench_name, 'r') as fp:
            name_list = fp.readlines()
        for ds in name_list:
            ds = ds.strip()
            print(f"################## {ds} ##################")
            df = pd.read_csv(f'datasets/{ds}/{ds}.csv', sep=',')
            random_indices_df = pd.read_csv(f'test_samples/{ds}/rand_idx.csv')
            random_indices = random_indices_df['Random_Index'].to_numpy()
            random_df = df.iloc[random_indices]
            X_random = random_df.iloc[:, :-1].to_numpy()
            num_rows = random_df.shape[0]
            time_shap_start = time.perf_counter()

            if in_md == 'dt':
                # dataset are either binary classification or regression
                train_df = pd.read_csv(f"datasets/{ds}/train.csv", sep=',', skiprows=[1, 2])
                train_xs = train_df.iloc[:, :-1].to_numpy()
                dt = DecisionTree.from_file(f"trained_models/dts/{ds}.pkl")
                preds = dt.predict(X_random)
                # SHAP does not support Orange models
                explainer = shap.KernelExplainer(model=dt.predict, data=shap.sample(train_xs), feature_names=dt.features)
                shap_sc = explainer(X_random)
                shap_scs_for_preds = handle_shap_scores(preds, shap_sc.values)
                header_line = ",".join(dt.features)
                header_line = header_line.lstrip("#")
                np.savetxt(f"shap_scores/{ds}.csv", shap_scs_for_preds,
                           delimiter=",", header=header_line, comments="", fmt='%.6f')
            elif in_md == 'bt':
                # dataset are multi-class classification
                md_file = f"trained_models/bts/{ds}/{ds}_nbestim_20_maxdepth_3_testsplit_0.2.mod.pkl"
                # Configuration for explaining
                options = XGOptions()
                options.use_categorical = False  # we don't have categorical features
                options.verb = 0
                options.files = [md_file]
                xgb = XGBooster(options, from_model=options.files[0])
                preds = xgb.model.predict(X_random)
                explainer = shap.TreeExplainer(xgb.model, xgb.X_train)
                shap_sc = explainer(X_random)
                shap_scs_for_preds = handle_shap_scores(preds, shap_sc.values)
                header_line = ",".join(df.columns[:-1].tolist())
                header_line = header_line.lstrip("#")
                np.savetxt(f"shap_scores/{ds}.csv", shap_scs_for_preds,
                           delimiter=",", header=header_line, comments="", fmt='%.6f')
            elif in_md == 'lr':
                # dataset are binary classification
                options = LROptions()
                train_df = pd.read_csv(f"datasets/{ds}/X_train.csv", sep=',')
                train_xs = train_df.to_numpy()
                data = XLRDataset(filename=f'datasets/{ds}/{ds}.csv', separator=',', use_categorical=False)
                options.classifier = f"trained_models/lrs/{ds}_LR_global_model.pkl"
                lr_explainer = LRExplainer(data, options)
                preds = lr_explainer.model.predict(X_random)
                feats_id = [i for i in range(len(data.feature_names))]
                X = df.iloc[:, :-1].to_numpy()
                explainer = shap.Explainer(lr_explainer.model, train_xs)
                shap_sc = explainer(X_random)
                shap_scs_for_preds = handle_shap_scores(preds, shap_sc.values)
                header_line = ",".join(data.feature_names)
                header_line = header_line.lstrip("#")
                np.savetxt(f"shap_scores/{ds}.csv", shap_scs_for_preds,
                           delimiter=",", header=header_line, comments="", fmt='%.6f')

            time_shap_end = time.perf_counter()
            shap_time = np.round(time_shap_end - time_shap_start, 4)
            exp_results = f"{ds} & {shap_time:.3f} & {np.round((shap_time / num_rows), 3):.3f}\n"

            with open(f'runtime_res/shap_{in_md}.txt', 'a') as f:
                f.write(exp_results)
