#!/usr/bin/env python
# -*- coding:utf-8 -*-
#
#   Boosted tree explainer, compute WFFA scores and FS scores
#
#
################################################################################
import sys
import statistics
import time
import pandas as pd
import numpy as np
from pyDOE import lhs
from ml_models.xgbooster import XGBooster
from ml_models.xgbooster.options import Options
from fs_scores import fssc
from pysat.card import EncType

encmap = {
    "pw": EncType.pairwise,
    "seqc": EncType.seqcounter,
    "cardn": EncType.cardnetwrk,
    "sortn": EncType.sortnetwrk,
    "tot": EncType.totalizer,
    "mtot": EncType.mtotalizer,
    "kmtot": EncType.kmtotalizer,
    "native": EncType.native
}

################################################################################

np.random.seed(90)


def get_real_valued_feature_domains(df, ds_name):
    feature_domains = {}

    if ds_name in ['mnist_10_10_1_vs_3', 'mnist_10_10_1_vs_7', 'mnist_28_28_1_vs_3']:
        # Image data
        for idx, column in enumerate(df.columns[:-1]):
            feature_domains[idx] = pd.Interval(left=0.0, right=1.0, closed='both')
    elif ds_name in ['pneumoniamnist_10_10', 'pneumoniamnist_28_28']:
        # Image data
        for idx, column in enumerate(df.columns[:-1]):
            feature_domains[idx] = pd.Interval(left=-1.0, right=1.0, closed='both')
    else:
        # Other data
        for idx, column in enumerate(df.columns[:-1]):  # Exclude the target column
            min_value = df[column].min()
            max_value = df[column].max()
            feature_domains[idx] = pd.Interval(left=min_value, right=max_value, closed='both')

    return feature_domains


def checkMHS(in_axps: list, in_cxps: list):
    # given a list of axp and a list of cxp,
    # check if they are minimal-hitting-set (MHS) of each other
    # 1. uniqueness, and no subset(superset) exists;
    if not in_axps or not in_cxps:
        print(f"input empty: {in_axps}, {in_cxps}")
        return False
    axps = sorted(in_axps, key=lambda x: len(x))
    axps_ = axps[:]
    while axps:
        axp = axps.pop()
        set_axp = set(axp)
        for ele in axps:
            set_ele = set(ele)
            if set_axp.issuperset(set_ele) or set_axp.issubset(set_ele):
                print(f"axp is not unique: {set_axp}, {set_ele}")
                return False
    cxps = sorted(in_cxps, key=lambda x: len(x))
    cxps_ = cxps[:]
    while cxps:
        cxp = cxps.pop()
        set_cxp = set(cxp)
        for ele in cxps:
            set_ele = set(ele)
            if set_cxp.issuperset(set_ele) or set_cxp.issubset(set_ele):
                print(f"cxp is not unique: {set_cxp}, {set_ele}")
                return False
    # 2. minimal hitting set;
    for axp in axps_:
        set_axp = set(axp)
        for cxp in cxps_:
            set_cxp = set(cxp)
            if not (set_axp & set_cxp):  # not a hitting set
                print(f"not a hitting set: axp:{set_axp}, cxp:{set_cxp}")
                return False
    # axp is a MHS of cxps
    for axp in axps_:
        set_axp = set(axp)
        for ele in set_axp:
            tmp = set_axp - {ele}
            size = len(cxps_)
            for cxp in cxps_:
                set_cxp = set(cxp)
                if tmp & set_cxp:
                    size -= 1
            if size == 0:  # not minimal
                print(f"axp is not minimal hitting set: "
                      f"axp {set_axp} covers #{len(cxps_)}, "
                      f"its subset {tmp} covers #{len(cxps_) - size}, "
                      f"so {ele} is redundant")
                return False
    # cxp is a MHS of axps
    for cxp in cxps_:
        set_cxp = set(cxp)
        for ele in set_cxp:
            tmp = set_cxp - {ele}
            size = len(axps_)
            for axp in axps_:
                set_axp = set(axp)
                if tmp & set_axp:
                    size -= 1
            if size == 0:
                print(f"cxp is not minimal hitting set: "
                      f"cxp {set_cxp} covers #{len(axps_)}, "
                      f"its subset {tmp} covers #{len(axps_) - size}, "
                      f"so {ele} is redundant")
                return False
    return True


def adversarial_sampling(cls, in_x, out_y, feat_doms, universal, n_samples=5000):
    def generate_k_lhs_samples(v, univ, k_samples):
        """
        Generates `k_samples` using Latin Hypercube Sampling for the features in `univ` within the space
        defined by `lbounds` and `ubounds`.
        """
        # Initialize the full sample matrix with copies of `v`
        samples = np.tile(v, (k_samples, 1))

        # Perform Latin Hypercube Sampling
        lhs_samples = lhs(len(univ), samples=k_samples)

        # Rescale the LHS samples to the actual bounds for the features in `univ`
        for idx, i in enumerate(univ):
            assert isinstance(feat_doms[i], pd.Interval)
            lb = feat_doms[i].left
            ub = feat_doms[i].right
            assert lb <= ub, f"Invalid bounds for feature {i}: [{lb}, {ub}]"
            lhs_samples[:, idx] = lb + lhs_samples[:, idx] * (ub - lb)

        # Insert the sampled values into the relevant positions of the full sample matrix
        for idx, i in enumerate(univ):
            samples[:, i] = lhs_samples[:, idx]

        for i in range(samples.shape[1]):
            assert isinstance(feat_doms[i], pd.Interval)
            if i not in univ:
                assert np.all(samples[:, i] == v[i]), f"Mismatch found in feature {i} for samples not in univ."
            else:
                lb = feat_doms[i].left
                ub = feat_doms[i].right
                assert lb <= ub, f"Invalid bounds for feature {i}: [{lb}, {ub}]"
                assert np.all(samples[:, i] >= lb) and np.all(samples[:, i] <= ub), \
                    f"Values in feature {i} exceed bounds [{lb}, {ub}] in univ."
        return samples

    gen_samples = generate_k_lhs_samples(in_x, universal, n_samples)
    assert len(np.unique(gen_samples, axis=0)) == len(gen_samples), "Some generated samples are identical."

    predictions = cls.model.predict(gen_samples)
    num_adversarial_examples = np.sum(predictions != out_y)

    if num_adversarial_examples == 0:
        # there exists at least one adversarial example, we did not find it
        weight = np.round(1.0 / n_samples, 6)
    else:
        weight = np.round(num_adversarial_examples / n_samples, 6)

    assert weight > 0

    return weight


if __name__ == '__main__':
    args = sys.argv[1:]

    if len(args) >= 1 and args[0] == '-bench':
        bench_name = args[1]
        # only for classification datasets

        with open(bench_name, 'r') as fp:
            name_list = fp.readlines()
        for ds in name_list:
            ds = ds.strip()
            print(f"################## {ds} ##################")
            df = pd.read_csv(f'datasets/{ds}/{ds}.csv', sep=',')
            f_d = get_real_valued_feature_domains(df, ds)
            features = df.columns[:-1].tolist()
            feats_id = [i for i in range(len(features))]
            X = df.iloc[:, :-1].to_numpy()
            random_indices_df = pd.read_csv(f'test_samples/{ds}/rand_idx.csv')
            random_indices = random_indices_df['Random_Index'].to_numpy()

            md_file = f"trained_models/bts/{ds}/{ds}_nbestim_20_maxdepth_3_testsplit_0.2.mod.pkl"
            # Configuration for explaining
            options = Options()
            options.encode = 'maxsat'           # use MAXSAT
            options.minz = True
            options.am1 = True
            options.exhaust = True
            options.trim = 1
            options.use_categorical = False     # we don't have categorical features
            options.reduce = 'lin'
            if ds in ['pneumoniamnist_28_28', 'mnist_28_28_1_vs_3']:
                options.xnum = 32               # approximation, for image data
                print(f"Approximation for image data, with {options.xnum}")
            elif ds in ['pneumoniamnist_10_10', 'mnist_10_10_1_vs_3', 'mnist_10_10_1_vs_7']:
                options.xnum = 1024             # approximation, for image data
                print(f"Approximation for image data, with {options.xnum}")
            else:
                options.xnum = -1               # enumerate all explanations
            options.unit_mcs = True
            options.solver = 'm22'
            options.verb = 0
            options.files = [md_file]
            options.cardenc = encmap[options.cardenc]

            xgb = XGBooster(options, from_model=options.files[0])
            xgb.encode(test_on=None)

            all_wffa = []
            all_fs_S = []
            all_fs_B = []
            wffa_time = []
            fs_time = []

            for i in random_indices:
                pred = xgb.model.predict(X[i].reshape(1, -1))
                # the output class has been encoded to 0, 1, 2, ...
                # for MNIST 1 vs 3 and 1 vs 7, the output 0 denotes digit 0, 1 denotes digit 3 or 7
                print(f"{ds}, {i}-th data point, prediction: {pred}")

                options.explain = [float(v) for v in list(X[i])]

                ################################################################################
                time_wffa_start = time.perf_counter()
                # enumerate all AXps
                options.xtype = 'abd'
                assert options.xtype == 'abd'
                axps = xgb.explain(options.explain)
                # compute WFFA scores
                wffa = np.zeros(len(feats_id))
                for f_id in feats_id:
                    for axp in axps:
                        if f_id in axp:
                            wffa[f_id] += np.round(1 / len(axp), 6)
                all_wffa.append(np.round(wffa / len(axps), 6))
                time_wffa_end = time.perf_counter()
                axp_time = np.round(time_wffa_end - time_wffa_start, 4)

                ################################################################################
                cxp_enum_start = time.perf_counter()
                # enumerate all CXps
                options.xtype = 'con'
                assert options.xtype == 'con'
                cxps = xgb.explain(options.explain)
                cxp_enum_end = time.perf_counter()

                time_fs_start = time.perf_counter()
                # sampling AExs for each CXp
                aexss = []
                for cxp in cxps:
                    aexss.append(adversarial_sampling(xgb, X[i], pred, f_d, cxp))

                # compute fs scores
                fssc_inst = fssc()
                fs_S = [0] * len(feats_id)
                fs_B = [0] * len(feats_id)
                for f_id in feats_id:
                    for cxp, aexs in zip(cxps, aexss):
                        fs_S[f_id] += fssc_inst.nth_shapley_like(f_id, cxp, aexs)
                        fs_B[f_id] += fssc_inst.nth_banzhaf_like(f_id, cxp, aexs)
                    fs_S[f_id] = np.round(fs_S[f_id] / len(cxps), 6)
                    fs_B[f_id] = np.round(fs_B[f_id] / len(cxps), 6)

                all_fs_S.append(fs_S)
                all_fs_B.append(fs_B)
                time_fs_end = time.perf_counter()
                cxp_time = np.round(cxp_enum_end - cxp_enum_start, 4)
                cxp_time += np.round((time_fs_end - time_fs_start) / 3, 4)

                wffa_time.append(axp_time)
                fs_time.append(cxp_time)

            header_line = ",".join(features)
            header_line = header_line.lstrip("#")
            np.savetxt(f"wffa_scores/{ds}.csv", np.array(all_wffa),
                       delimiter=",", header=header_line, comments="", fmt='%.6f')
            np.savetxt(f"fs_scores/shapley/{ds}.csv", np.array(all_fs_S),
                       delimiter=",", header=header_line, comments="", fmt='%.6f')
            np.savetxt(f"fs_scores/banzhaf/{ds}.csv", np.array(all_fs_B),
                       delimiter=",", header=header_line, comments="", fmt='%.6f')

            exp_results = f"{ds} & {sum(wffa_time):.3f} & {statistics.mean(wffa_time):.3f} & " \
                          f"{sum(fs_time):.3f} & {statistics.mean(fs_time):.3f}\n"

            with open('runtime_res/fs_wffa_bt.txt', 'a') as f:
                f.write(exp_results)

            runtime_df_wffa = pd.DataFrame(wffa_time, columns=["runtime"])
            runtime_df_wffa.to_csv(f"runtime_res/wffa/{ds}_bt.csv", index=False)
            runtime_df_fs = pd.DataFrame(fs_time, columns=["runtime"])
            runtime_df_fs.to_csv(f"runtime_res/fs/{ds}_bt.csv", index=False)