#!/usr/bin/env python
# -*- coding:utf-8 -*-
#
#   Tree explainer, compute WFFA scores and Fs scores
#
#
################################################################################
import sys
import time
import statistics
import numpy as np
import pandas as pd
from ml_models.decision_tree import DecisionTree
from xplainer.logicxplainer import LogicXplainer
from fs_scores import fssc
################################################################################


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


class XpDT(LogicXplainer):
    def __init__(self, custom_object, verb):
        super().__init__(custom_object, verb)

    def waxp(self, fixed, **additional_info) -> bool:
        dt, feats_idx, in_x, out_y = self.custom_object
        univ = [i for i in feats_idx if i not in fixed]
        delta = 0
        if 'delta' in additional_info:
            delta = additional_info['delta']
        if not dt.path_to_another_output(in_x, out_y, univ, delta):
            return True
        return False

    def wcxp(self, universal, **additional_info) -> bool:
        dt, feats_idx, in_x, out_y = self.custom_object
        delta = 0
        if 'delta' in additional_info:
            delta = additional_info['delta']
        if dt.path_to_another_output(in_x, out_y, universal, delta):
            return True
        return False


if __name__ == '__main__':
    args = sys.argv[1:]

    if len(args) >= 2 and args[0] == '-bench':
        bench_name = args[1]
        # get delta and converted it to real number
        my_delta = 0
        if len(args) == 3:
            my_delta = float(args[2])

        with open(bench_name, 'r') as fp:
            name_list = fp.readlines()
        for ds in name_list:
            ds = ds.strip()
            print(f"################## {ds} ##################")
            df = pd.read_csv(f'datasets/{ds}/{ds}.csv', sep=',')
            dt = DecisionTree.from_file(f"trained_models/dts/{ds}.pkl")
            feats_id = [i for i in range(len(dt.features))]
            X = df.iloc[:, :-1].to_numpy()
            random_indices_df = pd.read_csv(f'test_samples/{ds}/rand_idx.csv')
            random_indices = random_indices_df['Random_Index'].to_numpy()

            all_wffa = []
            all_fs_S = []
            all_fs_B = []
            wffa_time = []
            fs_time = []

            for i in random_indices:
                x = X[i]
                pred = dt.predict([x])
                print(f"{ds}, {i}-th data point, prediction: {pred}")

                xpdt = XpDT((dt, feats_id, x, pred), 0)
                axps, cxps, axp_time, cxp_time = xpdt.enum(feats_id, 'del', delta=my_delta)
                for item in axps:
                    assert xpdt.check_axp(item, delta=my_delta)
                for item in cxps:
                    assert xpdt.check_cxp(item, delta=my_delta)
                assert checkMHS(axps, cxps)

                ################################################################################
                time_wffa_start = time.perf_counter()
                # compute WFFA scores
                wffa = np.zeros(len(feats_id))
                for f_id in feats_id:
                    for axp in axps:
                        if f_id in axp:
                            wffa[f_id] += np.round(1 / len(axp), 6)
                all_wffa.append(np.round(wffa / len(axps), 6))
                time_wffa_end = time.perf_counter()
                axp_time.append(np.round(time_wffa_end - time_wffa_start, 4))

                ################################################################################
                time_fs_start = time.perf_counter()
                # get AExs for each CXp
                aexss  = []
                for cxp in cxps:
                    aexss.append(dt.count_aexs(x, pred, cxp, delta=my_delta))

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
                cxp_time.append(np.round((time_fs_end - time_fs_start)/3, 4))

                wffa_time.append(sum(axp_time))
                fs_time.append(sum(cxp_time))

            header_line = ",".join(dt.features)
            header_line = header_line.lstrip("#")
            np.savetxt(f"wffa_scores/{ds}.csv", np.array(all_wffa),
                       delimiter=",", header=header_line, comments="", fmt='%.6f')
            np.savetxt(f"fs_scores/shapley/{ds}.csv", np.array(all_fs_S),
                       delimiter=",", header=header_line, comments="", fmt='%.6f')
            np.savetxt(f"fs_scores/banzhaf/{ds}.csv", np.array(all_fs_B),
                       delimiter=",", header=header_line, comments="", fmt='%.6f')

            exp_results = f"{ds} & {sum(wffa_time):.3f} & {statistics.mean(wffa_time):.3f} & " \
                          f"{sum(fs_time):.3f} & {statistics.mean(fs_time):.3f}\n"

            with open('runtime_res/fs_wffa_dt.txt', 'a') as f:
                f.write(exp_results)

            runtime_df_wffa = pd.DataFrame(wffa_time, columns=["runtime"])
            runtime_df_wffa.to_csv(f"runtime_res/wffa/{ds}_dt.csv", index=False)
            runtime_df_fs = pd.DataFrame(fs_time, columns=["runtime"])
            runtime_df_fs.to_csv(f"runtime_res/fs/{ds}_dt.csv", index=False)
