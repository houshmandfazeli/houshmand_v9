# ============================================================
# HOUSHMAND BACKTEST V9
# ============================================================

import pandas as pd
import numpy as np
import subprocess
import shutil
import os
from pathlib import Path
from statistics import mean
import sys
from datetime import datetime


class Tee:

    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()

log_file = open(
    f"Backtest_Console_{datetime.now():%Y%m%d_%H%M%S}.txt",
    "w",
    encoding="utf-8"
)

sys.stdout = Tee(sys.stdout, log_file)
sys.stderr = Tee(sys.stderr, log_file)


# ============================================================
# CONFIG
# ============================================================

HISTORY_ORIGINAL = "history_original.xlsx"

TEMP_HISTORY = "history.xlsx"

HOUSHMAND_SCRIPT = "houshmand_v9.py"

FINAL_FILE = "Final_Scored_Combinations.csv"

REJECTED_FILE = "Rejected_Candidates.csv"


# ============================================================
# BUILD TEMP HISTORY
# ============================================================

def build_temp_history(history_df, target_idx):

    train_df = history_df.iloc[:target_idx].copy()

    train_df.to_excel(
        TEMP_HISTORY,
        index=False
    )

    return train_df

    

# ============================================================
# RUN HOUSHMAND
# ============================================================


def run_houshmand():

    subprocess.run(
        ["python",
         HOUSHMAND_SCRIPT,
         "--from-backtest"],
        check=True
)

# ============================================================
# LOAD OUTPUTS
# ============================================================

def load_outputs():

    if not Path(FINAL_FILE).exists():
        raise FileNotFoundError(FINAL_FILE)

    if not Path(REJECTED_FILE).exists():
        raise FileNotFoundError(REJECTED_FILE)

    try:

        final_df = pd.read_excel(
            FINAL_FILE
        )

    except:

        final_df = pd.read_csv(
            FINAL_FILE
        )

    rejected_df = pd.read_csv(
        REJECTED_FILE,
        low_memory=False
    )

    return final_df, rejected_df


# ============================================================
# DYNAMIC FEATURE EXPORT
# ============================================================

def collect_prefixed_columns(row, prefixes):

    result = {}

    for col in row.index:

        if any(col.startswith(p) for p in prefixes):

            result[col] = row[col]

    return result
# ============================================================
# HIT ANALYSIS
# ============================================================

def evaluate_hits(
    final_df,
    target
):

    target_set = set(target)

    hits = []

    for _, row in final_df.iterrows():

        nums = [

            row["N1"],
            row["N2"],
            row["N3"],
            row["N4"],
            row["N5"]

        ]

        hit = len(
            set(nums)
            &
            target_set
        )

        hits.append(hit)

    hits = np.array(hits)

    best_hit = int(hits.max())

    return {

        "best_hit": best_hit,

        "hit5_count":
            int((hits == 5).sum()),

        "hit4_count":
            int((hits == 4).sum()),

        "hit3_count":
            int((hits == 3).sum()),

        "hits_array":
            hits
    }

# ============================================================
# BACKTEST LOOP
# ============================================================

def run_backtest():

    global BACKTEST_ROWS
    report_rows = []

    hit5_tests = 0
    hit4_tests = 0
    hit3_tests = 0
    missed_hit5_rows = []

    killer_counter = {}
    failed_filter_counter = {}
    hpe_feature_counter = {}
    hit5_in_final = 0
    hit5_in_rejected = 0
    hit5_missing = 0
    hit5_final_details = []
    hit5_rejected_details = []
    history = pd.read_excel(
        HISTORY_ORIGINAL,
        header=None
    )

    history.columns = [0,1,2,3,4]

    if len(history) < 20:

        print("History file too small.")

        return
    print()

    print("="*60)

    print(
        "HOUSHMAND_V8 BACKTEST "
    )

    print("="*60)

    print(
        f"History Rows : {len(history)}"
    )

    print(
        f"Backtests    : {BACKTEST_ROWS}"
    )

    print("="*60)

    total_rows = len(history)
    if BACKTEST_ROWS >= total_rows:
 
        BACKTEST_ROWS = total_rows - 1

        print(
            f"\nBacktest rows adjusted to "
            f"{BACKTEST_ROWS}"
        )

    start_idx = (
        total_rows
        -
        BACKTEST_ROWS
    )

    for test_no, idx in enumerate(

        range(
            total_rows - 1,
            start_idx - 1,
            -1
        ),

        start=1

    ):

        target_row = history.iloc[idx]

        target = [

            int(target_row[0]),
            int(target_row[1]),
            int(target_row[2]),
            int(target_row[3]),
            int(target_row[4])

        ]

        

        build_temp_history(
            history,
            idx
        )

        print()

        print(
            f"[{test_no}/{BACKTEST_ROWS}] "
            f"Running Houshmand..."
        )

        print(
            f"Target : {target}"
        )

        try:

            run_houshmand()

        except Exception as e:

            print(
                f"\nHOUSHMAND ERROR: {e}"
            )

            continue

        try:

            final_df, rejected_df = (
                load_outputs()
            )

        except Exception as e:

            print(
                f"\nOUTPUT ERROR: {e}"
            )

            continue

        result = evaluate_hits(
            final_df,
            target
        )

        hits = result["hits_array"]

        hit5_idx = np.where(hits == 5)[0]
        hit4_idx = np.where(hits == 4)[0]
        hit3_idx = np.where(hits == 3)[0]

        if len(hit5_idx):

            r = final_df.iloc[hit5_idx[0]]

            details = {

            "Test": test_no,
            "Target": "-".join(map(str,target)),
            "Rank": int(hit5_idx[0] + 1),

            "FinalScore": r.get("FinalScore", np.nan),
            "ContinuousScore": r.get("ContinuousScore", np.nan),
            "StructureScore": r.get("StructureScore", np.nan),
            "HistoryScore": r.get("HistoryScore", np.nan),
            "TransitionScore": r.get("TransitionScore", np.nan),
            "GapScore": r.get("GapScore", np.nan),

            "PassedCount": r.get("PassedCount", np.nan),
            "PassRate": r.get("PassRate", np.nan),
   
            "N1": r["N1"],
            "N2": r["N2"],
            "N3": r["N3"],
            "N4": r["N4"],
            "N5": r["N5"],

            "RangeGroup": r.get("RangeGroup", np.nan),
  
            "Sum": r.get("Sum", np.nan),
            "Range": r.get("Range", np.nan),
            "MaxGap": r.get("MaxGap", np.nan),

            "HPE_RuleID": r.get("HPE_RuleID", np.nan),
            "HPE_Distance": r.get("HPE_Distance", np.nan),
            "HPE_FirstFailedFeature": r.get("HPE_FirstFailedFeature",""),
            "HPE_FailedFeatureCount": r.get("HPE_FailedFeatureCount",np.nan),

            "FailedCount": r.get("FailedCount",np.nan),
            "FailedFeatures": r.get("FailedFeatures",""),
            "NearPassScore": r.get("NearPassScore",np.nan),


            }
            details.update(
                collect_prefixed_columns(
                    r,
                    [
                        "Feature_",
                        "Score_",
                        "Distance_",
                        "PASS_",
                        "Limit_"
                    ]
                )
            )

            hit5_final_details.append(details)

        if len(hit5_idx):
            hit5_tests += 1
            hit5_in_final += 1

        if len(hit4_idx):
            hit4_tests += 1

        if len(hit3_idx):
            hit3_tests += 1


        def get_rank(arr, pos):
 
            if len(arr) > pos:
               return int(arr[pos] + 1)

            return np.nan


        def get_score(arr, pos):
   
            if len(arr) > pos:

                return float(
                    final_df.iloc[arr[pos]]["FinalScore"]
                )

            return np.nan

        def get_feature(arr, pos, col):

            if len(arr) > pos:

                row = final_df.iloc[arr[pos]]

                if col in row.index:

                    try:
                        return float(row[col])
                    except:
                        return row[col]

            return np.nan


        def avg_feature(arr, col):

            if len(arr):

                return float(
                    final_df.iloc[arr][col].mean()
                )

            return np.nan


        report_rows.append({

            "Test": test_no,
 
            "Target": "-".join(map(str,target)),

            "Candidates":len(final_df),

            "BestHit":result["best_hit"],

            "Hit5Count":result["hit5_count"],

            "Hit4Count":result["hit4_count"],
   
            "Hit3Count":result["hit3_count"],

            "Hit5Rank": get_rank(hit5_idx,0),

            "Hit5Score": get_score(hit5_idx,0),

            "Hit4Rank_1": get_rank(hit4_idx,0),
            "Hit4Rank_2": get_rank(hit4_idx,1),
            "Hit4Rank_3": get_rank(hit4_idx,2),

            "Hit3Rank_1": get_rank(hit3_idx,0),
            "Hit3Rank_2": get_rank(hit3_idx,1),
            "Hit3Rank_3": get_rank(hit3_idx,2),
   
            "Hit4Score_1": get_score(hit4_idx,0),
            "Hit4Score_2": get_score(hit4_idx,1),
            "Hit4Score_3": get_score(hit4_idx,2),

            "Hit3Score_1": get_score(hit3_idx,0),
            "Hit3Score_2": get_score(hit3_idx,1),
            "Hit3Score_3": get_score(hit3_idx,2),

            "Hit5_AgeMean":
                get_feature(
                    hit5_idx,
                    0,
                    "Feature_AgeMean"
                ),

            "Hit5_Repeat":
                get_feature(
                    hit5_idx,
                    0,
                   "Feature_RepeatCount"
                ),

            "Hit5_Distance":
                get_feature(
                    hit5_idx,
                    0,
                    "Feature_LastDrawDistance"
                ),

            "Hit5_OverlapLast3":
                get_feature(
                    hit5_idx,
                    0,
                    "Feature_OverlapLast3"
                ),

            "Hit5_OverlapPool30":
                get_feature(
                    hit5_idx,
                    0,
                    "Feature_OverlapPool30"
                ),

            "Hit5_PositionTransition1":
                get_feature(
                    hit5_idx,
                    0,
                   "Feature_PositionTransition1"
                ),

            "Hit5_PositionTransition2":
                get_feature(
                    hit5_idx,
                    0,
                    "Feature_PositionTransition2"
                ),

            "Hit5_PositionTransition3":
                get_feature(
                    hit5_idx,
                    0,
                    "Feature_PositionTransition3"
                ),

            "Hit5_PositionTransition4":
                get_feature(
                    hit5_idx,
                    0,
                    "Feature_PositionTransition4"
                ),

            "Hit5_PositionTransition5":
                get_feature(
                    hit5_idx,
                    0,
                    "Feature_PositionTransition5"
                ),

            "Hit4_AgeMean":
                avg_feature(
                    hit4_idx,
                   "Feature_AgeMean"
                ),

            "Hit4_Repeat":
                avg_feature(
                    hit4_idx,
                    "Feature_RepeatCount"
                ),

            "Hit4_Distance":
                avg_feature(
                    hit4_idx,
                    "Feature_LastDrawDistance"
                ),

            "Hit3_AgeMean":
                avg_feature(
                    hit3_idx,
                    "Feature_AgeMean"
                ),

            "Hit3_Repeat":
                avg_feature(
                    hit3_idx,
                   "Feature_RepeatCount"
                ),

            "Hit3_Distance":
                avg_feature(
                    hit3_idx,
                    "Feature_LastDrawDistance"
                )

        })

        # ==========================================
        # MISSED HIT5 ANALYSIS
        # ==========================================

        if result["hit5_count"] == 0:

            target_mask = (

                (rejected_df["N1"] == target[0]) &
                (rejected_df["N2"] == target[1]) &
                (rejected_df["N3"] == target[2]) &
                (rejected_df["N4"] == target[3]) &
                (rejected_df["N5"] == target[4])

            )

            target_row = rejected_df[target_mask]

            if len(target_row):

                hit5_in_rejected += 1

                killer = str(
                    target_row.iloc[0]["FirstKiller"]
                )

                killer_counter[killer] = (
                    killer_counter.get(killer,0) + 1
                )
                failed_filters = str(
                    target_row.iloc[0]["FailedFeatures"]
                )

                for f in failed_filters.split("|"):

                    f = f.strip()

                    if f:

                        failed_filter_counter[f] = (
                            failed_filter_counter.get(f,0)
                            + 1
                        )


                hpe_feature = str(
                    target_row.iloc[0].get(
                        "HPE_FirstFailedFeature",
                        ""
                    )
                )

                if hpe_feature and hpe_feature != "nan":

                    hpe_feature_counter[hpe_feature] = (
                        hpe_feature_counter.get(
                            hpe_feature,
                            0
                        )
                        + 1
                    )
                missed_hit5_rows.append({

                    "Test": test_no,

                    "Target":
                        "-".join(map(str,target)),

                    "FirstKiller":
                        killer,

                    "FailedCount":
                        target_row.iloc[0]["FailedCount"],

                    "NearPassScore":
                        target_row.iloc[0]["NearPassScore"],

                    "FailedFeatures":
                        target_row.iloc[0]["FailedFeatures"],

                    "HPE_RuleID":
                        target_row.iloc[0].get(
                            "HPE_RuleID",
                            np.nan
                        ),

                    "HPE_Distance":
                        target_row.iloc[0].get(
                            "HPE_Distance",
                            np.nan
                        ),

                    "HPE_FirstFailedFeature":
                        target_row.iloc[0].get(
                            "HPE_FirstFailedFeature",
                            ""
                        ),

                    "HPE_FailedFeatureCount":
                        target_row.iloc[0].get(
                            "HPE_FailedFeatureCount",
                            np.nan
                        )

                  })

                tr = target_row.iloc[0]

                distance_cols = [

                    "Distance_PairFreq",
                    "Distance_PairMedian",
                    "Distance_NumberFrequency",
                    "Distance_GapBalance",
                    "Distance_R12",
                    "Distance_R123",
                    "Distance_HistorySimilarity",
                    "Distance_FreqSpread",
                    "Distance_ColumnGapMean",
                    "Distance_ColumnGapRange",
                    "Distance_TripleFrequency",
                    "Distance_TripleSpread",
                    "Distance_TransitionMean",
                    "Distance_TransitionSpread",
                    "Distance_PositionTransition1",
                    "Distance_PositionTransition2",
                    "Distance_PositionTransition3",
                    "Distance_PositionTransition4",
                    "Distance_PositionTransition5"
                ]

                nearest_filter = ""
                nearest_distance = np.nan

                vals = {}

                for c in distance_cols:

                    vals[c] = tr.get(c,np.nan)

                valid_vals = {

                    k:v

                    for k,v in vals.items()

                    if pd.notna(v)

                }

                if len(valid_vals):

                     nearest_filter = min(
                         valid_vals,
                         key=lambda x:abs(valid_vals[x])
                     )

                     nearest_distance = valid_vals[nearest_filter]

     

                details = {

                    "Test":test_no,

                    "Target":"-".join(map(str,target)),

                    "FinalScore": tr.get("FinalScore", np.nan),

                    "ContinuousScore": tr.get("ContinuousScore", np.nan),
                    "StructureScore": tr.get("StructureScore", np.nan),
                    "HistoryScore": tr.get("HistoryScore", np.nan),
                    "TransitionScore": tr.get("TransitionScore", np.nan),
                    "GapScore": tr.get("GapScore", np.nan),

                    "PassedCount": tr.get("PassedCount", np.nan),
                    "PassRate": tr.get("PassRate", np.nan),
 
                    "N1":tr["N1"],
                    "N2":tr["N2"],
                    "N3":tr["N3"],
                    "N4":tr["N4"],
                    "N5":tr["N5"],
                    "FirstKiller":tr.get("FirstKiller",""),

                    "FailedCount":tr.get("FailedCount",np.nan),
  
                    "NearPassScore":tr.get("NearPassScore",np.nan),
 
                    "FailedFeatures":tr.get("FailedFeatures",""),
  
                    "HPE_RuleID":tr.get("HPE_RuleID",np.nan),

                    "HPE_Distance":tr.get("HPE_Distance",np.nan),

                    "HPE_FirstFailedFeature":tr.get("HPE_FirstFailedFeature",""),
  
                    "HPE_FailedFeatureCount":tr.get("HPE_FailedFeatureCount",np.nan),
 
                    "NearestPassFilter":nearest_filter,

                    "NearestPassDistance":nearest_distance,

                    
                }
                details.update(
                    collect_prefixed_columns(
                        tr,
                        [
                            "Feature_",
                            "Score_",
                            "Distance_",
                            "PASS_",
                            "Limit_"
                       ]  
                   )
                )

                hit5_rejected_details.append(details)
            else:

                hit5_missing += 1
        print()

        print("=" * 60)

        print(
            f"TEST "
            f"{test_no}"
            f"/"
            f"{BACKTEST_ROWS}"
        )

        print("=" * 60)

        print(
            "TARGET:",
            target
        )

        print(
            "CANDIDATES:",
            len(final_df)
        )

        print(
            "BEST HIT:",
            result["best_hit"]
        )

        print(
            "HIT5:",
            result["hit5_count"]
        )

        print(
            "HIT4:",
            result["hit4_count"]
        )

        print(
            "HIT3:",
            result["hit3_count"]
        )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    report_df = pd.DataFrame(report_rows)
    missed_df = pd.DataFrame(
        missed_hit5_rows
    )
    nearpass_avg = np.nan
    nearpass_min = np.nan
    nearpass_max = np.nan
    if len(missed_df):

        missed_df["NearPassScore"] = pd.to_numeric(
            missed_df["NearPassScore"],
            errors="coerce"
        )
    if len(missed_df):

        nearpass_avg = (
            missed_df["NearPassScore"]
            .mean()
        )

        nearpass_min = (
            missed_df["NearPassScore"]
            .min()
        )

        nearpass_max = (
            missed_df["NearPassScore"]
            .max()
        )
    if len(report_df) == 0:

        print("\nNo results collected.")
        return

    print()
    print("=" * 70)
    print("HOUSHMAND BACKTEST FINAL REPORT")
    print("=" * 70)

    tests = len(report_df)

    print(
        f"Tests               : {tests}"
    )

    print(
        f"Hit5 Rate           : "
        f"{100*hit5_tests/tests:.2f}%"
    )

    print(
        f"Hit4 Rate           : "
        f"{100*hit4_tests/tests:.2f}%"
    )

    print(
        f"Hit3 Rate           : "
        f"{100*hit3_tests/tests:.2f}%"
    )

    print("-" * 70)

    print(
        f"Candidates Avg      : "
        f"{report_df['Candidates'].mean():.2f}"
    )

    print(
        f"Candidates Min      : "
        f"{report_df['Candidates'].min()}"
    )

    print(
        f"Candidates Max      : "
        f"{report_df['Candidates'].max()}"
    )

    print("-" * 70)

    print(
        f"Hit5 Rank Avg       : "
        f"{report_df['Hit5Rank'].mean():.2f}"
    )

    print(
        f"Hit5 Rank Min       : "
        f"{report_df['Hit5Rank'].min():.0f}"
    )

    print(
        f"Hit5 Rank Max       : "
        f"{report_df['Hit5Rank'].max():.0f}"
    )

    print()

    print(
        f"Hit5 Score Avg      : "
        f"{report_df['Hit5Score'].mean():.2f}"
    )

    print(
        f"Hit5 Score Min      : "
        f"{report_df['Hit5Score'].min():.2f}"
    )

    print(
        f"Hit5 Score Max      : "
        f"{report_df['Hit5Score'].max():.2f}"
    )

    print("-" * 70)

    print(
        f"Hit4 Count Avg      : "
        f"{report_df['Hit4Count'].mean():.2f}"
    )

    print(
        f"Hit3 Count Avg      : "
        f"{report_df['Hit3Count'].mean():.2f}"
    )

    print("-" * 70)

    print(
        f"Hit4 Rank #1 Avg    : "
        f"{report_df['Hit4Rank_1'].mean():.2f}"
    )

    print(
        f"Hit4 Rank #2 Avg    : "
        f"{report_df['Hit4Rank_2'].mean():.2f}"
    )

    print(
        f"Hit4 Rank #3 Avg    : "
        f"{report_df['Hit4Rank_3'].mean():.2f}"
    )

    print()

    print(
        f"Hit3 Rank #1 Avg    : "
        f"{report_df['Hit3Rank_1'].mean():.2f}"
    )

    print(
        f"Hit3 Rank #2 Avg    : "
        f"{report_df['Hit3Rank_2'].mean():.2f}"
    )

    print(
        f"Hit3 Rank #3 Avg    : "
        f"{report_df['Hit3Rank_3'].mean():.2f}"
    )

    print("-" * 70)

    print(
        f"Hit4 Score #1 Avg   : "
        f"{report_df['Hit4Score_1'].mean():.2f}"
    )

    print(
        f"Hit4 Score #2 Avg   : "
        f"{report_df['Hit4Score_2'].mean():.2f}"
    )

    print(
        f"Hit4 Score #3 Avg   : "
        f"{report_df['Hit4Score_3'].mean():.2f}"
    )

    print()

    print(
        f"Hit3 Score #1 Avg   : "
        f"{report_df['Hit3Score_1'].mean():.2f}"
    )

    print(
        f"Hit3 Score #2 Avg   : "
        f"{report_df['Hit3Score_2'].mean():.2f}"
    )

    print(
        f"Hit3 Score #3 Avg   : "
        f"{report_df['Hit3Score_3'].mean():.2f}"
    )

    print("=" * 70)

    print()
    print("=" * 70)
    print("NEAR PASS ANALYSIS")
    print("=" * 70)

    print(
        f"NearPass Avg      : "
        f"{nearpass_avg:.4f}"
    )

    print(
        f"NearPass Min      : "
        f"{nearpass_min:.4f}"
    )

    print(
        f"NearPass Max      : "
        f"{nearpass_max:.4f}"
    )

    print("=" * 70)

    print()
    print("=" * 70)
    print("HIT5 SURVIVAL REPORT")
    print("=" * 70)

    print(
        f"Hit5 In Final      : "
        f"{hit5_in_final}"
    )

    print(
        f"Hit5 In Rejected   : "
        f"{hit5_in_rejected}"
    )

    print(
        f"Hit5 Missing       : "
        f"{hit5_missing}"
    )

   
  
    print()
    print("=" * 70)
    print("FAILED FILTERS ANALYSIS")
    total_failed = max(
        1,
        sum(failed_filter_counter.values())
    )

    for f,count in sorted(
        failed_filter_counter.items(),
        key=lambda x:x[1],
        reverse=True
    ):

        pct = (
            100 * count /
            total_failed
        )

        print(
            f"{f:<25} "
            f"{count:>5} "
            f"({pct:.1f}%)"
        )

    print()

    print(
        f"Total Missed Hit5   : "
        f"{len(missed_df)}"
    )
    print("=" * 70)
  
    
    
    print()
    print("=" * 70)
    print("NEW FEATURES ANALYSIS")
    print("=" * 70)

    print(f"Hit5 AgeMean Avg   : {report_df['Hit5_AgeMean'].mean():.2f}")
    print(f"Hit4 AgeMean Avg   : {report_df['Hit4_AgeMean'].mean():.2f}")
    print(f"Hit3 AgeMean Avg   : {report_df['Hit3_AgeMean'].mean():.2f}")

    print("-" * 70)

    print(f"Hit5 Repeat Avg    : {report_df['Hit5_Repeat'].mean():.2f}")
    print(f"Hit4 Repeat Avg    : {report_df['Hit4_Repeat'].mean():.2f}")
    print(f"Hit3 Repeat Avg    : {report_df['Hit3_Repeat'].mean():.2f}")

    print("-" * 70)

    print(f"Hit5 Distance Avg  : {report_df['Hit5_Distance'].mean():.2f}")
    print(f"Hit4 Distance Avg  : {report_df['Hit4_Distance'].mean():.2f}")
    print(f"Hit3 Distance Avg  : {report_df['Hit3_Distance'].mean():.2f}")

    print("-" * 70)

    print(
        f"Hit5 OverlapLast3 Avg : "
        f"{report_df['Hit5_OverlapLast3'].mean():.2f}"
    )

    print(
        f"Hit5 OverlapPool30 Avg : "
        f"{report_df['Hit5_OverlapPool30'].mean():.2f}"
    )

    

    print("-" * 70)

    print(f"Hit5 PT1 Avg : {report_df['Hit5_PositionTransition1'].mean():.2f}")



    print(f"Hit5 PT2 Avg : {report_df['Hit5_PositionTransition2'].mean():.2f}")

    print(f"Hit5 PT3 Avg : {report_df['Hit5_PositionTransition3'].mean():.2f}")

    print(f"Hit5 PT4 Avg : {report_df['Hit5_PositionTransition4'].mean():.2f}")

    print(f"Hit5 PT5 Avg : {report_df['Hit5_PositionTransition5'].mean():.2f}")
    print("=" * 70)
    print()
    print("=" * 70)
    print("TOP HIT5 KILLERS")
    print("=" * 70)

    total_killed = max(
        1,
        hit5_in_rejected
    )

    for killer,count in sorted(
        killer_counter.items(),
        key=lambda x:x[1],
        reverse=True
    ):

        pct = (
            100 * count /
            total_killed
        )

        print(
            f"{killer:<25} "
            f"{count:>5} "
            f"({pct:.1f}%)"
        )

    print("=" * 70)

    failed_filters_df = pd.DataFrame(

        sorted(
            failed_filter_counter.items(),
            key=lambda x:x[1],
            reverse=True
        ),

        columns=[
            "Filter",
            "Count"
        ]
    )

    engine_failure_df = failed_filters_df.copy()

    if len(engine_failure_df):

        engine_failure_df["Percent"] = (
            100
            * engine_failure_df["Count"]
            / engine_failure_df["Count"].sum()
        ).round(2)
    hpe_feature_df = pd.DataFrame(

        sorted(
            hpe_feature_counter.items(),
            key=lambda x:x[1],
            reverse=True
        ),

        columns=[
            "Feature",
            "KillCount"
        ]
    )
    killer_df = pd.DataFrame(

        sorted(
            killer_counter.items(),
            key=lambda x: x[1],
            reverse=True
        ),

        columns=[
            "FirstKiller",
            "Count"
        ]
    )
    hit5_final_df = pd.DataFrame(
        hit5_final_details
    )

    if not hit5_final_df.empty:

        transition_mean = round(
            hit5_final_df["Feature_TransitionMean"].mean(), 2
        )

        transition_spread = round(
            hit5_final_df["Feature_TransitionSpread"].mean(), 2
        )

    else:

        transition_mean = np.nan
        transition_spread = np.nan

    hit5_rejected_df = pd.DataFrame(
        hit5_rejected_details
    )

    if not hit5_final_df.empty:

        print(f"Hit5 TransitionMean Avg : {transition_mean:.2f}")
        print(f"Hit5 TransitionSpread Avg : {transition_spread:.2f}")

    else:

        print("Hit5 TransitionMean Avg : N/A")
        print("Hit5 TransitionSpread Avg : N/A")

    
    survival_df = pd.DataFrame({

        "Metric":[

            "Hit5 In Final",
            "Hit5 In Rejected",
            "Hit5 Missing",
            "Hit5 TransitionMean Avg",
            "Hit5 TransitionSpread Avg",
            "NearPass Avg",
            "NearPass Min",
            "NearPass Max"

        ],

        "Value":[

            hit5_in_final,
            hit5_in_rejected,
            hit5_missing,
            transition_mean,
            transition_spread,
            round(nearpass_avg,4),
            round(nearpass_min,4),
            round(nearpass_max,4)
        
        ]

    })


    final_score_df = pd.DataFrame({

        "Metric":[

            "Hit5 FinalScore Avg",

            "Hit5 ContinuousScore Avg",

            "Hit5 StructureScore Avg",

            "Hit5 HistoryScore Avg",

            "Hit5 TransitionScore Avg",
 
            "Hit5 GapScore Avg",

            "Hit5 PassedCount Avg",

            "Hit5 FailedCount Avg",

            "Hit5 PassRate Avg"

        ],

        "Value":[

            round(hit5_final_df["FinalScore"].mean(),2),

            round(hit5_final_df["ContinuousScore"].mean(),2),

            round(hit5_final_df["StructureScore"].mean(),2),

            round(hit5_final_df["HistoryScore"].mean(),2),

            round(hit5_final_df["TransitionScore"].mean(),2),

            round(hit5_final_df["GapScore"].mean(),2),

            round(hit5_final_df["PassedCount"].mean(),2),

            round(hit5_final_df["FailedCount"].mean(),2),

            round(hit5_final_df["PassRate"].mean(),2)

        ]

    })

    engine_pass_df = pd.DataFrame({

        "Metric":[

            "PassedCount Avg",
            "PassedCount Min",
            "PassedCount Max",

            "FailedCount Avg",
            "FailedCount Min",
            "FailedCount Max",

            "PassRate Avg",
            "PassRate Min",
            "PassRate Max"

        ],

        "Value":[

            round(hit5_final_df["PassedCount"].mean(),2),
            round(hit5_final_df["PassedCount"].min(),2),
            round(hit5_final_df["PassedCount"].max(),2),

            round(hit5_final_df["FailedCount"].mean(),2),
            round(hit5_final_df["FailedCount"].min(),2),
            round(hit5_final_df["FailedCount"].max(),2),

            round(hit5_final_df["PassRate"].mean(),2),
            round(hit5_final_df["PassRate"].min(),2),
            round(hit5_final_df["PassRate"].max(),2)

        ]

    })
    summary_df = pd.DataFrame({

        "Metric":[

            "Tests",

            "Hit5 Rate",
            "Hit4 Rate",
            "Hit3 Rate",

            "Candidates Avg",
            "Candidates Min",
            "Candidates Max",

            "Hit5 Rank Avg",
            "Hit5 Rank Min",
            "Hit5 Rank Max",

            "Hit5 Score Avg",
            "Hit5 Score Min",
            "Hit5 Score Max",

            "Hit4 Count Avg",
            "Hit3 Count Avg",

            "Hit4 Rank #1 Avg",
            "Hit4 Rank #2 Avg",
            "Hit4 Rank #3 Avg",

            "Hit3 Rank #1 Avg",
            "Hit3 Rank #2 Avg",
            "Hit3 Rank #3 Avg",

            "Hit4 Score #1 Avg",
            "Hit4 Score #2 Avg",
            "Hit4 Score #3 Avg",

            "Hit3 Score #1 Avg",
            "Hit3 Score #2 Avg",
            "Hit3 Score #3 Avg",

            "Hit5 In Final",
            "Hit5 In Rejected",
            "Hit5 Missing",

            "NearPass Avg",
            "NearPass Min",
            "NearPass Max",

            "Hit5 AgeMean Avg",
            "Hit4 AgeMean Avg",
            "Hit3 AgeMean Avg",

            "Hit5 Repeat Avg",
            "Hit4 Repeat Avg",
            "Hit3 Repeat Avg",

            "Hit5 Distance Avg",
            "Hit4 Distance Avg",
            "Hit3 Distance Avg",

            "Hit5 OverlapLast3 Avg",
            "Hit5 OverlapPool30 Avg",

            "Hit5 TransitionMean Avg",
            "Hit5 TransitionSpread Avg",

            "Hit5 PT1 Avg",
            "Hit5 PT2 Avg",
            "Hit5 PT3 Avg",
            "Hit5 PT4 Avg",
            "Hit5 PT5 Avg"


        ],

        "Value":[

            tests,

            round(100*hit5_tests/tests,2),
            round(100*hit4_tests/tests,2),
            round(100*hit3_tests/tests,2),

            round(report_df["Candidates"].mean(),2),
            report_df["Candidates"].min(),
            report_df["Candidates"].max(),

            round(report_df["Hit5Rank"].mean(),2),
            report_df["Hit5Rank"].min(),
            report_df["Hit5Rank"].max(),

            round(report_df["Hit5Score"].mean(),2),
            round(report_df["Hit5Score"].min(),2),
            round(report_df["Hit5Score"].max(),2),

            round(report_df["Hit4Count"].mean(),2),
            round(report_df["Hit3Count"].mean(),2),

            round(report_df["Hit4Rank_1"].mean(),2),
            round(report_df["Hit4Rank_2"].mean(),2),
            round(report_df["Hit4Rank_3"].mean(),2),

            round(report_df["Hit3Rank_1"].mean(),2),
            round(report_df["Hit3Rank_2"].mean(),2),
            round(report_df["Hit3Rank_3"].mean(),2),

            round(report_df["Hit4Score_1"].mean(),2),
            round(report_df["Hit4Score_2"].mean(),2),
            round(report_df["Hit4Score_3"].mean(),2),

            round(report_df["Hit3Score_1"].mean(),2),
            round(report_df["Hit3Score_2"].mean(),2),
            round(report_df["Hit3Score_3"].mean(),2),
                
            hit5_in_final,
            hit5_in_rejected,
            hit5_missing,

            round(nearpass_avg,4),
            round(nearpass_min,4),
            round(nearpass_max,4),

            round(report_df["Hit5_AgeMean"].mean(),2),
            round(report_df["Hit4_AgeMean"].mean(),2),
            round(report_df["Hit3_AgeMean"].mean(),2),

            round(report_df["Hit5_Repeat"].mean(),2),
            round(report_df["Hit4_Repeat"].mean(),2),
            round(report_df["Hit3_Repeat"].mean(),2),

            round(report_df["Hit5_Distance"].mean(),2),
            round(report_df["Hit4_Distance"].mean(),2),
            round(report_df["Hit3_Distance"].mean(),2),

            round(report_df["Hit5_OverlapLast3"].mean(),2),
            round(report_df["Hit5_OverlapPool30"].mean(),2),

            transition_mean,
            transition_spread,

            round(report_df["Hit5_PositionTransition1"].mean(),2),
            round(report_df["Hit5_PositionTransition2"].mean(),2),
            round(report_df["Hit5_PositionTransition3"].mean(),2),
            round(report_df["Hit5_PositionTransition4"].mean(),2),
            round(report_df["Hit5_PositionTransition5"].mean(),2)

        ]

    })
   
    with pd.ExcelWriter(
        "Houshmand_Backtest_Report.xlsx",
        engine="openpyxl"
    ) as writer:

        summary_df.to_excel(
            writer,
            sheet_name="SUMMARY",
            index=False
        )

        report_df.to_excel(
            writer,
            sheet_name="RAW_LOG",
            index=False
        )

        missed_df.to_excel(
            writer,
            sheet_name="MISSED_HIT5",
            index=False
        )
        hit5_final_df.to_excel(

            writer,

            sheet_name="HIT5_FINAL_DETAILS",

            index=False

        )

        hit5_rejected_df.to_excel(

            writer,

            sheet_name="HIT5_REJECT_DETAILS",

            index=False

        )
        killer_df.to_excel(
            writer,
            sheet_name="KILLER_ANALYSIS",
            index=False
        )

        failed_filters_df.to_excel(
            writer,
            sheet_name="FAILED_FILTERS",
            index=False
        )

        engine_failure_df.to_excel(
            writer,
            sheet_name="ENGINE_FAILURE_ANALYSIS",
            index=False
        )

        hpe_feature_df.to_excel(
            writer,
            sheet_name="HPE_FEATURES",
            index=False
        )
        survival_df.to_excel(
            writer,
            sheet_name="SURVIVAL_ANALYSIS",
            index=False
        )
        final_score_df.to_excel(
            writer,
            sheet_name="FINAL_SCORE_ANALYSIS",
            index=False
        )
        engine_pass_df.to_excel(
            writer,
            sheet_name="ENGINE_PASS_REPORT",
            index=False
        )
        feature_analysis_df = pd.DataFrame({

            "Metric":[

                "Hit5 AgeMean Avg",
                "Hit4 AgeMean Avg",
                "Hit3 AgeMean Avg",

                "Hit5 Repeat Avg",
                "Hit4 Repeat Avg",
                "Hit3 Repeat Avg",
  
                "Hit5 Distance Avg",
                "Hit4 Distance Avg",
                "Hit3 Distance Avg",

                "Hit5 OverlapLast3 Avg",
                "Hit5 OverlapPool30 Avg",

                "Hit5 TransitionMean Avg",
                "Hit5 TransitionSpread Avg",

                "Hit5 PT1 Avg",
                "Hit5 PT2 Avg",
                "Hit5 PT3 Avg",
                "Hit5 PT4 Avg",
                "Hit5 PT5 Avg",

            ],

            "Value":[

                round(report_df["Hit5_AgeMean"].mean(),2),
                round(report_df["Hit4_AgeMean"].mean(),2),
                round(report_df["Hit3_AgeMean"].mean(),2),

                round(report_df["Hit5_Repeat"].mean(),2),
                round(report_df["Hit4_Repeat"].mean(),2),
                round(report_df["Hit3_Repeat"].mean(),2),

                round(report_df["Hit5_Distance"].mean(),2),
                round(report_df["Hit4_Distance"].mean(),2),
                round(report_df["Hit3_Distance"].mean(),2),

                round(report_df["Hit5_OverlapLast3"].mean(),2),
                round(report_df["Hit5_OverlapPool30"].mean(),2),

                transition_mean,
                transition_spread,

                round(report_df["Hit5_PositionTransition1"].mean(),2),
                round(report_df["Hit5_PositionTransition2"].mean(),2),
                round(report_df["Hit5_PositionTransition3"].mean(),2),
                round(report_df["Hit5_PositionTransition4"].mean(),2),
                round(report_df["Hit5_PositionTransition5"].mean(),2),
  
            ]

        })

        feature_analysis_df.to_excel(
            writer,
            sheet_name="FEATURE_ANALYSIS",
            index=False
       )
    print(
        "\nReport Saved : "
        "Houshmand_Backtest_Report.xlsx"
    )
    # ============================================================
    # MAIN
    # ============================================================

if __name__ == "__main__":

    try:

        BACKTEST_ROWS = int(

            input(
                "\nHow many  historical backtests do you want ? : "
            )

        )

        run_backtest()
    finally:

        try:
            log_file.close()
        except:
            pass