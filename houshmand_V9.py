import pandas as pd
import numpy as np
import time
import sys
from datetime import datetime
from collections import Counter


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

RUN_FROM_BACKTEST = (
    "--from-backtest" in sys.argv
)

def enable_console_logging():

    if hasattr(enable_console_logging, "_enabled"):
        return

    enable_console_logging._enabled = True

    global log_file

    log_file = open(
        f"V9_Console_{datetime.now():%Y%m%d_%H%M%S}.txt",
        "w",
        encoding="utf-8"
    )

    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)


if not RUN_FROM_BACKTEST:
    enable_console_logging()
DEBUG = True
CATEGORY_TARGET_COVERAGE = 0.99      # 99%

# ============================================================
# UNIVERSAL GROUP FEATURE SCORING
# ============================================================

def build_group_feature_score(
    values,
    groups,
    profile,
    low_key,
    high_key,
    tolerance=0.0
):

    values = np.asarray(values, dtype=float)

    score = np.zeros(len(values))
    distance = np.zeros(len(values))
    passed = np.zeros(len(values), dtype=bool)

    for gid in np.unique(groups):

        if gid not in profile:

            if DEBUG:
                 print(f"WARNING : Missing Group Profile -> {gid}")

            continue

        idx = (groups == gid)

        low = profile[gid][low_key]
        high = profile[gid][high_key]

        width = high - low

        if high <= low:
            high = low + 1e-9

        # همان منطق فعلی موتور
        low -= width * tolerance
        high += width * tolerance

        center = (low + high) / 2.0
        half_width = max((high - low) / 2.0, 1e-9)

        d = np.abs(values[idx] - center)

        s = 100 * (1 - d / half_width)
        s = np.clip(s, 0, 100)

        score[idx] = s
        distance[idx] = 100 - s

        passed[idx] = (
            (values[idx] >= low)
            &
            (values[idx] <= high)
        )

    return score, distance, passed
# ============================================================
# UNIVERSAL MULTI FEATURE SCORING
# ============================================================

def build_multi_feature_score(

    value1,
    value2,

    groups,

    profile,

    low1,
    high1,

    low2,
    high2,

    tolerance1=0.0,
    tolerance2=0.0

):

    score1, distance1, pass1 = build_group_feature_score(

        value1,

        groups,

        profile,

        low1,

        high1,

        tolerance1

    )

    score2, distance2, pass2 = build_group_feature_score(

        value2,

        groups,

        profile,

        low2,

        high2,

        tolerance2

    )

    score = (score1 + score2) / 2

    distance = (distance1 + distance2) / 2

    passed = pass1 & pass2

    return (

        score,

        distance,

        passed,

        score1,

        score2,

        pass1,

        pass2

    )


def average_score(df, columns):

    cols = [
        c
        for c in columns
        if c in df.columns
    ]

    if len(cols) == 0:
        return np.zeros(len(df))

    return df[cols].mean(axis=1)
# ============================================================
# FEATURE REPORT
# ============================================================
def print_feature_report(df):

    if df.empty:
        print("Feature Report : Empty DataFrame")
        return

   
    print("\n")
    print("=" * 95)
    print("FEATURE REPORT")
    print("=" * 95)

    print(
        f'{"Feature":25}'
        f'{"Value":>12}'
        f'{"Score":>12}'
        f'{"Distance":>12}'
        f'{"PASS":>10}'
    )

    print("-" * 95)

    for col in sorted(df.columns):

        if not col.startswith("Feature_"):
            continue

        name = col.replace("Feature_", "")

        score = "Score_" + name
        dist  = "Distance_" + name
        pcol  = "PASS_" + name

        value = df.iloc[0][col]

        score_val = (
            df.iloc[0][score]
            if score in df.columns else "-"
        )

        dist_val = (
            df.iloc[0][dist]
            if dist in df.columns else "-"
        )

        pass_val = (
            "YES"
            if pcol in df.columns and df.iloc[0][pcol]
            else "NO"
        )

        if isinstance(value, (int, float, np.integer, np.floating)):

            value_txt = f"{value:.2f}"

        else:

            value_txt = str(value)

        if isinstance(score_val, (int, float, np.integer, np.floating)):

            score_txt = f"{score_val:.2f}"

        else:

            score_txt = str(score_val)

        if isinstance(dist_val, (int, float, np.integer, np.floating)):

            dist_txt = f"{dist_val:.2f}"

        else:

            dist_txt = str(dist_val)

        print(
            f"{name:25}"
            f"{value_txt:>12}"
            f"{score_txt:>12}"
            f"{dist_txt:>12}"
            f"{pass_val:>10}"
        )


# ============================================================
# GROUP REPORT
# ============================================================
def print_group_report(df):

    if df.empty:
        print("Group Report : Empty DataFrame")
        return


    print()
    print("=" * 60)
    print("GROUP SCORES")
    print("=" * 60)

    groups = [

        "ContinuousScore",

        "StructureScore",

        "HistoryScore",

        "TransitionScore",

        "GapScore",

        "FinalScore"

    ]

    for g in groups:

        if g in df.columns:

            print(
                f"{g:20}"
                f"{df.iloc[0][g]:8.2f}"
            )


# ============================================================
# SUMMARY REPORT
# ============================================================
def print_summary_report(df):

    if df.empty:
        print("Summary Report : Empty DataFrame")
        return


    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)

    feature_cols = [
        c for c in df.columns
        if c.startswith("PASS_")
    ]

    passed = int(
        df.iloc[0][feature_cols].sum()
    )

    total = len(feature_cols)

    failed = total - passed

    rate = (
        100 * passed / total
        if total else 0
    )

    print(f"Total Features : {total}")
    print(f"Passed         : {passed}")
    print(f"Failed         : {failed}")
    print(f"Pass Rate      : {rate:.2f}%")

    if "FinalScore" in df.columns:
        print(
            f"FinalScore     : "
            f"{df.iloc[0]['FinalScore']:.2f}"
        )
def run_pipeline(history):
    pipeline_start_time = time.time()
    # ============================================================
    # CONFIG
    # ============================================================


    FIB_SET = {1,2,3,5,8,13,21,34}
    PRIME_SET = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47}

    FIB_ARRAY = np.array(list(FIB_SET))
    PRIME_ARRAY = np.array(list(PRIME_SET))

    # ============================================================
    # LOAD HISTORY (FROM BACKTEST ENGINE)
    # ============================================================

    history = history.copy()
    history.columns = ["N1","N2","N3","N4","N5"]
    # اطمینان از مرتب بودن هر سطر
    history = history.apply(lambda row: sorted(row), axis=1, result_type='expand')
    history.columns = ["N1","N2","N3","N4","N5"]
    history_nums = history.values.tolist()
    
    # ============================================================
    # POSITION PROFILE ANALYSIS
    # ============================================================

    print("\n===== POSITION PROFILE =====")
    # ============================================================
    # PAIR FREQUENCY ANALYSIS
    # ============================================================

    from itertools import combinations
    from collections import Counter

    pair_counter = Counter()

    for row in history[["N1","N2","N3","N4","N5"]].values:

        for p in combinations(row, 2):

            pair_counter[p] += 1
    # ============================================================
    # TRIPLE FREQUENCY ANALYSIS
    # ============================================================

    triple_counter = Counter()

    for row in history_nums:

        for t in combinations(row, 3):

            triple_counter[t] += 1

    hist_pair_mean = []

    for row in history[["N1","N2","N3","N4","N5"]].values:

        vals = [
            pair_counter[p]
            for p in combinations(row, 2)
        ]

        hist_pair_mean.append(
            np.mean(vals)
        )
   
    hist_pair_mean = np.array(
        hist_pair_mean
    )

    print("\n===== PAIR FREQUENCY =====")

    print(
        "Mean:",
        round(hist_pair_mean.mean(),2)
    )

    

    print(
        "2%-98%:",
        round(np.quantile(hist_pair_mean,0.02),2),
        "->",
        round(np.quantile(hist_pair_mean,0.98),2)
    )
    # ============================================================
    # PAIR SPREAD ANALYSIS
    # ============================================================

    hist_pair_spread = []

    for row in history[["N1","N2","N3","N4","N5"]].values:

        vals = [
            pair_counter[p]
            for p in combinations(row, 2)
        ]

        hist_pair_spread.append(
            max(vals) - min(vals)
        )

    hist_pair_spread = np.array(
        hist_pair_spread
    )

    
    print("\n===== PAIR SPREAD =====")

    print(
        "Mean:",
        round(hist_pair_spread.mean(),2)
    )

    

    print(
        "2%-98%:",
        round(np.quantile(hist_pair_spread,0.02),2),
        "->",
        round(np.quantile(hist_pair_spread,0.98),2)
    )

    # ============================================================
    # HISTORICAL TRIPLE PROFILE
    # ============================================================

    hist_triple_mean = []

    for row in history[["N1","N2","N3","N4","N5"]].values:

        vals = [

            triple_counter[t]

            for t in combinations(row,3)

        ]

        hist_triple_mean.append(
            np.mean(vals)
        )

    hist_triple_mean = np.array(
        hist_triple_mean
    )

    # ============================================================
    # DECADE STRUCTURE ANALYSIS
    # ============================================================

    from collections import Counter

    decade_patterns = []

    for row in history_nums:
  
        d1 = sum(1 <= x <= 10 for x in row)
        d2 = sum(11 <= x <= 20 for x in row)
        d3 = sum(21 <= x <= 30 for x in row)
        d4 = sum(31 <= x <= 40 for x in row)
        d5 = sum(41 <= x <= 50 for x in row)

        decade_patterns.append(
            (d1,d2,d3,d4,d5)
        )

    print("\n===== DECADE STRUCTURE =====")

    for p,c in Counter(decade_patterns).most_common(20):

        pct = 100*c/len(decade_patterns)

        print(
            f"{p} -> {c} ({pct:.2f}%)"
        )
    decade_counter = Counter(decade_patterns)

    allowed_decade_patterns = {
        p
        for p,c in decade_counter.items()
        if c >= len(decade_patterns) * 0.01
    }

    print(
        "Allowed Decade Patterns:",
        len(allowed_decade_patterns)
    )
    
    for col in ["N1","N2","N3","N4","N5"]:

        q02 = history[col].quantile(0.02)
        q05 = history[col].quantile(0.05)
        q95 = history[col].quantile(0.95)
        q98= history[col].quantile(0.98)

        avg = history[col].mean()

        print(
            f"{col}: "
            f"mean={avg:.2f} | "
            f"5-95=({q05:.1f},{q95:.1f}) | "
            f"2-98=({q02:.1f},{q98:.1f})"
        )
    
    
    # ============================================================
    # HISTORY SUM DISTRIBUTION
    # ============================================================
    hist_nums = history[["N1","N2","N3","N4","N5"]].values
    hist_sorted = np.sort(hist_nums, axis=1)

    history["Range"] = hist_sorted.max(axis=1) - hist_sorted.min(axis=1)
    history["MaxGap"] = np.diff(hist_sorted, axis=1).max(axis=1)

    # ===== SUM BUCKETS (50 → 200 , step = 5) =====

    history["Sum"] = history[["N1","N2","N3","N4","N5"]].sum(axis=1)

   
    bucket_min = 50
    bucket_max = 200
    bucket_step = 5

    history["SumBucket"] = (
        ((history["Sum"] - bucket_min) / bucket_step)
        .astype(int)
    )

    max_bucket = int((bucket_max - bucket_min) / bucket_step)

    history["SumBucket"] = history["SumBucket"].clip(0, max_bucket)

 
    # ============================================================
    # LEARN FIB / PRIME DISTRIBUTION FROM HISTORY
    # ============================================================

    
    

    fib_counter = Counter()
    prime_counter = Counter()

    for row in history_nums:
        fib_count = sum(1 for n in row if n in FIB_SET)
        prime_count = sum(1 for n in row if n in PRIME_SET)

        fib_counter[fib_count] += 1
        prime_counter[prime_count] += 1

    total_hist = len(history_nums)

    fib_freq = {k: v/total_hist for k,v in fib_counter.items()}
    prime_freq = {k: v/total_hist for k,v in prime_counter.items()}

    #print("Fib distribution learned:", fib_freq)
    #print("Prime distribution learned:", prime_freq)

   
    print("START BUILDING COMBINATIONS...")
    print("START BUILDING 2,118,760 COMBINATIONS")
    all_combos = list(combinations(range(1, 51), 5))
    print("COMBINATIONS CREATED:", len(all_combos))

    all_candidates = pd.DataFrame(
        all_combos,
        columns=["N1","N2","N3","N4","N5"]
    )

    valid = all_candidates.copy()

    filter_masks = {}

    # ============================================================
    # BASE CANDIDATE ARRAYS
    # ============================================================

    candidate_nums = valid[
        ["N1","N2","N3","N4","N5"]
    ].values
    cand_sorted = np.sort(
        candidate_nums,
        axis=1
    )

    cand_gaps = np.diff(
        cand_sorted,
        axis=1
    )
    
    
    # ----- EVEN COUNT -----
    history["EvenCount"] = (
        history[["N1","N2","N3","N4","N5"]]
        .apply(lambda r: (r % 2 == 0).sum(), axis=1)
    )

    even_freq = (
        history["EvenCount"]
        .value_counts(normalize=True)
        .to_dict()
    )

    allowed_even = {
        k for k,v in even_freq.items()
        if v >= 0.01
    }

    # ----- PRIME COUNT -----
    history["PrimeCount"] = (
        history[["N1","N2","N3","N4","N5"]]
        .apply(lambda r: sum(x in PRIME_SET for x in r), axis=1)
    )
    # ----- FIB COUNT -----

    history["FibCount"] = (
        history[["N1","N2","N3","N4","N5"]]
        .apply(lambda r: sum(x in FIB_SET for x in r), axis=1)
    )

    prime_hist_freq = (
        history["PrimeCount"]
        .value_counts(normalize=True)
        .to_dict()
    )

    allowed_prime = {
        k for k,v in prime_hist_freq.items()
        if v >= 0.01
    }

    # ----- FIB COUNT -----
    allowed_fib = {
        k for k,v in fib_freq.items()
        if v >= 0.01
    }
   
    # ============================================================
    # RANGE GROUP PROFILE LEARNING
    # ============================================================

    range_min = history["Range"].min()
    range_max = history["Range"].max()

    range_step = (range_max - range_min) / 3

    history["RangeGroup"] = np.select(

        [

            history["Range"] < range_min + range_step,

            history["Range"] < range_min + 2 * range_step

        ],

        [

            1,

            2

        ],
 
        default=3

    )
    num_freq = np.zeros(51)
    print("\n===== RANGE GROUP REPORT =====")

    for gid in [1,2,3]:

        h = history[history["RangeGroup"] == gid]

        print(
            f"Group {gid} | "
            f"Range: {h['Range'].min()} -> {h['Range'].max()} | "
            f"Count: {len(h)} | "
            f"Sum: {h['Sum'].min()} -> {h['Sum'].max()} | "
            f"MaxGap: {h['MaxGap'].min()} -> {h['MaxGap'].max()}"
        )
    for row in history_nums:
        for n in row:
            num_freq[n] += 1
    GROUP_PROFILE = {}

    for gid in [1, 2, 3]:

        h = history[history["RangeGroup"] == gid]
        group_freq_means = []

        for r in h[["N1","N2","N3","N4","N5"]].values:

            vals = [num_freq[x] for x in r]

            group_freq_means.append(
                 np.mean(vals)
            )

        group_freq_means = np.array(
            group_freq_means
        )
        group_spreads = []

        for r in h[["N1","N2","N3","N4","N5"]].values:

            vals = [num_freq[x] for x in r]

            group_spreads.append(
            max(vals) - min(vals)
        )

        group_spreads = np.array(group_spreads)

        group_pair_spreads = []
  
        for r in h[["N1","N2","N3","N4","N5"]].values:

            vals = [
                pair_counter[p]
                for p in combinations(r,2)
            ]

            group_pair_spreads.append(
                max(vals)-min(vals)
            )

        group_pair_spreads=np.array(group_pair_spreads)
        
        group_gap_means = []
        group_gap_ranges = []
 
        group_hist = h[["N1","N2","N3","N4","N5"]].values

        for i in range(1,len(group_hist)):

            prev = group_hist[i-1]
            cur = group_hist[i]

            gaps = np.abs(cur-prev)

            group_gap_means.append(
                np.mean(gaps)
            )

            group_gap_ranges.append(
                gaps.max()-gaps.min()
            )

        group_gap_means = np.array(group_gap_means)
        group_gap_ranges = np.array(group_gap_ranges)
        group_hist_sim = []

        sum_mean_g = h["Sum"].mean()
        sum_std_g = h["Sum"].std() + 1e-9

        range_mean_g = h["Range"].mean()
        range_std_g = h["Range"].std() + 1e-9

        maxgap_mean_g = h["MaxGap"].mean()
        maxgap_std_g = h["MaxGap"].std() + 1e-9

        for _, row in h.iterrows():

            score = (
                abs(row["Sum"] - sum_mean_g) / sum_std_g
                +
                abs(row["Range"] - range_mean_g) / range_std_g
                +
                abs(row["MaxGap"] - maxgap_mean_g) / maxgap_std_g
            )

            group_hist_sim.append(score)

        group_hist_sim = np.array(group_hist_sim)

        group_balance = []

        for r in h[["N1","N2","N3","N4","N5"]].values:

            gaps = np.diff(np.sort(r))

            balance = (
                np.std(gaps)
                /
               (np.mean(gaps)+1e-9)
            )

            group_balance.append(balance)

        group_balance = np.array(group_balance)

        group_nums = h[["N1","N2","N3","N4","N5"]].values

        group_r12 = (
            (group_nums[:,0] + group_nums[:,1])
            /
            (group_nums[:,3] + group_nums[:,4] + 1e-9)
        )

        group_r123 = (
            (group_nums[:,0]
            + group_nums[:,1]
            + group_nums[:,2])
            /
            (group_nums[:,3]
            + group_nums[:,4]
            + 1e-9)
        )

        group_pair_mean = []

        for r in h[["N1","N2","N3","N4","N5"]].values:

            vals = [
                pair_counter[p]
                for p in combinations(r,2)
            ]

            group_pair_mean.append(
                np.mean(vals)
            )

        group_pair_mean = np.array(group_pair_mean)

        group_pair_median = []

        for r in h[["N1","N2","N3","N4","N5"]].values:

            vals = [
                pair_counter[p]
                for p in combinations(r,2)
            ]

            group_pair_median.append(
                np.median(vals)
            )

        group_pair_median = np.array(group_pair_median)


        group_triple_mean = []

        for r in h[["N1","N2","N3","N4","N5"]].values:

             vals = [
                 triple_counter[t]
                 for t in combinations(r,3)
             ]

             group_triple_mean.append(
                 np.mean(vals)
             )

        group_triple_mean = np.array(group_triple_mean)

        group_triple_spread = []

        for r in h[["N1","N2","N3","N4","N5"]].values:

            vals = [
                triple_counter[t]
                for t in combinations(r,3)
            ]

            group_triple_spread.append(
                max(vals) - min(vals)
            )

        group_triple_spread = np.array(group_triple_spread)

        GROUP_PROFILE[gid] = {

            "SumLow": h["Sum"].min(),

            "SumHigh": h["Sum"].max(),

            "RangeLow": h["Range"].min(),

            "RangeHigh": h["Range"].max(),

            "MaxGapLow": h["MaxGap"].min(),

            "MaxGapHigh": h["MaxGap"].max(),

            "NumberFreqLow": group_freq_means.min(),

            "NumberFreqHigh": group_freq_means.max(),

            "FreqSpreadLow": group_spreads.min(),

            "FreqSpreadHigh": group_spreads.max(),

            "PairSpreadLow": group_pair_spreads.min(),

            "PairSpreadHigh": group_pair_spreads.max(),

            "PairFreqLow": group_pair_mean.min(),

            "PairFreqHigh": group_pair_mean.max(),

            "PairMedianLow": group_pair_median.min(),

            "PairMedianHigh": group_pair_median.max(),

            "TripleFreqLow": group_triple_mean.min(),

            "TripleFreqHigh": group_triple_mean.max(),

            "TripleSpreadMin": group_triple_spread.min(),

            "TripleSpreadMax": group_triple_spread.max(),

            "ColumnGapMeanLow": group_gap_means.min(),

            "ColumnGapMeanHigh": group_gap_means.max(),

            "ColumnGapRangeLow": group_gap_ranges.min(),

            "ColumnGapRangeHigh": group_gap_ranges.max(),

            "HistorySimLow": group_hist_sim.min(),

            "HistorySimHigh": group_hist_sim.max(),

            "GapBalanceLow": group_balance.min(),

            "GapBalanceHigh": group_balance.max(),

            "R12Low": group_r12.min(),

            "R12High": group_r12.max(),

            "R123Low": group_r123.min(),

            "R123High": group_r123.max(),


        }
    # ============================================================
    # POSITION PROFILE LEARNING
    # ============================================================

    position_limits = {}

    for gid in [1,2,3]:

        h = history[history["RangeGroup"] == gid]

        position_limits[gid] = {}

        for col in ["N1","N2","N3","N4","N5"]:

            position_limits[gid][col] = (

                h[col].min(),

                h[col].max()

            )


    from collections import Counter



    transition_data = {}

    for gid in GROUP_PROFILE.keys():

        transition_data[gid] = {
            "Mean": [],
            "Spread": []
        }

    position_transition_data = {}

    for gid in GROUP_PROFILE.keys():

        position_transition_data[gid] = {
            1: [],
            2: [],
            3: [],
            4: [],
            5: []
        }

    history = history.reset_index(drop=True)

    for i in range(1, len(history)):

        prev = history.iloc[i-1]

        curr = history.iloc[i]

        gid = curr["RangeGroup"]

        prev_nums = np.array([
            prev.N1,
            prev.N2,
            prev.N3,
            prev.N4,
            prev.N5
        ])

        curr_nums = np.array([
            curr.N1,
            curr.N2,
            curr.N3,
            curr.N4,
           curr.N5
        ])

        delta = np.abs(curr_nums - prev_nums)

        transition_data[gid]["Mean"].append(
            delta.mean()
        )

        transition_data[gid]["Spread"].append(
            delta.std()
        )
        for pos in range(5):

            position_transition_data[gid][pos + 1].append(
            delta[pos]
        )

    transition_profiles = {}

    for gid in transition_data:

        mean_values = np.array(
            transition_data[gid]["Mean"]
        )

        spread_values = np.array(
            transition_data[gid]["Spread"]
        )

        transition_profiles[gid] = {

            "TransitionMeanLow":
                np.percentile(mean_values,5),

            "TransitionMeanHigh":
                np.percentile(mean_values,95),

            "TransitionSpreadLow":
                np.percentile(spread_values,5),

            "TransitionSpreadHigh":
                np.percentile(spread_values,95),

            "TransitionMeanAvg":
                mean_values.mean(),

            "TransitionSpreadAvg":
                spread_values.mean()

        }  
    for gid in sorted(transition_profiles):

        p = transition_profiles[gid]

        print(
            f"Group {gid}: "
            f"Mean[{p['TransitionMeanLow']:.2f} - "
            f"{p['TransitionMeanHigh']:.2f}] "
            f"Avg={p['TransitionMeanAvg']:.2f} | "
            f"Spread[{p['TransitionSpreadLow']:.2f} - "
            f"{p['TransitionSpreadHigh']:.2f}] "
            f"Avg={p['TransitionSpreadAvg']:.2f}"
        )

    
    position_transition_profiles = {}

    for gid in position_transition_data:

        position_transition_profiles[gid] = {}

        for pos in range(1,6):

            values = np.array(
                position_transition_data[gid][pos]
            )

            position_transition_profiles[gid][pos] = {

                "Low": np.percentile(values,5),

                "High": np.percentile(values,95),
  
                "Mean": values.mean()

           }            

    print("\n===== POSITION TRANSITION =====")

    for gid in [1,2,3]:

        print(f"\nGroup {gid}")

        for pos in range(1,6):

            p = position_transition_profiles[gid][pos]

            print(

                f"P{pos}: "

                f"{p['Low']:.2f} -> "

                f"{p['High']:.2f} "

                f"(Mean={p['Mean']:.2f})"

            )
    # ============================================================
    # ENGINE CONFIG
    # ============================================================

    TOLERANCE = {
        "Sum": 0.020,
        "Range": 0.010,
        "MaxGap": 0.015,
        "PairFreq": 0.015,
        "NumberFreq": 0.015,
        "GapBalance": 0.015,
        "TripleFreq": 0.015,
        "TripleSpread": 0.20,
        "ColumnGapMean": 0.015,
        "ColumnGapRange": 0.015,
        "HistorySim": 0.015,
        "R12": 0.015,
        "R123": 0.015,
        "Position": 0.015,
        "PairSpread": 0.015,
        "FreqSpread": 0.015
    }


    FEATURE_GROUPS = {

        "Continuous":[

            "Score_Sum",
            "Score_Range",
            "Score_MaxGap"

        ],

        "Structure":[

            "Score_NumberFrequency",
            "Score_FrequencySpread",

            "Score_PairFrequency",
            "Score_PairSpread",

            "Score_TripleFrequency",
            "Score_TripleSpread",

            "Score_Category",
            "Score_PositionProfile",
            "Score_DecadePattern",

        ],

        "History":[

            "Score_HistorySimilarity",
            "Score_GapBalance",
            "Score_R12_R123"

        ],

        "Transition":[

            "Score_Transition",

            "Score_PositionTransition"

        ],

        "Gap":[

            "Score_GapPattern",
            "Score_GapTransition",
            "Score_GapIntelligence"

        ]

    }

    GROUP_WEIGHTS = {

        "Continuous": 1.0,
        "Structure": 1.0,
        "History": 1.0,
        "Transition": 1.0,
        "Gap": 1.0

    }
    ENGINE_TOLERANCE = 0.02
    ENGINE_MAX_FAILED_FEATURES = 2
    print("DEBUG ENGINE_MAX_FAILED_FEATURES =", ENGINE_MAX_FAILED_FEATURES)
    GROUP_BASED_FILTERS = [

        "NumberFrequency",

        "FrequencySpread",

        "PairFrequency",

        "PairSpread",

        "ColumnGap",

        "HistorySimilarity",

        "GapBalance",

        "R12R123",

        "Transition",

        "PositionTransition",

        "PositionProfile"

    ]

    CONTINUOUS_FEATURES = [
        "Sum",
        "Range",
        "MaxGap"
    ]

    # ============================================================
    # ENGINE RULE BUILDER
    # ============================================================

    ENGINE_RULES = []

    ENGINE_INDEX = {}

    for rid, (_, row) in enumerate(history.iterrows()):


        

        rule = {}

        rule["RuleID"] = rid
        
        for feature in CONTINUOUS_FEATURES:

           if feature == "Sum":

               center = row["Sum"]

               low = center * (1 - TOLERANCE["Sum"])
               high = center * (1 + TOLERANCE["Sum"])
               width = high - low

               low -= width * TOLERANCE["Sum"]
               high += width * TOLERANCE["Sum"]

           elif feature == "Range":

               center = row["Range"]

               low = center * (1 - TOLERANCE["Range"])
               high = center * (1 + TOLERANCE["Range"])

               width = high - low

               low -= width * TOLERANCE["Range"]
               high += width * TOLERANCE["Range"]

           elif feature == "MaxGap":

               center = row["MaxGap"]
 
               low = center * (1 - TOLERANCE["MaxGap"])
               high = center * (1 + TOLERANCE["MaxGap"])

               width = high - low

               low -= width * TOLERANCE["MaxGap"]
               high += width * TOLERANCE["MaxGap"]
           rule[feature] = (low, high)

        rule["SumCenter"] = (
            rule["Sum"][0]
            + rule["Sum"][1]
        ) / 2
        key = int(rule["SumCenter"] / 5)
        if rid < 10:
            print(
                "RID", rid,
                "SUM", row["Sum"],
                "KEY", key
            )
        ENGINE_INDEX.setdefault(key, []).append(rule)

        

        ENGINE_RULES.append(rule)

    
    
    print("ENGINE rules created.")
    print("Unique ENGINE keys:", sorted(ENGINE_INDEX.keys()))
    print("Bucket count:", len(ENGINE_INDEX))
    # for k in sorted(ENGINE_INDEX.keys()):
    #    print(k, len(ENGINE_INDEX[k]))
    rule_counts = [len(v) for v in ENGINE_INDEX.values()]

    print("Mean bucket size:", np.mean(rule_counts))
    print("Max bucket size :", np.max(rule_counts))
    print("Min bucket size :", np.min(rule_counts))


    

    # =====================================================
    # GAP INTELLIGENCE LEARNING
    # =====================================================

    gap_vectors = np.diff(
        np.sort(
            history[["N1","N2","N3","N4","N5"]].values,
            axis=1
        ),
        axis=1
    )

    gap_learning = pd.DataFrame(
        gap_vectors,
        columns=[
            "Gap1",
            "Gap2",
            "Gap3",
            "Gap4"
        ]
    )

    GAP_FEATURES = [
        "Gap1",
        "Gap2",
        "Gap3",
        "Gap4"
    ]

    gap_rules = []

    for feature in GAP_FEATURES:

        vals = gap_learning[feature].values.astype(float)

        mean = np.mean(vals)
        median = np.median(vals)
        std = np.std(vals)

        mad = np.median(
            np.abs(vals - median)
        )

        var = np.var(vals)

        cv = (
            std /
            mean
            if mean > 0
            else 0
        )

        p01 = np.quantile(vals,0.01)
        p02 = np.quantile(vals,0.02)
        p05 = np.quantile(vals,0.05)
        p10 = np.quantile(vals,0.10)

        p25 = np.quantile(vals,0.25)
        p50 = np.quantile(vals,0.50)
        p75 = np.quantile(vals,0.75)

        p90 = np.quantile(vals,0.90)
        p95 = np.quantile(vals,0.95)
        p98 = np.quantile(vals,0.98)
        p99 = np.quantile(vals,0.99)

        gap_rules.append({

            "Feature":feature,

            "Mean":mean,

            "Median":median,
   
            "Std":std,
  
            "MAD":mad,

            "Variance":var,

            "CV":cv,

            "Min":vals.min(),

            "Max":vals.max(),

            "P01":p01,

            "P02":p02,

            "P05":p05,

            "P10":p10,

            "P25":p25,
  
            "P50":p50,

            "P75":p75,

            "P90":p90,

            "P95":p95,

            "P98":p98,

            "P99":p99,

            "Width95":p95-p05,

            "Width98":p98-p02

        })
    gap_rules_df = pd.DataFrame(gap_rules)

    # =====================================================
    # GAP STATISTICS
    # =====================================================

    gap_rules_df = gap_rules_df.sort_values(
        "Feature"
    ).reset_index(drop=True)

    GAP_RULES = {}

    GAP_LIMITS = {}
    

    for _, row in gap_rules_df.iterrows():

        feature = row["Feature"]

        GAP_RULES[feature] = row.to_dict()

        GAP_LIMITS[feature] = {

           "HardLow":row["P02"],

            "SoftLow":row["P05"],

            "Median":row["Median"],

            "SoftHigh":row["P95"],

            "HardHigh":row["P98"],

            "Std":row["Std"],

           "MAD":row["MAD"],

           "Width95":row["Width95"],
  
            "Width98":row["Width98"]

        }

    print()

    print("="*60)

    print(" GAP STATISTICS ")

    print("="*60)

    for feature in GAP_FEATURES:

        r = GAP_RULES[feature]

        print(

            f"{feature:<6}"

            f" Mean={r['Mean']:.2f}"

            f" Median={r['Median']:.2f}"

            f" Std={r['Std']:.2f}"

            f" MAD={r['MAD']:.2f}"

        )

    print("="*60)

    print(
        "Gap statistics learned:",
        len(GAP_RULES)
    )


    print()

    print("===== GAP RULES =====")

    print(gap_rules_df.round(3))

    # =====================================================
    # GAP ENTROPY LEARNING
    # =====================================================

    gap_entropy = []

    for gaps in gap_vectors:

        p = gaps / (gaps.sum() + 1e-9)

        entropy = -np.sum(
            p * np.log(p + 1e-9)
        )

        gap_entropy.append(entropy)

    gap_entropy = np.array(gap_entropy)

    GAP_ENTROPY = {

        "Mean": gap_entropy.mean(),

        "Std": gap_entropy.std(),

        "P02": np.quantile(gap_entropy,0.02),

        "P05": np.quantile(gap_entropy,0.05),

        "P50": np.quantile(gap_entropy,0.50),

        "P95": np.quantile(gap_entropy,0.95),

        "P98": np.quantile(gap_entropy,0.98)

    }


    print()

    print("="*60)

    print(" GAP ENTROPY ")

    print("="*60)

    print(GAP_ENTROPY)

    # =====================================================
    # GAP PATTERN LEARNING
    # =====================================================

    from collections import Counter

    # ---------- Pattern Limits ----------

    Q1 = np.quantile(gap_vectors,0.25)
    Q2 = np.quantile(gap_vectors,0.50)
    Q3 = np.quantile(gap_vectors,0.75)

    def gap_symbol(g):

        if g <= Q1:
            return "S"

        elif g <= Q2:
            return "M"

        elif g <= Q3:
            return "L"

        else:
            return "X"


    # ---------- Learn Patterns ----------

    gap_pattern_counter = Counter()

    gap_pattern_last_seen = {}

    gap_signature_history = []

    for draw_id,gaps in enumerate(gap_vectors):

        signature = tuple(
            gap_symbol(x)
            for x in gaps
        )

        gap_signature_history.append(signature)
  
        gap_pattern_counter[signature] += 1

        gap_pattern_last_seen[signature] = draw_id


    TOTAL_PATTERNS = sum(
        gap_pattern_counter.values()
    )

    gap_pattern_rules = []

    for pattern,count in sorted(
            gap_pattern_counter.items(),
            key=lambda x:x[1],
            reverse=True
    ):

        prob = count / TOTAL_PATTERNS
  
        stability = (
            count /
            (
                len(gap_vectors)
                -
                gap_pattern_last_seen[pattern]
            )
        )

        gap_pattern_rules.append({

            "Pattern":pattern,

            "Count":count,

            "Probability":prob,

            "LastSeen":
                gap_pattern_last_seen[pattern],

            "Stability":stability

        })

    gap_pattern_df = pd.DataFrame(
        gap_pattern_rules
    )

    MIN_PATTERN_PROB = 0.01

    allowed_gap_patterns = set(

        gap_pattern_df.loc[
            gap_pattern_df[
                "Probability"
            ] >= MIN_PATTERN_PROB,
            "Pattern"
        ]

    )

    print()

    print("="*60)

    print(" GAP PATTERNS ")

    print("="*60)

    print(
        gap_pattern_df.head(20)
    )

    print()

    print(
        "Allowed Patterns:",
        len(allowed_gap_patterns)
    )

    GAP_PATTERNS = gap_pattern_df.copy()
    # =====================================================
    # GAP TRANSITION LEARNING
    # =====================================================

    gap_transition_counter = Counter()

    for i in range(1, len(gap_signature_history)):

        prev_pattern = gap_signature_history[i - 1]

        curr_pattern = gap_signature_history[i]

        gap_transition_counter[
            (prev_pattern, curr_pattern)
        ] += 1
    gap_transition_probability = {}

    transition_total = Counter()

    for (prev_pattern, curr_pattern), count in gap_transition_counter.items():

        transition_total[prev_pattern] += count

    for key, count in gap_transition_counter.items():

        prev_pattern = key[0]

        gap_transition_probability[key] = (

            count

            /

            transition_total[prev_pattern]

        )
    print()

    print("="*60)

    print(" GAP TRANSITIONS ")

    print("="*60)

    print(
        "Unique Transitions:",
        len(gap_transition_counter)
    )

    print(
        "Previous Patterns:",
        len(transition_total)
    )
    # =====================================================
    # GAP CANDIDATE PATTERN FILTER
    # =====================================================

    candidate_gap_patterns = []

    candidate_gap_probability = np.zeros(len(valid))

    candidate_gap_stability = np.zeros(len(valid))

    for idx, gaps in enumerate(cand_gaps):

        signature = tuple(
            gap_symbol(x)
            for x in gaps
        )

        candidate_gap_patterns.append(signature)

        if signature in gap_pattern_counter:

            count = gap_pattern_counter[signature]

            candidate_gap_probability[idx] = (
                count / TOTAL_PATTERNS
            )

            last_seen = gap_pattern_last_seen[signature]

            candidate_gap_stability[idx] = (
                count /
                max(
                    len(gap_vectors) - last_seen,
                    1
                )
            )

    mask_gap_pattern = np.array([

        p in allowed_gap_patterns

        for p in candidate_gap_patterns

    ])

    valid["Feature_GapPattern"] = [

        "-".join(p)

        for p in candidate_gap_patterns

    ]

    valid["Score_GapPattern"] = (

        candidate_gap_probability * 100

    )

    valid["Distance_GapPattern"] = (

        100
        -
        valid["Score_GapPattern"]
 
    )

    valid["PASS_GapPattern"] = (

        mask_gap_pattern

    )

    filter_masks["GapPattern"] = (
 
        mask_gap_pattern

    )
    valid["Feature_GapPatternProbability"] = candidate_gap_probability

    valid["Feature_GapPatternStability"] = candidate_gap_stability


    
    
    print()

    print("="*60)

    print(" GAP PATTERN FILTER ")

    print("="*60)

    print(

        "PASS:",

        mask_gap_pattern.sum(),

        "/",

        len(mask_gap_pattern)

    )

    print(

        "Coverage:",

        round(

            100*

            mask_gap_pattern.mean(),

            2

        ),

        "%"

    )

    print(
        "Unique Patterns:",
        len(gap_pattern_counter)
    )

    print(
        "Accepted Patterns:",
        len(allowed_gap_patterns)
    )
    # =====================================================
    # GAP TRANSITION MATRIX
    # =====================================================

    incoming_transition = Counter()
    outgoing_transition = Counter()

    for (prev_pattern, next_pattern), prob in gap_transition_probability.items():

        incoming_transition[next_pattern] += prob

        outgoing_transition[prev_pattern] += prob

    incoming_probability = {}

    outgoing_probability = {}

    for pattern in gap_pattern_counter.keys():

        incoming_probability[pattern] = (
            incoming_transition.get(pattern,0.0)
        )

        outgoing_probability[pattern] = (
            outgoing_transition.get(pattern,0.0)
        )

    

    
    candidate_in_probability = np.zeros(len(valid))

    candidate_out_probability = np.zeros(len(valid))

    for i,pattern in enumerate(candidate_gap_patterns):

        candidate_in_probability[i] = (
            incoming_probability.get(pattern,0.0)
        )
        candidate_out_probability[i] = (
            outgoing_probability.get(pattern,0.0)
        )


    candidate_transition_score = (

        candidate_in_probability
        +
        candidate_out_probability

    ) / 2

    valid["Feature_GapTransitionIn"] = candidate_in_probability

    valid["Feature_GapTransitionOut"] = candidate_out_probability

    valid["Score_GapTransition"] = (
        candidate_transition_score * 100
    )

    valid["Distance_GapTransition"] = (
        100
        -
        valid["Score_GapTransition"]
    )
    mask_gap_transition = (
        candidate_transition_score >= 0.01
    )

    valid["PASS_GapTransition"] = (
        mask_gap_transition
    )

    filter_masks["GapTransition"] = (
        mask_gap_transition
    )


    # =====================================================
    # GAP INTELLIGENCE SCORE
    # =====================================================
    valid["Score_GapIntelligence"] = (

        0.50 * valid["Score_GapPattern"]

        +

        0.20 * (
            valid["Feature_GapPatternStability"] * 100
        )

        +

        0.30 * valid["Score_GapTransition"]

    )

    valid["Distance_GapIntelligence"] = (

        100
  
        -

        valid["Score_GapIntelligence"]

    )

    MIN_GAP_INTELLIGENCE = 5

    mask_gap_intelligence = (

        valid["Score_GapIntelligence"]

        >=

        MIN_GAP_INTELLIGENCE

    )

    valid["PASS_GapIntelligence"] = (

        mask_gap_intelligence

    )

    filter_masks["GapIntelligence"] = (

        mask_gap_intelligence

    )


    print()

    print("="*60)

    print(" GAP INTELLIGENCE ")

    print("="*60)

    print(

        "Mean Score:",

        round(

            valid["Score_GapIntelligence"].mean(),

            2

        )

    )

    print(

        "PASS:",
    
        mask_gap_intelligence.sum(),

        "/",

        len(mask_gap_intelligence)

    )
    print()

    print("="*60)

    print(" GAP TRANSITION FILTER ")

    print("="*60)

    print(
        "PASS:",
        mask_gap_transition.sum(),
        "/",
        len(mask_gap_transition)
    )

    print(
        "Coverage:",
        round(
            100 *
            mask_gap_transition.mean(),
            2
        ),
        "%"
    )
    # ============================================================
    # FAST HISTORICAL FILTER
    # ============================================================

    

    valid["Sum"] = candidate_nums.sum(axis=1)
    valid["Range"] = candidate_nums.max(axis=1) - candidate_nums.min(axis=1)

    gaps = np.diff(np.sort(candidate_nums, axis=1))
    valid["MaxGap"] = gaps.max(axis=1)

    valid["EvenCount"] = (candidate_nums % 2 == 0).sum(axis=1)
    valid["PrimeCount"] = np.isin(candidate_nums, PRIME_ARRAY).sum(axis=1)
    valid["FibCount"] = np.isin(candidate_nums, FIB_ARRAY).sum(axis=1)
    valid["RangeGroup"] = np.select(
        [
            valid["Range"] < range_min + range_step,
            valid["Range"] < range_min + 2 * range_step
        ],
        [1,2],
        default=3
    )
    
   

    

  

    

   



   

    
   
    
    # ============================================================
    # CATEGORY STRUCTURE FILTER (Analyse.py Logic)
    # ============================================================

    


    
    
    # ---------- Frequency Table ----------

    freq = Counter()
    for r in history[["N1","N2","N3","N4","N5"]].values:
        freq.update(r)

    freq_array = np.zeros(51)

    for n,c in freq.items():
        freq_array[n] = c

    # ============================================================
    # CATEGORY HOT/WARM/COLD
    # ============================================================

    freq_sorted = sorted(
        freq.items(),
        key=lambda x: x[1],
        reverse=True
    )

    HOT_SIZE = 13
    WARM_SIZE = 24
    COLD_SIZE = 13

    HOT = {
        n for n, _ in freq_sorted[:HOT_SIZE]
    }

    WARM = {
        n for n, _ in freq_sorted[
            HOT_SIZE:
            HOT_SIZE + WARM_SIZE
        ]
    }

    COLD = {
        n for n, _ in freq_sorted[
            HOT_SIZE + WARM_SIZE:
        ]
    }

    print("\nHOT :", sorted(HOT))
    print("WARM:", sorted(WARM))
    print("COLD:", sorted(COLD))

    CATEGORY_PROFILE = {
        1: Counter(),
        2: Counter(),
        3: Counter()
    }
    CATEGORY_SCORE = {
        1: {},
        2: {},
        3: {}
    }
    # ============================================================
    # CATEGORY HELPER
    # ============================================================

    def build_allowed_patterns(pattern_counter, target_coverage):

        total = sum(pattern_counter.values())

        pattern_prob = {
            p: c / total
            for p, c in pattern_counter.items()
        }

        sorted_patterns = sorted(
            pattern_prob.items(),
            key=lambda x: x[1],
            reverse=True
        )

        allowed_patterns = set()

        coverage = 0.0

        for pattern, prob in sorted_patterns:

            allowed_patterns.add(pattern)

            coverage += prob

            if coverage >= target_coverage:
                break

        return (
            allowed_patterns,
            pattern_prob,
            sorted_patterns,
            coverage
        )
    for _, row in history.iterrows():

        gid = row["RangeGroup"]

        nums_row = [
            row["N1"],
            row["N2"],
            row["N3"],
            row["N4"],
            row["N5"]
        ]

        h = sum(n in HOT for n in nums_row)
        w = sum(n in WARM for n in nums_row)
        c = sum(n in COLD for n in nums_row)

        CATEGORY_PROFILE[gid][(h,w,c)] += 1
        
    

    print("\n===== CATEGORY PROFILE =====")

    for gid in [1,2,3]:

        total_patterns = sum(
            CATEGORY_PROFILE[gid].values()
        )
        allowed_patterns, pattern_prob, sorted_patterns, coverage = \
            build_allowed_patterns(
                CATEGORY_PROFILE[gid],
                CATEGORY_TARGET_COVERAGE
            )
        print("\n" + "-"*60)
        print(f"GROUP {gid}")
        print("-"*60)

        print(
            f"{'Pattern':<15}"
            f"{'Count':>8}"
            f"{'Prob%':>10}"
            f"{'Status':>12}"
        )

        print("-"*60)
        rank = 1
        for p,prob in sorted_patterns:

            cnt = CATEGORY_PROFILE[gid][p]
            prob = cnt / total_patterns

            status = (
                "PASS"
                if p in allowed_patterns
                else "FAIL"
            )

            print(
                f"{rank:>4}"
                f"{str(p):>14}"
                f"{cnt:>8}"
                f"{prob*100:>9.2f}%"
                f"{status:>12}"
            )

            rank += 1
    
    mask_category = np.zeros(len(valid), dtype=bool)

    for gid in [1,2,3]:

        idx = valid["RangeGroup"] == gid

        allowed_patterns, pattern_prob, sorted_patterns, coverage = \
            build_allowed_patterns(
                CATEGORY_PROFILE[gid],
                CATEGORY_TARGET_COVERAGE
            )


        max_prob = sorted_patterns[0][1]

        n_patterns = len(sorted_patterns)

        for rank, (pattern, prob) in enumerate(sorted_patterns, start=1):

            prob_score = 100 * prob / max_prob
 
            if n_patterns == 1:
                rank_score = 100
            else:
                rank_score = (
                    100 *
                    (1 - (rank - 1) / (n_patterns - 1))
                )

            CATEGORY_SCORE[gid][pattern] = (
                0.70 * prob_score +
                0.30 * rank_score
            )
        nums_gid = valid.loc[idx, ["N1","N2","N3","N4","N5"]].values

        patterns = []

        for row in nums_gid:
            h = sum(n in HOT for n in row)
            w = sum(n in WARM for n in row)
            c = sum(n in COLD for n in row)
            patterns.append((h,w,c))

        
        mask_category[idx] = np.array([
            p in allowed_patterns
            for p in patterns
        ])

    filter_masks["Category"] = mask_category     
    # ============================================================
    # CATEGORY FEATURE
    # ============================================================

    feature_category = np.zeros(len(valid))
    score_category = np.zeros(len(valid))

    for gid in [1,2,3]:

        idx = valid["RangeGroup"] == gid

        nums_gid = valid.loc[
            idx,
            ["N1","N2","N3","N4","N5"]
        ].values

        patterns = []

        for row in nums_gid:

            h = sum(n in HOT for n in row)
            w = sum(n in WARM for n in row)
            c = sum(n in COLD for n in row)

            patterns.append((h,w,c))

        feature_category[idx] = [
            CATEGORY_SCORE[gid].get(p, 0.0)
            for p in patterns
        ]

        score_category[idx] = feature_category[idx]

    valid["Feature_Category"] = feature_category

    valid["Score_Category"] = score_category

    valid["Distance_Category"] = (
        100 - score_category
    )

    valid["PASS_Category"] = mask_category


    print("\n============================================================")
    print("CATEGORY COVERAGE REPORT")
    print("============================================================")

    for gid in [1, 2, 3]:

        total_patterns = sum(CATEGORY_PROFILE[gid].values())
        pattern_prob = {
            p: c / total_patterns
            for p, c in CATEGORY_PROFILE[gid].items()
        }
        sorted_patterns = sorted(
            pattern_prob.items(),
            key=lambda x: x[1],
            reverse=True
        )

        allowed_patterns = set()

        coverage_sum = 0.0

        for pattern, prob in sorted_patterns:

            allowed_patterns.add(pattern)

            coverage_sum += prob

            if coverage_sum >= CATEGORY_TARGET_COVERAGE:
                break
 
        accepted_rows = sum(
            c
            for p, c in CATEGORY_PROFILE[gid].items()
            if p in allowed_patterns
        )

        coverage = (
            100 * accepted_rows / total_patterns
        )

        print(f"\nGROUP {gid}")

        print(f"Historical Rows   : {total_patterns}")

        print(f"Unique Patterns   : {len(CATEGORY_PROFILE[gid])}")

        print(f"Accepted Patterns : {len(allowed_patterns)}")

        print(f"Coverage          : {coverage:.2f}%")
        min_possible_prob = 100 / total_patterns

        print(
            f"Minimum Prob      : "
            f"{min_possible_prob:.2f}%"
        )

       
    # ============================================================
    # NUMBER FREQUENCY BAND FILTER
    # ============================================================

    # فراوانی هر عدد در کل تاریخ
    num_freq = np.zeros(51)

    for n,c in freq.items():
        num_freq[n] = c

    # -------- historical profile --------

    hist_freq_means = []

    for row in history_nums:

        vals = [num_freq[x] for x in row]

        hist_freq_means.append(
            np.mean(vals)
        )

    hist_freq_means = np.array(hist_freq_means)

    

    # -------- candidate profile --------

    
    # candidate_nums = valid[["N1","N2","N3","N4","N5"]].values

    candidate_freq_mean = (
        num_freq[candidate_nums]
    ).mean(axis=1)

    
    

    # ============================================================
    # FREQUENCY SPREAD FILTER
    # ============================================================

    # ---------- historical spread ----------

    hist_spreads = []

    for row in history_nums:

        vals = [num_freq[x] for x in row]
 
        spread = max(vals) - min(vals)

        hist_spreads.append(spread)

    hist_spreads = np.array(hist_spreads)
    
    for gid in [1,2,3]:
        print(
            f"Group {gid}: "
            f"{GROUP_PROFILE[gid]['FreqSpreadLow']} -> "
            f"{GROUP_PROFILE[gid]['FreqSpreadHigh']}"
        )

    # ---------- candidate spread ----------

    
    candidate_freqs = num_freq[candidate_nums]
    candidate_spread = (
        candidate_freqs.max(axis=1)
        -
        candidate_freqs.min(axis=1)
    )

  

    

    # ============================================================
    # COLUMN GAP MEAN + RANGE FILTER
    # ============================================================

    hist_arr = history[["N1","N2","N3","N4","N5"]].values

    hist_gap_means = []
    hist_gap_ranges = []

    for i in range(1, len(hist_arr)):

        prev = hist_arr[i-1]
        cur  = hist_arr[i]

        col_gaps = np.abs(cur - prev)

        hist_gap_means.append(
            np.mean(col_gaps)
        )

        hist_gap_ranges.append(
            col_gaps.max() - col_gaps.min()
        )

    hist_gap_means = np.array(hist_gap_means)
    hist_gap_ranges = np.array(hist_gap_ranges)

    # ===== Historical Mean Band =====

    
       

    print("ColumnGap : Group Based")

    candidate_nums = valid[
        ["N1","N2","N3","N4","N5"]
    ].values

    nums = candidate_nums

    # ============================================================
    # APPLY ON CANDIDATES
    # ============================================================

    last_draw = np.array(
        history_nums[-1]
    )

    last3_rows = history_nums[-3:]
    last3_sets = [set(r) for r in last3_rows]

    pool30 = set()

    for r in history_nums[-30:]:
        pool30.update(r)

   
    candidate_overlap_pool30 = []

    for row in candidate_nums:

        s = set(row)

        candidate_overlap_pool30.append(
            len(s & pool30)
        )

    candidate_overlap_pool30 = np.array(
        candidate_overlap_pool30
    )
    candidate_col_gaps = np.abs(
        candidate_nums - last_draw
    )

    candidate_mean_gap = (
        candidate_col_gaps.mean(axis=1)
    )

    candidate_range_gap = (
        candidate_col_gaps.max(axis=1)
        -
        candidate_col_gaps.min(axis=1)
    )

    # ============================================================
    # TRANSITION FEATURES
    # ============================================================

    last_draw = np.array(history_nums[-1])
    candidate_transition = np.abs(candidate_nums - last_draw)
    candidate_transition_mean = candidate_transition.mean(axis=1)
   
    candidate_transition_spread = (
        candidate_transition.std(axis=1)
    )

    # ============================================================
    # POSITION TRANSITION FEATURES
    # ============================================================

    candidate_pt1 = candidate_transition[:,0]

    candidate_pt2 = candidate_transition[:,1]

    candidate_pt3 = candidate_transition[:,2]

    candidate_pt4 = candidate_transition[:,3]

    candidate_pt5 = candidate_transition[:,4]

    # ============================================================
    # TRANSITION FILTER
    # ============================================================

    transition_score, transition_distance, transition_pass, \
    transition_mean_score, transition_spread_score, \
    transition_mean_pass, transition_spread_pass = build_multi_feature_score(

        candidate_transition_mean,

        candidate_transition_spread,

        valid["RangeGroup"].values,

        transition_profiles,

        "TransitionMeanLow",
        "TransitionMeanHigh",

        "TransitionSpreadLow",
        "TransitionSpreadHigh",

        ENGINE_TOLERANCE,
        ENGINE_TOLERANCE

    )

    valid["Feature_TransitionMean"] = candidate_transition_mean
    valid["Feature_TransitionSpread"] = candidate_transition_spread

    valid["Score_Transition"] = transition_score
    valid["Distance_Transition"] = transition_distance
    valid["PASS_Transition"] = transition_pass

    filter_masks["Transition"] = transition_pass

    print(
        f"Transition FAIL: "
        f"{(~valid['PASS_Transition']).sum():,}"
    )


    # ============================================================
    # POSITION TRANSITION FILTER
    # ============================================================
    feature_position_transition = np.zeros(
        len(valid),
        dtype=np.int8
    )
    mask_position_transition = np.zeros(
        len(valid),
        dtype=bool
    )

    position_pass_counter = np.zeros(6, dtype=np.int64)

    position_individual_pass = np.zeros(5, dtype=np.int64)

    position_individual_total = np.zeros(5, dtype=np.int64)


    for gid in [1,2,3]:

        idx = valid["RangeGroup"] == gid

        pass_count = np.zeros(
            idx.sum(),
            dtype=np.int8
        )

        for pos, feature in enumerate(
            [
                candidate_pt1,
                candidate_pt2,
                candidate_pt3,
                candidate_pt4,
                candidate_pt5
            ],
            start=1
        ):

            low = position_transition_profiles[gid][pos]["Low"]
            high = position_transition_profiles[gid][pos]["High"]

            width = high - low

            low -= width * TOLERANCE["Position"]
            high += width * TOLERANCE["Position"]

            pass_count += (

                (feature[idx] >= low)

                &

                (feature[idx] <= high)

            )

        mask_position_transition[idx] = (
            pass_count >= 4
       )
        feature_position_transition[idx] = pass_count
        position_pass_counter += np.bincount(
           pass_count,
           minlength=6
        )

        for pos, feature in enumerate(
           [
                candidate_pt1,
                candidate_pt2,
                candidate_pt3,
                candidate_pt4,
                candidate_pt5
           ]
        ):

            low = position_transition_profiles[gid][pos+1]["Low"]
            high = position_transition_profiles[gid][pos+1]["High"]

            width = high - low

            low -= width * TOLERANCE["Position"]
            high += width * TOLERANCE["Position"]

            passed = (
                (feature[idx] >= low)
                &
                (feature[idx] <= high)
            )

            position_individual_pass[pos] += passed.sum()

            position_individual_total[pos] += len(passed)

    filter_masks["PositionTransition"] = mask_position_transition
    valid["Feature_PositionTransition"] = feature_position_transition

    valid["Score_PositionTransition"] = (
        feature_position_transition / 5.0
    ) * 100

    valid["Distance_PositionTransition"] = (
        100
        - valid["Score_PositionTransition"]
    )

    valid["PASS_PositionTransition"] = (
        mask_position_transition
    )

    print(
        f"Position Transition FAIL: "
        f"{(~mask_position_transition).sum():,}"
    )
    print("\n===== POSITION TRANSITION REPORT =====")

    for pos in range(5):

        rate = (
            100
            * position_individual_pass[pos]
            / max(position_individual_total[pos], 1)
        )
 
        print(
            f"P{pos+1} Pass : {rate:.2f}%"
        )

    print()

    for i in range(5, -1, -1):

        print(
            f"Pass {i} Positions : "
            f"{position_pass_counter[i]:,}"
        )
   
    # ============================================================
    # REPEAT COUNT FEATURE
    # ============================================================

    candidate_repeat_count = np.isin(
        candidate_nums,
        last_draw
    ).sum(axis=1)

    candidate_overlap_last3 = []

    for row in candidate_nums:

        s = set(row)

        max_overlap = max(
            len(s & h)
            for h in last3_sets
        )

        candidate_overlap_last3.append(
            max_overlap
        )

    candidate_overlap_last3 = np.array(
        candidate_overlap_last3
    )

    valid["Feature_OverlapLast3"] = candidate_overlap_last3
    valid["Feature_OverlapPool30"] = candidate_overlap_pool30

    mask_overlap_last3 = (
        candidate_overlap_last3 <= 2
    )

    mask_overlap_pool30 = (
        candidate_overlap_pool30 >= 4
    )

    filter_masks["OverlapPool30"] = (
        mask_overlap_pool30
    )

    filter_masks["OverlapLast3"] = (
        mask_overlap_last3
    )
    # ============================================================
    # NUMBER AGE FEATURE
    # ============================================================

    age_map = {}

    for n in range(1, 51):

        age = len(history_nums)

        for i in range(
            len(history_nums)-1,
            -1,
            -1
        ):

            if n in history_nums[i]:

                age = (
                    len(history_nums)-1
                    - i
                )

                break

        age_map[n] = age

    candidate_age_mean = np.array([

        np.mean(
            [age_map[x] for x in row]
        )

        for row in candidate_nums

    ])

    candidate_age_max = np.array([

        np.max(
            [age_map[x] for x in row]
        )
  
        for row in candidate_nums

    ])
    # ============================================================
    # LAST DRAW DISTANCE FEATURE
    # ============================================================

    candidate_lastdraw_distance = (
        np.abs(
            candidate_nums - last_draw
        )
        .sum(axis=1)
    )
    # ============================================================
    # HISTORY SIMILARITY FILTER
    # ============================================================

    win_window = history.tail(200)

    sum_mean = win_window["Sum"].mean()
    sum_std  = win_window["Sum"].std() + 1e-9

    range_mean = win_window["Range"].mean()
    range_std  = win_window["Range"].std() + 1e-9

    maxgap_mean = win_window["MaxGap"].mean()
    maxgap_std  = win_window["MaxGap"].std() + 1e-9

    # ---------- Historical Similarity Profile ----------

    hist_sim = []

    for _, row in history.iterrows():

        score = (
            abs(row["Sum"] - sum_mean) / sum_std
            +
            abs(row["Range"] - range_mean) / range_std
            +
            abs(row["MaxGap"] - maxgap_mean) / maxgap_std
        )

        hist_sim.append(score)

    hist_sim = np.array(hist_sim)

    print("HistorySimilarity : Group Based")

    # ---------- Candidate Similarity ----------

    candidate_sim = (
          np.abs(valid["Sum"]-sum_mean)/sum_std
        + np.abs(valid["Range"]-range_mean)/range_std
        + np.abs(valid["MaxGap"]-maxgap_mean)/maxgap_std
    )

    

  

    # ============================================================
    # GAP BALANCE FILTER
    # ============================================================

    hist_nums = history[
        ["N1","N2","N3","N4","N5"]
    ].values

    hist_balance = []


    # ============================================================
    # GAP ENTROPY PROFILE
    # ============================================================

    hist_entropy = []

    for row in hist_nums:

        gaps = np.diff(np.sort(row))

        p = gaps / (gaps.sum() + 1e-9)
    
        entropy = -np.sum(
            p * np.log(p + 1e-9)
        )

        hist_entropy.append(entropy)

    hist_entropy = np.array(hist_entropy)

    for row in hist_nums:

        gaps = np.diff(np.sort(row))

        balance = (
            np.std(gaps)
            /
            (np.mean(gaps)+1e-9)
        )

        hist_balance.append(balance)

    hist_balance = np.array(hist_balance)

    print("GapBalance : Group Based")
    # ---------- Candidates ----------

    

    cand_gaps = np.diff(
        np.sort(candidate_nums, axis=1),
        axis=1
    )

    candidate_balance = (
        cand_gaps.std(axis=1)
        /
        (cand_gaps.mean(axis=1)+1e-9)
    )

    

    
    # ============================================================
    # R12 / R123 STRUCTURE FILTER
    # ============================================================

    # ---------- Historical Profile ----------

    hist_nums = history[
        ["N1","N2","N3","N4","N5"]
    ].values

    hist_r12 = (
        (hist_nums[:,0] + hist_nums[:,1])
        /
        (hist_nums[:,3] + hist_nums[:,4] + 1e-9)
    )

    hist_r123 = (
        (hist_nums[:,0]
         + hist_nums[:,1]
         + hist_nums[:,2])
        /
        (hist_nums[:,3]
         + hist_nums[:,4]
         + 1e-9)
    )

    

    print("R12/R123 : Group Based")

    # ---------- Candidate Profile ----------

    
    candidate_r12 = (
        (candidate_nums[:,0] + candidate_nums[:,1])
        /
        (candidate_nums[:,3] + candidate_nums[:,4] + 1e-9)
    )

    candidate_r123 = (
        (candidate_nums[:,0]
         + candidate_nums[:,1]
         + candidate_nums[:,2])
        /
        (candidate_nums[:,3]
         + candidate_nums[:,4] + 1e-9)
    )
   

    
    # ============================================================
    # MEDIAN SPLIT FILTER (<=25 / >25)
    # ============================================================

    
    count_low = (
        candidate_nums <= 25
    ).sum(axis=1)

    
    candidate_pair_mean = []

    for row in candidate_nums:

        vals = [
            pair_counter[tuple(sorted(p))]
            for p in combinations(row, 2)
        ]

        candidate_pair_mean.append(np.mean(vals))

    candidate_pair_mean = np.array(candidate_pair_mean)
    print("PAIR MEAN REBUILT =", len(candidate_pair_mean))

    candidate_pair_median = []

    for row in candidate_nums:
        vals = [
            pair_counter[tuple(sorted(p))]
            for p in combinations(row, 2)
        ]

        candidate_pair_median.append(
            np.median(vals)
        )

    candidate_pair_median = np.array(
        candidate_pair_median
    )
   
    # ============================================================
    # CANDIDATE PAIR FREQUENCY ANALYSIS
    # ============================================================

    
    
    candidate_triple_mean = []

    for row in candidate_nums:

        vals = [
            triple_counter[t]
            for t in combinations(row,3)
        ]

        candidate_triple_mean.append(
            np.mean(vals)
        )

    candidate_triple_mean = np.array(
        candidate_triple_mean
    )

    candidate_triple_spread = []

    for row in candidate_nums:

        vals = [
            triple_counter[t]
            for t in combinations(row,3)
        ]

        candidate_triple_spread.append(
            max(vals) - min(vals)
        )

    candidate_triple_spread = np.array(
        candidate_triple_spread
    )

    print("\n===== CANDIDATE PAIR FREQUENCY =====")

    print(
        "Mean:",
        round(candidate_pair_mean.mean(),2)
    )

    print(
        "Min:",
        round(candidate_pair_mean.min(),2)
    )

    print(
        "Max:",
        round(candidate_pair_mean.max(),2)
    )
    # ============================================================
    # PAIR FREQUENCY FILTER
    # ============================================================
    
    pairfreq_score, pairfreq_distance, pairfreq_pass = build_group_feature_score(

        candidate_pair_mean,

        valid["RangeGroup"].values,

        GROUP_PROFILE,

        "PairFreqLow",

        "PairFreqHigh",

        TOLERANCE["PairFreq"] + 0.05

    )

    pairmedian_score, pairmedian_distance, pairmedian_pass = build_group_feature_score(

        candidate_pair_median,

        valid["RangeGroup"].values,

        GROUP_PROFILE,

        "PairMedianLow",

        "PairMedianHigh",

        TOLERANCE["PairFreq"] + 0.05

    )

    valid["Feature_PairFrequency"] = candidate_pair_mean

    valid["Feature_PairMedian"] = candidate_pair_median

    valid["Score_PairFrequency"] = (
        pairfreq_score + pairmedian_score
    ) / 2

    valid["Distance_PairFrequency"] = (
        pairfreq_distance + pairmedian_distance
    ) / 2

    valid["PASS_PairFrequency"] = (
        pairfreq_pass & pairmedian_pass
    )

    filter_masks["PairFrequency"] = (
        pairfreq_pass & pairmedian_pass
    )


    print(
        f"Pair Frequency FAIL: "
        f"{(~valid['PASS_PairFrequency']).sum():,}"
    )
    
    # ============================================================
    # TRIPLE FREQUENCY FILTER
    # ============================================================

    triplefreq_score, triplefreq_distance, triplefreq_pass = build_group_feature_score(

        candidate_triple_mean,

        valid["RangeGroup"].values,

        GROUP_PROFILE,

        "TripleFreqLow",

        "TripleFreqHigh",

        TOLERANCE["TripleFreq"]

    )

    valid["Feature_TripleFrequency"] = candidate_triple_mean

    valid["Score_TripleFrequency"] = triplefreq_score

    valid["Distance_TripleFrequency"] = triplefreq_distance

    valid["PASS_TripleFrequency"] = triplefreq_pass

    filter_masks["TripleFrequency"] = triplefreq_pass

    print(
        f"Triple Frequency FAIL: "
        f"{(~valid['PASS_TripleFrequency']).sum():,}"
    )

    # ============================================================
    # PAIR SPREAD FILTER
    # ============================================================

    

    candidate_pair_spread = []

    for row in candidate_nums:

        vals = [
            pair_counter[tuple(sorted(p))]
            for p in combinations(row, 2)
        ]

        candidate_pair_spread.append(
            max(vals) - min(vals)
        )

    candidate_pair_spread = np.array(
        candidate_pair_spread
    )

   
  

    pairspread_score, pairspread_distance, pairspread_pass = build_group_feature_score(

        candidate_pair_spread,

        valid["RangeGroup"].values,

        GROUP_PROFILE,

        "PairSpreadLow",

        "PairSpreadHigh",

        TOLERANCE["PairSpread"]

    )

    valid["Feature_PairSpread"] = candidate_pair_spread

    valid["Score_PairSpread"] = pairspread_score

    valid["Distance_PairSpread"] = pairspread_distance

    valid["PASS_PairSpread"] = pairspread_pass

    filter_masks["PairSpread"] = pairspread_pass

    # ============================================================
    # TRIPLE SPREAD FILTER
    # ============================================================

    triplespread_score, triplespread_distance, triplespread_pass = build_group_feature_score(

        candidate_triple_spread,

        valid["RangeGroup"].values,

        GROUP_PROFILE,

        "TripleSpreadMin",

        "TripleSpreadMax",
 
        TOLERANCE["TripleSpread"]

    )

    valid["Feature_TripleSpread"] = candidate_triple_spread

    valid["Score_TripleSpread"] = triplespread_score

    valid["Distance_TripleSpread"] = triplespread_distance

    valid["PASS_TripleSpread"] = triplespread_pass

    filter_masks["TripleSpread"] = triplespread_pass

    print(
        f"Triple Spread FAIL: "
        f"{(~valid['PASS_TripleSpread']).sum():,}"
    )

    # ============================================================
    # ENGINE PASS SUMMARY
    # ============================================================

    pass_columns = sorted(
        [
            c
            for c in valid.columns
            if c.startswith("PASS_")
        ]
    )

    valid["PassedCount"] = valid[pass_columns].sum(axis=1)

    valid["FailedCount"] = (~valid[pass_columns]).sum(axis=1)

    valid["PassRate"] = (
        100 * valid["PassedCount"] / len(pass_columns)
    )

    valid["FailedFeatures"] = ""

    for col in pass_columns:

        name = col.replace("PASS_", "")

        valid.loc[
            ~valid[col],
            "FailedFeatures"
        ] += name + "|"



    # ============================================================
    # POSITION PROFILE FILTER
    # ============================================================

    
    mask_position = np.zeros(
        len(valid),
        dtype=bool
    )

    for gid in [1,2,3]:

        idx_group = valid["RangeGroup"] == gid
        h = history[history["RangeGroup"] == gid]
        

        pass_count = np.zeros(
            idx_group.sum(),
            dtype=np.int8
        )

        nums_group = valid.loc[
            idx_group,
            ["N1","N2","N3","N4","N5"]
        ].values

        for pos, col in enumerate(
            ["N1","N2","N3","N4","N5"]
        ):

            low, high = position_limits[gid][col]

            width = high - low

            low -= width * TOLERANCE["Position"]
            high += width * TOLERANCE["Position"]

            pass_count += (

                (nums_group[:, pos] >= low)

                &

                (nums_group[:, pos] <= high)

            )

        mask_position[idx_group] = (
            pass_count >= 4
        )



    filter_masks["PositionProfile"] = mask_position

    # ============================================================
    # POSITION PROFILE FEATURE
    # ============================================================

    feature_position = np.zeros(len(valid))
    score_position = np.zeros(len(valid))

    for gid in [1,2,3]:

        idx_group = valid["RangeGroup"] == gid

        pass_count = np.zeros(
            idx_group.sum(),
            dtype=np.int8
        )

        nums_group = valid.loc[
            idx_group,
            ["N1","N2","N3","N4","N5"]
        ].values

        for pos, col in enumerate(
            ["N1","N2","N3","N4","N5"]
        ):

            low, high = position_limits[gid][col]

            width = high - low

            low -= width * TOLERANCE["Position"]
            high += width * TOLERANCE["Position"]

            pass_count += (

                (nums_group[:, pos] >= low)

                &

                (nums_group[:, pos] <= high)

            )

        feature_position[idx_group] = pass_count
        score_position[idx_group] = (
            pass_count / 5.0
        ) * 100

    valid["Feature_PositionProfile"] = feature_position

    valid["Score_PositionProfile"] = score_position
 
    valid["Distance_PositionProfile"] = (
        100 - score_position
    )

    valid["PASS_PositionProfile"] = mask_position

    # ============================================================
    # DECADE PATTERN FILTER
    # ============================================================

    
    d1 = ((nums >= 1) & (nums <= 10)).sum(axis=1)
    d2 = ((nums >= 11) & (nums <= 20)).sum(axis=1)
    d3 = ((nums >= 21) & (nums <= 30)).sum(axis=1)
    d4 = ((nums >= 31) & (nums <= 40)).sum(axis=1)
    d5 = ((nums >= 41) & (nums <= 50)).sum(axis=1)

    candidate_patterns = list(
        zip(d1,d2,d3,d4,d5)
    )

    
    decade_patterns_candidate = candidate_patterns.copy()

    pattern_score = np.array([
        decade_counter.get(p, 0) / len(decade_patterns)
        for p in candidate_patterns
    ])

    mask_decade = np.array([
        p in allowed_decade_patterns
        for p in candidate_patterns
    ])

    
    valid["Feature_DecadePattern"] = pattern_score

    max_score = max(pattern_score.max(), 1e-9)

    valid["Score_DecadePattern"] = (
        pattern_score / max_score
    ) * 100
    valid["Distance_DecadePattern"] = (
        100 - valid["Score_DecadePattern"]
    )
    valid["PASS_DecadePattern"] = mask_decade
    
    filter_masks["DecadePattern"] = mask_decade

 



    # ============================================================
    # ENGINE FINAL FILTER
    # ============================================================

    mask_engine = (
        valid["FailedCount"]
        <=
        ENGINE_MAX_FAILED_FEATURES
    )

    print()
    print("=" * 60)
    print("ENGINE FINAL FILTER")
    print("=" * 60)

    print(
        "Before :",
        len(valid)
    )

    print(
        "Rejected :",
        (~mask_engine).sum()
    )

    print(
        "Passed :",
        mask_engine.sum()
    )
    valid_before_filter = valid.copy()
    valid = valid.loc[
        mask_engine
    ].reset_index(drop=True)

    # ============================================================
    # ENGINE FILTER REPORT
    # ============================================================

    print()
    print("=" * 70)
    print("ENGINE FILTER REPORT")
    print("=" * 70)

    for col in sorted(pass_columns):

        feature = col.replace("PASS_", "")

        passed = int(valid_before_filter[col].sum())

        failed = len(valid_before_filter) - passed
 
        rate = (
            100 * passed / len(valid_before_filter)
            if len(valid_before_filter)
            else 0
        )

        print(
            f"{feature:25}"
            f"PASS={passed:9,d}"
            f"FAIL={failed:9,d}"
            f"PASS%={rate:7.2f}"
        )

    print("=" * 70)

    # ============================================================
    # ENGINE FAILURE ANALYSIS
    # ============================================================

    print()
    print("=" * 70)
    print("ENGINE FAILURE ANALYSIS")
    print("=" * 70)

    failure_counter = {}

    for col in pass_columns:
 
        feature = col.replace("PASS_", "")

        failure_counter[feature] = int((~valid_before_filter[col]).sum())

    for feature, failed in sorted(
        failure_counter.items(),
        key=lambda x: x[1],
        reverse=True
    ):

        print(
            f"{feature:25}"
            f"{failed:10,d}"
        )

    print("=" * 70)

    # ============================================================
    # RANKING ENGINE - GROUP SCORES
    # ============================================================

    valid["ContinuousScore"] = average_score(
        valid,
        FEATURE_GROUPS["Continuous"]
    )

    valid["StructureScore"] = average_score(
        valid,
        FEATURE_GROUPS["Structure"]
    )

    valid["HistoryScore"] = average_score(
        valid,
        FEATURE_GROUPS["History"]
    )

    valid["TransitionScore"] = average_score(
        valid,
        FEATURE_GROUPS["Transition"]
    )

    valid["GapScore"] = average_score(
        valid,
        FEATURE_GROUPS["Gap"]
    )

    valid["FinalScore"] = (

        valid["ContinuousScore"] * GROUP_WEIGHTS["Continuous"]

        + valid["StructureScore"] * GROUP_WEIGHTS["Structure"]

        + valid["HistoryScore"] * GROUP_WEIGHTS["History"]

        + valid["TransitionScore"] * GROUP_WEIGHTS["Transition"]

        + valid["GapScore"] * GROUP_WEIGHTS["Gap"]

    ) / sum(GROUP_WEIGHTS.values())


    valid = valid.sort_values(

        "FinalScore",

        ascending=False

    ).reset_index(drop=True)
    TOP_REPORT_COUNT = 1

    for i in range(min(TOP_REPORT_COUNT, len(valid))):
        print(f"\nTOP {i+1}")
        print_feature_report(valid.iloc[[i]])

    print_feature_report(valid.head(1))

    print_group_report(valid.head(1))

    print_summary_report(valid.head(1))


   
    


    # ============================================================
    # FEATURE EXTRACTOR (for history learning)
    # ============================================================

    def extract_features_array(arr):
        arr = np.sort(arr)
        gaps = np.diff(arr)

        return {
            "Sum": arr.sum(),
            "Range": arr.max()-arr.min(),
            "MaxGap": gaps.max(),
            "EvenCount": (arr%2==0).sum(),
            "PrimeCount": np.isin(arr, PRIME_ARRAY).sum(),
            "FibCount": np.isin(arr, FIB_ARRAY).sum()
       }

    # ===== FIBONACCI FILTER =====
    mask_fiblimit = (
        valid["FibCount"] <= 4
    )

    filter_masks["FibLimit"] = mask_fiblimit

    cand_sorted = np.sort(
        valid[["N1","N2","N3","N4","N5"]].values,
        axis=1
    )

    cand_gaps = np.diff(cand_sorted, axis=1)
    # ===== INTERNAL GAPS =====
    
    def gap_run_ok(g):
        run = 0
        for x in g:
            if x == 1:
                run += 1
                if run > 2:
                    return False
            else:
                run = 0
        return True
    
    mask_gap_run = np.array([gap_run_ok(g) for g in cand_gaps])
    valid["GapRunScore"] = mask_gap_run.astype(int)
    filter_masks["GapRun"] = mask_gap_run
    print("After consecutive gap=1 filter:", len(valid))
    # recompute gaps after filtering
    

    hist_sorted = np.sort(history[["N1","N2","N3","N4","N5"]].values, axis=1)
    hist_gaps = np.diff(hist_sorted, axis=1).flatten()
    hist_gap_low  = hist_gaps.min()
    hist_gap_high = hist_gaps.max()

    # ===== TRUE HISTORICAL INTERNAL GAP BAND =====


    

   
    # ============================================================
    # COLUMN GAP WEIGHTED SCORE
    # ============================================================
    # ===== DYNAMIC GAP MODEL FROM HISTORY (last 100 rows) =====

    hist_last = history.tail(100)[["N1","N2","N3","N4","N5"]].values
    # ===== BUILD GAP BAND FROM HISTORY =====

    hist_diffs = []

    for i in range(1, len(hist_last)):
        prev = hist_last[i-1]
        cur  = hist_last[i]
        hist_diffs.extend(np.abs(cur - prev))

    hist_diffs = np.array(hist_diffs)

    LOW  = np.quantile(hist_diffs, 0.015)
    HIGH = np.quantile(hist_diffs, 0.985)

    CENTER = (LOW + HIGH) / 2.0
    WIDTH  = max(HIGH - LOW, 1e-9)





    last_row = np.array(history_nums[-1])

    # =====================================================
    # ADAPTIVE GAP STRUCTURE
    # =====================================================

    recent_hist = history.tail(60)

    hist_sorted_full = np.sort(
        recent_hist[["N1","N2","N3","N4","N5"]].values,
        axis=1
    )

    hist_gaps_full = np.diff(
        hist_sorted_full,
        axis=1
    ).flatten()

    hist_gap_median = np.median(hist_gaps_full)

    gap_small_max = 0.75 * hist_gap_median

    gap_large_min = np.quantile(
        hist_gaps_full,
        0.85
    )
    

  
    print("History MaxGap band:",
          hist_gap_low, "→", hist_gap_high)

    # ---------- Stage1 Structural Band ----------
    print("\n--- Stage1 Diagnostics ---")
    print("Before Stage1:", len(valid))

   


    

    
    # ===== rebuild gaps AFTER filtering =====
    cand_sorted = np.sort(
        valid[["N1","N2","N3","N4","N5"]].values,
        axis=1
    )
    cand_gaps = np.diff(cand_sorted, axis=1)


    # ===== 3) SINGLE EXPANSION RULE =====

    # ===== Historical GAP RULE =====
    # فقط یک گپ اجازه دارد از سقف تاریخی بزرگ‌تر باشد
    # ===== STRICT HISTORICAL GAP RULE =====

   

    # گپ‌های بزرگ‌تر از تاریخ
    tolerance = 0.18 * hist_gap_high   # 10% historical tolerance
    gap_limit = hist_gap_high + tolerance

    above_band = (cand_gaps > gap_limit)

    # شرط:
    # همه گپ‌ها یا داخل باند باشند
    # و فقط دوتا اجازه خروج رو به بالا دارد
    mask_hist_gap_rule = (
        (above_band.sum(axis=1) <= 2)
    )

    filter_masks["HistGap"] = mask_hist_gap_rule
  

    
    

    print("Adaptive GAP (last 60 rows):",
          "small <=", round(gap_small_max,2),
          "| large >=", round(gap_large_min,2))

    
    print("Adaptive GAP limits:",
          "small <=", round(gap_small_max,2),
          "| large >=", round(gap_large_min,2))

    # ===== HISTORICAL COVERAGE TEST =====

    hist_small = (
        hist_gaps_full.reshape(-1,4)
        <= gap_small_max
    ).sum(axis=1)

    hist_large = (
        hist_gaps_full.reshape(-1,4)
        >= gap_large_min
    ).sum(axis=1)

    hist_mask = (
        (
            (hist_small >= 1)
            &
            (hist_small <= 3)
            &
            (hist_large <= 2)
        )
    )

    hist_kept = hist_mask.sum()
 
    print(
        f"Adaptive GAP historical coverage: "
        f"{hist_kept}/{len(hist_mask)} "
        f"({100*hist_kept/len(hist_mask):.2f}%)"
    )

    
    # statistics_df = pd.DataFrame(rows)

    # with pd.ExcelWriter("Engine_Rules.xlsx", engine="openpyxl") as writer:

    #   statistics_df.to_excel(
    #       writer,
    #       sheet_name="Statistics",
    #       index=False
    #   )
    #
    #   gap_rules_df.to_excel(
    #       writer,
    #       sheet_name="Gap_Intelligence",
    #       index=False
    #   )

    # print("Engine_Rules.xlsx saved.")


    # =====================================================
    # ADAPTIVE GAP PATTERN ANALYSIS
    # =====================================================

    from collections import Counter

    hist_patterns = []

    hist_sorted_tmp = np.sort(
        recent_hist[["N1","N2","N3","N4","N5"]].values,
        axis=1
    )

    hist_gaps_tmp = np.diff(
        hist_sorted_tmp,
        axis=1
    )

    for g in hist_gaps_tmp:

        small_cnt = (g <= gap_small_max).sum()
        large_cnt = (g >= gap_large_min).sum()

        hist_patterns.append(
            (small_cnt, large_cnt)
        )

    print("\n===== ADAPTIVE GAP PATTERNS =====")

    for p, c in Counter(hist_patterns).most_common(20):

        print(
            f"{p} -> {c}"
        )
    # apply on candidates
    

    small_count = (cand_gaps <= gap_small_max).sum(axis=1)
    large_count = (cand_gaps >= gap_large_min).sum(axis=1)
    # ---- SAFE balanced mid-gap allowance (controlled)
    balanced_gap = (
        (small_count == 1) &
        (large_count == 0) &
        (cand_gaps.max(axis=1) <= (gap_large_min + 2))
    )
    # ---- asymmetric expansion (NEW escape corridor)
    asymmetric_expansion = (
        (small_count >= 2) &
        (large_count == 1) &
        (cand_gaps.max(axis=1) <= gap_large_min * 1.5)
    )
    # =====================================================
    # ADAPTIVE GAP PATTERN FILTER
    # =====================================================

    allowed_patterns = {
        (2,1),
        (0,1),
        (1,0),
        (1,1),
        (2,0),
        (3,0),
        (3,1),
    }

    candidate_patterns = list(
        zip(
            small_count,
            large_count
        )
    )

    candidate_gap_pattern = []

    for g in cand_gaps:

        pattern = tuple(
            gap_symbol(x)
            for x in g
        )

        candidate_gap_pattern.append(
            pattern
        )

    mask_gap_pattern = np.array([

        p in allowed_gap_patterns

        for p in candidate_gap_pattern

    ])
    from collections import Counter

    print("\n===== CANDIDATE GAP PATTERNS =====")

    for p, c in Counter(candidate_patterns).most_common(15):

        print(f"{p} -> {c}")
    base_pattern_mask = np.array(
        [
            p in allowed_patterns
            for p in candidate_patterns
        ]
    )

    mask_gap_model = (
        (base_pattern_mask & balanced_gap)
        |
        (base_pattern_mask & asymmetric_expansion)
    )
   
    filtered_patterns = [
        p
        for p,m in zip(candidate_patterns, mask_gap_model)
        if m
    ]

    from collections import Counter

    print("\n===== ACCEPTED PATTERNS =====")

    for p,c in Counter(filtered_patterns).most_common(15):
        print(f"{p} -> {c}")
    # =====================================================
    # GAP CANDIDATE PATTERN
    # =====================================================

    candidate_gap_patterns = []

    candidate_gap_probability = np.zeros(len(valid))

    candidate_gap_stability = np.zeros(len(valid))

    for idx,gaps in enumerate(cand_gaps):

        signature = tuple(

            gap_symbol(x)

            for x in gaps

        )

        candidate_gap_patterns.append(signature)

        if signature in gap_pattern_counter:

            count = gap_pattern_counter[signature]

            candidate_gap_probability[idx] = (
                count /
                TOTAL_PATTERNS
            )

            last_seen = gap_pattern_last_seen[signature]

            candidate_gap_stability[idx] = (

                count /

                max(
                    len(gap_vectors)-last_seen,
                    1
                )

            )

    mask_gap_pattern = np.array(

        [

            p in allowed_gap_patterns

            for p in candidate_gap_patterns
        ]

    )
    valid["Feature_GapPattern"] = [

        "-".join(p)

        for p in candidate_gap_patterns

    ]

    valid["Score_GapPattern"] = (

        candidate_gap_probability * 100

    )

    valid["Distance_GapPattern"] = (

        100

        -

        valid["Score_GapPattern"]

    )

    valid["PASS_GapPattern"] = (

        mask_gap_pattern

    )

    GAP_INTELLIGENCE_PASS = 60
    # =====================================================
    # GAP INTELLIGENCE SCORE
    # =====================================================
    

    
    
    gap_score = np.zeros(len(valid), dtype=float)
    GAP_SCORE_SCALE = 20

    for i in range(4):
 
        feature = cand_gaps[:, i]

        rule = GAP_RULES[f"Gap{i+1}"]

        center = rule["Median"]

        scale = max(rule["Std"], 1e-9)

        z = np.abs(feature - center) / scale

        

        score = np.clip(
            100 - GAP_SCORE_SCALE*z,
            0,
            100
        )

        gap_score += score

    gap_score /= 4.0

    valid["PASS_GapIntelligence"] = (gap_score >= GAP_INTELLIGENCE_PASS)

    mask_gap_final = (

        mask_gap_model

        &

        mask_gap_pattern

        &

        valid["PASS_GapIntelligence"].values

    ) 

    filter_masks["GapModel"] = mask_gap_final

    valid["Score_GapIntelligence"] = gap_score

    valid["Feature_GapIntelligence"] = gap_score
    
    valid["Distance_GapIntelligence"] = 100.0 - gap_score
   
    
    valid["Distance_GapModel"] = 100.0 - gap_score
    valid["PASS_GapModel"] = mask_gap_final
    valid["Feature_GapPattern"] = mask_gap_pattern.astype(int)

    valid["PASS_GapPattern"] = mask_gap_pattern

    valid["Distance_GapPattern"] = (
       1-mask_gap_pattern.astype(int)
    )
    valid["Score_GapModel"] = gap_score
    print(
        "Gap Intelligence Score:",
        round(gap_score.mean(),2),
        "|",
        round(gap_score.min(),2),
        "->",
        round(gap_score.max(),2)
    )
    print(
        "GapModel PASS:",
        mask_gap_final.sum(),
        "/",
        len(mask_gap_final)
    )
    print(
        "Gap Intelligence PASS:",
        (gap_score >= GAP_INTELLIGENCE_PASS).sum(),
        "/",
        len(gap_score)
    )


    print("Median :", np.median(gap_score))
    print("Std    :", np.std(gap_score))
    print(
        "PASS:",
        (gap_score >= GAP_INTELLIGENCE_PASS).sum(),
        "/",
        len(gap_score)
    )
    print("After Adaptive GAP model:", len(valid))
    

    candidate_category_pattern = []

    candidate_category_score = []

    for gid in [1,2,3]:

        idx = valid["RangeGroup"] == gid

        nums_gid = valid.loc[
            idx,
            ["N1","N2","N3","N4","N5"]
        ].values

        patterns = []

        scores = []

        for row in nums_gid:

            h = sum(n in HOT for n in row)

            w = sum(n in WARM for n in row)

            c = sum(n in COLD for n in row)
  
            p = (h,w,c)

            patterns.append(
                f"{h}-{w}-{c}"
            )

            scores.append(
                CATEGORY_SCORE[gid].get(p,0)
            )

        candidate_category_pattern.extend(patterns)

        candidate_category_score.extend(scores)

    candidate_nums = valid[["N1","N2","N3","N4","N5"]].values

    candidate_freq_mean = (
        num_freq[candidate_nums]
    ).mean(axis=1)

    candidate_freqs = num_freq[candidate_nums]

    candidate_spread = (
        candidate_freqs.max(axis=1)
        - candidate_freqs.min(axis=1)
    )
    

    cand_sorted = np.sort(candidate_nums, axis=1)
    cand_gaps = np.diff(cand_sorted, axis=1)

    print("len(valid) =", len(valid))
    print("len(candidate_nums) =", len(candidate_nums))
    print("len(candidate_freq_mean) =", len(candidate_freq_mean))
    print("nums exists =", "nums" in locals(), len(nums) if "nums" in locals() else "N/A")
    print("len(candidate_mean_gap) =", len(candidate_mean_gap))
    print("len(candidate_range_gap) =", len(candidate_range_gap))
    print("len(nums) =", len(nums))
    # ============================================================
    # 
    # ============================================================

    candidate_col_gaps = np.abs(
        candidate_nums - last_draw
    )

    candidate_mean_gap = candidate_col_gaps.mean(axis=1)

    candidate_range_gap = (
        candidate_col_gaps.max(axis=1)
        - candidate_col_gaps.min(axis=1)
    )

    # valid["Feature_NumberFreqMean"] = candidate_freq_mean
    # valid["Feature_FrequencySpread"] = candidate_spread

    # valid["Feature_ColumnGapMean"] = candidate_mean_gap
    # valid["Feature_ColumnGapRange"] = candidate_range_gap

    # valid["Feature_TransitionMean"] = candidate_transition_mean

    # valid["Feature_TransitionSpread"] = candidate_transition_spread

    # valid["Feature_PositionTransition1"] = candidate_pt1

    # valid["Feature_PositionTransition2"] = candidate_pt2

    # valid["Feature_PositionTransition3"] = candidate_pt3

    # valid["Feature_PositionTransition4"] = candidate_pt4

    # valid["Feature_PositionTransition5"] = candidate_pt5

    # valid["Feature_HistorySimilarity"] = candidate_sim

    # valid["Feature_GapBalance"] = candidate_balance

    # valid["Feature_R12"] = candidate_r12
    # valid["Feature_R123"] = candidate_r123

    # valid["Feature_PairFrequency"] = candidate_pair_mean
    # valid["Feature_PairSpread"] = candidate_pair_spread

    # valid["Feature_PairMedian"] = candidate_pair_median

    # valid["Feature_CategoryPattern"] = candidate_category_pattern

    # valid["Feature_CategoryScore"] = candidate_category_score

    # valid["Feature_TripleFrequency"] = candidate_triple_mean
    # valid["Feature_TripleSpread"] = candidate_triple_spread

    # valid["Feature_DecadePattern"] = [
    #     f"{a}-{b}-{c}-{d}-{e}"
    #     for a,b,c,d,e in decade_patterns_candidate
    # ]

    # valid["Feature_SmallGapCount"] = small_count
    # valid["Feature_LargeGapCount"] = large_count

    # valid["Feature_GapPattern"] = [
    #    f"{s}-{l}"
    #    for s, l in candidate_patterns
    # ]

    # valid["Feature_GapModelScore"] = gap_score

    # valid["Feature_Position1"] = candidate_nums[:,0]
    # valid["Feature_Position2"] = candidate_nums[:,1]
    # valid["Feature_Position3"] = candidate_nums[:,2]
    # valid["Feature_Position4"] = candidate_nums[:,3]
    # valid["Feature_Position5"] = candidate_nums[:,4]
   
    

    # valid["Feature_RepeatCount"] = (
    #    candidate_repeat_count
    # )
    # valid["Feature_OverlapLast3"] = (
    #     candidate_overlap_last3
    # )

    #  valid["Feature_OverlapPool30"] = (
    #      candidate_overlap_pool30
    # )

    # valid["Feature_AgeMean"] = (
    #    candidate_age_mean
    # )

    # valid["Feature_AgeMax"] = (
    #    candidate_age_max
    # )

    # valid["Feature_LastDrawDistance"] = (
    #     candidate_lastdraw_distance
    # )
    print(len(candidate_pair_mean))
    print(len(candidate_mean_gap))
    print(len(candidate_range_gap))
    print(len(candidate_triple_mean))



    # ============================================================
    # FILTER LIMITS (for FailorChecker)
    # ============================================================

    valid["Limit_PairFreq_Low"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["PairFreqLow"]
    )

    valid["Limit_PairFreq_High"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["PairFreqHigh"]
    )

    valid["Limit_NumFreq_Low"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["NumberFreqLow"]
    )

    valid["Limit_NumFreq_High"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["NumberFreqHigh"]
    )

    valid["Limit_FreqSpread_Low"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["FreqSpreadLow"]
    )

    valid["Limit_FreqSpread_High"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["FreqSpreadHigh"]
    )

    valid["Limit_GapBalance_Low"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["GapBalanceLow"]
    )

    valid["Limit_GapBalance_High"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["GapBalanceHigh"]
    )

    valid["Limit_R12_Low"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["R12Low"]
    )

    valid["Limit_R12_High"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["R12High"]
    )

    valid["Limit_R123_Low"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["R123Low"]
    )

    valid["Limit_R123_High"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["R123High"]
    )   
    valid["Limit_HistorySim_Low"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["HistorySimLow"]
    )

    valid["Limit_HistorySim_High"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["HistorySimHigh"]
    )

    valid["Limit_ColumnGapMean_Low"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["ColumnGapMeanLow"]
    )

    valid["Limit_ColumnGapMean_High"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["ColumnGapMeanHigh"]
    )

    valid["Limit_ColumnGapRange_Low"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["ColumnGapRangeLow"]
    )

    valid["Limit_ColumnGapRange_High"] = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["ColumnGapRangeHigh"]
    )

    print("exists:", "final_mask" in locals())
    print(locals().get("final_mask", "NOT CREATED"))

    valid = valid[final_mask].copy()
    candidate_nums = valid[["N1","N2","N3","N4","N5"]].values
    nums = candidate_nums
    # ===============================
    # REBUILD ALL CANDIDATE FEATURES
    # ===============================

    candidate_freq_mean = (
        num_freq[candidate_nums]
    ).mean(axis=1)

    candidate_r12 = (
        (candidate_nums[:,0] + candidate_nums[:,1]) /
        (candidate_nums[:,3] + candidate_nums[:,4] + 1e-9)
    )

    candidate_r123 = (
        (candidate_nums[:,0] +
         candidate_nums[:,1] +
         candidate_nums[:,2]) /
        (candidate_nums[:,3] +
         candidate_nums[:,4] + 1e-9)
    )

    cand_gaps = np.diff(
        np.sort(candidate_nums, axis=1),
        axis=1
    )

    gap_mean = cand_gaps.mean(axis=1)
    gap_std = cand_gaps.std(axis=1)

    candidate_entropy = gap_std / (gap_mean + 1e-9)
    
    # ===== Rebuild GapBalance after final filtering =====

    cand_gaps = np.diff(np.sort(candidate_nums, axis=1), axis=1)
    candidate_balance = (
        cand_gaps.std(axis=1)
        /
        (cand_gaps.mean(axis=1) + 1e-9)
    )
   

   
    candidate_pair_mean = []

    for row in candidate_nums:

        vals = [
            pair_counter[tuple(sorted(p))]
            for p in combinations(row, 2)
        ]

        candidate_pair_mean.append(np.mean(vals))

    candidate_pair_mean = np.array(candidate_pair_mean)

   

    candidate_pair_median = []

    for row in candidate_nums:

        vals = [
            pair_counter[tuple(sorted(p))]
            for p in combinations(row, 2)
        ]

        candidate_pair_median.append(
            np.median(vals)
        )

    candidate_pair_median = np.array(
        candidate_pair_median
    )
    

    candidate_triple_mean = []

    for row in candidate_nums:

        vals = [
            triple_counter[t]
            for t in combinations(row, 3)
        ]

        candidate_triple_mean.append(
            np.mean(vals)
        )
 
    candidate_triple_mean = np.array(
        candidate_triple_mean
    )

    valid["Feature_PairFrequency"] = candidate_pair_mean
    valid["Feature_PairMedian"] = candidate_pair_median
    valid["Feature_TripleFrequency"] = candidate_triple_mean
    valid["FailCount"] = soft_fail_count[4652]

    valid["FailedFilters"] = np.array(
        failed_filters,
        dtype=object
    )[final_mask]

    pair_low = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["PairFreqLow"]
    )

    pair_high = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["PairFreqHigh"]
    )

    width = pair_high - pair_low

    pair_low -= width * TOLERANCE["PairFreq"]
    pair_high += width * TOLERANCE["PairFreq"]
    print("len(candidate_nums)      =", len(candidate_nums))
    print("len(candidate_pair_mean) =", len(candidate_pair_mean))
    print("len(valid)               =", len(valid))
    print("len(pair_low)            =", len(pair_low))


    print("\n===== DISTANCE CHECK =====")
    print("PAIR ID      =", id(candidate_pair_mean))
    print("PAIR LEN     =", len(candidate_pair_mean))
    print("VALID LEN    =", len(valid))
    print("PAIR_LOW LEN =", len(pair_low))
    valid["Distance_PairFreq"] = np.minimum(
        candidate_pair_mean - pair_low,
        pair_high - candidate_pair_mean
    )

    numfreq_low = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["NumberFreqLow"]
    )

    numfreq_high = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["NumberFreqHigh"]
    )

    width = numfreq_high - numfreq_low

    numfreq_low = (
        numfreq_low
        - width * TOLERANCE["NumberFreq"]
    )

    numfreq_high = (
        numfreq_high
        + width * TOLERANCE["NumberFreq"]
    )

    valid["Distance_NumFreq"] = np.minimum(
        candidate_freq_mean - numfreq_low,
        numfreq_high - candidate_freq_mean
    )


    gapbalance_low = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["GapBalanceLow"]
    )

    gapbalance_high = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["GapBalanceHigh"]
    )

    width = gapbalance_high - gapbalance_low

    gapbalance_low -= width * TOLERANCE["GapBalance"]
    gapbalance_high += width * TOLERANCE["GapBalance"]

    valid["Distance_GapBalance"] = np.minimum(
        candidate_balance - gapbalance_low,
        gapbalance_high - candidate_balance
    )
    pairmedian_low = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["PairMedianLow"]
    )

    pairmedian_high = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["PairMedianHigh"]
    )

    width = pairmedian_high - pairmedian_low

    pairmedian_low -= width * (
        TOLERANCE["PairFreq"] + 0.05
    )

    pairmedian_high += width * TOLERANCE["PairFreq"]

    valid["Distance_PairMedian"] = np.minimum(

        candidate_pair_median - pairmedian_low,

        pairmedian_high - candidate_pair_median

    )
    r12_low = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["R12Low"]
    )

    r12_high = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["R12High"]
    )

    width12 = r12_high - r12_low

    r12_low -= width12 * TOLERANCE["R12R123"]
    r12_high += width12 * TOLERANCE["R12R123"]

    r123_low = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["R123Low"]
    )

    r123_high = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["R123High"]
    )

    width123 = r123_high - r123_low

    r123_low -= width123 * TOLERANCE["R12R123"]
    r123_high += width123 * TOLERANCE["R12R123"]

    valid["Distance_R12"] = np.minimum(
        candidate_r12 - r12_low,
        r12_high - candidate_r12
    )

    valid["Distance_R123"] = np.minimum(
        candidate_r123 - r123_low,
        r123_high - candidate_r123
    )    

    historysim_low = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["HistorySimLow"]
    )

    historysim_high = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["HistorySimHigh"]
    )

    width = historysim_high - historysim_low

    historysim_low -= width * TOLERANCE["HistorySim"]
    historysim_high += width * TOLERANCE["HistorySim"]

    valid["Distance_HistorySim"] = np.minimum(
    candidate_sim - historysim_low,
    historysim_high - candidate_sim
    )

    freqspread_low = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["FreqSpreadLow"]
    )
    
    freqspread_high = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["FreqSpreadHigh"]
    )

    width = freqspread_high - freqspread_low

    freqspread_low = (
        freqspread_low
        - width * TOLERANCE["FreqSpread"]
    )

    freqspread_high = (
        freqspread_high
        + width * TOLERANCE["FreqSpread"]
    )

    valid["Distance_FreqSpread"] = np.minimum(
        candidate_spread - freqspread_low,
        freqspread_high - candidate_spread
    )

    triplespread_low = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["TripleSpreadMin"]
    )

    triplespread_high = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["TripleSpreadMax"]
    )

    width = triplespread_high - triplespread_low

    triplespread_low -= width * TOLERANCE["TripleSpread"]
    triplespread_high += width * TOLERANCE["TripleSpread"]

    valid["Distance_TripleSpread"] = np.minimum(
        candidate_triple_spread - triplespread_low,
        triplespread_high - candidate_triple_spread
    )
    triplefreq_low = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["TripleFreqLow"]
    )

    triplefreq_high = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["TripleFreqHigh"]
    )

    width = triplefreq_high - triplefreq_low

    triplefreq_low -= width * TOLERANCE["TripleFreq"]
    triplefreq_high += width * TOLERANCE["TripleFreq"]

    valid["Distance_TripleFrequency"] = np.minimum(
        candidate_triple_mean - triplefreq_low,
        triplefreq_high - candidate_triple_mean
    )

    colgap_mean_low = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["ColumnGapMeanLow"]
    )

    colgap_mean_high = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["ColumnGapMeanHigh"]
    )

    mean_width = colgap_mean_high - colgap_mean_low

    colgap_mean_low -= mean_width*TOLERANCE["ColumnGapMean"]
    colgap_mean_high += mean_width*TOLERANCE["ColumnGapMean"]

    colgap_range_low = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["ColumnGapRangeLow"]
    )

    colgap_range_high = valid["RangeGroup"].map(
        lambda g: GROUP_PROFILE[g]["ColumnGapRangeHigh"]
    )

    range_width = colgap_range_high - colgap_range_low

    colgap_range_low -= range_width*TOLERANCE["ColumnGapRange"]
    colgap_range_high += range_width*TOLERANCE["ColumnGapRange"]

    valid["Distance_ColumnGapMean"] = np.minimum(
        candidate_mean_gap - colgap_mean_low,
        colgap_mean_high - candidate_mean_gap
    )

    valid["Distance_ColumnGapRange"] = np.minimum(
        candidate_range_gap - colgap_range_low,
        colgap_range_high - candidate_range_gap
    )
    valid["Limit_TripleFreqLow"] = triplefreq_low
    valid["Limit_TripleFreqHigh"] = triplefreq_high

    valid["Limit_TripleSpreadLow"] = triplespread_low
    valid["Limit_TripleSpreadHigh"] = triplespread_high

    for fname, fmask in filter_masks.items():

        valid[f"PASS_{fname}"] = fmask.astype(int)
   

    print(">>> reached SOFT_FILTERS")
    SOFT_FILTERS = [
        "NumberFrequency",
        "FrequencySpread",
        "ColumnGap",
        "HistorySimilarity",
        "GapBalance",
        "R12R123",
        "MedianSplit",
        "PairFrequency",
        "TripleFrequency",
        "PairSpread",
        "TripleSpread",
        "DecadePattern",
        "PositionProfile",
        "FibLimit",
        "GapRun",
        "HistGap",
        "GapModel"
    ]
    # "Category",
    MAX_SOFT_FAILS = 1
    

    mask_hpe = np.zeros(len(valid), dtype=bool)
    hpe_rule_id = np.full(len(valid), -1, dtype=int)

    hpe_distance = np.full(len(valid), np.inf)

    hpe_failed_feature = np.full(
        len(valid),
        "",
        dtype=object
    )

    hpe_failed_count = np.zeros(
        len(valid),
        dtype=int
    )

    candidate_features = valid[
        [
            "Sum",
            "Range",
            "MaxGap"
        ]
    ]

    print("\n========================")
    print("START ENGINE MATCHING")
    print("========================")
    print("Candidates:", len(candidate_features))
    print("Rules:", len(ENGINE_RULES))
    print("========================")
    hpe_fallback_count = 0
    for i, cand in candidate_features.iterrows():
        if i % 100000 == 0:
            print(
                f"ENGINE Matching : {i:,} / {len(candidate_features):,}"
            )



   
        

        cand_sum = cand["Sum"]

        key = int(cand_sum / 5)

        candidate_rules = (
            ENGINE_INDEX.get(key, []) +
            ENGINE_INDEX.get(key-1, []) +
            ENGINE_INDEX.get(key+1, [])
        )


        if len(candidate_rules) == 0:
            hpe_fallback_count += 1
            continue   
      
        best_failed_distance = np.inf
        best_failed_feature = ""
        best_failed_count = 999
        best_failed_rule = -1

        for rule in candidate_rules:

            ok = True

            continuous_failed = 0
            first_failed = ""
            distance_sum = 0.0

           

            # ---------- CONTINUOUS ----------

       

            for f in CONTINUOUS_FEATURES:

                low, high = rule[f]

                if not (low <= cand[f] <= high):

                    continuous_failed += 1

                    if first_failed == "":
                        first_failed = f

                    if cand[f] < low:
                        distance_sum += (low - cand[f])
                    else:
                        distance_sum += (cand[f] - high)

            ok = (
                 continuous_failed
                 <= ENGINE_MAX_FAILED_FEATURES
            )
            if not ok:

                if distance_sum < best_failed_distance:

                    best_failed_distance = distance_sum

                    best_failed_feature = first_failed

                    best_failed_count = continuous_failed

                    best_failed_rule = rule["RuleID"]
            if ok:
                if distance_sum < hpe_distance[i]:
                    mask_hpe[i] = True
                    hpe_distance[i] = distance_sum
                    hpe_rule_id[i] = rule["RuleID"]
        if not mask_hpe[i]:

            hpe_distance[i] = best_failed_distance

            hpe_rule_id[i] = best_failed_rule

            hpe_failed_feature[i] = best_failed_feature

            hpe_failed_count[i] = best_failed_count

    print("ENGINE fallback total:", hpe_fallback_count)
    filter_masks["ENGINE"] = mask_hpe
    valid["ENGINE_RuleID"] = hpe_rule_id

    valid["ENGINE_Distance"] = hpe_distance

    valid["ENGINE_FirstFailedFeature"] = hpe_failed_feature

    valid["ENGINE_FailedFeatureCount"] = hpe_failed_count
    print(">>> reached HARD_FILTERS")


    HARD_FILTERS = [
    
        "Category",
        "ENGINE",
        "Even",
        "Prime",
        "Fib",
        "OverlapLast3",
        "OverlapPool30"
    ]
        
    hard_mask = np.ones(
        len(valid),
        dtype=bool
    )

    for f in HARD_FILTERS:
        hard_mask &= filter_masks[f]

    soft_fail_count = np.zeros(
        len(valid),
        dtype=np.int16
    )

    for f in SOFT_FILTERS:
        soft_fail_count += (
            ~filter_masks[f]
        ).astype(np.int16)

    failed_filters = []

    for i in range(len(valid)):

        failed = []

        for name, mask in filter_masks.items():

            if not mask[i]:
                failed.append(name)

        failed_filters.append(
            "|".join(failed)
        )
    print(">>> creating final_mask")
    final_mask = (
        hard_mask
        &
        (soft_fail_count <= MAX_SOFT_FAILS)
    )

    # ============================================================
    # FIRST KILLER
    # ============================================================

    first_killers = []

    for txt in failed_filters:

        if txt == "":
            first_killers.append("PASS")

        else:
            first_killers.append(
                txt.split("|")[0]
            )

    valid["FirstKiller"] = first_killers

    rejected = valid[~final_mask].copy()
   
    rejected["FailCount"] = soft_fail_count[~final_mask]

    rejected["FailedFilters"] = np.array(
        failed_filters,
        dtype=object
    )[~final_mask]

    # ============================================================
    # NEAR PASS SCORE
    # ============================================================

    rejected["NearPassScore"] = (
        rejected[
            [
                "Distance_PairFreq",
                "Distance_NumFreq",
                "Distance_GapBalance",
                "Distance_R12",
                "Distance_R123",
                "Distance_HistorySim",
                "Distance_FreqSpread",
                "Distance_ColumnGapMean",
                "Distance_ColumnGapRange"
            ]
        ]        
        .clip(lower=0)
        .sum(axis=1)
    )

    
  

    
    # ============================================================
    # CATEGORY SCORE
    # ============================================================

    valid["Score_Category"] = 0.0

    for gid in [1,2,3]:

        idx = valid["RangeGroup"] == gid

        nums_gid = valid.loc[
            idx,
            ["N1","N2","N3","N4","N5"]
        ].values

        scores = []

        for row in nums_gid:

            h = sum(n in HOT for n in row)
            w = sum(n in WARM for n in row)
            c = sum(n in COLD for n in row)

            scores.append(
                CATEGORY_SCORE[gid].get(
                    (h,w,c),
                    0
                )
            )

        valid.loc[idx,"Score_Category"] = scores
    print("\n===== CATEGORY SCORE =====")

    print(
        valid["Score_Category"].describe()
    )
    
    # ============================================================
    # ADVANCED SCORING ENGINE
    # ============================================================

    
    

    cand_gaps = np.diff(
        np.sort(nums, axis=1),
        axis=1
    )

    g = np.sort(nums, axis=1)
    cand_gaps = np.diff(g, axis=1)

    gap_mean = cand_gaps.mean(axis=1)
    gap_std  = cand_gaps.std(axis=1)
    
    candidate_entropy = gap_std / (gap_mean + 1e-9)
    valid["Feature_GapEntropy"] = candidate_entropy
    
    # ============================================================
    # HISTORY SIMILARITY SCORE
    # ============================================================

    z_sum = np.abs(
        valid["Sum"] - sum_mean
    ) / (sum_std + 1e-9)

    z_range = np.abs(
        valid["Range"] - range_mean
    ) / (range_std + 1e-9)

    z_maxgap = np.abs(
        valid["MaxGap"] - maxgap_mean
    ) / (maxgap_std + 1e-9)

    valid["Score_HistorySimilarity"] = (
        100 *
        np.exp(
            -(z_sum + z_range + z_maxgap) / 3
        )
    )
    
   

    pair_center = hist_pair_mean.mean()

    pair_std = hist_pair_mean.std() + 1e-9

    z_pair = (
        np.abs(
            candidate_pair_mean - pair_center
        )
        /
        pair_std
    )

    valid["Score_PairFrequency"] = (
        100 *
        np.exp(-z_pair)
    )

    # ============================================================
    # TRIPLE FREQUENCY SCORE
    # ============================================================

    triple_center = (
        hist_triple_mean.mean()
    )

    triple_std = (
        hist_triple_mean.std()
        + 1e-9
    )

    z_triple = (

        np.abs(
            candidate_triple_mean
            -
            triple_center
        )

        /

        triple_std

    )

    valid["Score_TripleFrequency"] = (

        100 *

        np.exp(-z_triple)

    )

    # ============================================================
    # NUMBER FREQUENCY SCORE
    # ============================================================

    candidate_freq_mean = (
        num_freq[nums]
    ).mean(axis=1)

    freq_center = hist_freq_means.mean()

    freq_std = hist_freq_means.std() + 1e-9

    z_freq = (
        np.abs(
            candidate_freq_mean
            -
            freq_center
        )
        /
        freq_std
    )

    valid["Score_Frequency"] = (
        100 *
        np.exp(-z_freq)
    ) 

    # ============================================================
    # RARITY SCORE
    # ============================================================

    mean_freq = np.mean(
        list(freq.values())
    )

    candidate_freqs = num_freq[nums]

    rarity_matrix = np.maximum(
        0,
        (mean_freq - candidate_freqs)
        /
        mean_freq
    )

    candidate_rarity = (
        rarity_matrix.mean(axis=1)
    )

    valid["Score_Rarity"] = (
        100 *
        np.tanh(
            candidate_rarity * 2
        )
    )	
    # ============================================================
    # GAP BALANCE SCORE
    # ============================================================

    balance_center = np.median(
        hist_balance
    )

    balance_std = (
        hist_balance.std()
        + 1e-9
    )

    z_balance = (
        np.abs(
            candidate_balance
            -
            balance_center
        )
        /
        balance_std
    )

    valid["Score_GapBalance"] = (
        100 *
        np.exp(-z_balance)
    )

    # ============================================================
    # ENTROPY SCORE
    # ============================================================

    entropy_center = np.median(
        hist_entropy
    )

    entropy_std = (
        hist_entropy.std()
        + 1e-9
    )

    z_entropy = (
        np.abs(
            candidate_entropy
            - entropy_center
        )
        /
        entropy_std
    )

    valid["Score_Entropy"] = (
        100 *
        np.exp(-z_entropy)
    )

    

    candidate_col_gaps = np.abs(
        nums - last_draw
    )

    candidate_mean_gap = (
        candidate_col_gaps.mean(axis=1)
    )

    candidate_range_gap = (
        candidate_col_gaps.max(axis=1)
        -
        candidate_col_gaps.min(axis=1)
    )
    	
    # ============================================================
    # COLUMN GAP SCORE
    # ============================================================

    z_col1 = (
        np.abs(
            candidate_mean_gap
            -
            np.median(hist_gap_means)
        )
        /
        (
            hist_gap_means.std()
            + 1e-9
        )
    )

    z_col2 = (
       np.abs(
            candidate_range_gap
            -
            np.median(hist_gap_ranges)
        )
        /
        (
            hist_gap_ranges.std()
            + 1e-9
        )
    )

    valid["Score_ColumnGap"] = (
        100 *
        np.exp(
            -(z_col1 + z_col2) / 2
        )
    )
    # ============================================================
    # MULTI Z SCORE
    # ============================================================

    distance = np.sqrt(

          z_sum**2

        + z_range**2

        + z_maxgap**2

        + z_pair**2

        + z_freq**2

        + z_balance**2

    )

    valid["Score_MultiZ"] = (
        100
        /
        (1 + distance)
    )
    # ============================================================
    # TEMPORAL FREQUENCY PROFILE (LAST 100 ROWS)
    # ============================================================

    recent100 = history.tail(100)

    recent_freq = np.zeros(51)

    for row in recent100[["N1","N2","N3","N4","N5"]].values:
        for n in row:
            recent_freq[n] += 1

    recent_pct = recent_freq / recent_freq.sum()

    freq_values = recent_pct[1:]

    Q20 = np.quantile(freq_values, 0.20)
    Q40 = np.quantile(freq_values, 0.40)
    Q60 = np.quantile(freq_values, 0.60)
    Q80 = np.quantile(freq_values, 0.80)
    # ============================================================
    # CANDIDATE TEMPORAL PROFILE
    # ============================================================

    candidate_recent_pct = recent_pct[nums]

    VL_Count = (
        candidate_recent_pct <= Q20
    ).sum(axis=1)

    L_Count = (
        (candidate_recent_pct > Q20)
        &
        (candidate_recent_pct <= Q40)
    ).sum(axis=1)

    M_Count = (
        (candidate_recent_pct > Q40)
        &
        (candidate_recent_pct <= Q60)
    ).sum(axis=1)

    H_Count = (
        (candidate_recent_pct > Q60)
        &
        (candidate_recent_pct <= Q80)
    ).sum(axis=1)

    VH_Count = (
        candidate_recent_pct > Q80
    ).sum(axis=1)

    MeanPercentile = (
        candidate_recent_pct.mean(axis=1)
    )

    PercentileSpread = (
        candidate_recent_pct.max(axis=1)
        -
        candidate_recent_pct.min(axis=1)
    )

    ProfileScore = (

        1.00 * VL_Count +
        1.00 * L_Count +
        0.80 * M_Count +
        0.50 * H_Count +
        0.20 * VH_Count

    ) / 5

    valid["Score_RecentFrequency"] = (

        70 *
        ProfileScore

        +

        30 *
        np.exp(
            -40 * PercentileSpread
        )

    )
 

    

    
    candidate_freq_mean = (
        num_freq[nums]
    ).mean(axis=1)

    cand_gaps = np.diff(
        np.sort(nums, axis=1),
        axis=1
    )

    

    candidate_r12 = (
        (nums[:,0] + nums[:,1])
        /
        (nums[:,3] + nums[:,4] + 1e-9)
    )

    candidate_r123 = (
        (nums[:,0] + nums[:,1] + nums[:,2])
        /
        (nums[:,3] + nums[:,4] + 1e-9)
    )

    
    # ============================================================
    # COHERENCE SCORE (MAHALANOBIS)
    # ============================================================

    hist_pair_feature = []

    for row in history_nums:

        vals = [
            pair_counter[p]
            for p in combinations(row, 2)
        ]
    
        hist_pair_feature.append(
            np.mean(vals)
        )

    hist_pair_feature = np.array(
        hist_pair_feature
    )

    hist_nums_arr = history[
        ["N1","N2","N3","N4","N5"]
    ].values

    
    X_hist = np.column_stack([

        history["Sum"].values,

        history["Range"].values,

        history["MaxGap"].values,

        hist_pair_feature,

        hist_freq_means,

        hist_balance,

        hist_entropy,

        hist_r12,

        hist_r123,

        history["EvenCount"].values,

        history["PrimeCount"].values,

        history["FibCount"].values
       
    ])

    X_cand = np.column_stack([

        valid["Sum"].values,

        valid["Range"].values,

        valid["MaxGap"].values,

        candidate_pair_mean,

        candidate_freq_mean,

        candidate_balance,

        candidate_entropy,

        candidate_r12,

        candidate_r123,

        valid["EvenCount"].values,

        valid["PrimeCount"].values,

        valid["FibCount"].values

    ])

    hist_mean = X_hist.mean(axis=0)

    hist_std = X_hist.std(axis=0) + 1e-9

    X_hist_z = (
        X_hist - hist_mean
    ) / hist_std

    X_cand_z = (
        X_cand - hist_mean
    ) / hist_std

    cov = np.cov(
        X_hist_z.T
    )

    cov += np.eye(
        cov.shape[0]
    ) * 0.001

    inv_cov = np.linalg.inv(cov)

    center = np.mean(
        X_hist_z,
        axis=0
    )

    diff = (
        X_cand_z
        -
        center
    )

    mahal_dist = np.sqrt(
        np.einsum(
            'ij,jk,ik->i',
            diff,
            inv_cov,
            diff
        )
    )

    valid["Score_Coherence"] = (
        100 *
        np.exp(
            -mahal_dist / 3
        )
    )
    # ============================================================
    # FINAL SCORE
    # ============================================================

    valid["Score_Final"] = (

          0.26 * valid["Score_Coherence"]

        + 0.16 * valid["Score_MultiZ"]

        + 0.10 * valid["Score_HistorySimilarity"]

        + 0.10 * valid["Score_Frequency"]

        + 0.04 * valid["Score_Rarity"]

        + 0.05 * valid["Score_PairFrequency"]

        + 0.04 * valid["Score_TripleFrequency"]

        + 0.03 * valid["Score_GapBalance"]

        + 0.03 * valid["Score_ColumnGap"]

        + 0.02 * valid["Score_Entropy"]

        + 0.09 * valid["Score_RecentFrequency"]

        + 0.03 * valid["Score_Category"]
      
    )

    # ============================================================
    # RANKING
    # ============================================================

    valid = valid.sort_values(
        "Score_Final",
        ascending=False
    )

    valid["Rank"] = np.arange(
        1,
        len(valid)+1
    )

    cols = [

        "N1","N2","N3","N4","N5",

        "Score_Coherence",

        "Score_MultiZ",

        "Score_HistorySimilarity",

        "Score_Frequency",

        "Score_Rarity",

        "Score_PairFrequency",

        "Score_TripleFrequency",

        "Score_GapBalance",

        "Score_ColumnGap",
  
        "Score_Entropy",  

        "Score_RecentFrequency",

        "Score_Category",

        "Feature_RepeatCount",

        "Feature_AgeMean",

        "Feature_AgeMax",

        "Feature_LastDrawDistance",

        "Score_Final",

        "Rank"

    ]
  
    valid = valid[cols]
    print("\n" + "="*60)
    print("UNIVERSE CHECK")
    print("="*60)

    print(f"TOTAL COMBINATIONS : {len(all_candidates):,}")
    print(f"FINAL CANDIDATES   : {len(valid):,}")
    print(f"REJECTED CANDIDATES: {len(rejected):,}")

    print(
        f"FINAL + REJECTED   : "
        f"{len(valid)+len(rejected):,}"
    )

    print(
        f"MISSING            : "
        f"{len(all_candidates)-len(valid)-len(rejected):,}"
    )

    print("\n===== FILTER FAIL COUNTS =====")

    for fname, fmask in filter_masks.items():

        print(
            f"{fname:<20}"
            f"{(~fmask).sum():,}"
        )

    valid.to_csv(
        "Final_Scored_Combinations.csv",
        index=False
    )	

    rejected.to_csv(
        "Rejected_Candidates.csv",
        index=False
    )
    elapsed = time.time() - pipeline_start_time

    print("\n" + "="*60)
    print(f"TOTAL EXECUTION TIME: {elapsed:.2f} seconds")
    print(f"TOTAL EXECUTION TIME: {elapsed/60:.2f} minutes")
    print("="*60)	
if __name__ == "__main__":

    try:
        history = pd.read_excel("history.xlsx")
        print(f"Rows: {len(history)}")

        if not RUN_FROM_BACKTEST:
            enable_console_logging()
        run_pipeline(history)

        print("FINISHED")
    
    except Exception as e:

        import traceback

        print("\nERROR OCCURRED:\n")
        traceback.print_exc()
    
    # input("\nPress Enter to exit...")
