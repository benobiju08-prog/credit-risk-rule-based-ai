import sys
import numpy as np
import pandas as pd
import os, glob
import matplotlib.pyplot as plt

SEED = 42
TARGET = "loan_status"          # 1 = default, 0 = repaid


OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
REQUIRED = ["person_age", "person_income", "person_home_ownership", "person_emp_length",
            "loan_intent", "loan_grade", "loan_amnt", "loan_int_rate", "loan_status",
            "loan_percent_income", "cb_person_default_on_file", "cb_person_cred_hist_length"]


def find_csv():
    """Locate the credit risk CSV automatically (Kaggle input folder, then local)."""
    hits = glob.glob("/kaggle/input/**/*.csv", recursive=True) + glob.glob("*.csv")
    for h in hits:
        if "credit" in os.path.basename(h).lower():
            return h
    if hits:
        return hits[0]
    raise FileNotFoundError("No CSV found. In Kaggle click 'Add Input' and add the "
                            "'Credit Risk Dataset'.")


# ----------------------------------------------------------------------------
# 1. Data loading, cleaning and splitting
# ----------------------------------------------------------------------------
def load_and_clean(path):
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"CSV {path} is missing columns: {missing}. Columns found: {list(df.columns)}")
    df = df.drop_duplicates()
    n0 = len(df)
    # Remove impossible values (known data-quality issues in this dataset)
    df = df[(df["person_age"] <= 100) & (df["person_emp_length"].fillna(0) <= 60)]
    # Impute missing values
    df["person_emp_length"] = df["person_emp_length"].fillna(df["person_emp_length"].median())
    df["loan_int_rate"] = df.groupby("loan_grade")["loan_int_rate"].transform(
        lambda s: s.fillna(s.median()))
    df["loan_int_rate"] = df["loan_int_rate"].fillna(df["loan_int_rate"].median())
    print(f"Rows after cleaning: {len(df)} (removed {n0 - len(df)}); "
          f"default rate = {df[TARGET].mean():.3f}")
    return df.reset_index(drop=True)


def stratified_split(df, test_size=0.3, seed=SEED):
    rng = np.random.default_rng(seed)
    test_idx = []
    for cls in df[TARGET].unique():
        idx = df.index[df[TARGET] == cls].to_numpy().copy()
        rng.shuffle(idx)
        test_idx.extend(idx[: int(len(idx) * test_size)])
    test = df.loc[test_idx]
    train = df.drop(index=test_idx)
    return train.reset_index(drop=True), test.reset_index(drop=True)


# ----------------------------------------------------------------------------
# 2. Evaluation metrics
# ----------------------------------------------------------------------------
def evaluate(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    tp = int((y_true & y_pred).sum()); tn = int((~y_true & ~y_pred).sum())
    fp = int((~y_true & y_pred).sum()); fn = int((y_true & ~y_pred).sum())
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return dict(Accuracy=acc, Precision=prec, Recall=rec, F1=f1,
                BalancedAcc=(rec + spec) / 2, TP=tp, FP=fp, TN=tn, FN=fn)


# ----------------------------------------------------------------------------
# 3. ALGORITHM 1 - Expert weighted-rule scoring system (forward chaining)
# ----------------------------------------------------------------------------
# Each rule: (description, condition(df) -> boolean Series, risk points).
# Rules are based on standard credit-risk reasoning (affordability, loan grade,
# pricing of risk, housing stability, credit history).
EXPERT_RULES = [
    ("IF loan_grade in {D,E,F,G} THEN +3", lambda d: d.loan_grade.isin(list("DEFG")), 3),
    ("IF loan_grade = C THEN +1",          lambda d: d.loan_grade == "C", 1),
    ("IF loan_percent_income >= 0.30 THEN +3", lambda d: d.loan_percent_income >= 0.30, 3),
    ("IF 0.20 <= loan_percent_income < 0.30 THEN +1",
     lambda d: (d.loan_percent_income >= 0.20) & (d.loan_percent_income < 0.30), 1),
    ("IF loan_int_rate >= 15 THEN +2",     lambda d: d.loan_int_rate >= 15, 2),
    ("IF 12 <= loan_int_rate < 15 THEN +1",
     lambda d: (d.loan_int_rate >= 12) & (d.loan_int_rate < 15), 1),
    ("IF home_ownership in {RENT,OTHER} THEN +2",
     lambda d: d.person_home_ownership.isin(["RENT", "OTHER"]), 2),
    ("IF home_ownership = OWN THEN -2",    lambda d: d.person_home_ownership == "OWN", -2),
    ("IF previous default on file THEN +1", lambda d: d.cb_person_default_on_file == "Y", 1),
    ("IF person_income < 30000 THEN +1",   lambda d: d.person_income < 30000, 1),
    ("IF loan_intent in {MEDICAL,DEBTCONSOLIDATION} THEN +1",
     lambda d: d.loan_intent.isin(["MEDICAL", "DEBTCONSOLIDATION"]), 1),
    ("IF employment length < 2 years THEN +1", lambda d: d.person_emp_length < 2, 1),
]


class ExpertRuleSystem:
    def __init__(self, rules=EXPERT_RULES):
        self.rules, self.threshold = rules, None

    def score(self, df):
        total = np.zeros(len(df))
        for _, cond, pts in self.rules:
            total += cond(df).to_numpy() * pts
        return total

    def fit_threshold(self, df):
        """Only the decision threshold is tuned on training data (maximise F1);
        the rules themselves stay fixed expert knowledge."""
        s, y = self.score(df), df[TARGET].to_numpy()
        best_t, best_f1 = None, -1
        for t in np.unique(s):
            f1 = evaluate(y, s >= t)["F1"]
            if f1 > best_f1:
                best_t, best_f1 = t, f1
        self.threshold = best_t
        return self

    def predict(self, df):
        return self.score(df) >= self.threshold


# ----------------------------------------------------------------------------
# 4. ALGORITHM 2 - Sequential covering rule induction
# ----------------------------------------------------------------------------
class SequentialCovering:
    """Learns an ordered set of IF (a AND b AND ...) THEN default rules.
    Numeric features are discretised into quantile bins; each rule is grown
    greedily by adding the condition with the best Laplace-corrected precision,
    then all examples it covers are removed (the 'separate-and-conquer' strategy)."""

    def __init__(self, n_bins=5, min_cov=30, min_prec=0.60, max_len=4, max_rules=15):
        self.n_bins, self.min_cov, self.min_prec = n_bins, min_cov, min_prec
        self.max_len, self.max_rules = max_len, max_rules
        self.rules, self.edges = [], {}

    def _discretise(self, df, fit=False):
        out = pd.DataFrame(index=df.index)
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 10:
                if fit:
                    e = np.unique(np.quantile(df[col], np.linspace(0, 1, self.n_bins + 1)[1:-1]))
                    self.edges[col] = e
                out[col] = ["bin%d" % b for b in np.digitize(df[col], self.edges[col])]
            else:
                out[col] = df[col].astype(str)
        return out

    def _masks(self, X):
        return {(c, v): (X[c] == v).to_numpy() for c in X.columns for v in X[c].unique()}

    def _grow_rule(self, masks, y, active):
        rule, covered, used, cur = [], active.copy(), set(), -1.0
        while len(rule) < self.max_len:
            best = None
            for (f, v), m in masks.items():
                if f in used:
                    continue
                c = covered & m
                n = int(c.sum())
                if n < self.min_cov:
                    continue
                p = int((c & y).sum())
                score = (p + 1) / (n + 2)               # Laplace precision
                if best is None or (score, p) > (best[0], best[1]):
                    best = (score, p, (f, v), c)
            if best is None or (rule and best[0] <= cur):
                break
            cur, covered = best[0], best[3]
            rule.append(best[2]); used.add(best[2][0])
        return rule, cur, covered

    def fit(self, df):
        y = df[TARGET].to_numpy().astype(bool)
        X = self._discretise(df.drop(columns=[TARGET]), fit=True)
        masks, active = self._masks(X), np.ones(len(df), dtype=bool)
        self.rules = []
        while len(self.rules) < self.max_rules and (active & y).sum() >= self.min_cov:
            rule, prec, cov = self._grow_rule(masks, y, active)
            if not rule or prec < self.min_prec:
                break
            self.rules.append((rule, prec, int(cov.sum())))
            active &= ~cov
        return self

    def predict(self, df):
        X = self._discretise(df.drop(columns=[TARGET], errors="ignore"))
        pred = np.zeros(len(df), dtype=bool)
        for rule, _, _ in self.rules:
            fired = np.ones(len(df), dtype=bool)
            for f, v in rule:
                fired &= (X[f] == v).to_numpy()
            pred |= fired
        return pred

    def describe(self):
        lines = []
        for i, (rule, prec, n) in enumerate(self.rules, 1):
            cond = " AND ".join(f"{f} = {v}" for f, v in rule)
            lines.append(f"R{i}: IF {cond} THEN default  (train precision {prec:.2f}, covers {n})")
        return "\n".join(lines)

    def bin_ranges(self):
        return {c: [float(round(x, 2)) for x in e] for c, e in self.edges.items()}


# ----------------------------------------------------------------------------
# 5. Experiment
# ----------------------------------------------------------------------------
def main(path):
    df = load_and_clean(path)
    train, test = stratified_split(df)
    print(f"Train: {len(train)}  Test: {len(test)}\n")
    results = {}

    # Baseline: always predict the majority class (non-default)
    results["Majority baseline"] = evaluate(test[TARGET], np.zeros(len(test)))

    # Algorithm 1
    expert = ExpertRuleSystem().fit_threshold(train)
    print(f"Expert system threshold (tuned on train): score >= {expert.threshold}")
    results["Expert rules"] = evaluate(test[TARGET], expert.predict(test))

    # Algorithm 2
    sc = SequentialCovering().fit(train)
    print("\nInduced rules:\n" + sc.describe())
    print("\nBin edges used:", sc.bin_ranges())
    results["Sequential covering"] = evaluate(test[TARGET], sc.predict(test))

    table = pd.DataFrame(results).T
    table.insert(0, "Rules", [0, len(EXPERT_RULES), len(sc.rules)])
    print("\n=== Test-set results ===")
    print(table.round(3).to_string())
    table.round(4).to_csv(os.path.join(OUT_DIR, "results.csv"))

    # Figure: metric comparison
    metrics = ["Accuracy", "Precision", "Recall", "F1", "BalancedAcc"]
    x, w = np.arange(len(metrics)), 0.27
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, name in enumerate(table.index):
        ax.bar(x + (i - 1) * w, table.loc[name, metrics].astype(float), w, label=name)
    ax.set_xticks(x); ax.set_xticklabels(metrics)
    ax.set_ylabel("Score"); ax.set_ylim(0, 1)
    ax.set_title("Test-set performance of the rule-based systems")
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "metrics_comparison.png"), dpi=200)
    plt.show()

    # Sensitivity: effect of min_prec on the induced rule set (for discussion)
    print("\n=== Sensitivity of sequential covering to min_prec ===")
    for mp in (0.4, 0.5, 0.6, 0.7, 0.8):
        m = SequentialCovering(min_prec=mp).fit(train)
        r = evaluate(test[TARGET], m.predict(test))
        print(f"min_prec={mp}: rules={len(m.rules):2d}  P={r['Precision']:.3f}  "
              f"R={r['Recall']:.3f}  F1={r['F1']:.3f}")


main(find_csv())