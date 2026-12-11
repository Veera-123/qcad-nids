"""Loading and preprocessing of NSL-KDD and UNSW-NB15 (official train / test files).

All transforms are fitted on NORMAL training traffic only (one-class setting).
"""
import paths as _P
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA

DATA = str(_P.DATA) + "/"

KDD_COLS = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
            "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
            "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
            "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
            "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
            "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
            "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
            "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
            "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
            "attack", "difficulty"]


def load_raw(name):
    if name == "NSL-KDD":
        tr = pd.read_csv(DATA + "KDDTrain+.txt", names=KDD_COLS)
        te = pd.read_csv(DATA + "KDDTest+.txt", names=KDD_COLS)
        cat = ["protocol_type", "service", "flag"]
        ytr = (tr.attack != "normal").astype(int).values
        yte = (te.attack != "normal").astype(int).values
        atk_te = te.attack.values
        tr = tr.drop(columns=["attack", "difficulty"])
        te = te.drop(columns=["attack", "difficulty"])
    elif name == "UNSW-NB15":
        tr = pd.read_csv(DATA + "UNSW_NB15_training-set.csv")
        te = pd.read_csv(DATA + "UNSW_NB15_testing-set.csv")
        tr.columns = [c.strip().lstrip("﻿") for c in tr.columns]
        te.columns = [c.strip().lstrip("﻿") for c in te.columns]
        cat = ["proto", "service", "state"]
        ytr, yte = tr.label.values.astype(int), te.label.values.astype(int)
        atk_te = te.attack_cat.fillna("Normal").str.strip().values
        tr = tr.drop(columns=["id", "attack_cat", "label"])
        te = te.drop(columns=["id", "attack_cat", "label"])
    elif name == "Edge-IIoTset":
        import json
        log = json.load(open(DATA + "edge/edge_prep_log.json"))
        tr = pd.read_csv(DATA + "edge/edge_train.csv", dtype={c: str for c in log["cat_cols"]}, keep_default_na=False)
        te = pd.read_csv(DATA + "edge/edge_test.csv", dtype={c: str for c in log["cat_cols"]}, keep_default_na=False)
        cat = log["cat_cols"]
        ytr, yte = tr.label.values.astype(int), te.label.values.astype(int)
        atk_te = te.category.values
        tr = tr.drop(columns=["Attack_type", "label", "category"])
        te = te.drop(columns=["Attack_type", "label", "category"])
    else:
        raise ValueError(name)
    return tr, ytr, te, yte, atk_te, cat


class Preprocessor:
    """one-hot(categorical) + log1p(numeric) -> z-score -> PCA(n) -> unit-variance, clipped at +-3."""

    def __init__(self, n_components, cat_cols, seed=0):
        self.n, self.cat, self.seed = n_components, cat_cols, seed

    def _num(self, df):
        num = df.drop(columns=self.cat).astype(float).values
        return np.sign(num) * np.log1p(np.abs(num))

    def fit(self, df):
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(df[self.cat])
        Z = np.hstack([self._num(df), self.ohe.transform(df[self.cat])])
        self.keep = Z.std(0) > 0
        self.sc = StandardScaler().fit(Z[:, self.keep])
        P = self.sc.transform(Z[:, self.keep])
        self.pca = PCA(self.n, random_state=self.seed).fit(P)
        T = self.pca.transform(P)
        self.std = T.std(0) + 1e-12
        return self

    def full(self, df):
        Z = np.hstack([self._num(df), self.ohe.transform(df[self.cat])])
        return self.sc.transform(Z[:, self.keep])

    def transform(self, df):
        T = self.pca.transform(self.full(df)) / self.std
        return np.clip(T, -3, 3)


def make_split(name, seed, n_qubits, m_train=1000, m_val=500, n_test_norm=2000, n_test_att=2000,
               full_test=False, cache={}):
    """Return a seeded experimental split.

    train : m_train normal flows from the official training file (model fitting)
    val   : m_val held-out normal flows from the training file (label-free calibration)
    test  : n_test_norm normal + n_test_att attack flows from the official test file
    """
    if name not in cache:
        cache[name] = load_raw(name)
    tr, ytr, te, yte, atk, cat = cache[name]
    rng = np.random.default_rng(seed)
    norm_idx = np.flatnonzero(ytr == 0)
    fit_idx = rng.choice(norm_idx, size=min(20000, len(norm_idx)), replace=False)
    pp = Preprocessor(n_qubits, cat, seed).fit(tr.iloc[fit_idx])
    pick = rng.choice(fit_idx, size=m_train + m_val, replace=False)
    i_tr, i_va = pick[:m_train], pick[m_train:]
    n_bal = min(n_test_norm, n_test_att, int((yte == 0).sum()))
    tn = rng.choice(np.flatnonzero(yte == 0), n_bal, replace=False)
    ta = rng.choice(np.flatnonzero(yte == 1), n_bal, replace=False)
    i_te = np.arange(len(yte)) if full_test else np.concatenate([tn, ta])
    out = dict(Xtr=pp.transform(tr.iloc[i_tr]), Xva=pp.transform(tr.iloc[i_va]),
               Xte=pp.transform(te.iloc[i_te]), yte=yte[i_te], atk=atk[i_te],
               evr=pp.pca.explained_variance_ratio_.sum(), pp=pp,
               Ftr=pp.full(tr.iloc[i_tr]), Fva=pp.full(tr.iloc[i_va]), Fte=pp.full(te.iloc[i_te]))
    return out


if __name__ == "__main__":
    for nm in ["NSL-KDD", "UNSW-NB15", "Edge-IIoTset"]:
        tr, ytr, te, yte, atk, cat = load_raw(nm)
        print(nm, "train", tr.shape, "attack frac %.3f" % ytr.mean(), "test", te.shape,
              "attack frac %.3f" % yte.mean(), "attack types in test:", len(set(atk)) - 1)
        s = make_split(nm, 0, 8)
        print("  split", s["Xtr"].shape, s["Xte"].shape, "PCA EVR(8)=%.3f" % s["evr"], "full dim", s["Ftr"].shape[1])
