"""Leakage-safe preparation of Edge-IIoTset (ML-EdgeIIoT-dataset.csv, 157,800 records).

1. Read every field as text.
2. Drop the 15 identifier / payload / timestamp fields listed in the dataset recipe.
3. Drop fields that identify capture sessions rather than behaviour (checksums, raw sequence and
   acknowledgement numbers, stream and ICMP counters) and the two DNS-name fields, whose content is
   shifted between columns in normal records.
4. Canonicalise absent-value placeholders ('0', '0.0', '', 'nan', 'None', 'null') to one token,
   which removes the '0' versus '0.0' serialisation artifact that separates normal from attack rows.
5. Convert numeric fields to float; keep the remaining text fields as categorical.
6. Remove exact duplicate records (features + label) and records whose features occur with both labels.
7. Report the single-field class separability (cross-validated balanced accuracy of a small tree on that
   field alone) and drop any field above 0.999.
8. Fixed 70/30 split stratified by attack category (random_state = 2026), used for every experiment.
"""
import paths as _P
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SRC = str(_P.DATA / "edge" / "ML-EdgeIIoT-dataset.csv")
OUT = str(_P.DATA / "edge") + "/"
RECIPE_DROP = ["frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
               "http.file_data", "http.request.full_uri", "icmp.transmit_timestamp", "http.request.uri.query",
               "tcp.options", "tcp.payload", "tcp.srcport", "tcp.dstport", "udp.port", "mqtt.msg"]
SESSION_DROP = ["icmp.checksum", "tcp.checksum", "tcp.ack_raw", "udp.stream", "icmp.seq_le",
                "dns.qry.name", "dns.qry.name.len"]
PLACEHOLDERS = {"0", "0.0", "", "nan", "NaN", "None", "null", "NULL"}
CATEGORY = {"DDoS_UDP": "DDoS", "DDoS_ICMP": "DDoS", "DDoS_HTTP": "DDoS", "DDoS_TCP": "DDoS",
            "SQL_injection": "Injection", "XSS": "Injection", "Uploading": "Injection",
            "Backdoor": "Malware", "Password": "Malware", "Ransomware": "Malware",
            "MITM": "MITM", "Fingerprinting": "Scanning", "Port_Scanning": "Scanning",
            "Vulnerability_scanner": "Scanning", "Normal": "Normal"}


def separability(col, y):
    """5-fold cross-validated balanced accuracy of a 16-leaf decision tree trained on this field alone
    (0.5 = no information, 1.0 = the field alone separates normal from attack records)."""
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.model_selection import cross_val_score
    x = pd.to_numeric(col, errors="coerce")
    if x.isna().any():
        x = col.astype("category").cat.codes
    clf = DecisionTreeClassifier(max_leaf_nodes=16, random_state=0)
    return cross_val_score(clf, x.values.reshape(-1, 1), y.values, cv=5, scoring="balanced_accuracy").mean()


def main():
    d = pd.read_csv(SRC, dtype=str, keep_default_na=False)
    log = {"raw_records": len(d)}
    y_type = d.pop("Attack_type").str.strip()
    y = d.pop("Attack_label").astype(int)
    d = d.drop(columns=RECIPE_DROP + SESSION_DROP)
    d = d.apply(lambda c: c.str.strip().where(~c.str.strip().isin(PLACEHOLDERS), "0"))
    num_cols, cat_cols = [], []
    for c in d.columns:
        if pd.to_numeric(d[c], errors="coerce").notna().all():
            num_cols.append(c)
        else:
            cat_cols.append(c)
    for c in num_cols:
        d[c] = d[c].astype(float)
    d["Attack_type"], d["label"] = y_type.values, y.values
    feats = num_cols + cat_cols
    n0 = len(d)
    d = d.drop_duplicates()
    log["exact_duplicates_removed"] = n0 - len(d)
    key = d[feats].astype(str).agg("|".join, axis=1)
    conflict = key.map(d.groupby(key)["label"].nunique()) > 1
    log["conflicting_records_removed"] = int(conflict.sum())
    d = d[~conflict.values]
    sep = {c: float(separability(d[c].astype(str), d["label"])) for c in feats}
    base = 0.5
    drop_sep = [c for c, v in sep.items() if v > 0.999]
    log.update(majority_baseline=base, separability=sep, dropped_separators=drop_sep)
    feats = [c for c in feats if c not in drop_sep]
    num_cols = [c for c in num_cols if c in feats]
    cat_cols = [c for c in cat_cols if c in feats]
    d = d[feats + ["Attack_type", "label"]].reset_index(drop=True)
    d["category"] = d["Attack_type"].map(CATEGORY)
    log["clean_type_counts"] = d["Attack_type"].value_counts().to_dict()
    tr, te = train_test_split(d, test_size=0.3, stratify=d["category"], random_state=2026)
    tr.to_csv(OUT + "edge_train.csv", index=False)
    te.to_csv(OUT + "edge_test.csv", index=False)
    log.update(clean_records=len(d), num_cols=num_cols, cat_cols=cat_cols,
               train=dict(n=len(tr), normal=int((tr.label == 0).sum()), attack=int((tr.label == 1).sum())),
               test=dict(n=len(te), normal=int((te.label == 0).sum()), attack=int((te.label == 1).sum())),
               test_types=te["Attack_type"].value_counts().to_dict(),
               test_categories=te["category"].value_counts().to_dict())
    json.dump(log, open(OUT + "edge_prep_log.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in log.items() if k != "separability"}, indent=1))
    print("max separability", max(sep.values()), "baseline", base)
    print(sorted(sep.items(), key=lambda kv: -kv[1])[:8])


if __name__ == "__main__":
    main()
