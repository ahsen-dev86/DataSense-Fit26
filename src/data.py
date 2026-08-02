"""Loading, feature partitioning, and subset construction."""
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from . import config as C


def load_frame() -> pd.DataFrame:
    if not C.PARQUET.exists():
        raise FileNotFoundError(
            f"{C.PARQUET} not found. The DataSense archive is not redistributed "
            "with this repository; see README section 'Getting the data'."
        )
    return pd.read_parquet(C.PARQUET)


def load_partition() -> dict:
    """Invert the released column->role map into role->[columns].

    The dataset's own prefixes define the modality split. We do not construct
    it by hand, which removes the objection that the split was chosen to
    flatter the result.
    """
    with open(C.PARTITION) as f:
        raw = json.load(f)
    roles = raw["partition"] if "partition" in raw else raw

    by_role: dict[str, list[str]] = {}
    for col, role in roles.items():
        by_role.setdefault(role, []).append(col)
    return by_role


def feature_sets(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (NET, SEN). Falls back to prefix rules if the JSON is absent."""
    try:
        by_role = load_partition()
        net, sen = by_role["NET"], by_role["SEN"]
    except (FileNotFoundError, KeyError):
        drop_exact = {"device_name", "device_mac", "label1", "label2",
                      "label3", "label4", "label_full"}
        net = [c for c in df.columns
               if c.startswith("network_") and c not in drop_exact
               and pd.api.types.is_numeric_dtype(df[c])]
        sen = [c for c in df.columns
               if c.startswith("log_") and pd.api.types.is_numeric_dtype(df[c])]

    assert len(net) == 64, f"expected 64 NET features, got {len(net)}"
    assert len(sen) == 7, f"expected 7 SEN features, got {len(sen)}"
    return net, sen


def load_publishers() -> list[str]:
    """The 14 of 38 devices that ever publish MQTT."""
    with open(C.PUBLISHERS) as f:
        pubs = json.load(f)
    return pubs["devices"] if isinstance(pubs, dict) else list(pubs)


def attack_only(df: pd.DataFrame) -> pd.DataFrame:
    """Drop benign.

    Benign and attack were captured months apart, so any benign-vs-attack task
    on this release measures capture session, not attack. Every experiment in
    the paper is attack-only for that reason.
    """
    return df[df[C.LABEL_COLUMN] != C.BENIGN_LABEL].reset_index(drop=True)


def encode(frame: pd.DataFrame):
    """Return (y, class_names, groups)."""
    le = LabelEncoder()
    y = le.fit_transform(frame[C.LABEL_COLUMN])
    return y, le.classes_, frame[C.GROUP_COLUMN].values


def matrix(frame: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return frame[cols].to_numpy(dtype=np.float32)


def publisher_subset(frame: pd.DataFrame) -> pd.DataFrame:
    pubs = set(load_publishers())
    return frame[frame["device_name"].isin(pubs)].reset_index(drop=True)
