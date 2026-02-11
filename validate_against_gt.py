#!/usr/bin/env python3
import argparse
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


HYPHEN_TRANSLATION = str.maketrans(
    {
        "－": "-",
        "ー": "-",
        "―": "-",
        "‐": "-",
        "—": "-",
        "–": "-",
        "ｰ": "-",
        "−": "-",
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Order-first validation of OCR output against GT CSV.")
    parser.add_argument("--ocr", default="/data/output.csv", help="OCR result CSV path.")
    parser.add_argument(
        "--gt",
        default="/data/機器表と電力制御盤表.xlsx のコピー.xlsx - 電力制御盤４列のみ.csv",
        help="Ground-truth CSV path.",
    )
    parser.add_argument("--out", default="/data/validation_report.csv", help="Validation report CSV path.")
    parser.add_argument("--tolerance", type=float, default=0.05, help="kW numeric tolerance for match.")
    parser.add_argument("--swap-threshold", type=float, default=0.30, help="If kw_diff is above this, try adjacent swap.")
    parser.add_argument("--top-n", type=int, default=25, help="Top mismatch rows to print.")
    return parser.parse_args()


def read_csv_auto(path: str) -> pd.DataFrame:
    last_error: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "cp932"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise RuntimeError(f"Failed to read CSV: {path} ({last_error})")


def normalize_equip_no(value: object) -> str:
    cleaned = str(value or "").strip().upper().translate(HYPHEN_TRANSLATION)
    cleaned = re.sub(r"[|()\[\]{}・\.,]", "", cleaned)
    cleaned = re.sub(r"\s+", "", cleaned)
    cleaned = re.sub(r"[^A-Z0-9-]", "", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")

    cleaned = re.sub(r"^(?:[0OV]{1,5})(?=[A-Z]{1,4}-)", "", cleaned)
    cleaned = re.sub(r"(?<=\d)O(?=\d|$|-)", "0", cleaned)
    cleaned = re.sub(r"(?<=\d)I(?=\d|$|-)", "1", cleaned)
    cleaned = re.sub(r"(?<=\d)S(?=\d|$|-)", "5", cleaned)
    cleaned = re.sub(r"(^|-)O(?=\d)", r"\g<1>0", cleaned)
    cleaned = re.sub(r"(^|-)I(?=\d)", r"\g<1>1", cleaned)

    patterns = [
        r"([A-Z]{1,4}-[A-Z0-9]{1,4}-\d{1,3})",
        r"([A-Z]{1,4}\d?-\d{1,3})",
        r"([A-Z]{1,4}-\d{1,3})",
    ]
    for pat in patterns:
        m = re.search(pat, cleaned)
        if m:
            cleaned = m.group(1)
            break

    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    return cleaned


def parse_kw_number(value: object) -> float:
    text = str(value or "").strip()
    if not text:
        return np.nan
    m = re.search(r"\d+(?:\.\d+)?", text)
    if not m:
        return np.nan
    try:
        return float(m.group(0))
    except ValueError:
        return np.nan


def lev_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def side_label_to_en(value: object) -> str:
    s = str(value or "").strip()
    if s in {"左", "left", "LEFT", "L", "l"}:
        return "left"
    if s in {"右", "right", "RIGHT", "R", "r"}:
        return "right"
    return ""


def build_gt_sequence(df: pd.DataFrame) -> pd.DataFrame:
    gt_id_col = "機器記号" if "機器記号" in df.columns else "機器番号"
    if gt_id_col not in df.columns:
        raise SystemExit("Ground-truth CSV must include '機器記号' or '機器番号'.")
    if "容量(kW)" not in df.columns:
        raise SystemExit("Ground-truth CSV must include '容量(kW)'.")

    gt = df[[gt_id_col, "機器名称", "電圧(V)", "容量(kW)"]].copy().replace({np.nan: ""})
    gt = gt[
        (gt[gt_id_col].astype(str).str.strip() != "")
        | (gt["機器名称"].astype(str).str.strip() != "")
        | (gt["電圧(V)"].astype(str).str.strip() != "")
        | (gt["容量(kW)"].astype(str).str.strip() != "")
    ].copy()
    gt["gt_row_order"] = np.arange(len(gt))
    gt["機器番号_raw"] = gt[gt_id_col].astype(str)
    gt["equip_no_norm"] = gt["機器番号_raw"].map(normalize_equip_no)
    gt["gt_kw"] = gt["容量(kW)"].map(parse_kw_number)
    gt = gt[gt["gt_kw"].notna()].reset_index(drop=True)
    gt["gt_row_order"] = np.arange(len(gt))
    return gt


def build_ocr_sequence(df: pd.DataFrame) -> pd.DataFrame:
    if "容量(kW)" not in df.columns:
        raise SystemExit("OCR CSV must include '容量(kW)'.")

    ocr = df.copy().replace({np.nan: ""})
    ocr["side_en"] = ocr.get("面(左/右)", "").map(side_label_to_en)
    ocr["row_y_num"] = pd.to_numeric(ocr.get("row_y", ""), errors="coerce")
    ocr["ocr_kw"] = ocr["容量(kW)"].map(parse_kw_number)
    ocr["機器番号_raw"] = ocr.get("機器番号", "").astype(str)
    ocr["equip_no_norm"] = ocr["機器番号_raw"].map(normalize_equip_no)
    if "容量_raw" not in ocr.columns:
        ocr["容量_raw"] = ocr["容量(kW)"]

    ocr = ocr[(ocr["ocr_kw"].notna()) & (ocr["side_en"].isin(["left", "right"]))].copy()
    ocr = ocr.sort_values(["side_en", "row_y_num"]).reset_index(drop=True)
    ocr["row_index"] = ocr.groupby("side_en").cumcount()
    return ocr


def orientation_score(gt_kw: List[float], ocr_left_kw: List[float], ocr_right_kw: List[float], left_first: bool) -> float:
    n = len(gt_kw)
    n_left = len(ocr_left_kw)
    n_right = len(ocr_right_kw)

    if left_first:
        left_seq = gt_kw[: min(n_left, n)]
        right_seq = gt_kw[min(n_left, n) :]
    else:
        right_seq = gt_kw[: min(n_right, n)]
        left_seq = gt_kw[min(n_right, n) :]

    def seq_cost(a: List[float], b: List[float]) -> float:
        m = min(len(a), len(b))
        if m == 0:
            return abs(len(a) - len(b)) * 2.0
        diff = sum(abs(a[i] - b[i]) for i in range(m))
        penalty = abs(len(a) - len(b)) * 2.0
        return diff + penalty

    return seq_cost(left_seq, ocr_left_kw) + seq_cost(right_seq, ocr_right_kw)


def assign_gt_sides(gt: pd.DataFrame, ocr: pd.DataFrame) -> pd.DataFrame:
    ocr_left = ocr[ocr["side_en"] == "left"]
    ocr_right = ocr[ocr["side_en"] == "right"]

    gt_kw = gt["gt_kw"].astype(float).tolist()
    left_kw = ocr_left["ocr_kw"].astype(float).tolist()
    right_kw = ocr_right["ocr_kw"].astype(float).tolist()

    score_left_first = orientation_score(gt_kw, left_kw, right_kw, left_first=True)
    score_right_first = orientation_score(gt_kw, left_kw, right_kw, left_first=False)
    left_first = score_left_first <= score_right_first

    n = len(gt)
    n_left = len(left_kw)
    n_right = len(right_kw)
    labels = []
    if left_first:
        labels.extend(["left"] * min(n_left, n))
        labels.extend(["right"] * max(0, n - len(labels)))
    else:
        labels.extend(["right"] * min(n_right, n))
        labels.extend(["left"] * max(0, n - len(labels)))

    gt = gt.copy()
    gt["side_en"] = labels[:n]
    gt["row_index"] = gt.groupby("side_en").cumcount()
    gt["side"] = gt["side_en"].map({"left": "左", "right": "右"})
    gt["side_assignment_mode"] = "left_first" if left_first else "right_first"
    return gt


def kw_diff(a: float, b: float) -> float:
    if math.isnan(a) or math.isnan(b):
        return float("inf")
    return abs(a - b)


def optimize_adjacent_swaps(gt_side: pd.DataFrame, ocr_side: pd.DataFrame, swap_threshold: float) -> Tuple[Dict[int, int], Dict[int, bool]]:
    n = min(len(gt_side), len(ocr_side))
    mapping = {i: i for i in range(n)}
    swapped_flag = {i: False for i in range(n)}

    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            a = mapping[i]
            b = mapping[i + 1]
            d1 = kw_diff(float(gt_side.iloc[i]["gt_kw"]), float(ocr_side.iloc[a]["ocr_kw"]))
            d2 = kw_diff(float(gt_side.iloc[i + 1]["gt_kw"]), float(ocr_side.iloc[b]["ocr_kw"]))
            current = d1 + d2

            if d1 <= swap_threshold and d2 <= swap_threshold:
                continue

            sd1 = kw_diff(float(gt_side.iloc[i]["gt_kw"]), float(ocr_side.iloc[b]["ocr_kw"]))
            sd2 = kw_diff(float(gt_side.iloc[i + 1]["gt_kw"]), float(ocr_side.iloc[a]["ocr_kw"]))
            swapped = sd1 + sd2

            if swapped + 1e-9 < current:
                mapping[i], mapping[i + 1] = b, a
                swapped_flag[i] = True
                swapped_flag[i + 1] = True
                improved = True

    return mapping, swapped_flag


def build_report(gt: pd.DataFrame, ocr: pd.DataFrame, tolerance: float, swap_threshold: float) -> pd.DataFrame:
    report_rows = []

    for side_en in ["left", "right"]:
        gt_side = gt[gt["side_en"] == side_en].sort_values("row_index").reset_index(drop=True)
        ocr_side = ocr[ocr["side_en"] == side_en].sort_values("row_index").reset_index(drop=True)

        mapping, swapped = optimize_adjacent_swaps(gt_side, ocr_side, swap_threshold)
        n = max(len(gt_side), len(ocr_side))

        for i in range(n):
            gt_exists = i < len(gt_side)
            ocr_pos = mapping.get(i, i)
            ocr_exists = ocr_pos < len(ocr_side)

            if gt_exists:
                g = gt_side.iloc[i]
                gt_no_raw = g["機器番号_raw"]
                gt_no_norm = g["equip_no_norm"]
                gt_kw = float(g["gt_kw"])
                side_jp = g["side"]
                row_index = int(g["row_index"])
            else:
                gt_no_raw = ""
                gt_no_norm = ""
                gt_kw = np.nan
                side_jp = "左" if side_en == "left" else "右"
                row_index = i

            if ocr_exists:
                o = ocr_side.iloc[ocr_pos]
                ocr_no_raw = o["機器番号_raw"]
                ocr_no_norm = o["equip_no_norm"]
                ocr_kw = float(o["ocr_kw"])
                raw_kw = o["容量_raw"]
                row_y = float(o["row_y_num"])
            else:
                ocr_no_raw = ""
                ocr_no_norm = ""
                ocr_kw = np.nan
                raw_kw = ""
                row_y = np.nan

            diff = kw_diff(gt_kw, ocr_kw)
            if not gt_exists:
                reason = "gt_row_missing"
            elif not ocr_exists:
                reason = "ocr_row_missing"
            elif diff > tolerance:
                reason = "kw_diff"
            else:
                reason = ""

            if gt_no_norm and ocr_no_norm:
                equip_dist = lev_distance(gt_no_norm, ocr_no_norm)
            else:
                equip_dist = np.nan

            report_rows.append(
                {
                    "side": side_jp,
                    "row_index": row_index,
                    "swapped_flag": bool(swapped.get(i, False)),
                    "機器番号": gt_no_raw,
                    "equip_no_norm": gt_no_norm,
                    "ocr_equip_no_raw": ocr_no_raw,
                    "ocr_equip_no_norm": ocr_no_norm,
                    "gt_kw": gt_kw,
                    "ocr_kw": ocr_kw,
                    "kw_diff": diff if math.isfinite(diff) else np.nan,
                    "equip_no_edit_distance": equip_dist,
                    "raw_kw": raw_kw,
                    "row_y": row_y,
                    "match": bool(gt_exists and ocr_exists and diff <= tolerance),
                    "unmatched_reason": reason,
                    "matched_by": "row_index_swap" if swapped.get(i, False) else "row_index",
                }
            )

    report = pd.DataFrame(report_rows)
    report = report.sort_values(["side", "row_index"]).reset_index(drop=True)
    return report


def print_summary(report: pd.DataFrame, top_n: int) -> None:
    total = len(report)
    matched = int(report["match"].sum())
    mismatched = total - matched
    rate = (matched / total * 100.0) if total else 0.0

    exact_eq = int(((report["equip_no_edit_distance"] == 0) & report["match"]).sum())
    fuzzy_eq = int(((report["equip_no_edit_distance"].fillna(99) <= 2) & (report["equip_no_edit_distance"].fillna(99) > 0) & report["match"]).sum())
    swapped_count = int(report["swapped_flag"].sum())

    reasons = Counter(report.loc[~report["match"], "unmatched_reason"].fillna("unmatched").astype(str).tolist())

    print(f"Compared rows: {total}")
    print(f"Matched rows: {matched}")
    print(f"Unmatched rows: {mismatched}")
    print(f"Match rate: {rate:.2f}%")
    print(f"Exact equip_no matches (matched rows): {exact_eq}")
    print(f"Fuzzy-like equip_no matches (dist<=2, matched rows): {fuzzy_eq}")
    print(f"Swapped rows used: {swapped_count}")

    if reasons:
        print("Unmatched breakdown:")
        for k, v in reasons.most_common():
            print(f"  - {k}: {v}")

    mismatch_view = report[~report["match"]].copy()
    mismatch_view["sort_diff"] = mismatch_view["kw_diff"].fillna(10**9)
    mismatch_view = mismatch_view.sort_values("sort_diff", ascending=False).head(top_n)
    if len(mismatch_view):
        print("\nTop mismatches:")
        print(
            mismatch_view[
                [
                    "side",
                    "row_index",
                    "機器番号",
                    "gt_kw",
                    "ocr_equip_no_raw",
                    "ocr_kw",
                    "kw_diff",
                    "equip_no_edit_distance",
                    "swapped_flag",
                    "unmatched_reason",
                ]
            ].to_string(index=False)
        )


def main() -> None:
    args = parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    gt_df = read_csv_auto(args.gt)
    ocr_df = read_csv_auto(args.ocr)

    gt = build_gt_sequence(gt_df)
    ocr = build_ocr_sequence(ocr_df)
    gt = assign_gt_sides(gt, ocr)

    report = build_report(gt, ocr, args.tolerance, args.swap_threshold)
    report.to_csv(args.out, index=False, encoding="utf-8")
    print_summary(report, args.top_n)


if __name__ == "__main__":
    main()
