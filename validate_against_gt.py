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
    parser.add_argument("--set-diff-out", default="/data/set_diff.csv", help="Set difference CSV output path.")
    parser.add_argument("--coverage-out", default="/data/coverage_report.txt", help="Coverage report text output path.")
    parser.add_argument(
        "--coverage-csv-out",
        default="/data/coverage_complete.csv",
        help="GT-covered complete CSV output path.",
    )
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


def detect_gt_id_col(df: pd.DataFrame) -> str:
    gt_id_col = "機器記号" if "機器記号" in df.columns else "機器番号"
    if gt_id_col not in df.columns:
        raise SystemExit("Ground-truth CSV must include '機器記号' or '機器番号'.")
    return gt_id_col


def col_or_empty(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return df[col]
    return pd.Series([""] * len(df), index=df.index)


def build_gt_sequence(df: pd.DataFrame) -> pd.DataFrame:
    gt_id_col = detect_gt_id_col(df)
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
    ocr["side_en"] = col_or_empty(ocr, "面(左/右)").map(side_label_to_en)
    ocr["row_y_num"] = pd.to_numeric(col_or_empty(ocr, "row_y"), errors="coerce")
    ocr["ocr_kw"] = ocr["容量(kW)"].map(parse_kw_number)
    ocr["機器番号_raw"] = col_or_empty(ocr, "機器番号").astype(str)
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


def build_normalized_counter(df: pd.DataFrame, col: str) -> Counter:
    series = df[col].fillna("").astype(str).str.strip()
    series = series[series != ""]
    return Counter(series.tolist())


def build_set_diff(gt: pd.DataFrame, ocr: pd.DataFrame) -> Tuple[pd.DataFrame, Counter, Counter]:
    gt_counter = build_normalized_counter(gt, "equip_no_norm")
    ocr_counter = build_normalized_counter(ocr, "equip_no_norm")

    gt_set = set(gt_counter.keys())
    ocr_set = set(ocr_counter.keys())

    rows = []
    for equip in sorted(gt_set - ocr_set):
        rows.append(
            {
                "diff_type": "gt_only",
                "equip_no_norm": equip,
                "gt_count": int(gt_counter[equip]),
                "ocr_count": 0,
            }
        )
    for equip in sorted(ocr_set - gt_set):
        rows.append(
            {
                "diff_type": "ocr_only",
                "equip_no_norm": equip,
                "gt_count": 0,
                "ocr_count": int(ocr_counter[equip]),
            }
        )

    set_diff = pd.DataFrame(rows, columns=["diff_type", "equip_no_norm", "gt_count", "ocr_count"])
    return set_diff, gt_counter, ocr_counter


def estimate_gap_reason(
    row: pd.Series,
    gap_type: str,
    gt_counter: Counter,
    ocr_counter: Counter,
) -> str:
    if gap_type == "ocr_only":
        raw_no = str(row.get("ocr_equip_no_raw", "") or "").strip()
        norm_no = str(row.get("ocr_equip_no_norm", "") or "").strip()
        raw_kw = str(row.get("raw_kw", "") or "").strip()
        if not raw_no and not raw_kw:
            return "空行"
        if norm_no and ocr_counter.get(norm_no, 0) > 1:
            return "重複"
        if not norm_no:
            return "継承誤り"
        if norm_no in gt_counter:
            return "重複"
        return "継承誤り"

    raw_no = str(row.get("機器番号", "") or "").strip()
    norm_no = str(row.get("equip_no_norm", "") or "").strip()
    if not raw_no and pd.isna(row.get("gt_kw", np.nan)):
        return "空行"
    if norm_no and gt_counter.get(norm_no, 0) > 1:
        return "重複"
    if not norm_no:
        return "継承誤り"
    if norm_no in ocr_counter:
        return "重複"
    return "継承誤り"


def build_row_gap_analysis(report: pd.DataFrame, gt_counter: Counter, ocr_counter: Counter) -> pd.DataFrame:
    gap_rows = []

    ocr_only = report[report["unmatched_reason"] == "gt_row_missing"].copy()
    for _, row in ocr_only.iterrows():
        gap_rows.append(
            {
                "gap_type": "ocr_only",
                "side": row["side"],
                "row_index": int(row["row_index"]),
                "gt_equip_no_norm": "",
                "ocr_equip_no_norm": row["ocr_equip_no_norm"],
                "gt_kw": np.nan,
                "ocr_kw": row["ocr_kw"],
                "reason_estimate": estimate_gap_reason(row, "ocr_only", gt_counter, ocr_counter),
            }
        )

    gt_only = report[report["unmatched_reason"] == "ocr_row_missing"].copy()
    for _, row in gt_only.iterrows():
        gap_rows.append(
            {
                "gap_type": "gt_only",
                "side": row["side"],
                "row_index": int(row["row_index"]),
                "gt_equip_no_norm": row["equip_no_norm"],
                "ocr_equip_no_norm": "",
                "gt_kw": row["gt_kw"],
                "ocr_kw": np.nan,
                "reason_estimate": estimate_gap_reason(row, "gt_only", gt_counter, ocr_counter),
            }
        )

    gap_df = pd.DataFrame(
        gap_rows,
        columns=[
            "gap_type",
            "side",
            "row_index",
            "gt_equip_no_norm",
            "ocr_equip_no_norm",
            "gt_kw",
            "ocr_kw",
            "reason_estimate",
        ],
    )
    if not gap_df.empty:
        gap_df = gap_df.sort_values(["gap_type", "side", "row_index"]).reset_index(drop=True)
    return gap_df


def summarize_source_rows(gt_df_raw: pd.DataFrame, ocr_df_raw: pd.DataFrame) -> Dict[str, int]:
    gt_id_col = detect_gt_id_col(gt_df_raw)
    if "容量(kW)" not in gt_df_raw.columns:
        raise SystemExit("Ground-truth CSV must include '容量(kW)'.")
    if "容量(kW)" not in ocr_df_raw.columns:
        raise SystemExit("OCR CSV must include '容量(kW)'.")

    gt_view = gt_df_raw[[gt_id_col, "機器名称", "電圧(V)", "容量(kW)"]].copy().replace({np.nan: ""})
    gt_non_empty_mask = (
        (gt_view[gt_id_col].astype(str).str.strip() != "")
        | (gt_view["機器名称"].astype(str).str.strip() != "")
        | (gt_view["電圧(V)"].astype(str).str.strip() != "")
        | (gt_view["容量(kW)"].astype(str).str.strip() != "")
    )
    gt_kw = gt_view["容量(kW)"].map(parse_kw_number)

    ocr_view = ocr_df_raw.copy().replace({np.nan: ""})
    ocr_kw = ocr_view["容量(kW)"].map(parse_kw_number)
    ocr_side = col_or_empty(ocr_view, "面(左/右)").map(side_label_to_en)
    ocr_non_empty_mask = (
        col_or_empty(ocr_view, "機器番号").astype(str).str.strip().ne("")
        | col_or_empty(ocr_view, "機器名称").astype(str).str.strip().ne("")
        | col_or_empty(ocr_view, "電圧(V)").astype(str).str.strip().ne("")
        | ocr_view["容量(kW)"].astype(str).str.strip().ne("")
    )

    return {
        "gt_raw_rows": int(len(gt_df_raw)),
        "gt_blank_rows": int((~gt_non_empty_mask).sum()),
        "gt_kw_unparseable_rows": int((gt_non_empty_mask & gt_kw.isna()).sum()),
        "gt_effective_rows": int((gt_non_empty_mask & gt_kw.notna()).sum()),
        "ocr_raw_rows": int(len(ocr_df_raw)),
        "ocr_blank_rows": int((~ocr_non_empty_mask).sum()),
        "ocr_kw_unparseable_rows": int((ocr_non_empty_mask & ocr_kw.isna()).sum()),
        "ocr_invalid_side_rows": int((ocr_non_empty_mask & ~ocr_side.isin(["left", "right"])).sum()),
        "ocr_effective_rows": int((ocr_kw.notna() & ocr_side.isin(["left", "right"])).sum()),
    }


def kw_match_metrics(report: pd.DataFrame, tolerance: float) -> Dict[str, float]:
    comparable = report[report["gt_kw"].notna() & report["ocr_kw"].notna()].copy()
    comparable_count = int(len(comparable))
    exact_count = int((comparable["kw_diff"].fillna(np.inf) == 0).sum())
    tol_count = int((comparable["kw_diff"].fillna(np.inf) <= tolerance).sum())
    exact_rate = (exact_count / comparable_count * 100.0) if comparable_count else 0.0
    tol_rate = (tol_count / comparable_count * 100.0) if comparable_count else 0.0
    return {
        "comparable_count": comparable_count,
        "exact_count": exact_count,
        "tol_count": tol_count,
        "exact_rate": exact_rate,
        "tol_rate": tol_rate,
    }


COVERAGE_COMPLETE_COLUMNS = [
    "side",
    "row_index",
    "機器番号",
    "容量(kW)",
    "機器番号_norm",
    "gt_機器番号_raw",
    "gt_機器番号_norm",
    "gt_kw",
    "ocr_機器番号_raw",
    "ocr_機器番号_norm",
    "ocr_kw",
    "row_y",
    "kw_diff",
    "kw_exact_match",
    "kw_tolerance_match",
    "id_exact_match",
    "補完フラグ",
    "補完理由",
    "matched_by",
]


def normalize_kw_for_counter(value: object) -> str:
    if value is None:
        return ""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return ""
    if math.isnan(num):
        return ""
    return f"{num:.6f}".rstrip("0").rstrip(".")


def build_coverage_complete_csv(report: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    coverage_src = report[(report["gt_kw"].notna()) & (report["ocr_kw"].notna())].copy()
    if coverage_src.empty:
        return pd.DataFrame(columns=COVERAGE_COMPLETE_COLUMNS)

    gt_norm = coverage_src["equip_no_norm"].fillna("").astype(str).str.strip()
    ocr_norm = coverage_src["ocr_equip_no_norm"].fillna("").astype(str).str.strip()
    ocr_raw = coverage_src["ocr_equip_no_raw"].fillna("").astype(str).str.strip()

    kw_diff_series = pd.to_numeric(coverage_src["kw_diff"], errors="coerce")
    kw_exact_match = kw_diff_series.notna() & (kw_diff_series == 0)
    kw_tolerance_match = kw_diff_series.notna() & (kw_diff_series <= tolerance)
    id_exact_match = (gt_norm != "") & (ocr_norm != "") & (gt_norm == ocr_norm)

    reason = np.where(
        gt_norm == "",
        "gt_id_blank",
        np.where(ocr_raw == "", "ocr_id_missing", np.where(gt_norm != ocr_norm, "ocr_id_mismatch", "")),
    )
    supplement_flag = (reason != "").astype(int)

    coverage = pd.DataFrame(
        {
            "side": coverage_src["side"].astype(str),
            "row_index": coverage_src["row_index"].astype(int),
            "機器番号": coverage_src["機器番号"].fillna("").astype(str),
            "容量(kW)": coverage_src["gt_kw"].astype(float),
            "機器番号_norm": gt_norm,
            "gt_機器番号_raw": coverage_src["機器番号"].fillna("").astype(str),
            "gt_機器番号_norm": gt_norm,
            "gt_kw": coverage_src["gt_kw"].astype(float),
            "ocr_機器番号_raw": coverage_src["ocr_equip_no_raw"].fillna("").astype(str),
            "ocr_機器番号_norm": ocr_norm,
            "ocr_kw": coverage_src["ocr_kw"].astype(float),
            "row_y": pd.to_numeric(coverage_src["row_y"], errors="coerce"),
            "kw_diff": kw_diff_series,
            "kw_exact_match": kw_exact_match.astype(bool),
            "kw_tolerance_match": kw_tolerance_match.astype(bool),
            "id_exact_match": id_exact_match.astype(bool),
            "補完フラグ": supplement_flag,
            "補完理由": reason,
            "matched_by": coverage_src["matched_by"].fillna("").astype(str),
        }
    )
    coverage = coverage.sort_values(["side", "row_index"]).reset_index(drop=True)
    return coverage[COVERAGE_COMPLETE_COLUMNS]


def counter_delta_summary(expected: Counter, actual: Counter, max_items: int = 8) -> str:
    missing = expected - actual
    extra = actual - expected
    miss_items = list(missing.items())[:max_items]
    extra_items = list(extra.items())[:max_items]
    return f"missing={miss_items} extra={extra_items}"


def validate_coverage_complete(coverage: pd.DataFrame, gt: pd.DataFrame) -> None:
    expected_rows = int(len(gt))
    actual_rows = int(len(coverage))
    if actual_rows != expected_rows:
        raise SystemExit(
            "Coverage row count mismatch: "
            f"expected {expected_rows} (GT effective rows), got {actual_rows}."
        )

    expected_kw_counter = Counter(normalize_kw_for_counter(v) for v in gt["gt_kw"].tolist())
    actual_kw_counter = Counter(normalize_kw_for_counter(v) for v in coverage["容量(kW)"].tolist())
    expected_kw_counter.pop("", None)
    actual_kw_counter.pop("", None)
    if actual_kw_counter != expected_kw_counter:
        detail = counter_delta_summary(expected_kw_counter, actual_kw_counter)
        raise SystemExit(f"kW multiset mismatch between GT and coverage CSV: {detail}")

    expected_id_counter = Counter(v for v in gt["equip_no_norm"].fillna("").astype(str).str.strip().tolist() if v)
    actual_id_counter = Counter(v for v in coverage["機器番号_norm"].fillna("").astype(str).str.strip().tolist() if v)
    if actual_id_counter != expected_id_counter:
        detail = counter_delta_summary(expected_id_counter, actual_id_counter)
        raise SystemExit(f"機器番号 multiset mismatch between GT and coverage CSV: {detail}")


def write_coverage_report(
    path: str,
    args: argparse.Namespace,
    report: pd.DataFrame,
    set_diff: pd.DataFrame,
    row_gap: pd.DataFrame,
    source_stats: Dict[str, int],
    gt_counter: Counter,
    ocr_counter: Counter,
) -> None:
    metrics = kw_match_metrics(report, args.tolerance)

    gt_only_set_count = int((set_diff["diff_type"] == "gt_only").sum()) if not set_diff.empty else 0
    ocr_only_set_count = int((set_diff["diff_type"] == "ocr_only").sum()) if not set_diff.empty else 0

    gt_only_rows = row_gap[row_gap["gap_type"] == "gt_only"] if not row_gap.empty else pd.DataFrame()
    ocr_only_rows = row_gap[row_gap["gap_type"] == "ocr_only"] if not row_gap.empty else pd.DataFrame()

    gt_only_reason = Counter(gt_only_rows["reason_estimate"].tolist()) if not gt_only_rows.empty else Counter()
    ocr_only_reason = Counter(ocr_only_rows["reason_estimate"].tolist()) if not ocr_only_rows.empty else Counter()

    lines = [
        "Coverage Verification Report",
        "==========================",
        f"OCR CSV: {args.ocr}",
        f"GT CSV: {args.gt}",
        f"Validation CSV: {args.out}",
        f"Set Diff CSV: {args.set_diff_out}",
        f"Coverage CSV: {args.coverage_csv_out}",
        f"Tolerance: {args.tolerance}",
        "",
        "[1] 機器番号集合の差分（正規化後）",
        f"- GT unique equip_no_norm: {len(gt_counter)}",
        f"- OCR unique equip_no_norm: {len(ocr_counter)}",
        f"- gt_only count: {gt_only_set_count}",
        f"- ocr_only count: {ocr_only_set_count}",
    ]

    if gt_only_set_count:
        gt_only_vals = set_diff.loc[set_diff["diff_type"] == "gt_only", "equip_no_norm"].head(15).tolist()
        lines.append(f"- gt_only sample: {', '.join(gt_only_vals)}")
    if ocr_only_set_count:
        ocr_only_vals = set_diff.loc[set_diff["diff_type"] == "ocr_only", "equip_no_norm"].head(15).tolist()
        lines.append(f"- ocr_only sample: {', '.join(ocr_only_vals)}")
    lines.append("")

    lines.extend(
        [
            "[2] kW一致率",
            f"- comparable rows (gt_kw && ocr_kw): {metrics['comparable_count']}",
            f"- abs(diff) == 0: {metrics['exact_count']} ({metrics['exact_rate']:.2f}%)",
            f"- abs(diff) <= tolerance ({args.tolerance}): {metrics['tol_count']} ({metrics['tol_rate']:.2f}%)",
            "",
            "[3] 行数差の原因分析",
            f"- OCRのみ存在する行: {len(ocr_only_rows)}",
            f"- GTのみ存在する行: {len(gt_only_rows)}",
            "- 理由候補の定義: 空行 / 重複 / 継承誤り",
            f"- GT側で除外された空行: {source_stats['gt_blank_rows']}",
            f"- OCR側で除外された空行: {source_stats['ocr_blank_rows']}",
            f"- GT側の除外(容量未解釈): {source_stats['gt_kw_unparseable_rows']}",
            f"- OCR側の除外(容量未解釈): {source_stats['ocr_kw_unparseable_rows']}",
            f"- OCR側の除外(左右面不正): {source_stats['ocr_invalid_side_rows']}",
        ]
    )

    if ocr_only_reason:
        lines.append("- OCRのみ行の推定理由内訳:")
        lines.extend([f"  * {k}: {v}" for k, v in ocr_only_reason.most_common()])
    if gt_only_reason:
        lines.append("- GTのみ行の推定理由内訳:")
        lines.extend([f"  * {k}: {v}" for k, v in gt_only_reason.most_common()])

    if not row_gap.empty:
        lines.append("")
        lines.append("[3.1] 行差分の先頭20件")
        view = row_gap.head(20)
        for _, r in view.iterrows():
            lines.append(
                f"- {r['gap_type']} side={r['side']} row_index={int(r['row_index'])} "
                f"gt={r['gt_equip_no_norm']} ocr={r['ocr_equip_no_norm']} reason={r['reason_estimate']}"
            )

    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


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
    metrics = kw_match_metrics(report, tolerance=float("inf"))
    exact_count = metrics["exact_count"]

    reasons = Counter(report.loc[~report["match"], "unmatched_reason"].fillna("unmatched").astype(str).tolist())

    print(f"Compared rows: {total}")
    print(f"Matched rows: {matched}")
    print(f"Unmatched rows: {mismatched}")
    print(f"Match rate: {rate:.2f}%")
    print(f"Exact equip_no matches (matched rows): {exact_eq}")
    print(f"Fuzzy-like equip_no matches (dist<=2, matched rows): {fuzzy_eq}")
    print(f"Swapped rows used: {swapped_count}")
    print(f"kW exact matches (abs(diff)==0): {exact_count}")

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
    Path(args.set_diff_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.coverage_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.coverage_csv_out).parent.mkdir(parents=True, exist_ok=True)

    gt_df = read_csv_auto(args.gt)
    ocr_df = read_csv_auto(args.ocr)

    source_stats = summarize_source_rows(gt_df, ocr_df)
    gt = build_gt_sequence(gt_df)
    ocr = build_ocr_sequence(ocr_df)
    gt = assign_gt_sides(gt, ocr)

    report = build_report(gt, ocr, args.tolerance, args.swap_threshold)
    set_diff, gt_counter, ocr_counter = build_set_diff(gt, ocr)
    row_gap = build_row_gap_analysis(report, gt_counter, ocr_counter)
    coverage_complete = build_coverage_complete_csv(report, args.tolerance)
    validate_coverage_complete(coverage_complete, gt)

    report.to_csv(args.out, index=False, encoding="utf-8")
    set_diff.to_csv(args.set_diff_out, index=False, encoding="utf-8")
    coverage_complete.to_csv(args.coverage_csv_out, index=False, encoding="utf-8")
    write_coverage_report(
        args.coverage_out,
        args,
        report,
        set_diff,
        row_gap,
        source_stats,
        gt_counter,
        ocr_counter,
    )
    print_summary(report, args.top_n)


if __name__ == "__main__":
    main()
