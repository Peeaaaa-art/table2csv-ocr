#!/usr/bin/env python3
import argparse
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import pytesseract
from pdf2image import convert_from_path
from pytesseract import Output


# Baseline size of /data/page0.png used to define hard-coded crop coordinates.
BASE_WIDTH = 3308
BASE_HEIGHT = 2340

# TODO: Replace hard-coded coordinates with robust table/column auto-detection.
COLUMN_SPECS = {
    "left": {
        "機器番号": (330, 240, 420, 2080),
        "機器名称": (420, 240, 640, 2080),
        "電圧(V)": (646, 240, 699, 2080),
        "容量(kW)": (690, 240, 755, 2080),
    },
    "right": {
        "機器番号": (1910, 240, 2040, 2080),
        "機器名称": (2020, 240, 2240, 2080),
        "電圧(V)": (2246, 240, 2299, 2080),
        "容量(kW)": (2250, 240, 2330, 2080),
    },
}

OUTPUT_COLUMNS = ["機器番号", "機器名称", "電圧(V)", "容量(kW)", "面(左/右)", "row_y"]
KW_DEBUG_COLUMNS = ["容量_raw", "容量_candidates", "容量_selected", "容量_parse_note"]
DEBUG_COLUMN_SLUG = {
    "機器番号": "device_no",
    "機器名称": "device_name",
    "電圧(V)": "voltage",
    "容量(kW)": "capacity_kw",
}
OCR_CONFIG_BY_COLUMN = {
    "機器番号": "--oem 1 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
    "機器名称": "--oem 1 --psm 6",
    "電圧(V)": "--oem 1 --psm 6 -c tessedit_char_whitelist=0123456789.",
    "容量(kW)": "--oem 1 --psm 6 -c tessedit_char_whitelist=0123456789.",
}
DEVICE_NO_FALLBACK_CONFIG = "--oem 1 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
VALID_VOLTAGES = {100, 200, 400}
MAX_VALID_VOLTAGE = 600
NOISE_CHARS_PATTERN = re.compile(r"[|()\[\]{}\s]+")
CELL_MERGE_GAP_PX = 8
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
DEVICE_NO_ALLOWED_RE = re.compile(r"^[A-Z0-9-]+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract fixed columns from power control table image/PDF using pytesseract.")
    parser.add_argument("--image", default=None, help="Path to input image (preferred).")
    parser.add_argument("--pdf", default=None, help="Path to input PDF (optional; first page will be used).")
    parser.add_argument("--out", default="/data/output.csv", help="CSV output path (UTF-8).")
    parser.add_argument("--debug-dir", default="/data/debug", help="Directory for debug crop/bbox images.")
    parser.add_argument("--conf-threshold", type=float, default=35.0, help="Minimum OCR confidence to keep token.")
    parser.add_argument("--y-cluster", type=float, default=15.0, help="Y clustering tolerance in px.")
    return parser.parse_args()


def ensure_parent_dir(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def load_image(image_path: str = None, pdf_path: str = None) -> np.ndarray:
    if image_path:
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {image_path}")
        return image

    if pdf_path:
        pages = convert_from_path(pdf_path, first_page=1, last_page=1, dpi=300)
        if not pages:
            raise RuntimeError(f"No pages found in PDF: {pdf_path}")
        rgb = np.array(pages[0])
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    raise ValueError("Either --image or --pdf must be provided.")


def scale_rect(rect: Tuple[int, int, int, int], scale_x: float, scale_y: float, width: int, height: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = rect
    sx1 = max(0, min(width, int(round(x1 * scale_x))))
    sy1 = max(0, min(height, int(round(y1 * scale_y))))
    sx2 = max(0, min(width, int(round(x2 * scale_x))))
    sy2 = max(0, min(height, int(round(y2 * scale_y))))
    return sx1, sy1, sx2, sy2


def preprocess_crop(crop_bgr: np.ndarray, column_name: str) -> np.ndarray:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    if column_name == "容量(kW)":
        # kWは細い小数点や桁欠けを避けるため、二値化/罫線除去を行わない。
        return gray

    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    h, w = binary_inv.shape
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 8), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 30)))

    h_lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, h_kernel, iterations=1)
    v_lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, v_kernel, iterations=1)
    lines = cv2.bitwise_or(h_lines, v_lines)

    cleaned_inv = cv2.bitwise_and(binary_inv, cv2.bitwise_not(lines))
    cleaned = cv2.bitwise_not(cleaned_inv)
    return cleaned


def clean_token_text(text: str) -> str:
    normalized = (text or "").translate(HYPHEN_TRANSLATION)
    return NOISE_CHARS_PATTERN.sub("", normalized)


def normalize_cell_text(text: str) -> str:
    value = (text or "").translate(HYPHEN_TRANSLATION).strip()
    value = NOISE_CHARS_PATTERN.sub("", value)
    return value


def has_digit(value: str) -> bool:
    return bool(re.search(r"\d", value or ""))


def is_dash(value: str) -> bool:
    return normalize_cell_text(value) in {"-", "—", "―", "–"}


def normalize_device_no(value: str) -> str:
    cleaned = normalize_cell_text(value).upper()
    cleaned = re.sub(r"[|()\[\]{}・\.,]", "", cleaned)
    cleaned = re.sub(r"\s+", "", cleaned)
    cleaned = re.sub(r"[^A-Z0-9-]", "", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")

    # Prefix noise like OOVEF-B2-1 -> EF-B2-1
    cleaned = re.sub(r"^(?:[0OV]{1,5})(?=[A-Z]{1,4}-)", "", cleaned)

    # Common OCR confusions in numeric contexts.
    cleaned = re.sub(r"(?<=\d)O(?=\d|$|-)", "0", cleaned)
    cleaned = re.sub(r"(?<=\d)I(?=\d|$|-)", "1", cleaned)
    cleaned = re.sub(r"(?<=\d)S(?=\d|$|-)", "5", cleaned)
    cleaned = re.sub(r"(^|-)O(?=\d)", r"\g<1>0", cleaned)
    cleaned = re.sub(r"(^|-)I(?=\d)", r"\g<1>1", cleaned)

    # Keep the leading canonical equipment-like fragment if extra tail noise is attached.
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


def is_valid_device_no(value: str) -> bool:
    token = normalize_device_no(value)
    if not token or len(token) > 24:
        return False
    if not DEVICE_NO_ALLOWED_RE.fullmatch(token):
        return False
    if not has_digit(token):
        return False
    return bool(re.search(r"[A-Z]", token))


def normalize_device_name(value: str) -> str:
    cleaned = normalize_cell_text(value)
    return cleaned


def is_valid_device_name(value: str) -> bool:
    token = normalize_device_name(value)
    if not token:
        return False
    if len(token) > 40:
        return False
    if is_dash(token):
        return False
    if re.fullmatch(r"[\d\.\-]+", token):
        return False
    return True


def extract_tokens(processed_img: np.ndarray, conf_threshold: float, ocr_config: str) -> List[Dict]:
    data = pytesseract.image_to_data(
        processed_img,
        lang="jpn+eng",
        output_type=Output.DICT,
        config=ocr_config,
    )

    tokens: List[Dict] = []
    n = len(data["text"])
    for i in range(n):
        text = clean_token_text(data["text"][i] or "")
        if not text:
            continue

        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0

        if conf < conf_threshold:
            continue

        left = int(data["left"][i])
        top = int(data["top"][i])
        width = int(data["width"][i])
        height = int(data["height"][i])
        center_y = top + (height / 2.0)

        tokens.append(
            {
                "text": text,
                "conf": conf,
                "left": left,
                "top": top,
                "width": width,
                "height": height,
                "center_y": center_y,
                "right": left + width,
            }
        )

    return tokens


def is_device_token_like(text: str) -> bool:
    t = normalize_cell_text(text).upper()
    if not t:
        return False
    if not re.fullmatch(r"[A-Z0-9-]+", t):
        return False
    return bool(re.search(r"[A-Z]", t) and re.search(r"\d", t))


def score_device_tokens(tokens: List[Dict]) -> float:
    if not tokens:
        return 0.0
    conf_score = sum(max(0.0, float(t.get("conf", 0.0))) for t in tokens)
    valid_bonus = sum(30.0 for t in tokens if is_device_token_like(t.get("text", "")))
    length_bonus = sum(min(len(t.get("text", "")), 12) for t in tokens)
    return conf_score + valid_bonus + length_bonus


def save_bbox_debug(crop_bgr: np.ndarray, tokens: List[Dict], out_path: str) -> None:
    vis = crop_bgr.copy()
    for t in tokens:
        x = t["left"]
        y = t["top"]
        w = t["width"]
        h = t["height"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 1)
    cv2.imwrite(out_path, vis)


def cluster_rows(tokens: List[Dict], y_cluster: float) -> List[Dict]:
    if not tokens:
        return []

    sorted_tokens = sorted(tokens, key=lambda t: t["center_y_abs"])
    clusters: List[Dict] = []

    for t in sorted_tokens:
        cy = t["center_y_abs"]
        if not clusters:
            clusters.append({"center": cy, "count": 1})
            continue

        last = clusters[-1]
        if abs(cy - last["center"]) <= y_cluster:
            new_count = last["count"] + 1
            last["center"] = (last["center"] * last["count"] + cy) / new_count
            last["count"] = new_count
        else:
            clusters.append({"center": cy, "count": 1})

    return clusters


def normalize_voltage(value: str) -> str:
    token = normalize_cell_text(value)
    if not token:
        return token
    m = re.search(r"\d+", token)
    return m.group(0) if m else value


def normalize_kw(value: str) -> str:
    token = normalize_cell_text(value)
    if not token:
        return token
    m = re.search(r"(?:\d+\.\d+|\.\d+|\d+)", token)
    if not m:
        return token
    numeric = m.group(0)
    if numeric.startswith("."):
        return f"0{numeric}"
    return numeric


def format_kw_value(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".")


def parse_kw_value(raw_text: str) -> Tuple[str, List[str], str]:
    token = normalize_cell_text(raw_text)
    if not token:
        return "", [], "no_candidate"

    # 指定ルール: raw から \d+(?:\.\d+)? で候補抽出
    # 先頭小数点に備えて .54 -> 0.54 を事前補正
    token_for_regex = re.sub(r"(?<!\d)\.(\d+)", r"0.\1", token)
    normalized_candidates = re.findall(r"\d+(?:\.\d+)?", token_for_regex)

    if not normalized_candidates:
        return "", [], "no_candidate"

    decimal_candidates = [c for c in normalized_candidates if "." in c]
    if decimal_candidates:
        return decimal_candidates[0], normalized_candidates, "decimal_priority"

    int_candidates: List[int] = []
    for c in normalized_candidates:
        try:
            int_candidates.append(int(c))
        except ValueError:
            continue

    if not int_candidates:
        return "", normalized_candidates, "no_integer_candidate"

    picked = int_candidates[0]
    if picked >= 50:
        return format_kw_value(picked / 100.0), normalized_candidates, "integer_scaled_div100"
    if 10 <= picked <= 49:
        return format_kw_value(picked / 10.0), normalized_candidates, "integer_scaled_div10"
    return str(picked), normalized_candidates, "integer_direct"


def parse_voltage(value: str) -> int:
    m = re.search(r"\d+", value or "")
    if not m:
        return -1
    try:
        return int(m.group(0))
    except ValueError:
        return -1


def merge_cell_tokens(tokens: List[Dict], max_gap: int = CELL_MERGE_GAP_PX) -> str:
    if not tokens:
        return ""

    sorted_tokens = sorted(tokens, key=lambda t: t["x_abs"])
    groups: List[List[Dict]] = []
    current: List[Dict] = [sorted_tokens[0]]

    for t in sorted_tokens[1:]:
        prev = current[-1]
        gap = t["x_abs"] - prev["x_right_abs"]
        if gap <= max_gap:
            current.append(t)
        else:
            groups.append(current)
            current = [t]
    groups.append(current)

    merged_groups = []
    for g in groups:
        text = "".join(clean_token_text(tok["text"]) for tok in g)
        if text:
            merged_groups.append(text)

    merged = "".join(merged_groups)
    return normalize_cell_text(merged)


def process_side(
    image_bgr: np.ndarray,
    side: str,
    specs: Dict[str, Tuple[int, int, int, int]],
    conf_threshold: float,
    y_cluster: float,
    debug_dir: str,
    scale_x: float,
    scale_y: float,
) -> Tuple[List[Dict], List[Dict[str, Any]]]:
    h, w = image_bgr.shape[:2]
    all_tokens: List[Dict] = []
    tokens_by_col: Dict[str, List[Dict]] = {k: [] for k in specs.keys()}

    for col_name, rect in specs.items():
        x1, y1, x2, y2 = scale_rect(rect, scale_x, scale_y, w, h)
        if x2 <= x1 or y2 <= y1:
            logging.warning("Invalid crop area for %s %s: %s", side, col_name, (x1, y1, x2, y2))
            continue

        crop = image_bgr[y1:y2, x1:x2]
        processed = preprocess_crop(crop, col_name)

        slug = DEBUG_COLUMN_SLUG.get(col_name, col_name)
        crop_path = os.path.join(debug_dir, f"{side}_{slug}.png")
        bbox_path = os.path.join(debug_dir, f"{side}_{slug}_bbox.png")
        cv2.imwrite(crop_path, crop)
        if side == "right" and col_name == "容量(kW)":
            cv2.imwrite(os.path.join(debug_dir, "right_kw_crop.png"), crop)

        ocr_config = OCR_CONFIG_BY_COLUMN.get(col_name, "--oem 1 --psm 6")
        if col_name == "機器番号":
            primary = extract_tokens(processed, conf_threshold, ocr_config)
            fallback = extract_tokens(processed, conf_threshold, DEVICE_NO_FALLBACK_CONFIG)
            if score_device_tokens(fallback) > score_device_tokens(primary):
                tokens = fallback
            else:
                tokens = primary
        else:
            tokens = extract_tokens(processed, conf_threshold, ocr_config)
        for t in tokens:
            t["x_abs"] = x1 + t["left"]
            t["x_right_abs"] = x1 + t["right"]
            t["center_y_abs"] = y1 + t["center_y"]
            t["column"] = col_name

        save_bbox_debug(crop, tokens, bbox_path)

        tokens_by_col[col_name].extend(tokens)
        all_tokens.extend(tokens)

    if not all_tokens:
        logging.warning("No OCR tokens found for side: %s", side)
        return [], []

    clusters = cluster_rows(all_tokens, y_cluster)
    if not clusters:
        logging.warning("No row clusters generated for side: %s", side)
        return [], []

    side_label = "左" if side == "left" else "右"
    row_cells: Dict[int, Dict[str, List[Dict]]] = {}
    unmatched_tokens = 0

    for idx, c in enumerate(clusters):
        row_cells[idx] = {k: [] for k in specs.keys()}

    for col_name, tokens in tokens_by_col.items():
        for t in tokens:
            cy = t["center_y_abs"]
            diffs = [abs(cy - c["center"]) for c in clusters]
            row_idx = int(np.argmin(diffs))
            if diffs[row_idx] <= y_cluster:
                row_cells[row_idx][col_name].append(t)
            else:
                unmatched_tokens += 1

    accepted_rows: List[Dict] = []
    dropped_rows: List[Dict[str, Any]] = []
    seed_flagged_rows = 0
    for row_idx, cells in row_cells.items():
        row = {
            "機器番号": "",
            "機器名称": "",
            "電圧(V)": "",
            "容量(kW)": "",
            "容量_raw": "",
            "容量_candidates": "",
            "容量_selected": "",
            "容量_parse_note": "",
            "面(左/右)": side_label,
            "row_y": int(round(clusters[row_idx]["center"])),
        }

        for col_name, pieces in cells.items():
            if not pieces:
                continue
            merged = merge_cell_tokens(pieces, max_gap=CELL_MERGE_GAP_PX)
            if col_name == "電圧(V)":
                merged = normalize_voltage(merged)
            elif col_name == "容量(kW)":
                selected_kw, kw_candidates, kw_note = parse_kw_value(merged)
                row["容量_raw"] = merged
                row["容量_candidates"] = "|".join(kw_candidates)
                row["容量_selected"] = selected_kw
                row["容量_parse_note"] = kw_note
                merged = selected_kw
            row[col_name] = merged

        row["機器番号"] = normalize_device_no(row["機器番号"])
        row["機器名称"] = normalize_device_name(row["機器名称"])
        row["電圧(V)"] = normalize_voltage(row["電圧(V)"])
        if row["容量(kW)"]:
            row["容量(kW)"] = normalize_kw(row["容量(kW)"])
        row["容量_selected"] = row["容量(kW)"]

        voltage_text = row["電圧(V)"]
        kw_text = row["容量(kW)"]
        seed_reasons: List[str] = []
        notes: List[str] = []

        if is_dash(row["容量_raw"]) or is_dash(kw_text):
            seed_reasons.append("dash capacity")

        voltage_num = parse_voltage(voltage_text)
        if voltage_num > MAX_VALID_VOLTAGE:
            seed_reasons.append(f"voltage outlier {voltage_num}")
        elif voltage_num != -1 and voltage_num not in VALID_VOLTAGES:
            row["電圧(V)"] = ""
            notes.append(f"voltage normalized to empty ({voltage_num})")

        if not (has_digit(row["電圧(V)"]) or has_digit(kw_text) or is_valid_device_no(row["機器番号"]) or is_valid_device_name(row["機器名称"])):
            seed_reasons.append("weak_row_no_numeric_anchor")

        if seed_reasons:
            seed_flagged_rows += 1
            logging.info(
                "[%s] row_y=%d seed-row flagged: %s (V='%s', kW='%s', kW_raw='%s', kW_candidates='%s')",
                side,
                row["row_y"],
                ", ".join(seed_reasons),
                voltage_text,
                kw_text,
                row["容量_raw"],
                row["容量_candidates"],
            )
        elif notes:
            logging.info(
                "[%s] row_y=%d accepted with note: %s (V='%s', kW='%s', kW_raw='%s', kW_candidates='%s')",
                side,
                row["row_y"],
                ", ".join(notes),
                row["電圧(V)"],
                row["容量(kW)"],
                row["容量_raw"],
                row["容量_candidates"],
            )
        else:
            logging.info(
                "[%s] row_y=%d accepted (V='%s', kW='%s', kW_raw='%s', kW_candidates='%s')",
                side,
                row["row_y"],
                row["電圧(V)"],
                row["容量(kW)"],
                row["容量_raw"],
                row["容量_candidates"],
            )
        accepted_rows.append(row)

    rows = sorted(accepted_rows, key=lambda r: r["row_y"])
    empty_cells = sum(1 for r in rows for c in ["機器番号", "機器名称", "電圧(V)", "容量(kW)"] if not str(r[c]).strip())
    total_cells = max(1, len(rows) * 4)
    empty_cell_rate = empty_cells / total_cells
    logging.info(
        "[%s] rows=%d, flagged_rows=%d, tokens=%d, unmatched_tokens=%d, empty_cell_rate=%.2f%%",
        side,
        len(rows),
        seed_flagged_rows,
        len(all_tokens),
        unmatched_tokens,
        empty_cell_rate * 100.0,
    )

    return rows, dropped_rows


def postprocess_rows_by_side(rows: List[Dict], side: str, up_window: int = 2, down_window: int = 1) -> Tuple[List[Dict], List[Dict[str, Any]], Dict[str, int]]:
    if not rows:
        return [], [], {"main_rows_before": 0, "main_rows_after": 0, "inherit_no_count": 0, "inherit_name_count": 0, "absorbed_drop_count": 0}

    df = pd.DataFrame(rows).sort_values("row_y").reset_index(drop=True)
    for col in OUTPUT_COLUMNS + KW_DEBUG_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    dropped_rows: List[Dict[str, Any]] = []
    side_label = "左" if side == "left" else "右"

    for idx in range(len(df)):
        df.at[idx, "機器番号"] = normalize_device_no(df.at[idx, "機器番号"])
        df.at[idx, "機器名称"] = normalize_device_name(df.at[idx, "機器名称"])
        df.at[idx, "電圧(V)"] = normalize_voltage(df.at[idx, "電圧(V)"])
        df.at[idx, "容量(kW)"] = normalize_kw(df.at[idx, "容量(kW)"]) if df.at[idx, "容量(kW)"] else ""
        df.at[idx, "容量_selected"] = df.at[idx, "容量(kW)"]
        df.at[idx, "面(左/右)"] = side_label

    main_rows_before = int(df["容量(kW)"].apply(has_digit).sum())
    inherit_no_count = 0
    inherit_name_count = 0

    for idx in range(len(df)):
        if not has_digit(df.at[idx, "容量(kW)"]):
            continue

        if not is_valid_device_no(df.at[idx, "機器番号"]):
            for delta in range(1, up_window + 1):
                prev = idx - delta
                if prev < 0:
                    break
                candidate_no = df.at[prev, "機器番号"]
                if is_valid_device_no(candidate_no):
                    df.at[idx, "機器番号"] = normalize_device_no(candidate_no)
                    inherit_no_count += 1
                    logging.info("[%s] row_y=%d inherited 機器番号 from row_y=%d", side, int(df.at[idx, "row_y"]), int(df.at[prev, "row_y"]))
                    break

        if not is_valid_device_name(df.at[idx, "機器名称"]):
            for delta in range(1, up_window + 1):
                prev = idx - delta
                if prev < 0:
                    break
                candidate_name = df.at[prev, "機器名称"]
                if is_valid_device_name(candidate_name):
                    df.at[idx, "機器名称"] = normalize_device_name(candidate_name)
                    inherit_name_count += 1
                    logging.info("[%s] row_y=%d inherited 機器名称 from row_y=%d", side, int(df.at[idx, "row_y"]), int(df.at[prev, "row_y"]))
                    break

    absorbed_drop_count = 0
    absorbed_indices = set()
    for idx in range(len(df)):
        if has_digit(df.at[idx, "容量(kW)"]):
            continue
        if not (is_valid_device_no(df.at[idx, "機器番号"]) or is_valid_device_name(df.at[idx, "機器名称"])):
            continue

        target_idx = -1
        for delta in range(1, down_window + 1):
            nxt = idx + delta
            if nxt >= len(df):
                break
            if has_digit(df.at[nxt, "容量(kW)"]):
                target_idx = nxt
                break
        if target_idx < 0:
            continue

        moved = False
        if is_valid_device_no(df.at[idx, "機器番号"]) and not is_valid_device_no(df.at[target_idx, "機器番号"]):
            df.at[target_idx, "機器番号"] = normalize_device_no(df.at[idx, "機器番号"])
            inherit_no_count += 1
            moved = True

        if is_valid_device_name(df.at[idx, "機器名称"]) and not is_valid_device_name(df.at[target_idx, "機器名称"]):
            df.at[target_idx, "機器名称"] = normalize_device_name(df.at[idx, "機器名称"])
            inherit_name_count += 1
            moved = True

        if moved:
            absorbed_indices.add(idx)
            absorbed_drop_count += 1
            dropped = {
                "機器番号": df.at[idx, "機器番号"],
                "機器名称": df.at[idx, "機器名称"],
                "電圧(V)": df.at[idx, "電圧(V)"],
                "容量(kW)": df.at[idx, "容量(kW)"],
                "容量_raw": df.at[idx, "容量_raw"],
                "容量_candidates": df.at[idx, "容量_candidates"],
                "容量_selected": df.at[idx, "容量_selected"],
                "容量_parse_note": df.at[idx, "容量_parse_note"],
                "面(左/右)": df.at[idx, "面(左/右)"],
                "row_y": int(df.at[idx, "row_y"]),
                "drop_reason": f"absorbed_to_main_row_y={int(df.at[target_idx, 'row_y'])}",
            }
            dropped_rows.append(dropped)
            logging.info(
                "[%s] row_y=%d absorbed into row_y=%d",
                side,
                int(df.at[idx, "row_y"]),
                int(df.at[target_idx, "row_y"]),
            )

    kept_rows: List[Dict] = []
    for idx in range(len(df)):
        row = {
            "機器番号": normalize_device_no(df.at[idx, "機器番号"]),
            "機器名称": normalize_device_name(df.at[idx, "機器名称"]),
            "電圧(V)": normalize_voltage(df.at[idx, "電圧(V)"]),
            "容量(kW)": normalize_kw(df.at[idx, "容量(kW)"]),
            "容量_raw": df.at[idx, "容量_raw"],
            "容量_candidates": df.at[idx, "容量_candidates"],
            "容量_selected": normalize_kw(df.at[idx, "容量(kW)"]) if df.at[idx, "容量(kW)"] else "",
            "容量_parse_note": df.at[idx, "容量_parse_note"],
            "面(左/右)": df.at[idx, "面(左/右)"],
            "row_y": int(df.at[idx, "row_y"]),
        }

        if idx in absorbed_indices:
            continue

        if has_digit(row["容量(kW)"]):
            kept_rows.append(row)
        else:
            dropped = dict(row)
            dropped["drop_reason"] = "postprocess_non_main_row"
            dropped_rows.append(dropped)

    main_rows_after = sum(1 for r in kept_rows if has_digit(r["容量(kW)"]))
    stats = {
        "main_rows_before": main_rows_before,
        "main_rows_after": main_rows_after,
        "inherit_no_count": inherit_no_count,
        "inherit_name_count": inherit_name_count,
        "absorbed_drop_count": absorbed_drop_count,
    }
    return kept_rows, dropped_rows, stats


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    if not args.image and not args.pdf:
        raise SystemExit("Either --image or --pdf must be provided.")

    out_csv = args.out
    debug_dir = args.debug_dir
    ensure_parent_dir(out_csv)
    Path(debug_dir).mkdir(parents=True, exist_ok=True)

    image = load_image(image_path=args.image, pdf_path=args.pdf)
    h, w = image.shape[:2]
    scale_x = w / BASE_WIDTH
    scale_y = h / BASE_HEIGHT
    logging.info("Loaded image size: %dx%d (scale_x=%.4f, scale_y=%.4f)", w, h, scale_x, scale_y)

    results: List[Dict] = []
    dropped_records: List[Dict[str, Any]] = []
    for side in ["left", "right"]:
        side_rows, side_dropped = process_side(
            image_bgr=image,
            side=side,
            specs=COLUMN_SPECS[side],
            conf_threshold=args.conf_threshold,
            y_cluster=args.y_cluster,
            debug_dir=debug_dir,
            scale_x=scale_x,
            scale_y=scale_y,
        )
        dropped_records.extend(side_dropped)

        corrected_rows, correction_dropped, stats = postprocess_rows_by_side(side_rows, side=side, up_window=2, down_window=1)
        dropped_records.extend(correction_dropped)
        results.extend(corrected_rows)
        logging.info(
            "[%s] postprocess summary: main_rows %d -> %d, inherit_no=%d, inherit_name=%d, absorbed_drop=%d",
            side,
            stats["main_rows_before"],
            stats["main_rows_after"],
            stats["inherit_no_count"],
            stats["inherit_name_count"],
            stats["absorbed_drop_count"],
        )

    kept_df = pd.DataFrame(results)
    for col in OUTPUT_COLUMNS + KW_DEBUG_COLUMNS:
        if col not in kept_df.columns:
            kept_df[col] = ""
    kept_df = kept_df.sort_values(["面(左/右)", "row_y"]).reset_index(drop=True)

    out_df = kept_df[OUTPUT_COLUMNS + KW_DEBUG_COLUMNS].copy()
    out_df.to_csv(out_csv, index=False, encoding="utf-8")
    logging.info("CSV written: %s (rows=%d)", out_csv, len(out_df))

    kept_preview_path = str(Path(debug_dir) / "rows_kept.csv")
    kept_df[OUTPUT_COLUMNS + KW_DEBUG_COLUMNS].to_csv(kept_preview_path, index=False, encoding="utf-8")
    logging.info("Debug kept rows CSV written: %s (rows=%d)", kept_preview_path, len(kept_df))

    dropped_df = pd.DataFrame(dropped_records)
    drop_cols = OUTPUT_COLUMNS + KW_DEBUG_COLUMNS + ["drop_reason"]
    if dropped_df.empty:
        dropped_df = pd.DataFrame(columns=drop_cols)
    else:
        for col in drop_cols:
            if col not in dropped_df.columns:
                dropped_df[col] = ""
        dropped_df = dropped_df[drop_cols].sort_values(["面(左/右)", "row_y"]).reset_index(drop=True)
    dropped_preview_path = str(Path(debug_dir) / "rows_dropped.csv")
    dropped_df.to_csv(dropped_preview_path, index=False, encoding="utf-8")
    logging.info("Debug dropped rows CSV written: %s (rows=%d)", dropped_preview_path, len(dropped_df))

    xlsx_path = str(Path(out_csv).with_suffix(".xlsx"))
    try:
        out_df.to_excel(xlsx_path, index=False)
        logging.info("Excel written: %s", xlsx_path)
    except Exception as exc:
        logging.warning("Excel output skipped due to error: %s", exc)


if __name__ == "__main__":
    main()
