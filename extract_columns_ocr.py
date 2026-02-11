#!/usr/bin/env python3
import argparse
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
DEVICE_NO_DEBUG_COLUMNS = ["機器番号_raw", "機器番号_norm"]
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
DEVICE_NO_OCR_CONFIG = "--oem 1 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
DEVICE_NO_COLUMN_OCR_CONFIG = "--oem 1 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
DEVICE_NO_X1_EXPAND_PX = -10
DEVICE_NO_X2_EXPAND_PX = 30
DEVICE_NO_RIGHT_X1_EXPAND_PX = -30
DEVICE_NO_RIGHT_X2_EXPAND_PX = -30
DEVICE_NO_PAD_TOP = 10
DEVICE_NO_PAD_BOTTOM = 10
DEVICE_NO_PAD_LEFT = 20
DEVICE_NO_PAD_RIGHT = 40
DEVICE_NO_OCR_SCALE = 3.0
DEVICE_NO_ASSIGN_MAX_DIST = 80
DEVICE_NO_MIN_CONF = -1.0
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
DEVICE_NO_CANDIDATE_PATTERNS = [
    re.compile(r"^[A-Z]{1,4}-[A-Z0-9]{1,4}-\d{1,3}$"),
    re.compile(r"^[A-Z]{1,4}-\d{1,3}$"),
    re.compile(r"^[A-Z]{1,4}\d{0,2}-\d{1,3}$"),
]
DEVICE_NO_LEXICON = {
    "EF-P-1",
    "SF-P-1",
    "EF-1-2",
    "SF-1-2",
    "F-B1-1",
    "FSS-B1-1",
    "SS-B1-1",
    "PAC-4-1",
    "PAC-5-1",
    "JU-1",
}
for _n in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14]:
    DEVICE_NO_LEXICON.add(f"DP-{_n}")
for _n in [1, 2, 3, 4, 6]:
    DEVICE_NO_LEXICON.add(f"EF-B2-{_n}")
    DEVICE_NO_LEXICON.add(f"SF-B2-{_n}")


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


def upscale_for_ocr(img: np.ndarray, scale: float = 2.5) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(
        img,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_CUBIC,
    )


def preprocess_crop(crop_bgr: np.ndarray, column_name: str) -> np.ndarray:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    if column_name == "機器番号":
        return attenuate_vertical_rules(gray)
    if column_name == "容量(kW)":
        # kW/機器番号は二値化・罫線除去を行わずグレースケールを使う。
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


def attenuate_vertical_rules(gray: np.ndarray) -> np.ndarray:
    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = binary_inv.shape
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, h // 25)))
    vertical = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, vertical_kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(vertical, connectivity=8)
    mask = np.zeros_like(vertical)
    min_height = int(h * 0.55)
    max_width = max(6, int(w * 0.02))
    for i in range(1, num_labels):
        x, y, ww, hh, _area = stats[i]
        if hh >= min_height and ww <= max_width:
            mask[labels == i] = 255

    if cv2.countNonZero(mask) == 0:
        return gray

    thin_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    mask = cv2.erode(mask, thin_kernel, iterations=1)
    return cv2.inpaint(gray, mask, 1, cv2.INPAINT_TELEA)


def extract_device_no_by_rows(
    processed_img: np.ndarray,
    clusters: List[Dict],
    col_top_abs: int,
    ocr_scale: float,
    conf_threshold: float,
) -> Dict[int, str]:
    if processed_img is None or len(clusters) == 0:
        return {}

    h, _w = processed_img.shape[:2]
    centers = [float(c["center"]) for c in clusters]
    row_texts: Dict[int, str] = {}

    for i, center in enumerate(centers):
        if i == 0:
            top_abs = center - ((centers[i + 1] - center) / 2.0) if len(centers) > 1 else center - 30.0
        else:
            top_abs = (centers[i - 1] + center) / 2.0
        if i == len(centers) - 1:
            bottom_abs = center + ((center - centers[i - 1]) / 2.0) if len(centers) > 1 else center + 30.0
        else:
            bottom_abs = (center + centers[i + 1]) / 2.0

        top = max(0, int(round((top_abs - col_top_abs) * ocr_scale)))
        bottom = min(h, int(round((bottom_abs - col_top_abs) * ocr_scale)))
        if bottom <= top:
            continue

        roi = processed_img[top:bottom, :]
        tokens = extract_tokens(roi, conf_threshold, DEVICE_NO_OCR_CONFIG)
        if not tokens:
            continue
        for t in tokens:
            t["x_abs"] = t["left"]
            t["x_right_abs"] = t["right"]
        merged = merge_cell_tokens(tokens, max_gap=CELL_MERGE_GAP_PX)
        if merged:
            row_texts[i] = merged

    return row_texts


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
    cleaned = str(value or "").strip().upper().translate(HYPHEN_TRANSLATION)
    cleaned = re.sub(r"[^A-Z0-9-]", "", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    cleaned = cleaned.strip("-")
    return cleaned


def levenshtein_distance(a: str, b: str) -> int:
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


def weak_correct_device_no(value: str) -> str:
    token = normalize_device_no(value)
    if not token:
        return token

    # Common OCR confusions around this table's device-code format.
    token = token.replace("WSF", "SF").replace("WFF", "EF")
    token = token.replace("1FSS", "FSS").replace("FSS-8-1", "FSS-B1-1")
    token = re.sub(r"(?<=-)8(?=\d)", "B", token)
    token = token.replace("82-", "B2-").replace("-82", "-B2")
    token = token.replace("B26", "B2-6")
    token = normalize_device_no(token)

    if token in DEVICE_NO_LEXICON:
        return token

    pool = [c for c in DEVICE_NO_LEXICON if abs(c.count("-") - token.count("-")) <= 1]
    if not pool:
        pool = list(DEVICE_NO_LEXICON)

    best = ""
    best_dist = 999
    for cand in pool:
        d = levenshtein_distance(token, cand)
        if d < best_dist:
            best_dist = d
            best = cand

    threshold = 2 if len(token) <= 8 else 3
    if best and best_dist <= threshold:
        return best
    return token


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


def preprocess_device_no_for_tsv(crop_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, light_binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.addWeighted(blurred, 0.75, light_binary, 0.25, 0)


def is_device_no_candidate_token(value: str) -> bool:
    token = normalize_device_no(value)
    if not token:
        return False
    if len(token) > 24:
        return False
    if not DEVICE_NO_ALLOWED_RE.fullmatch(token):
        return False
    if not (re.search(r"[A-Z]", token) and re.search(r"\d", token)):
        return False
    for pat in DEVICE_NO_CANDIDATE_PATTERNS:
        if pat.fullmatch(token):
            return True
    return token.count("-") in {1, 2} and 3 <= len(token) <= 16


def is_device_no_source_token(value: str) -> bool:
    token = normalize_device_no(value)
    if not token:
        return False
    if len(token) > 24:
        return False
    if not DEVICE_NO_ALLOWED_RE.fullmatch(token):
        return False
    return bool(re.search(r"\d", token))


def score_device_no_text(value: str, conf: float = 0.0) -> float:
    token = normalize_device_no(value)
    if not token:
        return -999.0
    score = 0.0
    if is_device_no_candidate_token(token):
        score += 5.0
    if token.count("-") in {1, 2}:
        score += 2.5
    if re.search(r"[A-Z]", token) and re.search(r"\d", token):
        score += 2.0
    score += max(-2.0, 2.0 - abs(len(token) - 7) * 0.3)
    score += max(0.0, float(conf)) / 50.0
    return score


def save_device_no_rows_debug(img: np.ndarray, rows: List[Dict[str, Any]], out_path: str) -> None:
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    for row in rows:
        x1 = int(row["bbox_left"])
        y1 = int(row["bbox_top"])
        x2 = int(row["bbox_right"])
        y2 = int(row["bbox_bottom"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            vis,
            str(row["機器番号"]),
            (x1, max(0, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 128, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(out_path, vis)


def extract_device_no_rows_from_column(
    side: str,
    crop_bgr: np.ndarray,
    x1_abs: int,
    y1_abs: int,
    y_cluster: float,
    conf_threshold: float,
    debug_dir: str,
) -> List[Dict[str, Any]]:
    pad_top = DEVICE_NO_PAD_TOP
    pad_bottom = DEVICE_NO_PAD_BOTTOM
    pad_left = DEVICE_NO_PAD_LEFT
    pad_right = DEVICE_NO_PAD_RIGHT
    ocr_scale = DEVICE_NO_OCR_SCALE

    cv2.imwrite(os.path.join(debug_dir, f"equip_no_crop_{side}.png"), crop_bgr)
    padded = cv2.copyMakeBorder(
        crop_bgr,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=255,
    )
    cv2.imwrite(os.path.join(debug_dir, f"equip_no_padded_{side}.png"), padded)

    upscaled = upscale_for_ocr(padded, scale=ocr_scale)
    cv2.imwrite(os.path.join(debug_dir, f"equip_no_upscaled_{side}.png"), upscaled)
    processed = preprocess_device_no_for_tsv(upscaled)
    cv2.imwrite(os.path.join(debug_dir, f"equip_no_preprocessed_{side}.png"), processed)

    data = pytesseract.image_to_data(
        processed,
        lang="jpn+eng",
        output_type=Output.DICT,
        config=DEVICE_NO_COLUMN_OCR_CONFIG,
    )
    gray_upscaled = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    extra_data = pytesseract.image_to_data(
        gray_upscaled,
        lang="jpn+eng",
        output_type=Output.DICT,
        config=DEVICE_NO_COLUMN_OCR_CONFIG,
    )

    min_conf = DEVICE_NO_MIN_CONF
    accepted_tokens: List[Dict[str, Any]] = []
    n = len(data.get("text", []))
    keep_flags: List[int] = []
    norm_texts: List[str] = []
    for i in range(n):
        raw_text = str(data["text"][i] or "").strip()
        norm_text = normalize_device_no(raw_text)
        norm_texts.append(norm_text)
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0

        is_keep = 0
        if raw_text and conf >= min_conf and is_device_no_source_token(norm_text):
            left = int(data["left"][i])
            top = int(data["top"][i])
            width = int(data["width"][i])
            height = int(data["height"][i])
            center_y = top + (height / 2.0)
            accepted_tokens.append(
                {
                    "text_raw": raw_text,
                    "text_norm": norm_text,
                    "conf": conf,
                    "left": left,
                    "top": top,
                    "width": width,
                    "height": height,
                    "right": left + width,
                    "bottom": top + height,
                    "x_abs": x1_abs + (left / ocr_scale) - pad_left,
                    "x_right_abs": x1_abs + ((left + width) / ocr_scale) - pad_left,
                    "center_y_abs": y1_abs + (center_y / ocr_scale) - pad_top,
                }
            )
            is_keep = 1
        keep_flags.append(is_keep)

    extra_n = len(extra_data.get("text", []))
    for i in range(extra_n):
        raw_text = str(extra_data["text"][i] or "").strip()
        norm_text = normalize_device_no(raw_text)
        try:
            conf = float(extra_data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if not raw_text or conf < min_conf or not is_device_no_source_token(norm_text):
            continue
        left = int(extra_data["left"][i])
        top = int(extra_data["top"][i])
        width = int(extra_data["width"][i])
        height = int(extra_data["height"][i])
        center_y = top + (height / 2.0)
        accepted_tokens.append(
            {
                "text_raw": raw_text,
                "text_norm": norm_text,
                "conf": conf,
                "left": left,
                "top": top,
                "width": width,
                "height": height,
                "right": left + width,
                "bottom": top + height,
                "x_abs": x1_abs + (left / ocr_scale) - pad_left,
                "x_right_abs": x1_abs + ((left + width) / ocr_scale) - pad_left,
                "center_y_abs": y1_abs + (center_y / ocr_scale) - pad_top,
            }
        )

    # Merge duplicate tokens from multi-pass OCR while keeping the higher confidence one.
    deduped: Dict[Tuple[str, int, int, int, int], Dict[str, Any]] = {}
    for token in accepted_tokens:
        key = (
            str(token["text_norm"]),
            int(token["left"]),
            int(token["top"]),
            int(token["width"]),
            int(token["height"]),
        )
        prev = deduped.get(key)
        if prev is None or float(token["conf"]) > float(prev["conf"]):
            deduped[key] = token
    accepted_tokens = list(deduped.values())

    tsv_df = pd.DataFrame(data)
    tsv_df["norm_text"] = norm_texts
    tsv_df["is_device_no_token"] = keep_flags
    tsv_path = os.path.join(debug_dir, f"equip_no_{side}.tsv")
    tsv_df.to_csv(tsv_path, sep="\t", index=False, encoding="utf-8")

    if not accepted_tokens:
        save_device_no_rows_debug(
            processed,
            [],
            os.path.join(debug_dir, f"equip_no_{side}_accepted_bbox.png"),
        )
        return []

    sorted_tokens = sorted(accepted_tokens, key=lambda t: t["center_y_abs"])
    row_clusters: List[Dict[str, Any]] = []
    for token in sorted_tokens:
        if not row_clusters:
            row_clusters.append({"center": token["center_y_abs"], "tokens": [token]})
            continue
        last = row_clusters[-1]
        if abs(token["center_y_abs"] - last["center"]) <= y_cluster:
            count = len(last["tokens"]) + 1
            last["center"] = (last["center"] * len(last["tokens"]) + token["center_y_abs"]) / count
            last["tokens"].append(token)
        else:
            row_clusters.append({"center": token["center_y_abs"], "tokens": [token]})

    device_rows: List[Dict[str, Any]] = []
    for cluster in row_clusters:
        tokens = sorted(cluster["tokens"], key=lambda t: t["x_abs"])
        merged_text = normalize_device_no("".join(t["text_norm"] for t in tokens))
        candidate_pairs: List[Tuple[str, float, List[Dict[str, Any]]]] = []
        avg_conf = sum(max(0.0, float(t["conf"])) for t in tokens) / max(1, len(tokens))
        candidate_pairs.append((merged_text, avg_conf, tokens))
        for t in tokens:
            candidate_pairs.append((normalize_device_no(t["text_norm"]), float(t["conf"]), [t]))

        candidate_pairs = [c for c in candidate_pairs if is_device_no_source_token(c[0])]
        if not candidate_pairs:
            continue
        chosen_text, _chosen_conf, used_tokens = max(
            candidate_pairs,
            key=lambda c: score_device_no_text(c[0], c[1]),
        )

        bbox_left = min(t["left"] for t in used_tokens)
        bbox_top = min(t["top"] for t in used_tokens)
        bbox_right = max(t["right"] for t in used_tokens)
        bbox_bottom = max(t["bottom"] for t in used_tokens)
        row_y = int(round(sum(t["center_y_abs"] for t in used_tokens) / len(used_tokens)))
        device_rows.append(
            {
                "機器番号_raw": chosen_text,
                "機器番号": weak_correct_device_no(chosen_text),
                "row_y": row_y,
                "bbox_left": bbox_left,
                "bbox_top": bbox_top,
                "bbox_right": bbox_right,
                "bbox_bottom": bbox_bottom,
            }
        )

    save_device_no_rows_debug(
        processed,
        device_rows,
        os.path.join(debug_dir, f"equip_no_{side}_accepted_bbox.png"),
    )
    return sorted(device_rows, key=lambda r: r["row_y"])


def assign_device_no_to_main_rows(
    df: pd.DataFrame,
    device_rows: List[Dict[str, Any]],
    side: str,
    max_distance: int,
) -> int:
    if df.empty or not device_rows:
        return 0

    main_indices = [idx for idx in range(len(df)) if has_digit(str(df.at[idx, "容量(kW)"]))]
    if not main_indices:
        return 0

    assigned = 0
    for idx in main_indices:
        row_y = int(df.at[idx, "row_y"])
        best_key: Optional[Tuple[int, float, int]] = None
        best_i = -1
        for cand_i, cand in enumerate(device_rows):
            dist = abs(int(cand["row_y"]) - row_y)
            if dist > max_distance:
                continue
            is_above = int(cand["row_y"]) <= row_y
            rank_group = 0 if is_above else 1
            tie_break = -int(cand["row_y"]) if is_above else int(cand["row_y"])
            key = (rank_group, float(dist), tie_break)
            if best_key is None or key < best_key:
                best_key = key
                best_i = cand_i

        if best_i < 0:
            continue

        chosen = device_rows[best_i]
        df.at[idx, "機器番号_raw"] = str(chosen["機器番号_raw"])
        df.at[idx, "機器番号_norm"] = weak_correct_device_no(str(chosen["機器番号"]))
        df.at[idx, "機器番号"] = str(df.at[idx, "機器番号_norm"])
        assigned += 1

    logging.info(
        "[%s] 機器番号割り当て: extracted_rows=%d, kw_rows=%d, assigned=%d, max_distance=%d",
        side,
        len(device_rows),
        len(main_indices),
        assigned,
        max_distance,
    )
    return assigned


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
) -> Tuple[List[Dict], List[Dict[str, Any]], List[Dict[str, Any]]]:
    h, w = image_bgr.shape[:2]
    all_tokens: List[Dict] = []
    tokens_by_col: Dict[str, List[Dict]] = {k: [] for k in specs.keys()}
    device_no_rows: List[Dict[str, Any]] = []

    for col_name, rect in specs.items():
        x1, y1, x2, y2 = scale_rect(rect, scale_x, scale_y, w, h)
        if col_name == "機器番号":
            x1_delta = DEVICE_NO_X1_EXPAND_PX
            x2_delta = DEVICE_NO_X2_EXPAND_PX
            if side == "right":
                x1_delta = DEVICE_NO_RIGHT_X1_EXPAND_PX
                x2_delta = DEVICE_NO_RIGHT_X2_EXPAND_PX
            x1 = max(0, x1 + int(round(x1_delta * scale_x)))
            x2 = min(w, x2 + int(round(x2_delta * scale_x)))
        if x2 <= x1 or y2 <= y1:
            logging.warning("Invalid crop area for %s %s: %s", side, col_name, (x1, y1, x2, y2))
            continue

        crop = image_bgr[y1:y2, x1:x2]
        if col_name == "機器番号":
            device_no_rows = extract_device_no_rows_from_column(
                side=side,
                crop_bgr=crop,
                x1_abs=x1,
                y1_abs=y1,
                y_cluster=y_cluster,
                conf_threshold=conf_threshold,
                debug_dir=debug_dir,
            )
            logging.info("[%s] 機器番号抽出行数: %d", side, len(device_no_rows))
            continue

        processed = preprocess_crop(crop, col_name)

        slug = DEBUG_COLUMN_SLUG.get(col_name, col_name)
        crop_path = os.path.join(debug_dir, f"{side}_{slug}.png")
        bbox_path = os.path.join(debug_dir, f"{side}_{slug}_bbox.png")
        cv2.imwrite(crop_path, crop)
        if side == "right" and col_name == "容量(kW)":
            cv2.imwrite(os.path.join(debug_dir, "right_kw_crop.png"), crop)

        ocr_config = OCR_CONFIG_BY_COLUMN.get(col_name, "--oem 1 --psm 6")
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
        return [], [], device_no_rows

    clusters = cluster_rows(all_tokens, y_cluster)
    if not clusters:
        logging.warning("No row clusters generated for side: %s", side)
        return [], [], device_no_rows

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
            "機器番号_raw": "",
            "機器番号_norm": "",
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
            if col_name == "機器番号":
                row["機器番号_raw"] = merged
            elif col_name == "電圧(V)":
                merged = normalize_voltage(merged)
            elif col_name == "容量(kW)":
                selected_kw, kw_candidates, kw_note = parse_kw_value(merged)
                row["容量_raw"] = merged
                row["容量_candidates"] = "|".join(kw_candidates)
                row["容量_selected"] = selected_kw
                row["容量_parse_note"] = kw_note
                merged = selected_kw
            row[col_name] = merged

        row["機器番号_raw"] = str(row["機器番号_raw"]).strip()
        row["機器番号_norm"] = normalize_device_no(row["機器番号_raw"])
        row["機器番号"] = row["機器番号_norm"]
        row["機器名称"] = normalize_device_name(row["機器名称"])
        row["電圧(V)"] = normalize_voltage(row["電圧(V)"])
        if row["容量(kW)"]:
            row["容量(kW)"] = normalize_kw(row["容量(kW)"])
        row["容量_selected"] = row["容量(kW)"]
        logging.info("[%s] row_y=%d device_no raw='%s' norm='%s'", side, row["row_y"], row["機器番号_raw"], row["機器番号_norm"])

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

    return rows, dropped_rows, device_no_rows


def postprocess_rows_by_side(
    rows: List[Dict],
    side: str,
    device_no_rows: List[Dict[str, Any]],
    up_window: int = 2,
    down_window: int = 1,
) -> Tuple[List[Dict], List[Dict[str, Any]], Dict[str, int]]:
    if not rows:
        return [], [], {
            "main_rows_before": 0,
            "main_rows_after": 0,
            "inherit_no_count": 0,
            "inherit_name_count": 0,
            "absorbed_drop_count": 0,
            "device_rows_count": len(device_no_rows),
            "assigned_no_count": 0,
        }

    df = pd.DataFrame(rows).sort_values("row_y").reset_index(drop=True)
    for col in OUTPUT_COLUMNS + DEVICE_NO_DEBUG_COLUMNS + KW_DEBUG_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    dropped_rows: List[Dict[str, Any]] = []
    side_label = "左" if side == "left" else "右"

    for idx in range(len(df)):
        raw_no = str(df.at[idx, "機器番号_raw"]).strip() if "機器番号_raw" in df.columns else ""
        if not raw_no:
            raw_no = str(df.at[idx, "機器番号"]).strip()
        norm_no = weak_correct_device_no(raw_no)
        df.at[idx, "機器番号_raw"] = raw_no
        df.at[idx, "機器番号_norm"] = norm_no
        df.at[idx, "機器番号"] = norm_no
        df.at[idx, "機器名称"] = normalize_device_name(df.at[idx, "機器名称"])
        df.at[idx, "電圧(V)"] = normalize_voltage(df.at[idx, "電圧(V)"])
        df.at[idx, "容量(kW)"] = normalize_kw(df.at[idx, "容量(kW)"]) if df.at[idx, "容量(kW)"] else ""
        df.at[idx, "容量_selected"] = df.at[idx, "容量(kW)"]
        df.at[idx, "面(左/右)"] = side_label

    main_rows_before = int(df["容量(kW)"].apply(has_digit).sum())
    inherit_no_count = 0
    assigned_no_count = assign_device_no_to_main_rows(
        df=df,
        device_rows=device_no_rows,
        side=side,
        max_distance=DEVICE_NO_ASSIGN_MAX_DIST,
    )
    inherit_name_count = 0

    for idx in range(len(df)):
        if not has_digit(df.at[idx, "容量(kW)"]):
            continue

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
        row_no_raw = str(df.at[idx, "機器番号_raw"]).strip()
        row_no_norm = weak_correct_device_no(row_no_raw if row_no_raw else str(df.at[idx, "機器番号"]))
        row = {
            "機器番号": row_no_norm,
            "機器番号_raw": row_no_raw,
            "機器番号_norm": row_no_norm,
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
        "device_rows_count": len(device_no_rows),
        "assigned_no_count": assigned_no_count,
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
        side_rows, side_dropped, device_no_rows = process_side(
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

        corrected_rows, correction_dropped, stats = postprocess_rows_by_side(
            side_rows,
            side=side,
            device_no_rows=device_no_rows,
            up_window=2,
            down_window=1,
        )
        dropped_records.extend(correction_dropped)
        results.extend(corrected_rows)
        logging.info(
            "[%s] postprocess summary: main_rows %d -> %d, device_rows=%d, assigned_no=%d, inherit_no=%d, inherit_name=%d, absorbed_drop=%d",
            side,
            stats["main_rows_before"],
            stats["main_rows_after"],
            stats["device_rows_count"],
            stats["assigned_no_count"],
            stats["inherit_no_count"],
            stats["inherit_name_count"],
            stats["absorbed_drop_count"],
        )

    kept_df = pd.DataFrame(results)
    for col in OUTPUT_COLUMNS + DEVICE_NO_DEBUG_COLUMNS + KW_DEBUG_COLUMNS:
        if col not in kept_df.columns:
            kept_df[col] = ""
    kept_df = kept_df.sort_values(["面(左/右)", "row_y"]).reset_index(drop=True)

    out_df = kept_df[OUTPUT_COLUMNS + DEVICE_NO_DEBUG_COLUMNS + KW_DEBUG_COLUMNS].copy()
    out_df.to_csv(out_csv, index=False, encoding="utf-8")
    logging.info("CSV written: %s (rows=%d)", out_csv, len(out_df))

    kept_preview_path = str(Path(debug_dir) / "rows_kept.csv")
    kept_df[OUTPUT_COLUMNS + DEVICE_NO_DEBUG_COLUMNS + KW_DEBUG_COLUMNS].to_csv(kept_preview_path, index=False, encoding="utf-8")
    logging.info("Debug kept rows CSV written: %s (rows=%d)", kept_preview_path, len(kept_df))

    dropped_df = pd.DataFrame(dropped_records)
    drop_cols = OUTPUT_COLUMNS + DEVICE_NO_DEBUG_COLUMNS + KW_DEBUG_COLUMNS + ["drop_reason"]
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
