# -*- coding: utf-8 -*-
"""Tiền xử lý bộ dữ liệu Ham/Spam đã gán nhãn thủ công.

Nguồn duy nhất: data/labeled/comments_manually_labeled.csv
Đầu ra: data/final/comments_final.csv và preprocessing_report.json

Chương trình chỉ đọc file nguồn, không sửa hoặc ghi đè file gán nhãn.
Tách từ tiếng Việt bằng underthesea; không cần pandas hoặc notebook.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List


# Bảo đảm thông báo tiếng Việt hiển thị đúng trên Windows/PowerShell cũ.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_PACKAGES = PROJECT_ROOT / ".python_packages"
if LOCAL_PACKAGES.is_dir():
    sys.path.insert(0, str(LOCAL_PACKAGES))

try:
    import underthesea
    from underthesea import text_normalize as uts_text_normalize
    from underthesea import word_tokenize
except ImportError as exc:
    raise RuntimeError(
        "Thiếu underthesea. Chạy: python -m pip install underthesea==9.5.0"
    ) from exc

DEFAULT_INPUT = PROJECT_ROOT / "data" / "labeled" / "comments_manually_labeled.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "final"
DEFAULT_OUTPUT = DEFAULT_OUTPUT_DIR / "comments_final.csv"
DEFAULT_REPORT = DEFAULT_OUTPUT_DIR / "preprocessing_report.json"

REQUIRED_COLUMNS = {"source_row", "id", "content", "label", "spam_reason"}
LABEL_TO_ID = {"Ham": 0, "Spam": 1}
ALLOWED_SPAM_REASONS = {
    "advertising_contact", "loan_finance_scam", "group_recruitment",
    "competitor_promotion", "meaningless_symbols", "gibberish_random",
    "numeric_junk", "abusive_trolling", "off_topic", "other_spam",
}

# Chỉ chuẩn hóa các dạng viết tắt tương đối rõ nghĩa trong ngữ cảnh đánh giá.
# Tránh ánh xạ mơ hồ như "kh" vì có thể là "không" hoặc "khách hàng".
TEENCODE = {
    "k": "không", "ko": "không", "khong": "không", "kg": "không",
    "hk": "không", "hok": "không", "hem": "không",
    "dc": "được", "đc": "được", "duoc": "được", "đuoc": "được",
    "sp": "sản phẩm", "dmx": "điện máy xanh", "đmx": "điện máy xanh",
    "tgdd": "thế giới di động", "tgdđ": "thế giới di động",
    "bh": "bảo hành", "nv": "nhân viên", "sdt": "số điện thoại",
    "sđt": "số điện thoại", "sd": "sử dụng", "gh": "giao hàng",
    "ml": "máy lạnh", "mg": "máy giặt", "tv": "tivi",
    "okie": "ổn", "oke": "ổn", "gud": "tốt", "tks": "cảm ơn",
    "thanks": "cảm ơn", "mik": "mình", "mk": "mình",
    "mn": "mọi người", "j": "gì", "vs": "với", "cx": "cũng",
    "bth": "bình thường", "bt": "bình thường", "htr": "hỗ trợ",
    "cskh": "chăm sóc khách hàng", "đt": "điện thoại",
    "dt": "điện thoại", "ib": "inbox", "lh": "liên hệ",
    "ship": "giao hàng", "đag": "đang", "mún": "muốn",
    "sài": "xài", "tot": "tốt", "tôt": "tốt", "rat": "rất",
}

# Chỉ sửa các cụm mất dấu/lỗi gõ có nghĩa đủ rõ trong miền đánh giá điện máy.
# Cụm dài được thay trước để tránh thay từng phần sai ngữ cảnh.
PHRASE_NORMALIZATION = {
    "cham soc khach hang": "chăm sóc khách hàng",
    "ky thuat vien": "kỹ thuật viên",
    "ki thuat vien": "kĩ thuật viên",
    "dien may xanh": "điện máy xanh",
    "the gioi di dong": "thế giới di động",
    "giao hag": "giao hàng",
    "giao hang": "giao hàng",
    "nhan vien": "nhân viên",
    "bao hanh": "bảo hành",
    "san pham": "sản phẩm",
    "hoat dong": "hoạt động",
    "ho tro": "hỗ trợ",
    "lap dat": "lắp đặt",
    "lắp đăt": "lắp đặt",
    "khach hang": "khách hàng",
    "nhiet tinh": "nhiệt tình",
    "su dung": "sử dụng",
    "chat luong": "chất lượng",
    "may giat": "máy giặt",
    "may lanh": "máy lạnh",
    "tu lanh": "tủ lạnh",
    "dien thoai": "điện thoại",
    "rất tôt": "rất tốt",
}

DOMAIN_FIXED_WORDS = [
    "điện máy xanh", "thế giới di động", "chăm sóc khách hàng",
    "kỹ thuật viên", "kĩ thuật viên", "sản phẩm", "nhân viên",
    "bảo hành", "giao hàng", "lắp đặt", "hoạt động", "hỗ trợ",
    "khách hàng", "dịch vụ", "sử dụng", "chất lượng", "tư vấn",
    "đổi trả", "điện thoại", "máy lạnh", "máy giặt", "tủ lạnh",
    "nồi cơm điện", "lò vi sóng", "máy lọc nước", "máy xay sinh tố",
    "bếp từ", "máy hút bụi", "điều hòa", "âm thanh", "màn hình",
]

SPECIAL_TAGS = {
    "specialurltoken": "<URL>",
    "specialemailtoken": "<EMAIL>",
    "specialphonetoken": "<PHONE_NUMBER>",
    "specialemojitoken": "<EMOJI>",
}

# Danh sách bảo thủ cho cột thử nghiệm loại stopword. Không bỏ từ phủ định
# (không, chưa, chẳng...) và các từ có thể biểu đạt đánh giá.
STOPWORDS = {
    "và", "là", "mà", "thì", "của", "cho", "với", "ở", "tại", "trong",
    "trên", "dưới", "từ", "đến", "về", "này", "đó", "kia", "các", "những",
    "một", "cái", "chiếc", "con", "khi", "lúc", "nên", "để", "theo", "do",
    "bởi", "như", "vậy", "ra", "vào", "lên", "xuống", "qua", "lại",
}

URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
EMAIL_RE = re.compile(r"(?i)\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[ .-]?\d){8,10}(?!\d)")
HTML_TAG_RE = re.compile(r"<[^>]*>")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
WHITESPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"(?u)\b[\wđĐ]+\b")
EMOJI_RE = re.compile(
    "[\U0001F1E6-\U0001F1FF\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF\uFE0E-\uFE0F]",
    flags=re.UNICODE,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_display_text(value: str) -> str:
    """Chuẩn hóa nhẹ, giữ nguyên thông tin ngữ nghĩa cho mô hình hiện đại."""
    text = unicodedata.normalize("NFC", value or "")
    text = html.unescape(text)
    text = HTML_TAG_RE.sub(" ", text)
    text = ZERO_WIDTH_RE.sub("", text)
    # Tách từ/số bị dính chữ hoa, kể cả chữ hoa tiếng Việt:
    # "tốtNhé" -> "tốt Nhé", "5.950.000ĐMX" -> "5.950.000 ĐMX".
    separated: List[str] = []
    previous = ""
    for char in text:
        if previous and (previous.islower() or previous.isdigit()) and char.isupper():
            separated.append(" ")
        separated.append(char)
        previous = char
    text = "".join(separated)
    text = "".join(
        " " if unicodedata.category(char) in {"Cc", "Cf"} else char
        for char in text
    )
    return WHITESPACE_RE.sub(" ", text).strip()


def replace_sensitive_patterns(text: str) -> str:
    """Ẩn giá trị riêng nhưng giữ tín hiệu URL/email/số điện thoại cho mô hình."""
    # Dùng token nội bộ không có dấu câu để bảo vệ thẻ qua bước tách từ.
    text = URL_RE.sub(" specialurltoken ", text)
    text = EMAIL_RE.sub(" specialemailtoken ", text)
    return PHONE_RE.sub(" specialphonetoken ", text)


def restore_special_tags(text: str) -> str:
    """Khôi phục các token bảo vệ thành thẻ rõ nghĩa trong dữ liệu đầu ra."""
    for internal_token, final_tag in SPECIAL_TAGS.items():
        # Underthesea đôi khi nối token bảo vệ với từ bên cạnh bằng dấu `_`.
        # Hấp thụ dấu nối đó để thẻ luôn trở lại thành một token độc lập.
        text = re.sub(
            rf"_?{re.escape(internal_token)}_?", f" {final_tag} ", text
        )
    return WHITESPACE_RE.sub(" ", text).strip()


def normalize_teencode(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        # Không đổi các ký hiệu đơn vị/model khi đứng ngay sau một con số.
        if token in {"k", "j", "ml", "mg"} and re.search(
            r"\d[\w./-]*\s*$", text[: match.start()]
        ):
            return token
        return TEENCODE.get(token, token)

    return WORD_RE.sub(replace, text)


def normalize_language_text(display_text: str) -> str:
    """Chuẩn hóa chữ thường, teencode và lỗi gõ đủ chắc chắn về ngữ nghĩa."""
    text = replace_sensitive_patterns(display_text.lower())
    text = EMOJI_RE.sub(" specialemojitoken ", text)
    # Một chuỗi emoji liền nhau chỉ cần một thẻ đại diện cho tín hiệu emoji.
    text = re.sub(
        r"(?:\s*specialemojitoken\s*)+", " specialemojitoken ", text
    )
    # Tách riêng dạng viết dính số lượng với "sp": "3sp" -> "3 sản phẩm".
    text = re.sub(r"(?<=\d)sp\b", " sản phẩm", text)
    # Giảm kéo dài quá mức nhưng vẫn giữ dấu hiệu nhấn mạnh/lặp ký tự.
    text = re.sub(r"([^\W\d_])\1{3,}", r"\1\1\1", text, flags=re.UNICODE)

    for source, target in sorted(
        PHRASE_NORMALIZATION.items(), key=lambda item: len(item[0]), reverse=True
    ):
        pattern = rf"(?<!\w){re.escape(source)}(?!\w)"
        text = re.sub(pattern, target, text)

    text = normalize_teencode(text)
    text = uts_text_normalize(text)
    return WHITESPACE_RE.sub(" ", text).strip()


def segment_vietnamese(normalized_text: str) -> str:
    """Tách từ ghép tiếng Việt bằng mô hình CRF của underthesea."""
    segmented = word_tokenize(
        normalized_text,
        format="text",
        use_token_normalize=True,
        fixed_words=DOMAIN_FIXED_WORDS,
    )
    return WHITESPACE_RE.sub(" ", segmented).strip()


def build_tfidf_text(segmented_text: str) -> str:
    """Bỏ dấu câu sau khi đã tách từ; giữ từ ghép nối bằng dấu gạch dưới."""
    # Tách token bảo vệ khỏi dấu câu/từ ghép lân cận trước khi làm sạch.
    for internal_token in SPECIAL_TAGS:
        segmented_text = re.sub(
            rf"_?{re.escape(internal_token)}_?",
            f" {internal_token} ",
            segmented_text,
        )
    # Thay dấu câu bằng khoảng trắng thay vì xóa cả token. Ví dụ
    # "4.990.000" -> "4 990 000" và thẻ đặc biệt vẫn được giữ nguyên.
    without_punctuation = re.sub(r"(?u)[^\w\s]", " ", segmented_text)
    tokens = WORD_RE.findall(without_punctuation)
    # Các mẫu như "...", "!!!" là dữ liệu Spam có giá trị, không được xóa.
    result = " ".join(tokens) if tokens else "symboltoken"
    return restore_special_tags(result)


def remove_stopwords(tokenized_text: str) -> str:
    return " ".join(token for token in tokenized_text.split() if token not in STOPWORDS)


def read_and_validate(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file nguồn: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"File nguồn thiếu cột bắt buộc: {sorted(missing)}")
        rows = list(reader)

    if not rows:
        raise ValueError("File nguồn không có dữ liệu.")

    ids = set()
    source_rows = set()
    errors: List[str] = []
    for line_number, row in enumerate(rows, start=2):
        content = (row.get("content") or "").strip()
        label = (row.get("label") or "").strip()
        spam_reason = (row.get("spam_reason") or "").strip()
        record_id = (row.get("id") or "").strip()
        source_row = (row.get("source_row") or "").strip()

        if not content:
            errors.append(f"dòng {line_number}: content trống")
        if not record_id:
            errors.append(f"dòng {line_number}: id trống")
        elif record_id in ids:
            errors.append(f"dòng {line_number}: id trùng {record_id}")
        ids.add(record_id)

        if not source_row.isdigit():
            errors.append(f"dòng {line_number}: source_row không hợp lệ")
        elif source_row in source_rows:
            errors.append(f"dòng {line_number}: source_row trùng {source_row}")
        source_rows.add(source_row)

        if label not in LABEL_TO_ID:
            errors.append(f"dòng {line_number}: nhãn không hợp lệ {label!r}")
        elif label == "Spam" and spam_reason not in ALLOWED_SPAM_REASONS:
            errors.append(f"dòng {line_number}: spam_reason không hợp lệ {spam_reason!r}")
        elif label == "Ham" and spam_reason:
            errors.append(f"dòng {line_number}: Ham không được có spam_reason")

        if len(errors) >= 20:
            break

    if errors:
        raise ValueError("Dữ liệu nguồn chưa đạt kiểm tra:\n- " + "\n- ".join(errors))
    return rows


def transform_rows(rows: Iterable[Dict[str, str]]) -> List[Dict[str, object]]:
    result: List[Dict[str, object]] = []
    for row in rows:
        original = row["content"]
        display_text = normalize_display_text(original)
        normalized_internal = normalize_language_text(display_text)
        phobert_internal = segment_vietnamese(normalized_internal)
        normalized = restore_special_tags(normalized_internal)
        phobert = restore_special_tags(phobert_internal)
        tfidf = build_tfidf_text(phobert_internal)
        no_stopwords = remove_stopwords(tfidf)
        label_name = row["label"].strip()
        if not normalized or not phobert or not tfidf:
            raise ValueError(f"Văn bản rỗng sau tiền xử lý tại source_row={row['source_row']}")

        result.append({
            "source_row": int(row["source_row"]),
            "id": row["id"].strip(),
            "content_original": original,
            "text_normalized": normalized,
            "text_phobert": phobert,
            "text_tfidf": tfidf,
            "text_tfidf_no_stopwords": no_stopwords or tfidf,
            "label": LABEL_TO_ID[label_name],
            "label_name": label_name.lower(),
            "spam_reason": row["spam_reason"].strip() if label_name == "Spam" else "",
        })
    return result


def atomic_write_csv(rows: List[Dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    fieldnames = [
        "source_row", "id", "content_original", "text_normalized", "text_phobert",
        "text_tfidf", "text_tfidf_no_stopwords", "label", "label_name",
        "spam_reason",
    ]
    with temp_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(output_path)


def atomic_write_json(data: Dict[str, object], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temp_path.replace(output_path)


def verify_output(path: Path, expected_rows: int) -> Dict[str, object]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != expected_rows:
        raise RuntimeError(f"Sai số dòng đầu ra: {len(rows)} != {expected_rows}")
    label_counts = Counter(row["label_name"] for row in rows)
    if set(label_counts) - {"ham", "spam"}:
        raise RuntimeError(f"Đầu ra có nhãn lạ: {dict(label_counts)}")
    if any(
        not row["text_normalized"].strip()
        or not row["text_phobert"].strip()
        or not row["text_tfidf"].strip()
        for row in rows
    ):
        raise RuntimeError("Đầu ra còn văn bản rỗng sau tiền xử lý.")
    if len({row["id"] for row in rows}) != len(rows):
        raise RuntimeError("Đầu ra có id trùng lặp.")
    return {
        "row_count": len(rows),
        "label_counts": dict(sorted(label_counts.items())),
        "output_sha256": sha256_file(path),
    }


def run(input_path: Path, output_path: Path, report_path: Path) -> None:
    source_hash_before = sha256_file(input_path)
    rows = read_and_validate(input_path)
    transformed = transform_rows(rows)
    atomic_write_csv(transformed, output_path)
    verification = verify_output(output_path, len(rows))
    source_hash_after = sha256_file(input_path)
    if source_hash_before != source_hash_after:
        raise RuntimeError("File nguồn đã thay đổi trong khi xử lý; dừng để bảo vệ dữ liệu.")

    reason_counts = Counter(
        row["spam_reason"] for row in transformed if row["label_name"] == "spam"
    )
    compound_rows = sum("_" in str(row["text_phobert"]) for row in transformed)
    compound_tokens = sum(
        sum("_" in token for token in str(row["text_phobert"]).split())
        for row in transformed
    )
    report: Dict[str, object] = {
        "source_file": str(input_path),
        "source_sha256_before": source_hash_before,
        "source_sha256_after": source_hash_after,
        "source_unchanged": True,
        "output_file": str(output_path),
        **verification,
        "vietnamese_tokenizer": f"underthesea {underthesea.__version__}",
        "rows_with_compound_words": compound_rows,
        "compound_word_token_count": compound_tokens,
        "teencode_dictionary_size": len(TEENCODE),
        "phrase_normalization_size": len(PHRASE_NORMALIZATION),
        "spam_reason_counts": dict(sorted(reason_counts.items())),
        "columns": list(transformed[0].keys()),
        "notes": {
            "content_original": "Nội dung gốc để đối chiếu; không dùng đồng thời với cột text khác làm đặc trưng.",
            "text_normalized": "Chữ thường; chuẩn hóa Unicode/HTML/khoảng trắng, teencode, lỗi gõ chắc nghĩa và token URL/email/phone/emoji.",
            "text_phobert": "Văn bản đã tách từ ghép tiếng Việt bằng underthesea; giữ dấu câu, dùng cho PhoBERT/word embeddings.",
            "text_tfidf": "Văn bản underthesea đã bỏ dấu câu nhưng giữ từ ghép bằng dấu gạch dưới; dùng cho BoW/TF-IDF.",
            "text_tfidf_no_stopwords": "Biến thể thử nghiệm bỏ stopword bảo thủ; vẫn giữ từ phủ định.",
            "label": "0=Ham, 1=Spam.",
            "spam_reason": "Chỉ dùng phân tích/thống kê, không làm đặc trưng để tránh rò rỉ nhãn.",
        },
    }
    atomic_write_json(report, report_path)

    print(f"[OK] Nguồn không đổi: {source_hash_after}")
    print(f"[OK] Số dòng: {verification['row_count']:,}")
    print(f"[OK] Phân bố nhãn: {verification['label_counts']}")
    print(f"[OK] Tách từ tiếng Việt: underthesea {underthesea.__version__}")
    print(f"[OK] Dòng có từ ghép: {compound_rows:,}/{len(transformed):,}")
    print(f"[OK] Dữ liệu cuối: {output_path}")
    print(f"[OK] Báo cáo kiểm tra: {report_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tiền xử lý dữ liệu Ham/Spam đã gán nhãn.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


if __name__ == "__main__":
    try:
        args = parse_args()
        run(args.input.resolve(), args.output.resolve(), args.report.resolve())
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1)
