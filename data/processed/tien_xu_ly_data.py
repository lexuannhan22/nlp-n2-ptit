
import html
import re
import unicodedata

import emoji
import pandas as pd
from underthesea import word_tokenize
from sklearn.model_selection import train_test_split


FILE_INPUT = "C:/Users/Admin/nlp-n2-ptit/data/labeled/raw_7k2_deepseek_labeled.csv"
FILE_OUTPUT = "C:/Users/Admin/nlp-n2-ptit/data/processed/new_processed.csv"
TEST_SIZE = 0.2
RANDOM_STATE = 42

TEENCODE = {
    "ko": "không", "k": "không", "hok": "không", "hông": "không",
    "dc": "được", "đc": "được", "sp": "sản phẩm", "nv": "nhân viên",
    "dmx": "điện máy xanh", "ib": "inbox", "oke": "ok",
}

# Các token này được giữ lại khi xóa dấu câu.
TOKENS = {"urltoken", "emailtoken", "phonetoken", "numtoken",
          "emojitoken", "symboltoken"}
TOKEN_PATTERN = r"\b(urltoken|emailtoken|phonetoken|numtoken|emojitoken|symboltoken)\b"


def doc_du_lieu(duong_dan):
    """Đọc CSV và lấy hai cột cần dùng, không thay đổi nhãn hay lọc dòng."""
    df = pd.read_csv(duong_dan, encoding="utf-8-sig", dtype=str,
                     keep_default_na=False)
    df = df[["noi_dung", "label"]].copy()
    print("Số dòng đọc được:", len(df))
    return df


def chuan_hoa_van_ban(text):
    """Chuẩn hóa Unicode, chuyển chữ thường và bỏ HTML, khoảng trắng thừa."""
    text = unicodedata.normalize("NFC", text).lower()
    text = html.unescape(text)
    text = re.sub(r"<!--[\s\S]*?-->|</?[a-z][^>]*>", " ", text)
    return " ".join(text.split())


def bo_dau_tieng_viet(text):
    """Bỏ dấu bằng Unicode combining để tạo khóa so khớp trùng."""
    text = unicodedata.normalize("NFD", str(text))
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(ky_tu for ky_tu in text if unicodedata.combining(ky_tu) == 0)


def thay_thong_tin(text):
    """Thay email, URL, số điện thoại, số và emoji bằng token chung."""
    # Xử lý email trước URL và số điện thoại trước số thường để tránh nhận nhầm.
    text = re.sub(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", " emailtoken ", text)
    text = re.sub(
        r"(?:https?://|www\.)[^\s<>]+|"
        r"\b[\w-]+(?:\.[\w-]+)*\.(?:com|vn|net|org|info|io|me|ly|xyz)"
        r"(?![\w-])(?:/[^\s<>]*)?",
        " urltoken ", text,
    )
    text = re.sub(
        r"(?<!\w)(?:\+?84|0)(?:[ .-]*\d){9}(?!\w)", " phonetoken ", text
    )
    # Xử lý emoji trước số để nhận diện nguyên vẹn emoji như 1️⃣.
    text = emoji.replace_emoji(text, replace=" emojitoken ")
    text = re.sub(r"\d+(?:[.,]\d+)*", " numtoken ", text)
    return " ".join(text.split())


def bo_dau_cau_va_sua_teencode(text):
    """Bỏ dấu câu và thay các từ viết tắt có trong bảng TEENCODE."""
    text_goc = text
    text = re.sub(r"[^\w\s]|_", " ", text)
    ket_qua = []
    for tu in text.split():
        ket_qua.append(TEENCODE.get(tu, tu))
    text = " ".join(ket_qua)

    
    if text == "" and text_goc.strip() != "":
        text = "symboltoken"
    return text


def tach_tu(text):
    """Tách từ tiếng Việt và giữ nguyên các token đặc biệt."""
    ket_qua = []
    for phan in re.split(TOKEN_PATTERN, text):
        if phan in TOKENS:
            ket_qua.append(phan)
        elif phan.strip():
            ket_qua.append(word_tokenize(phan, format="text"))
    return " ".join(" ".join(ket_qua).split())


def loai_bo_dong_trung(df):
    """Giữ lại dòng đầu tiên của câu trùng nhau, kể cả khi khác cách gõ dấu."""
    df = df.copy()
    df["noi_dung_khong_dau"] = df["noi_dung"].apply(bo_dau_tieng_viet)
    df = df.drop_duplicates(
        subset=["noi_dung_khong_dau", "label"],
        keep="first",
    )
    df = df.drop(columns=["noi_dung_khong_dau"])
    print("Sau bỏ dòng trùng:", len(df), "dòng")
    return df.reset_index(drop=True)


def chia_train_test(df):
    """Thêm cột split với 80% train, 20% test và giữ tỉ lệ nhãn tương tự."""
    train_idx, test_idx = train_test_split(
        df.index,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    df["split"] = "train"
    df.loc[test_idx, "split"] = "test"

    print("Phân chia dữ liệu:")
    for ten_tap in ("train", "test"):
        tap = df[df["split"] == ten_tap]
        print(f"  {ten_tap}: {len(tap)} dòng")

    return df


def main():
    # Đọc dữ liệu rồi lần lượt xử lý nội dung.
    df = doc_du_lieu(FILE_INPUT)

    df["noi_dung"] = df["noi_dung"].apply(chuan_hoa_van_ban)
    print("Sau chuẩn hóa cơ bản:", len(df), "dòng")
    df["noi_dung"] = df["noi_dung"].apply(thay_thong_tin)
    print("Sau thay thông tin bằng token:", len(df), "dòng")
    df["noi_dung"] = df["noi_dung"].apply(bo_dau_cau_va_sua_teencode)
    print("Sau bỏ dấu câu và sửa teencode:", len(df), "dòng")
    df["noi_dung"] = df["noi_dung"].apply(tach_tu)
    print("Sau tách từ:", len(df), "dòng")

    # Loại các dòng trùng trước khi lưu kết quả.
    df = loai_bo_dong_trung(df)
    df = chia_train_test(df)

    df.to_csv(FILE_OUTPUT, index=False, encoding="utf-8-sig")
    print("Đã lưu:", FILE_OUTPUT)
    print("Số mẫu mỗi nhãn:")
    print(df["label"].value_counts().sort_index())


if __name__ == "__main__":
    main()
