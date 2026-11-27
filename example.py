import unicodedata

s1 = "Tôi Yêu VIỆt         nAM"
s2 = "toi yeu viet nam."

def chuan_hoa_de_so_sanh(text):
    text = text.lower()

    text = unicodedata.normalize("NFD", text)

    ket_qua = ""
    for ky_tu in text:
        if not unicodedata.combining(ky_tu):
            ket_qua += ky_tu

    ket_qua = ket_qua.replace("đ", "d")

    ket_qua = " ".join(ket_qua.split())

    return ket_qua


cau_1 = chuan_hoa_de_so_sanh(s1)
cau_2 = chuan_hoa_de_so_sanh(s2)

if cau_1 == cau_2:
    print(1)
else:
    print(0)

