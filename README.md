# Đồng hồ sức khỏe | Phân loại nhiễu tín hiệu PPG

**Vũ Ngọc Quý · 23DT4 · Đại học Bách khoa Đà Nẵng**

Khi cổ tay di chuyển, tín hiệu quang học trên đồng hồ có thể bị nhiễu. Liệu một mạng nhỏ có thể phân biệt hai mức nhiễu trước bước ước tính nhịp tim?

Đây là bản thử nghiệm viết lại cho portfolio cá nhân, tập trung vào xử lý tín hiệu và đánh giá mô hình. Dữ liệu là sóng sin cộng nhiễu, không chứa bản ghi người đeo. Thử nghiệm chưa đánh giá khả năng phát hiện bất thường sức khỏe hay đo SpO₂.

![Tín hiệu mô phỏng và đường học](examples/overview.png)

## Chạy lại bằng Python 3.11 hoặc 3.12

Trong thư mục dự án, tạo môi trường bằng `python -m venv .venv`. Kích hoạt bằng `.venv\Scripts\activate.bat` trong Windows CMD hoặc `source .venv/bin/activate` trên Linux.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python train.py
```

## Thiết kế thí nghiệm

[train.py](train.py) tạo 1.200 đoạn dài 4 giây ở 25 Hz với tần số 0,9–2 Hz. Độ lệch chuẩn của nhiễu Gauss nằm trong khoảng 0,05–0,45 hoặc 0,37–0,77. Hai khoảng có phần giao nhau. Mỗi đoạn cho 99 hiệu số giữa các điểm liên tiếp.

MLP có hai lớp ẩn 32 và 8 nút, dùng Adam, lô 32 mẫu và seed 42. Tập huấn luyện, xác thực và kiểm thử lần lượt gồm 840, 180 và 180 mẫu. Sau 40 epoch, chương trình ghi biểu đồ và hai tệp CSV vào `outputs/`.

## Kết quả trên dữ liệu mô phỏng

| Nhãn gốc | Dự đoán thấp | Dự đoán cao |
|---|---:|---:|
| Nhiễu thấp | 71 | 17 |
| Nhiễu cao | 31 | 61 |

Mô hình phân loại đúng **132/180 mẫu (73,33%)** nhưng bỏ sót 31/92 mẫu nhiễu cao. [Lịch sử huấn luyện](examples/history.csv) cho thấy loss xác thực tăng trở lại trong khi loss huấn luyện tiếp tục giảm. Có thể thử dừng sớm dựa trên tập xác thực và kiểm tra trên dữ liệu Red/IR tách theo người đeo.

[Xem ma trận gốc](examples/confusion.csv) · [Kiểm thử bộ sinh tín hiệu](test_signal.py)
