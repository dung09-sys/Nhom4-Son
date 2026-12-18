# AI pha màu sơn tự động – giao diện demo

## Chạy trong VS Code
1. Mở thư mục `paint_demo` bằng VS Code (File → Open Folder).
2. Mở Terminal (Ctrl + `) và chạy:
```
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
3. Trình duyệt tự mở địa chỉ http://localhost:8501.

Lần đầu mở, ứng dụng mất khoảng 5–10 giây để huấn luyện mô hình từ `data.csv`, các lần sau chạy ngay.

## Cấu trúc
- `app.py`: toàn bộ giao diện và mô hình
- `data.csv`: dữ liệu công thức và màu Lab (364 mẫu có số đo)
- `.streamlit/config.toml`: màu giao diện

## Gợi ý trình bày với thầy cô
1. Tab **Mô hình thuận**: nạp một mẫu có sẵn, kéo thanh trượt thay đổi công thức và xem màu đổi theo.
2. Tab **Mô hình nghịch**: chọn "Ảnh mẫu", kéo thanh chọn vùng màu, xem công thức đề xuất và màu mô phỏng.
3. Tab **Kết quả mô hình**: ΔE00, R², biểu đồ so sánh các mô hình.
