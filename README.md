# Web cuối kì Python nâng cao (FastAPI + Render)

Mỗi bài = 1 trang: /bai-1 (video Brown), /bai-2 (bảng điều khiển ABC-12), /bai-3 (hồi quy cholesterol), /bai-4 (GDP & lạm phát).

## QUAN TRỌNG: thay dữ liệu mẫu bằng dữ liệu thật
Các file trong `data/` hiện là DỮ LIỆU MẪU ngẫu nhiên chỉ để chạy thử. Hãy chép đè file thật của bạn (cùng tên):
- data/abc-12.csv (không tiêu đề, 7 cột giá)
- data/health.csv (cột age, bmi, chol)
- data/vietnam_gdp_growth_1985_2024.csv (cột Nam, Tang_truong_%)
- data/vietnam_inflation_1996_2024.csv (cột Nam, Lam_phat_%)
Và chép video thật của bạn đè static/video/brownian.mp4 (video hiện tại chỉ là bản thử 30 giây, tạo bằng tools/video.py).

## Chạy local
python -m venv .venv ; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload     # mở http://127.0.0.1:8000

## Deploy: push lên GitHub rồi tạo Web Service/Blueprint trên Render (render.yaml có sẵn).
