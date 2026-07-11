# GCN Movie Recommender

Train và export mô hình gợi ý phim GCN/LightGCN với MovieLens 100K hoặc MovieLens 1M.

> Các lệnh bên dưới dành cho Windows PowerShell.

## Yêu cầu

- Git
- Python 3.10

## Bước 1: Clone repository

```powershell
git clone https://github.com/Nguyenit21262/GCN.git
cd GCN
```

## Bước 2: Tạo môi trường và cài dependency

Kết quả `python --version` phải là Python 3.10.x. Sau đó tạo môi trường ảo:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirement.txt
```

Nếu PowerShell chặn lệnh kích hoạt môi trường:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Bước 3: Tải dataset

Nên tải MovieLens 100K để chạy thử trước:

```powershell
Invoke-WebRequest -Uri "https://files.grouplens.org/datasets/movielens/ml-100k.zip" -OutFile "ml-100k.zip"
Expand-Archive -Path "ml-100k.zip" -DestinationPath "."
Remove-Item "ml-100k.zip"
```

Nếu muốn train với MovieLens 1M:

```powershell
Invoke-WebRequest -Uri "https://files.grouplens.org/datasets/movielens/ml-1m.zip" -OutFile "ml-1m.zip"
Expand-Archive -Path "ml-1m.zip" -DestinationPath "."
Remove-Item "ml-1m.zip"
```

## Bước 4: Kiểm tra cài đặt

```powershell
python -c "import torch, torch_geometric; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

## Bước 5: Chạy thử

Lệnh sau train 2 epochs bằng CPU với MovieLens 100K:

```powershell
python scripts/export_gcn_100k_artifacts.py --epochs 2 --force-cpu --output-dir artifacts/gcn_100k_smoke
```

Setup thành công khi lệnh chạy xong và tạo thư mục `artifacts/gcn_100k_smoke`.

## Bước 6: Train mô hình

MovieLens 100K:

```powershell
python scripts/export_gcn_100k_artifacts.py
```

MovieLens 1M:

```powershell
python scripts/export_gcn_1m_artifacts.py
```

Bundle dùng cho hệ thống gợi ý được tạo tại:

- `artifacts/gcn_100k/gcn_100k_recommender_bundle.pt`
- `artifacts/gcn_1m/gcn_1m_recommender_bundle.pt`
