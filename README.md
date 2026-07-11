# GCN Movie Recommender

Thu muc nay dung de train va export mo hinh goi y phim GCN/LightGCN tren
MovieLens 100K hoac MovieLens 1M. File quan trong nhat sau khi train la
`*_recommender_bundle.pt`, dung lam source bundle cho `AI-service`.

## Cau truc chinh

- `scripts/export_gcn_100k_artifacts.py`: train/export MovieLens 100K.
- `scripts/export_gcn_1m_artifacts.py`: train/export MovieLens 1M.
- `requirement.txt`: dependency Python.
- `*.ipynb`: notebook phan tich va thu nghiem.
- `artifacts/`: output model, checkpoint, summary.

## Cai dat

```powershell
cd GCN_model\recommender_GCN
py -3.10 -m venv gcn_env
.\gcn_env\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirement.txt
```

Neu PowerShell chan activate:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\gcn_env\Scripts\Activate.ps1
```

Kiem tra nhanh:

```powershell
python -c "import torch; import torch_geometric; print(torch.__version__, torch.cuda.is_available())"
```

## Tai dataset

Tai MovieLens tu GroupLens: https://grouplens.org/datasets/movielens/

Giai nen vao dung thu muc:

```text
recommender_GCN/
  ml-100k/
    u.data
    u.item
    u.user
  ml-1m/
    ratings.dat
    movies.dat
    users.dat
```

Tai nhanh bang PowerShell:

```powershell
Invoke-WebRequest https://files.grouplens.org/datasets/movielens/ml-100k.zip -OutFile ml-100k.zip
Expand-Archive ml-100k.zip -DestinationPath .
Remove-Item ml-100k.zip

Invoke-WebRequest https://files.grouplens.org/datasets/movielens/ml-1m.zip -OutFile ml-1m.zip
Expand-Archive ml-1m.zip -DestinationPath .
Remove-Item ml-1m.zip
```

## Chay train/export

Smoke test 100K, nen chay truoc de kiem tra setup:

```powershell
python scripts/export_gcn_100k_artifacts.py --epochs 2 --force-cpu --output-dir artifacts/gcn_100k_smoke
```

Train 100K mac dinh:

```powershell
python scripts/export_gcn_100k_artifacts.py
```

Train 1M mac dinh:

```powershell
python scripts/export_gcn_1m_artifacts.py
```

Neu may yeu hoac muon ep CPU:

```powershell
python scripts/export_gcn_1m_artifacts.py --force-cpu --epochs 20 --bpr-samples-per-epoch 4096 --output-dir artifacts/gcn_1m_cpu_fast
```

## Output

Mac dinh output nam tai:

```text
artifacts/gcn_100k/
  gcn_100k_checkpoint.pt
  gcn_100k_recommender_bundle.pt
  gcn_100k_training_summary.json

artifacts/gcn_1m/
  gcn_1m_checkpoint.pt
  gcn_1m_recommender_bundle.pt
  gcn_1m_training_summary.json
```

- `*_recommender_bundle.pt`: file dung cho service goi y.
- `*_checkpoint.pt`: checkpoint day du neu muon train/evaluate tiep.
- `*_training_summary.json`: metric va thong tin lan train.

## Noi voi AI-service

Trong `AI-service/.env`, tro source bundle ve file GCN da train:

```env
GCN_SOURCE_BUNDLE_PATH=C:\path\to\Movie-App\GCN_model\recommender_GCN\artifacts\gcn_1m\gcn_1m_recommender_bundle.pt
GCN_BUNDLE_PATH=C:\path\to\Movie-App\AI-service\artifacts\movie_app_gcn_catalog_bundle.pt
AUTO_BUILD_GCN_CATALOG_ON_STARTUP=true
```

Sau do build catalog bundle:

```powershell
cd ..\..\AI-service
.\env\Scripts\python.exe -m app.build_catalog_gcn_bundle
```

## Ghi chu

- `artifacts/`, `ml-100k/`, `ml-1m/`, `gcn_env/` la file local va khong nen commit.
- Neu loi `FileNotFoundError`, kiem tra dataset da nam ngang hang voi `scripts/`.
- Neu train cham, giam `--epochs`, `--embedding-dim`, `--bpr-samples-per-epoch` hoac them `--force-cpu`.
