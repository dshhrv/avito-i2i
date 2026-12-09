import requests
import zipfile
from pathlib import Path

def download_data():
    data_dir = Path(__file__).resolve().parents[2] / "data"
    data_dir.mkdir(exist_ok=True)
    archive = data_dir / "public_dataset.zip"
    url = "https://disk.yandex.ru/d/YHEYBQ3mEMhQwg"
    api = "https://cloud-api.yandex.net/v1/disk/public/resources/download"
    response = requests.get(api, params={"public_key": url, "path": "/public_dataset.zip"}, timeout=60)
    response.raise_for_status()
    with requests.get(response.json()["href"], stream=True, timeout=60) as response:
        response.raise_for_status()
        with archive.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024**2):
                file.write(chunk)
    with zipfile.ZipFile(archive) as file:
        file.extractall(data_dir)
    archive.unlink()
    print("Dataset downloaded and extracted")

if __name__ == "__main__":
    download_data()