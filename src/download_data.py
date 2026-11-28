"""Download the transcripts used locally (dataset stats and the analysis notebooks).

    python src/download_data.py

  data/raw/fleurs_km/{train,dev,test}.tsv   FLEURS Khmer transcripts (Hugging Face, ~1 MB)
  data/raw/slr42/km_kh_male/                SLR42 audio + line_index.tsv (OpenSLR, 866 MB zip)

FLEURS audio is not needed locally: training and evaluation run on Kaggle
(notebooks/train_whisper), which downloads its own copy.
"""

import os
import shutil
import urllib.request
import zipfile

from huggingface_hub import hf_hub_download

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = f"{ROOT}/data/raw"
SLR42_URLS = ["https://www.openslr.org/resources/42/km_kh_male.zip",
              "https://openslr.trmal.net/resources/42/km_kh_male.zip"]


def fleurs():
    os.makedirs(f"{RAW}/fleurs_km", exist_ok=True)
    for split in ("train", "dev", "test"):
        path = hf_hub_download("google/fleurs", f"data/km_kh/{split}.tsv", repo_type="dataset")
        shutil.copy(path, f"{RAW}/fleurs_km/{split}.tsv")
        print(f"FLEURS {split}.tsv")


def slr42():
    out = f"{RAW}/slr42"
    if os.path.exists(f"{out}/km_kh_male/line_index.tsv"):
        print("SLR42 already downloaded")
        return
    os.makedirs(out, exist_ok=True)
    zip_path = f"{out}/km_kh_male.zip"
    for url in SLR42_URLS:
        try:
            print(f"downloading {url} (866 MB)...")
            urllib.request.urlretrieve(url, zip_path)
            break
        except OSError as e:
            print(f"  failed: {e}")
    else:
        raise RuntimeError("SLR42 download failed from all mirrors")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out)
    print("SLR42 extracted")


if __name__ == "__main__":
    fleurs()
    slr42()
