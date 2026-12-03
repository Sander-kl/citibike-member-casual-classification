# %%
"""
Step 01 - Download the raw Citi Bike trip data.

Downloads the monthly Citi Bike trip files for 2024 and 2025 and extracts
the CSV files into Raw_data/. The 2024 files are used for training
(step 02) and the 2025 files for the test set (step 08).

Source:  https://s3.amazonaws.com/tripdata/{YYYYMM}-citibike-tripdata.zip
Input:   none (downloads from the Citi Bike S3 bucket)
Output:  Raw_data/{YYYYMM}-citibike-tripdata*.csv
Run:     python data_preparation/01_download_citi_bike.py   (from the repo root)
"""
import requests
import zipfile
from pathlib import Path
from io import BytesIO

# %%
# --- config ---
RAW_DIR = Path("Raw_data")
RAW_DIR.mkdir(parents=True, exist_ok=True)

# All months of 2024 and 2025. Only January to August 2025 end up in the
# test set (see TEST_END in modeling/config.py).
MONTHS = [
    "202401", "202402", "202403", "202404", "202405", "202406",
    "202407", "202408", "202409", "202410", "202411", "202412",
    "202501", "202502", "202503", "202504", "202505", "202506",
    "202507", "202508", "202509", "202510", "202511", "202512",
]

BASE_URL = "https://s3.amazonaws.com/tripdata/{month}-citibike-tripdata.zip"


# %%
# --- download and extract one month ---
def download_month(month: str) -> bool:
    """Download one monthly zip and extract its CSV files into RAW_DIR."""
    url = BASE_URL.format(month=month)
    print(f"Downloading {month} from {url} ...")
    resp = requests.get(url, timeout=120)

    if resp.status_code != 200:
        print(f"  FAILED ({resp.status_code}): check the URL/month manually.")
        return False

    with zipfile.ZipFile(BytesIO(resp.content)) as z:
        # only extract the trip CSVs, skip macOS metadata (__MACOSX)
        members = [
            m for m in z.namelist()
            if m.endswith(".csv") and "__MACOSX" not in m
        ]
        for m in members:
            z.extract(m, RAW_DIR)
            # some zips contain a subfolder; move the CSV up into RAW_DIR
            extracted_path = RAW_DIR / m
            if extracted_path.parent != RAW_DIR:
                target = RAW_DIR / extracted_path.name
                extracted_path.rename(target)

    print(f"  Extracted {len(members)} file(s) for {month}.")
    return True


# %%
results = {month: download_month(month) for month in MONTHS}

# %%
# --- summary ---
print("\nSummary:")
for month, ok in results.items():
    print(f"  {month}: {'OK' if ok else 'FAILED'}")

failed = [m for m, ok in results.items() if not ok]
if failed:
    print(f"\nRetry these manually or check the URL: {failed}")
