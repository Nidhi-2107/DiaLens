"""Try downloading a public mirror of the Pima CSV. If it fails, download manually from Kaggle."""
from pathlib import Path
import requests

DEST = Path(__file__).parent / "data" / "diabetes.csv"
URLS = [
    "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv",
    "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv",
]

def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"Dataset already exists: {DEST}")
        return
    for url in URLS:
        try:
            print(f"Trying {url}")
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            if b"Outcome" not in r.content[:5000] and b"outcome" not in r.content[:5000]:
                print("Downloaded file did not look like the expected Pima CSV; trying next source.")
                continue
            DEST.write_bytes(r.content)
            print(f"Saved dataset to {DEST}")
            return
        except Exception as exc:
            print(f"Could not download from this source: {exc}")
    print("\nAutomatic download failed.")
    print("Download the CSV from https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database")
    print(f"and save it as: {DEST}")

if __name__ == "__main__":
    main()
