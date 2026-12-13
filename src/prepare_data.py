import os
from pathlib import Path

from dotenv import load_dotenv

from data_prep import save_wine_data


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def main():
    data_path = os.getenv("DATA_PATH")
    if not data_path:
        raise ValueError("Brak DATA_PATH w konfiguracji.")

    output_path = save_wine_data(ROOT / data_path)
    print(f"Dane zapisano w: {output_path}", flush=True)


if __name__ == "__main__":
    main()
