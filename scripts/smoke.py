import argparse
import json
from pathlib import Path

from app.model import HousingModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="models/california-housing")
    parser.add_argument("--rows", type=Path, default=Path("examples/rows.json"))
    args = parser.parse_args()
    model = HousingModel.load(args.model_path)
    result = model.predict_usd(json.loads(args.rows.read_text()))
    print(json.dumps({"shape": list(result.shape), "price_usd": result.ravel().tolist()}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
