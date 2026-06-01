"""
validar um ficheiro de dados com o Pandera
python scripts/run_validation.py --data-path data/processed/clean_data.csv
"""
import argparse, sys
from pathlib import Path
# adiciona a raiz do projeto ao path para conseguir importar os módulos
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from data_validation.validation import validate_heart_data_pandera

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", required=True)   # caminho do CSV a validar
    args = ap.parse_args()
    df = pd.read_csv(args.data_path)
    ok, errors = validate_heart_data_pandera(df)
    print(f"Validation {'PASSED' if ok else 'FAILED'} for {args.data_path}")
    if not ok:
        print(errors)
        sys.exit(1)   
