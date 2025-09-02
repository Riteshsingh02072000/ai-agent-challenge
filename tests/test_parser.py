import pandas as pd
import importlib
# import os

def test_parser():
    target = "icici"  # Change if testing another bank
    parser_module = importlib.import_module(f"custom_parser.{target}_parser")
    pdf_path = f"data/{target}/{target}_sample.pdf"
    csv_path = f"data/{target}/result.csv"

    df_pdf = parser_module.parse(pdf_path)
    df_csv = pd.read_csv(csv_path)

    assert df_pdf.equals(df_csv), "Parser output does not match expected CSV"
