#!/usr/bin/env python3
"""
Simple agent.py for the Karbon "Agent-as-Coder" challenge.

Usage:
    python agent.py --target icici        # generate parser (if missing) and run tests
    python agent.py --target icici --force   # overwrite existing parser with template
"""

import pandas as pd
import argparse
import importlib
import os
import shutil
import subprocess
import sys
import textwrap
from datetime import datetime
from typing import Tuple

TEMPLATE = r'''
"""Auto-generated parser template for {target}.

This parser uses pdfplumber to extract text lines, heuristics to parse
date/description/amount/balance and a balance-diff + keyword fallback
to decide debit vs credit. 
"""

from datetime import datetime
from typing import Any, Dict, List
import pandas as pd
import pdfplumber


DEBIT_KEYWORDS = [
    "credit card payment", "card payment", "payment", "paid to", "imps", "upi",
    "neft transfer to", "withdrawal", "atm", "auto debit", "emi", "utility bill",
    "insurance premium", "debit card", "cash withdrawal", "upi qr", "transfer to",
    "service charge", "gst", "fee", "tax"
]
CREDIT_KEYWORDS = [
    "salary", "salary credit", "neft transfer from", "cheque deposit", "cash deposit",
    "deposit", "interest credit", "credit from", "refund", "credit"
]


def _parse_date(s: str) -> datetime:
    for fmt in ("%d-%m-%Y", "%d/%m/%Y", "%d-%m-%y"):
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            pass
    # last attempt: try ISO-like parse
    return datetime.strptime(s, "%Y-%m-%d")


def _clean_number(s: str) -> float:
    s2 = s.replace(",", "").replace("CR", "").replace("DR", "").strip()
    # If empty, return 0.0
    if s2 == "":
        return 0.0
    return float(s2)


def parse(pdf_path: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text:
                continue
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                if line.lower().startswith("date") or "karbon" in line.lower():
                    continue
                parts = line.split()
                if len(parts) < 3:
                    continue
                # date is first token, balance is last token, amount is second last
                date_str = parts[0]
                balance_str = parts[-1]
                amount_str = parts[-2]
                description = " ".join(parts[1:-2])
                try:
                    date_obj = _parse_date(date_str)
                    amt = _clean_number(amount_str)
                    bal = _clean_number(balance_str)
                except Exception:
                    # if parsing fails, skip the row
                    continue

                rows.append({
                    "date_obj": date_obj,
                    "Date": date_str,
                    "Description": description,
                    "amount": amt,
                    "Balance": bal
                })

    if not rows:
        return pd.DataFrame(columns=["Date", "Description", "Debit Amt", "Credit Amt", "Balance"])

    # sort by date to compute balance-diffs
    rows.sort(key=lambda r: r["date_obj"])

    output_rows = []
    prev_balance = None
    for r in rows:
        amt = r["amount"]
        bal = r["Balance"]
        desc = r["Description"].strip()

        debit_val = float("nan")
        credit_val = float("nan")

        if prev_balance is not None:
            diff = bal - prev_balance
            tol = max(0.01, 0.01 * max(1.0, amt))
            if abs(abs(diff) - amt) <= tol:
                # balance changed by amount -> determine sign
                if diff > 0:
                    credit_val = f"{amt:.2f}"
                else:
                    debit_val = f"{amt:.2f}"
            else:
                # fallback to keywords (debit-first intentionally)
                dl = desc.lower()
                matched = False
                for kw in DEBIT_KEYWORDS:
                    if kw in dl:
                        debit_val = f"{amt:.2f}"
                        matched = True
                        break
                if not matched:
                    for kw in CREDIT_KEYWORDS:
                        if kw in dl:
                            credit_val = f"{amt:.2f}"
                            matched = True
                            break
                if not matched:
                    # last-resort: use sign of diff if diff non-zero
                    if abs(diff) > tol:
                        if diff > 0:
                            credit_val = f"{amt:.2f}"
                        else:
                            debit_val = f"{amt:.2f}"
                    else:
                        debit_val = f"{amt:.2f}"
        else:
            # first row -> keyword fallback or default to debit
            dl = desc.lower()
            matched = False
            for kw in DEBIT_KEYWORDS:
                if kw in dl:
                    debit_val = f"{amt:.2f}"
                    matched = True
                    break
            if not matched:
                for kw in CREDIT_KEYWORDS:
                    if kw in dl:
                        credit_val = f"{amt:.2f}"
                        matched = True
                        break
            if not matched:
                debit_val = f"{amt:.2f}"

        output_rows.append([r["Date"], desc, debit_val, credit_val, f"{bal:.2f}"])
        prev_balance = bal

    df = pd.DataFrame(output_rows, columns=["Date", "Description", "Debit Amt", "Credit Amt", "Balance"])
    return df
'''.strip()


def _backup_if_exists(path: str) -> None:
    if os.path.exists(path):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        bak = f"{path}.bak.{stamp}"
        shutil.copy2(path, bak)
        print(f"Backed up existing parser -> {bak}")


def _write_parser(path: str, target: str) -> None:
    content = TEMPLATE.format(target=target)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Wrote parser template to {path}")


def _run_pytest() -> Tuple[int, str, str]:
    """Run pytest in subprocess and return (returncode, stdout, stderr)."""
    try:
        completed = subprocess.run(
            ["pytest", "-q"], capture_output=True, text=True, check=False
        )
        return completed.returncode, completed.stdout, completed.stderr
    except Exception as e:
        return 1, "", f"Failed to run pytest: {e}"


def _normalize_df_for_compare(df, df_expected):
    """Normalize common issues: strip strings, round numeric columns to 2 decimals,
    reorder columns to match expected, and ensure same dtypes where reasonable."""
    df2 = df.copy()

    # Ensure column order matches expected
    expected_cols = list(df_expected.columns)
    # If expected has cols not in df, create them
    for c in expected_cols:
        if c not in df2.columns:
            df2[c] = ""

    df2 = df2[expected_cols]

    # Strip whitespace from string columns
    for c in df2.select_dtypes(include=["object"]).columns:
        df2[c] = df2[c].astype(str).str.strip()

    # For numeric-like columns in expected, attempt to coerce and round
    for c in expected_cols:
        if pd.api.types.is_float_dtype(df_expected[c]) or pd.api.types.is_integer_dtype(df_expected[c]):
            # coerce and round
            try:
                df2[c] = df2[c].replace("", "0").astype(float).round(2)
            except Exception:
                # if cannot coerce, leave as-is
                pass

    return df2


def _local_debug_run(target: str) -> None:
    """Import the parser, run parse(), compare with CSV and write debug files."""
    parser_mod_name = f"custom_parser.{target}_parser"
    try:
        # ensure fresh import
        if parser_mod_name in sys.modules:
            del sys.modules[parser_mod_name]
        parser_module = importlib.import_module(parser_mod_name)
    except Exception as e:
        print(f"Failed to import parser module {parser_mod_name}: {e}")
        return

    pdf_path = os.path.join("data", target, f"{target}_sample.pdf")
    csv_path = os.path.join("data", target, "result.csv")

    if not os.path.exists(pdf_path):
        print(f"Missing PDF at {pdf_path}")
        return
    if not os.path.exists(csv_path):
        print(f"Missing expected CSV at {csv_path}")
        return

    try:
        df_pdf = parser_module.parse(pdf_path)
    except Exception as e:
        print(f"Parser raised an exception when parsing PDF: {e}")
        return

    df_expected = pd.read_csv(csv_path)

    df_pdf_norm = _normalize_df_for_compare(df_pdf, df_expected)
    df_expected_norm = _normalize_df_for_compare(df_expected, df_expected)

    # Write debug CSVs
    debug_out = os.path.join("debug_out.csv")
    debug_expected = os.path.join("debug_expected.csv")
    df_pdf_norm.to_csv(debug_out, index=False)
    df_expected_norm.to_csv(debug_expected, index=False)
    print(f"Wrote debug output to {debug_out} and expected to {debug_expected}")

    # Quick comparisons
    same_shape = df_pdf_norm.shape == df_expected_norm.shape
    equal = df_pdf_norm.equals(df_expected_norm)

    print(f"Shapes -> parsed: {df_pdf_norm.shape}, expected: {df_expected_norm.shape}")
    print(f"Exact equality: {equal}")

    if not equal:
        # show first 5 rows of each for quick inspection
        print("\n--- Parsed (first 5 rows) ---")
        print(df_pdf_norm.head(5).to_string(index=False))
        print("\n--- Expected (first 5 rows) ---")
        print(df_expected_norm.head(5).to_string(index=False))

        # Show row-wise boolean comparison (up to 10 rows)
        comp = df_pdf_norm.eq(df_expected_norm)
        print("\n--- Column-wise equality counts (parsed == expected) ---")
        print(comp.sum(axis=0).to_string())
    else:
        print("Parsed output matches expected CSV (after normalization).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, help="bank target name (e.g. icici)")
    ap.add_argument("--force", action="store_true", help="overwrite existing parser file")
    args = ap.parse_args()

    target = args.target.strip().lower()
    parser_path = os.path.join("custom_parser", f"{target}_parser.py")

    # ensure directories exist
    os.makedirs("custom_parser", exist_ok=True)
    data_dir = os.path.join("data", target)
    if not os.path.isdir(data_dir):
        print(f"data directory for target not found: {data_dir}")
        sys.exit(1)

    # Create or backup parser
    if not os.path.exists(parser_path) or args.force:
        if os.path.exists(parser_path) and args.force:
            _backup_if_exists(parser_path)
        elif os.path.exists(parser_path):
            print(f"Parser already exists at {parser_path}; use --force to overwrite.")
        _write_parser(parser_path, target)
    else:
        print(f"Parser exists at {parser_path}; skipping write. Use --force to overwrite.")

    # Run pytest
    print("\nRunning pytest to validate parser... (this may show failures if parser doesn't match expected CSV)\n")
    code, out, err = _run_pytest()
    print(out)
    if code == 0:
        print("✅ pytest passed. Parser parse() matches the expected CSV.")
        sys.exit(0)

    print("\n❌ pytest failed (non-zero exit). Running local debug parsing to assist...\n")
    _local_debug_run(target)

    # Final exit with pytest's return code to indicate failure to caller/CI
    sys.exit(code)


if __name__ == "__main__":
    main()
