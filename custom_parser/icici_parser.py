import pandas as pd
import pdfplumber
from datetime import datetime
from typing import List, Dict, Any

# Helper lists for keyword fallback (debit-first)
DEBIT_KEYWORDS = [
    "credit card payment", "card payment", "payment", "paid to", "imps", "upi",
    "neft transfer to", "withdrawal", "atm", "auto debit", "emi", "utility bill",
    "insurance premium", "debit card", "cash withdrawal", "upi qr", "transfer to"
]
CREDIT_KEYWORDS = [
    "salary", "salary credit", "neft transfer from", "cheque deposit", "cash deposit",
    "deposit", "interest credit", "credit from", "refund"
]


def _parse_date(s: str) -> datetime:
    # expect format like "01-08-2024"
    for fmt in ("%d-%m-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            pass
    # fallback: try parsing year-month-day
    return datetime.strptime(s, "%Y-%m-%d")


def _clean_number(s: str) -> float:
    # remove commas, stray chars (like CR/DR), then convert
    s2 = s.replace(",", "").replace("CR", "").replace("DR", "").strip()
    return float(s2)


def parse(pdf_path: str) -> pd.DataFrame:
    raw_rows: List[Dict[str, Any]] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text:
                continue
            for line in text.split("\n"):
                # skip header/footer lines that are not data rows
                line_l = line.strip()
                if not line_l or line_l.lower().startswith("date") or "chatgpt" in line_l.lower() or "karbon" in line_l.lower():
                    continue

                parts = line_l.split()
                if len(parts) < 3:
                    continue

                # Typical layout (as in your file):
                # Date  Description (many words)  Amount  Balance
                try:
                    date_str = parts[0]
                    balance_str = parts[-1]
                    amount_str = parts[-2]
                    description = " ".join(parts[1:-2])
                    # parse values
                    date_obj = _parse_date(date_str)
                    amt = _clean_number(amount_str)
                    bal = _clean_number(balance_str)
                except Exception:
                    # If parsing failed, skip that line
                    continue

                raw_rows.append({
                    "date": date_obj,
                    "date_str": date_str,
                    "description": description,
                    "amount": amt,
                    "balance": bal
                })

    if not raw_rows:
        return pd.DataFrame(columns=["Date", "Description", "Debit Amt", "Credit Amt", "Balance"])

    # sort chronologically (oldest -> newest)
    raw_rows.sort(key=lambda r: r["date"])

    final_rows = []
    prev_balance = None

    for r in raw_rows:
        amt = r["amount"]
        bal = r["balance"]
        desc = r["description"].strip()

        debit_val = float("nan")
        credit_val = float("nan")

        if prev_balance is not None:
            diff = bal - prev_balance
            # tolerance: absolute small value or 1% of amount
            tol = max(0.01, 0.01 * max(1.0, amt))
            if abs(abs(diff) - amt) <= tol:
                # balance change matches amount
                if diff > 0:
                    credit_val = f"{amt:.2f}"
                else:
                    debit_val = f"{amt:.2f}"
            else:
                # fallback to keyword rules
                dl = desc.lower()
                # check debit keywords first (ensures "credit card payment" -> debit)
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
                    # last fallback: use sign of diff if diff is non-zero
                    if abs(diff) > tol:
                        credit_val = f"{amt:.2f}" if diff > 0 else ""
                        debit_val = f"{amt:.2f}" if diff < 0 else ""
                    else:
                        # unknown: put amount into debit or credit as empty strings (prefer debit)
                        debit_val = f"{amt:.2f}"
        else:
            # first row: no previous balance. Try keyword fallback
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
                # default to debit if uncertain
                debit_val = f"{amt:.2f}"

        final_rows.append([r["date_str"], desc, debit_val, credit_val, f"{bal:.2f}"])
        prev_balance = bal

    df = pd.DataFrame(final_rows, columns=["Date", "Description", "Debit Amt", "Credit Amt", "Balance"])
    return df
