import os 
from dotenv import load_dotenv

load_dotenv()

DB_CONFIG = {
    'host': os.getenv('POSTGRES_HOST', 'localhost'),
    'port': int(os.getenv('POSTGRES_PORT', 5432)),
    'user': os.getenv('POSTGRES_USER', 'qcs'),
    'password': os.getenv('POSTGRES_PASSWORD', 'qcs_pass'),
    'database': os.getenv('POSTGRES_DB', 'qcs_db')
}

TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "KOTAKBANK.NS", "LT.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS",
    "HINDUNILVR.NS", "AXISBANK.NS", "BAJFINANCE.NS", "WIPRO.NS",
    "TITAN.NS", "MARUTI.NS", "SUNPHARMA.NS", "ULTRACEMCO.NS",
    "ASIANPAINT.NS", "HCLTECH.NS"
    ]

LOOKBACK_YEARS = 5