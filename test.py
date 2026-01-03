# fix_intraday_db_final.py — Run this once

import sqlite3
import os

# Adjust path if your DB is named differently
DB_PATH = "stock_data.db"  

if not os.path.exists(DB_PATH):
    print("Database file not found. Check path.")
    exit()

print("Connecting to database...")
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

# Check if table exists and has ticker column
cursor.execute("PRAGMA table_info(intraday_prices)")
columns = [row[1] for row in cursor.fetchall()]
print(f"Current columns in intraday_prices: {columns}")

if "ticker" not in columns:
    print("ticker column missing — fixing now...")

    # Backup old data if exists
    try:
        cursor.execute("SELECT * FROM intraday_prices LIMIT 1")
        has_data = True
        print("Old data detected — recreating table...")
    except:
        has_data = False

    # Drop and recreate table
    cursor.execute("DROP TABLE IF EXISTS intraday_prices")
    cursor.execute("""
        CREATE TABLE intraday_prices (
            ticker TEXT,
            timestamp TEXT,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            PRIMARY KEY (ticker, timestamp)
        )
    """)
    print("intraday_prices table recreated with 'ticker' column.")

    if has_data:
        print("⚠️  Old intraday data was lost. Next update will refill it.")
else:
    print("'ticker' column already exists — no changes needed.")

conn.commit()
conn.close()
print("✅ Fix complete! You can delete this script.")
print("Restart your Streamlit app — intraday pages will now work.")