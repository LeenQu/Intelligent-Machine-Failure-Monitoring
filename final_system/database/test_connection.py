import os

import psycopg2
from dotenv import load_dotenv


load_dotenv()

database_url = os.getenv("DATABASE_URL")

if not database_url:
    raise ValueError("DATABASE_URL was not found in .env")

try:
    connection = psycopg2.connect(database_url)
    cursor = connection.cursor()

    print("✅ Connected to PostgreSQL successfully!\n")

    tables = ["sensor_readings", "predictions"]

    for table in tables:
        print(f"--- {table} ---")

        cursor.execute(
            """
            SELECT
                column_name,
                data_type,
                is_nullable
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = %s
            ORDER BY ordinal_position;
            """,
            (table,)
        )

        columns = cursor.fetchall()

        for column_name, data_type, is_nullable in columns:
            print(
                f"{column_name:<30} "
                f"{data_type:<25} "
                f"nullable={is_nullable}"
            )

        print()

    cursor.close()
    connection.close()

except Exception as error:
    print("❌ PostgreSQL connection failed.")
    print(error)