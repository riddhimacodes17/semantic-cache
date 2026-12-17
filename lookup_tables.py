import sqlite3

conn = sqlite3.connect("evaluation.db")
cursor = conn.cursor()

print("SEED CACHE TABLE:")
cursor.execute("SELECT * FROM seed_cache")

for row in cursor.fetchall():
    print(row)
    
print("\nBENCHMARK QUERIES TABLE:")
cursor.execute("SELECT * FROM benchmark_queries")

for row in cursor.fetchall():
    print(row)

conn.close()