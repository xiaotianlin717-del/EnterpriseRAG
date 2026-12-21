import sqlite3, json
from pathlib import Path

db = Path("data/enterprise_rag.db")
print("DB exists:", db.exists(), db.stat().st_size if db.exists() else None)
if db.exists():
    con = sqlite3.connect(db)
    cur = con.cursor()
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    print("tables:", tables)
    for t in tables:
        try:
            cnt = cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            print(f"  {t}: {cnt} rows")
        except Exception as e:
            print("  ", t, e)
    # documents
    try:
        cols = [d[1] for d in cur.execute("PRAGMA table_info(documents)")]
        print("documents columns:", cols)
        for row in cur.execute("SELECT id, user_id, original_filename FROM documents ORDER BY id"):
            print("  doc:", row)
    except Exception as e:
        print("documents err:", e)
    try:
        for row in cur.execute("SELECT id, document_id, chunk_index, substr(content,1,80) FROM document_chunks ORDER BY id LIMIT 40"):
            print("  chunk:", row)
    except Exception as e:
        print("chunks err:", e)
    con.close()
