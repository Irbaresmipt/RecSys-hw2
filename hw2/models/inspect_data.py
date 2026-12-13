"""python -m models.inspect_data data — показать начало файлов архива."""
import gzip
import sys

for name in ("user_ratings.gz", "item_meta.gz"):
    path = f"{sys.argv[1] if len(sys.argv) > 1 else 'data'}/{name}"
    print(f"=== {path}")
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for _ in range(2):
            print(f.readline()[:600])
