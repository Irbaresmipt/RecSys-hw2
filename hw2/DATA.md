# Данные

**Студент:** Поплевин Никита Дмитриевич, группа Б05-326

**Архив:** https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0

## Подготовка (из директории hw2)

```bash
mkdir -p data
curl -L -o zen_dataset.tar.gz "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1"
tar -xzf zen_dataset.tar.gz -C data
# если файлы распаковались во вложенную папку:
find data -mindepth 2 -name '*.gz' -exec mv {} data/ \;
python -m models.inspect_data data
```

Нужны `data/user_ratings.gz` и `data/item_meta.gz`. Это CSV в gzip:

- `user_ratings.gz`: `userId`, `trainRatings`, `testRatings` (словари `{itemId: 0/1}` строкой);
- `item_meta.gz`: `itemId`, `title`, `content`.

Первый столбец без имени (номер строки) не используется.

## Подвыборка

Параметры заданы в `models/config.py`: `n_users`, `min_train_pos`, `min_item_count`, `seed`.
Статистика до и после фильтрации выводится в разделе 1 ноутбука. `n_users=0` берёт всех пользователей.
