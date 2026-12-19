"""
Magic: The Gathering (Scryfall Oracle Cards) — сборка датасета и цифры для журнала.

Запуск (локально или в Google Colab):
    pip install pandas numpy requests
    python mtg_dataset_stats.py                 # скачает свежую выгрузку Scryfall
    python mtg_dataset_stats.py oracle-cards.json   # или возьмёт уже скачанный файл

Что делает:
  1. Скачивает bulk-файл "Oracle Cards" (одна запись на уникальную карту).
  2. Убирает мусор: токены, эмблемы, шуточные Un-сеты, цифровые карты Arena и т.п.
  3. Разворачивает вложенный JSON (цены, легальности, двусторонние карты) в плоскую таблицу.
  4. Сохраняет mtg_cards.csv — это и есть ваш датасет (снимок на сегодняшнюю дату).
  5. Печатает строку для журнала: N, d, K, % пропусков, баланс классов, % выбросов, типы признаков.

Задача: классификация редкости карты (common / uncommon / rare / mythic) по её свойствам и тексту.
"""
import json
import re
import sys
import datetime as dt

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 1. Загрузка
# ----------------------------------------------------------------------------
# Scryfall требует заголовки User-Agent и Accept, без них API отвечает ошибкой.
HEADERS = {"User-Agent": "MLCourseProject/1.0", "Accept": "application/json"}


def download_oracle_cards(path="oracle-cards.json"):
    import requests

    bulk = requests.get("https://api.scryfall.com/bulk-data", headers=HEADERS, timeout=30)
    bulk.raise_for_status()
    items = bulk.json()["data"]
    item = next(b for b in items if b.get("type") == "oracle_cards")

    # Ищем ссылку на сам файл, не полагаясь на точное имя поля:
    # сначала известные варианты, потом любую ссылку на .json, кроме самого API.
    url = item.get("download_uri") or item.get("download_url")
    if not url:
        candidates = [
            v for v in item.values()
            if isinstance(v, str) and v.startswith("http") and ".json" in v
        ]
        url = next((v for v in candidates if "api.scryfall.com" not in v), None)
    if not url:
        print("Не нашёл ссылку на файл. Вот что вернул Scryfall:")
        print(json.dumps(item, indent=2, ensure_ascii=False))
        raise RuntimeError(
            "Скачайте Oracle Cards вручную: https://scryfall.com/docs/api/bulk-data → "
            "кнопка Download у «Oracle Cards», и положите файл рядом со скриптом."
        )

    print(f"Скачиваю {url} (обновлено {item.get('updated_at', '?')}) ...")
    with requests.get(url, headers={"User-Agent": HEADERS["User-Agent"]}, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return path


# ----------------------------------------------------------------------------
# 2. Фильтрация: оставляем только "настоящие" бумажные карты
# ----------------------------------------------------------------------------
BAD_LAYOUTS = {
    "token", "double_faced_token", "emblem", "art_series", "planar",
    "scheme", "vanguard", "reversible_card", "augment", "host",
}
BAD_SET_TYPES = {"token", "memorabilia", "funny", "minigame", "alchemy", "vanguard"}
TARGET_CLASSES = ["common", "uncommon", "rare", "mythic"]  # special/bonus — единицы карт, выкидываем


def keep(card):
    return (
        card.get("layout") not in BAD_LAYOUTS
        and card.get("set_type") not in BAD_SET_TYPES
        and not card.get("digital", False)
        and "paper" in card.get("games", [])
        and card.get("rarity") in TARGET_CLASSES
    )


# ----------------------------------------------------------------------------
# 3. Разворачиваем JSON в плоскую строку
# ----------------------------------------------------------------------------
# Легальности pauper/paupercommander = "карта когда-то печаталась как common" —
# это прямая утечка целевой переменной, поэтому их не берём.
LEAKY_FORMATS = {"pauper", "paupercommander"}

SUPERTYPES = {"Legendary", "Basic", "Snow", "World", "Ongoing", "Elite", "Host"}


def face_value(card, key, how="first"):
    """Значение поля с верхнего уровня, а у двусторонних/split-карт — из card_faces."""
    if card.get(key) not in (None, ""):
        return card[key]
    faces = card.get("card_faces") or []
    vals = [f.get(key) for f in faces if f.get(key) not in (None, "")]
    if not vals:
        return None
    if how == "join":
        return "\n//\n".join(vals)
    return vals[0]


def to_number(x):
    """'3' -> 3.0; '*', '1+*', 'X', '?' -> NaN (переменная сила/выносливость)."""
    if x is None:
        return np.nan
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def to_price(x):
    return float(x) if x not in (None, "") else np.nan


def split_type_line(type_line):
    front = (type_line or "").split(" // ")[0]
    main, _, sub = front.partition(" — ")
    words = main.split()
    supers = [w for w in words if w in SUPERTYPES]
    types = [w for w in words if w not in SUPERTYPES]
    return " ".join(supers) or "none", " ".join(types) or "none", sub.strip() or None


def flatten(card):
    supertype, types, subtypes = split_type_line(face_value(card, "type_line"))
    prices = card.get("prices") or {}
    colors = face_value(card, "colors")
    row = {
        # --- служебное (не признаки) ---
        "name": card.get("name"),
        "rarity": card.get("rarity"),  # ЦЕЛЕВАЯ ПЕРЕМЕННАЯ
        # --- числовые ---
        "cmc": card.get("cmc"),
        "power": to_number(face_value(card, "power")),
        "toughness": to_number(face_value(card, "toughness")),
        "loyalty": to_number(face_value(card, "loyalty")),
        "edhrec_rank": card.get("edhrec_rank", np.nan),
        "penny_rank": card.get("penny_rank", np.nan),
        "price_usd": to_price(prices.get("usd")),
        "price_usd_foil": to_price(prices.get("usd_foil")),
        "price_eur": to_price(prices.get("eur")),
        "price_tix": to_price(prices.get("tix")),
        # --- категориальные ---
        "mana_cost": face_value(card, "mana_cost"),
        "supertype": supertype,
        "types": types,
        "subtypes": subtypes,
        "colors": "".join(colors) if colors is not None else None,
        "color_identity": "".join(card.get("color_identity", [])) or "C",
        "keywords": ";".join(card.get("keywords", [])) or None,
        "layout": card.get("layout"),
        "set": card.get("set"),
        "set_type": card.get("set_type"),
        "frame": card.get("frame"),
        "border_color": card.get("border_color"),
        "artist": face_value(card, "artist"),
        # --- бинарные ---
        "reserved": card.get("reserved"),
        "reprint": card.get("reprint"),
        "promo": card.get("promo"),
        "full_art": card.get("full_art"),
        "textless": card.get("textless"),
        "story_spotlight": card.get("story_spotlight"),
        "game_changer": card.get("game_changer"),
        # --- текстовые ---
        "oracle_text": face_value(card, "oracle_text", how="join"),
        "flavor_text": face_value(card, "flavor_text", how="join"),
        # --- дата ---
        "released_at": card.get("released_at"),
    }
    # легальности по форматам: legal / not_legal / banned / restricted
    for fmt, status in (card.get("legalities") or {}).items():
        if fmt not in LEAKY_FORMATS:
            row[f"legal_{fmt}"] = status
    return row


# ----------------------------------------------------------------------------
# 4. Типы признаков (для колонок журнала)
# ----------------------------------------------------------------------------
NUMERIC = ["cmc", "power", "toughness", "loyalty", "edhrec_rank", "penny_rank",
           "price_usd", "price_usd_foil", "price_eur", "price_tix"]
TEXT = ["oracle_text", "flavor_text"]
BOOLEAN = ["reserved", "reprint", "promo", "full_art", "textless", "story_spotlight", "game_changer"]
DATE = ["released_at"]
SERVICE = ["name", "rarity"]


def oracle_id(card):
    if card.get("oracle_id"):
        return card["oracle_id"]
    faces = card.get("card_faces") or []
    return faces[0].get("oracle_id") if faces and faces[0].get("oracle_id") else card.get("id")


def dedupe(cards):
    """Одна запись на уникальную карту (oracle_id).

    В Oracle Cards так уже есть, а в Default Cards одна карта встречается
    во всех тиражах. Тогда берём английский, не промо, самый свежий тираж —
    примерно так же Scryfall выбирает тираж для Oracle Cards.
    """
    def priority(c):
        return (c.get("lang") == "en", not c.get("promo", False), c.get("released_at") or "")

    best = {}
    for c in cards:
        key = oracle_id(c)
        if key not in best or priority(c) > priority(best[key]):
            best[key] = c
    if len(best) < len(cards):
        print(f"Убрал повторные тиражи: {len(cards)} -> {len(best)} уникальных карт")
    return list(best.values())


def build(path):
    import gzip
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        text = f.read()
    try:
        cards = json.loads(text)  # обычный JSON: [ {...}, {...} ]
    except json.JSONDecodeError:
        # JSON Lines (.jsonl): одна карта на строку
        cards = [json.loads(line.strip().rstrip(","))
                 for line in text.splitlines()
                 if line.strip() not in ("", "[", "]")]
    if not isinstance(cards, list):
        raise ValueError(
            f"{path} — это не выгрузка карт Scryfall (ожидался список карт, а внутри {type(cards).__name__}). "
            "Удалите файл и запустите скрипт ещё раз, он скачает выгрузку заново."
        )
    raw_n = len(cards)
    cards = dedupe([c for c in cards if keep(c)])
    df = pd.DataFrame([flatten(c) for c in cards])
    df["released_at"] = pd.to_datetime(df["released_at"])
    # бинарные: отсутствие поля у Scryfall означает False, а не пропуск
    for c in BOOLEAN:
        df[c] = df[c].fillna(False).astype(bool)
    return df, raw_n


def outlier_share(s):
    """Доля значений вне [Q1 - 1.5*IQR, Q3 + 1.5*IQR]."""
    s = s.dropna()
    if s.empty:
        return pd.Series(dtype=bool)
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)


def report(df, raw_n, path=""):
    features = [c for c in df.columns if c not in SERVICE]
    categorical = [c for c in features if c not in NUMERIC + TEXT + BOOLEAN + DATE]

    N, d, K = len(df), len(features), df["rarity"].nunique()
    dist = df["rarity"].value_counts(normalize=True).reindex(TARGET_CLASSES).fillna(0) * 100

    miss_cells = df[features].isna().mean().mean() * 100
    miss_rows = df[features].isna().any(axis=1).mean() * 100
    miss_by_col = (df[features].isna().mean() * 100).sort_values(ascending=False)

    out_rows = pd.Series(False, index=df.index)
    out_by_col = {}
    for c in NUMERIC:
        mask = outlier_share(df[c])
        out_by_col[c] = mask.mean() * 100 if len(mask) else 0
        out_rows.loc[mask[mask].index] = True
    out_any = out_rows.mean() * 100
    out_price = outlier_share(df["price_usd"]).mean() * 100

    print("\n" + "=" * 70)
    print(f"Карт в выгрузке: {raw_n}, после фильтрации: {N}")
    print("=" * 70)
    print("\nПропуски по признакам, % (топ-15):")
    print(miss_by_col.head(15).round(1).to_string())
    print("\nВыбросы по правилу 1.5*IQR, % от непустых значений:")
    for c, v in out_by_col.items():
        print(f"  {c:16s} {v:5.1f}")
    print("\nДлина oracle_text, слов: медиана",
          int(df["oracle_text"].fillna("").str.split().str.len().median()))

    print("\n" + "=" * 70)
    print("СТРОКА ДЛЯ ЖУРНАЛА")
    print("=" * 70)
    rows = [
        ("Ссылка на данные", f"свои данные: выгрузка Scryfall {'Default Cards' if 'default' in path else 'Oracle Cards'} от {dt.date.today()} "
                             f"(https://scryfall.com/docs/api/bulk-data)"),
        ("Название датасета", "Magic: The Gathering cards (Scryfall)"),
        ("N (число объектов)", N),
        ("d (число признаков)", d),
        ("K (количество классов)", f"{K} ({', '.join(TARGET_CLASSES)})"),
        ("Пропуски, % (одно число)", f"{miss_cells:.0f} % ячеек (строк хотя бы с одним пропуском: {miss_rows:.0f} %)"),
        ("Несбалансированные классы", "/".join(f"{v:.0f}" for v in dist.values) + "  (common/uncommon/rare/mythic)"),
        ("Выбросы, примерный %", f"{out_any:.0f} % объектов имеют выброс хотя бы в одном числовом признаке "
                                 f"(по цене price_usd: {out_price:.0f} %)"),
        ("Кол-во числовых признаков", len(NUMERIC)),
        ("Кол-во категориальных признаков", len(categorical)),
        ("Кол-во текстовых признаков", len(TEXT)),
        ("Кол-во признаков других типов", f"{len(BOOLEAN) + len(DATE)} ({len(BOOLEAN)} бинарных, {len(DATE)} дата)"),
    ]
    for k, v in rows:
        print(f"{k:34s} {v}")
    print("\nКатегориальные:", ", ".join(categorical))


if __name__ == "__main__":
    import os

    print("Скрипт запущен, ищу файл с картами...", flush=True)

    # В Jupyter/Colab в sys.argv лежат служебные аргументы ядра ("-f kernel-....json"),
    # поэтому аргументы командной строки читаем только при запуске обычным python.
    # Если oracle-cards.json уже скачан раньше — используем его, не качаем заново.
    in_notebook = "ipykernel" in sys.modules
    args = [] if in_notebook else [a for a in sys.argv[1:] if os.path.exists(a)]
    # файл, скачанный вручную с сайта, называется вроде oracle-cards-20261009090000.json
    import glob
    local = (sorted(glob.glob("oracle-cards*.json*")) or sorted(glob.glob("default-cards*.json*")))
    if args:
        path = args[0]
    elif local:
        path = local[-1]
        print(f"Беру локальный файл {path}")
    else:
        path = download_oracle_cards()
    df, raw_n = build(path)
    df.to_csv("mtg_cards.csv", index=False)
    print(f"Сохранено: mtg_cards.csv ({len(df)} строк)")
    report(df, raw_n, path)
