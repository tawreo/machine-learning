# Предсказание редкости карт Magic: The Gathering

Домашнее задание по курсу «Машинное обучение».

**Задача:** классификация редкости карты MTG (common / uncommon / rare / mythic) по её характеристикам,
ценам и тексту правил.

**Данные:** выгрузка [Scryfall](https://scryfall.com/docs/api/bulk-data) (Default Cards от 09.10.2026),
32 360 уникальных бумажных карт, 54 признака.

| Файл | Что это |
|---|---|
| `mtg_rarity.ipynb` | основной ноутбук: разведочный анализ, предобработка, kNN и другие классификаторы |
| `mtg_dataset_stats.py` | сборка `mtg_cards.csv` из выгрузки Scryfall и подсчёт характеристик датасета |
| `mtg_cards.csv` | готовый датасет (снимок от 09.10.2026) |

## Результат

Лучшая модель — градиентный бустинг с весами классов: ошибка на тестовой выборке 0.214 (точность ≈ 79%),
полнота класса mythic 0.79. Метод ближайших соседей (k = 10): ошибка 0.383.

## Как запустить

```
pip install numpy pandas matplotlib seaborn scikit-learn scipy jupyter ipykernel
jupyter notebook mtg_rarity.ipynb
```

Чтобы пересобрать датасет: скачать Default Cards со страницы Scryfall в папку со скриптом и выполнить
`python mtg_dataset_stats.py`.
