# eda_stream_ultra.py
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pyarrow.parquet as pq
import pandas as pd

# Настройка шрифта для графиков
plt.rcParams["font.family"] = "DejaVu Sans"

# Пути к данным
TX_PATH = Path("transaction_fraud_data.parquet")
FX_PATH = Path("historical_currency_exchange.parquet")
OUT = Path("plots"); OUT.mkdir(exist_ok=True)

# Параметры потоковой обработки
BATCH_SIZE = 20_000      # размер загружаемой пачки строк (меньше — экономнее по памяти)
RESERVOIR  = 50_000      # размер случайной подвыборки для анализа распределения

# Функция для поиска имени колонки по ключевым словам
def pick(cols, keys):
    low = [c.lower() for c in cols]
    for k in keys:
        for i, c in enumerate(low):
            if k in c:
                return cols[i]
    return None

# ----- 1) Определяем нужные колонки в транзакциях -----
pf = pq.ParquetFile(str(TX_PATH))
tx_cols = pf.schema.names
col_amount = pick(tx_cols, ["amount", "sum", "value"])    # сумма транзакции
col_label  = pick(tx_cols, ["is_fraud","fraud","label","target"])  # метка мошенничества
col_time   = pick(tx_cols, ["timestamp","time","date"])  # время транзакции
need_tx = [c for c in [col_amount, col_label, col_time] if c]
print("Колонки:", need_tx)

# ----- 2) Переменные для агрегаций -----
rows_total = 0
fraud_sum = 0.0
hour_sum = np.zeros(24, dtype=np.float64)  # сумма меток по часам
hour_cnt = np.zeros(24, dtype=np.int64)    # количество транзакций по часам
day_sum = {}  # дата -> сумма меток
day_cnt = {}  # дата -> количество транзакций
rng = np.random.default_rng(42)
reservoir = np.empty(0, dtype=np.float64)  # подвыборка сумм транзакций

# ----- 3) Первый проход по данным: собираем статистику -----
for batch in pf.iter_batches(columns=need_tx, batch_size=BATCH_SIZE):
    df = batch.to_pandas(types_mapper=None)
    rows_total += len(df)

    # Суммируем метки мошенничества
    if col_label in df:
        fraud_sum += df[col_label].fillna(0).astype(float).sum()

    if col_time in df:
        t = pd.to_datetime(df[col_time], errors="coerce")
        hr = t.dt.hour.to_numpy()
        lab = df[col_label].fillna(0).to_numpy(dtype=float) if col_label in df else None

        # Статистика по часам
        if lab is not None:
            for h in range(24):
                mask = (hr == h)
                if mask.any():
                    hour_cnt[h] += int(mask.sum())
                    hour_sum[h] += float(lab[mask].sum())

        # Статистика по дням
        d = t.dt.date
        if lab is not None:
            for day, s in zip(d, lab):
                if pd.isna(day):
                    continue
                if day not in day_sum:
                    day_sum[day] = 0.0
                    day_cnt[day] = 0
                day_sum[day] += float(s)
                day_cnt[day] += 1

    # Reservoir sampling для сумм транзакций
    if col_amount in df:
        a = df[col_amount].astype(float).to_numpy()
        a = a[np.isfinite(a)]
        if a.size:
            if reservoir.size < RESERVOIR:
                take = min(RESERVOIR - reservoir.size, a.size)
                reservoir = np.concatenate([reservoir, a[:take]])
                a = a[take:]
            seen = rows_total
            for v in a:
                j = rng.integers(0, seen + 1)
                if j < RESERVOIR:
                    k = rng.integers(0, max(reservoir.size, 1))
                    reservoir[k] = v

print(f"Строк всего: {rows_total:,}")
fraud_rate = (fraud_sum / sum(day_cnt.values())) if day_cnt else np.nan
if not np.isnan(fraud_rate):
    print(f"Доля фрода: {fraud_rate:.4f}")

# Оценка 99-го перцентиля
p99 = np.percentile(reservoir, 99) if reservoir.size else None

# ----- 4) Визуализация -----
# 4.1 Гистограмма сумм (до p99) и лог-шкала
if reservoir.size:
    clip = reservoir[reservoir <= p99] if p99 else reservoir
    plt.figure(figsize=(8,5))
    plt.hist(clip, bins=60)
    plt.title("Распределение сумм (до 99-го перцентиля)")
    plt.xlabel("Сумма"); plt.ylabel("Количество")
    plt.tight_layout(); plt.savefig(OUT/"1_amount_hist_p99.png", dpi=160); plt.close()

    pos = reservoir[reservoir > 0]
    if pos.size:
        plt.figure(figsize=(8,5))
        plt.hist(pos, bins=80)
        plt.xscale("log")
        plt.title("Распределение сумм (лог-шкала)")
        plt.xlabel("Сумма (лог)"); plt.ylabel("Количество")
        plt.tight_layout(); plt.savefig(OUT/"1_amount_hist_log.png", dpi=160); plt.close()

# 4.2 Доля фрода по часам
if hour_cnt.sum() > 0:
    rate_hour = np.divide(hour_sum, hour_cnt, out=np.zeros_like(hour_sum), where=hour_cnt>0)
    plt.figure(figsize=(8,4))
    plt.plot(range(24), rate_hour, marker="o")
    plt.title("Доля мошенничества по часам суток")
    plt.xlabel("Час"); plt.ylabel("Доля фрода")
    plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT/"2_fraud_by_hour.png", dpi=160); plt.close()

# 4.3 Дневная доля фрода + сглаживание
if day_cnt:
    days = np.array(sorted(day_cnt.keys()))
    vals = np.array([day_sum[d]/day_cnt[d] for d in days], dtype=float)
    win = 7
    ma = np.convolve(vals, np.ones(win)/win, mode="same")
    plt.figure(figsize=(10,4))
    plt.plot(days, vals, label="Дневная доля")
    plt.plot(days, ma, label="Скользящее среднее (7 дней)")
    plt.title("Дневная доля мошенничества")
    plt.xlabel("Дата"); plt.ylabel("Доля фрода")
    plt.legend()
    plt.tight_layout(); plt.savefig(OUT/"3_daily_fraud_rate.png", dpi=160); plt.close()

# ----- 5) Анализ FX и корреляции -----
try:
    fx_schema = pq.read_schema(str(FX_PATH))
    fx_cols = fx_schema.names
    col_fx_date = pick(fx_cols, ["date"])
    col_fx_val = None
    for i in range(len(fx_schema)):
        t = fx_schema[i].type
        if t.is_floating() or t.is_integer():
            col_fx_val = fx_schema.names[i]; break

    if col_fx_date and col_fx_val and day_cnt:
        tbl = pq.read_table(str(FX_PATH), columns=[col_fx_date, col_fx_val])
        fx = tbl.to_pandas()
        fx[col_fx_date] = pd.to_datetime(fx[col_fx_date], errors="coerce").dt.date
        fx = fx.dropna().sort_values(col_fx_date)
        fx["ret"] = fx[col_fx_val].pct_change()
        fx["vol7"] = fx["ret"].rolling(7, min_periods=3).std()

        fraud_daily = pd.Series({d: day_sum[d]/day_cnt[d] for d in day_cnt})
        join = pd.DataFrame({"fraud": fraud_daily}).join(
            fx.set_index(col_fx_date)["vol7"], how="inner"
        ).dropna()

        if not join.empty:
            corr = float(join["fraud"].corr(join["vol7"]))
            plt.figure(figsize=(7,5))
            plt.scatter(join["vol7"], join["fraud"], s=10)
            plt.title(f"Фрод vs Волатильность валюты (corr = {corr:.2f})")
            plt.xlabel("Волатильность FX (ст. откл. 7д доходности)")
            plt.ylabel("Доля фрода")
            plt.tight_layout(); plt.savefig(OUT/"4_fraud_vs_fx_vol.png", dpi=160); plt.close()
            print(f"Корреляция фрод vs FX: {corr:.3f}")
except Exception as e:
    print("FX пропущен:", e)

print("Готово. Графики в папке:", OUT.resolve())
