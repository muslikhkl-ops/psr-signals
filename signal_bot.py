"""PSR Session Breakout — сигналы в Telegram.

Каждый запуск (раз в 5 минут через GitHub Actions) бот:
  1. скачивает 5-минутные свечи USD/JPY и NASDAQ (Yahoo Finance);
  2. по правилам стратегии восстанавливает, что уже произошло сегодня:
     выставление ордеров, срабатывание, безубыток, стоп, цель, закрытие по времени;
  3. отправляет в Telegram только новые события и запоминает их в state.json.

Правила те же, что в советнике PSR_Session_Breakout.mq5 и в отчёте:
  ночной диапазон с 18:00 NY -> в начале окна buy stop над максимумом и sell stop под минимумом,
  стоп = другая граница, цель = 2R, при +1R стоп в безубыток, закрытие в заданное время.
"""
import json
import os
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests

NY = ZoneInfo("America/New_York")
LOCAL = ZoneInfo(os.environ.get("LOCAL_TZ", "Asia/Tashkent"))
STATE_FILE = os.environ.get("STATE_FILE", "state.json")
TOKEN = os.environ.get("TELEGRAM_TOKEN", "").strip()
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
DEPOSIT = float(os.environ.get("DEPOSIT", "0") or 0)       # депозит в $, для расчёта лота
RISK_PCT = float(os.environ.get("RISK_PCT", "0.5") or 0.5)  # риск на сделку, %
NAS_USD_PER_POINT = float(os.environ.get("NAS_USD_PER_POINT", "1") or 1)  # $ за 1 пункт при 1 лоте у брокера

RR = 2.0
BE_R = 1.0
BUF_ATR = 0.05

# символ, тикер диапазона, окно (NY), закрытие (NY), тикер «наличного» индекса для пересчёта
JOBS = [
    dict(id="USDJPY-LON", name="USD/JPY", sym="USDJPY", ticker="USDJPY=X", start="02:00", end="06:00", flat="12:00", digits=3),
    dict(id="USDJPY-NY", name="USD/JPY", sym="USDJPY", ticker="USDJPY=X", start="08:00", end="11:00", flat="12:00", digits=3),
    dict(id="NAS100", name="NASDAQ 100", sym="NAS100", ticker="NQ=F", cash="^NDX", start="09:30", end="11:30", flat="15:55", digits=1),
]


# ---------------------------------------------------------------- данные
def fetch_yahoo(ticker, days=5):
    """5-минутные свечи из Yahoo Finance (публичный chart API, без ключа)."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {"interval": "5m", "range": f"{days}d", "includePrePost": "true"}
    headers = {"User-Agent": "Mozilla/5.0"}
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=20)
            r.raise_for_status()
            res = r.json()["chart"]["result"][0]
            q = res["indicators"]["quote"][0]
            df = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"]},
                              index=pd.to_datetime(res["timestamp"], unit="s", utc=True))
            return df.dropna().tz_convert(NY)
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3)
    raise RuntimeError(f"Yahoo {ticker}: {last}")


def hm(s):
    h, m = s.split(":")
    return int(h), int(m)


def at(day, s):
    h, m = hm(s)
    return datetime(day.year, day.month, day.day, h, m, tzinfo=NY)


def atr15(df):
    m15 = df.resample("15min").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    pc = m15.close.shift(1)
    tr = pd.concat([m15.high - m15.low, (m15.high - pc).abs(), (m15.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / 14, adjust=False).mean()


# ---------------------------------------------------------------- логика одного окна
def timeline(job, df, day, now, basis=0.0, busy_until=None):
    """Восстанавливает события окна `job` за NY-дату `day` по свечам до `now`.
    Возвращает (события, статус): статус None — сделки нет, "open" — сделка открыта, datetime — время выхода."""
    ev = []
    t_start, t_end, t_flat = at(day, job["start"]), at(day, job["end"]), at(day, job["flat"])
    if now < t_start:
        return ev, None
    if busy_until == "open" or (busy_until is not None and busy_until > t_start):
        ev.append(("skip", t_start, {}))
        return ev, None
    day_open = t_start.replace(hour=18, minute=0) - timedelta(days=1)
    rng = df[(df.index >= day_open) & (df.index < t_start)]
    if len(rng) < 12:
        return ev, None
    a = atr15(df[df.index < t_start])
    buf = BUF_ATR * (a.iloc[-1] if len(a) else 0)
    hi, lo = rng.high.max() - basis, rng.low.min() - basis
    buyP, sellP = hi + buf, lo - buf
    o = dict(hi=hi, lo=lo, buyP=buyP, sellP=sellP, buySL=lo, sellSL=hi,
             buyTP=buyP + RR * (buyP - lo), sellTP=sellP - RR * (hi - sellP))
    ev.append(("setup", t_start, o))

    bars = df[(df.index >= t_start) & (df.index <= now)]
    bars = bars.assign(high=bars.high - basis, low=bars.low - basis, close=bars.close - basis, open=bars.open - basis)
    fill = None
    for ts, b in bars.iterrows():
        if ts >= t_end:
            break
        up, dn = b.high >= buyP, b.low <= sellP
        if up or dn:
            d = 1 if (up and not dn) else -1 if (dn and not up) else (1 if b.open - buyP > sellP - b.open else -1)
            fill = (ts, d)
            break
    if fill is None:
        if now >= t_end:
            ev.append(("nofill", t_end, o))
        return ev, None

    ts0, d = fill
    entry = buyP if d == 1 else sellP
    sl = o["buySL"] if d == 1 else o["sellSL"]
    tp = o["buyTP"] if d == 1 else o["sellTP"]
    R = abs(entry - sl)
    ev.append(("fill", ts0, dict(o, dir=d, entry=entry, sl=sl, tp=tp, R=R)))
    be_done = False
    for ts, b in bars[bars.index >= ts0].iterrows():
        hit_sl = b.low <= sl if d == 1 else b.high >= sl
        if hit_sl:
            res = d * (sl - entry) / R
            ev.append(("be_hit" if be_done else "sl", ts, dict(price=sl, r=res)))
            return ev, ts
        if ts == ts0:
            continue  # в свече входа цель не засчитываем (как в бэктесте)
        hit_tp = b.high >= tp if d == 1 else b.low <= tp
        if hit_tp:
            ev.append(("tp", ts, dict(price=tp, r=RR)))
            return ev, ts
        if not be_done and BE_R > 0 and ((b.high >= entry + BE_R * R) if d == 1 else (b.low <= entry - BE_R * R)):
            be_done = True
            sl = entry
            ev.append(("be", ts, dict(price=entry)))
        if ts >= t_flat:
            ev.append(("flat", ts, dict(price=b.close, r=d * (b.close - entry) / R)))
            return ev, ts
    return ev, "open"


# ---------------------------------------------------------------- тексты
def lots_text(job, price, dist):
    if DEPOSIT <= 0:
        return ""
    risk = DEPOSIT * RISK_PCT / 100
    if job["sym"] == "USDJPY":
        loss_per_lot = dist * 100000 / price  # $ на 1 лот
    else:
        loss_per_lot = dist * NAS_USD_PER_POINT
    lots = risk / loss_per_lot if loss_per_lot > 0 else 0
    return f"\nЛот при риске {RISK_PCT}% ({risk:.0f}$): <b>{max(lots, 0.01):.2f}</b>"


def fmt(x, job):
    return f"{x:.{job['digits']}f}"


def loc(ts):
    return ts.astimezone(LOCAL).strftime("%H:%M")


def render(job, kind, ts, p, last_price=None):
    n = f"<b>{job['name']}</b>"
    f = lambda x: fmt(x, job)  # noqa: E731
    if kind == "setup":
        bp = f"\nЦена сейчас (по данным бота): {f(last_price)}" if last_price is not None else ""
        return (f"📋 {n} — окно {job['start']}–{job['end']} NY (до {loc(at(ts.date(), job['end']))} у вас)\n"
                f"Ночной диапазон: {f(p['lo'])} – {f(p['hi'])}{bp}\n\n"
                f"Поставьте ДВА отложенных ордера:\n"
                f"🟢 <b>BUY STOP</b> {f(p['buyP'])}\n   стоп {f(p['buySL'])}, цель {f(p['buyTP'])}"
                f"{lots_text(job, p['buyP'], p['buyP'] - p['buySL'])}\n"
                f"🔴 <b>SELL STOP</b> {f(p['sellP'])}\n   стоп {f(p['sellSL'])}, цель {f(p['sellTP'])}"
                f"{lots_text(job, p['sellP'], p['sellSL'] - p['sellP'])}\n\n"
                f"Если цена у брокера отличается от цены бота, сдвиньте все уровни на эту разницу.")
    if kind == "fill":
        side = "BUY" if p["dir"] == 1 else "SELL"
        other = "SELL STOP" if p["dir"] == 1 else "BUY STOP"
        late = ""
        if ts <= at(ts.date(), job["start"]):
            late = (f"\n⚠️ Цена прошла уровень сразу на открытии окна. Если у брокера она ещё рядом с {f(p['entry'])} "
                    f"(не дальше {f(0.2 * p['R'])}), откройте {side} по рынку с этим стопом и целью, иначе пропустите.")
        return (f"⚡ {n}: сработал <b>{side}</b> по {f(p['entry'])} ({loc(ts)}){late}\n"
                f"❌ Удалите второй ордер ({other}).\n"
                f"Стоп {f(p['sl'])}, цель {f(p['tp'])}. При +1R ({f(p['entry'] + p['dir'] * p['R'])}) пришлю «стоп в безубыток».")
    if kind == "be":
        return f"🛡 {n}: +1R. Перенесите стоп в безубыток на {f(p['price'])}."
    if kind == "tp":
        return f"✅ {n}: цель {f(p['price'])} достигнута, сделка закрыта: <b>+{p['r']:.1f}R</b>."
    if kind == "sl":
        return f"🛑 {n}: стоп {f(p['price'])}, сделка закрыта: <b>{p['r']:.1f}R</b>. Это нормально, система живёт серией."
    if kind == "be_hit":
        return f"⚪ {n}: закрылось в безубыток по {f(p['price'])} (0R)."
    if kind == "flat":
        return f"⏰ {n}: время вышло. <b>Закройте позицию по рынку</b> (около {f(p['price'])}, {p['r']:+.1f}R)."
    if kind == "nofill":
        return f"🕒 {n}: окно закрылось без пробоя. <b>Удалите оба отложенных ордера.</b>"
    if kind == "skip":
        return f"⏭ {n}: окно {job['start']} NY пропускаем, по символу ещё открыта сделка прошлого окна."
    return f"{n}: {kind}"


# ---------------------------------------------------------------- Telegram
def tg(method, **data):
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/{method}", data=data, timeout=20)
    return r.json()


def resolve_chat(state):
    """CHAT_ID из секрета, иначе из последнего сообщения боту (напишите боту /start)."""
    if CHAT_ID:
        return CHAT_ID
    if state.get("chat_id"):
        return state["chat_id"]
    upd = tg("getUpdates").get("result", [])
    for u in reversed(upd):
        m = u.get("message") or u.get("channel_post")
        if m:
            state["chat_id"] = str(m["chat"]["id"])
            tg("sendMessage", chat_id=state["chat_id"], parse_mode="HTML",
               text="✅ PSR бот подключён. Сигналы будут приходить сюда по рабочим дням.\n"
                    "USD/JPY: окна 12:00–16:00 и 18:00–21:00, NASDAQ: 19:30–21:30 (Ташкент, зимой).")
            return state["chat_id"]
    return None


def send(chat, text):
    if chat is None:
        print("[нет чата]\n" + text)
        return True
    res = tg("sendMessage", chat_id=chat, text=text, parse_mode="HTML", disable_web_page_preview="true")
    if not res.get("ok"):
        print("Ошибка Telegram:", res)
    return bool(res.get("ok"))


# ---------------------------------------------------------------- основной цикл
def collect(now, data, cash=None):
    """Все события на текущий NY-торговый день. data: ticker -> DataFrame."""
    day = (now + timedelta(hours=6)).date()  # торговый день начинается в 18:00 NY
    if day.weekday() >= 5:
        return []
    out = []
    busy = {}
    for job in JOBS:
        df = data.get(job["ticker"])
        if df is None or df.empty:
            continue
        basis = 0.0
        if job.get("cash") and cash is not None and not cash.empty:
            common = df.index.intersection(cash.index)
            common = common[common <= now]
            if len(common):
                basis = float(df.loc[common[-1], "close"] - cash.loc[common[-1], "close"])
        ev, exit_ts = timeline(job, df[df.index <= now], day, now, basis, busy.get(job["sym"]))
        if exit_ts is not None:
            busy[job["sym"]] = exit_ts
        last = float(df[df.index <= now].close.iloc[-1]) - basis if len(df[df.index <= now]) else None
        for kind, ts, p in ev:
            key = f"{day}|{job['id']}|{kind}"
            out.append((key, job, kind, ts, p, last))
    return out


def main():
    state = json.load(open(STATE_FILE)) if os.path.exists(STATE_FILE) else {}
    sent = set(state.get("sent", []))
    now = datetime.now(NY)
    tickers = {j["ticker"] for j in JOBS}
    data = {}
    for t in tickers:
        try:
            data[t] = fetch_yahoo(t)
        except Exception as e:  # noqa: BLE001
            print("Нет данных", t, e)
    cash = None
    try:
        cash = fetch_yahoo("^NDX")
    except Exception as e:  # noqa: BLE001
        print("Нет данных ^NDX", e)

    chat = resolve_chat(state) if TOKEN else None
    for key, job, kind, ts, p, last in collect(now, data, cash):
        if key in sent:
            continue
        # старые события (бот был выключен) не присылаем, кроме итогов
        if now - ts > timedelta(minutes=90) and kind in ("setup", "fill", "be"):
            sent.add(key)
            continue
        if send(chat, render(job, kind, ts, p, last)):
            sent.add(key)
    # храним только последние 10 дней
    cutoff = str((now - timedelta(days=10)).date())
    state["sent"] = sorted(k for k in sent if k.split("|")[0] >= cutoff)
    state["last_run"] = now.isoformat(timespec="seconds")
    json.dump(state, open(STATE_FILE, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if not TOKEN:
        print("TELEGRAM_TOKEN не задан: сообщения будут только в логе", file=sys.stderr)
    main()
