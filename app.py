
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import re

st.set_page_config(page_title="スイング自動判定", layout="centered")
st.title("📈 スイング自動判定（押し目①②③・売り②）")

code = st.text_input("銘柄コード（例：3003.T）", value="3003.T").strip()
period = st.selectbox("データ期間", ["6mo", "1y", "2y"], index=1)
ma_mid = st.selectbox("中期線（日）", [20, 25, 30], index=1)
ma_fast = st.selectbox("短期線（日）", [5, 10, 13], index=0)

st.caption("※スクショは記録用。判定は日足データ（終値ベース）で行います。")

# -----------------------------
# 保存先（アプリフォルダ直下）
# -----------------------------
APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
IMG_DIR = DATA_DIR / "screenshots"
LOG_PATH = DATA_DIR / "trade_log.csv"
DATA_DIR.mkdir(exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# 判定ロジック（numpy版：整列エラー回避）
# -----------------------------
def sma_np(arr: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=float)
    if len(arr) < n:
        return out
    cumsum = np.cumsum(arr, dtype=float)
    cumsum[n:] = cumsum[n:] - cumsum[:-n]
    out[n - 1:] = cumsum[n - 1:] / n
    return out

def to_1d_series(x) -> pd.Series:
    if isinstance(x, pd.DataFrame):
        return x.iloc[:, 0]
    return x

def normalize_yf(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if df is None or df.empty:
        return df

    df = df.copy()

    if isinstance(df.columns, pd.MultiIndex):
        lvl_last = list(df.columns.get_level_values(-1))
        if ticker in lvl_last:
            df = df.xs(ticker, level=-1, axis=1)
        else:
            df.columns = [c[0] for c in df.columns]

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns and isinstance(df[col], pd.DataFrame):
            df[col] = df[col].iloc[:, 0]

    required = ["Open", "High", "Low", "Close", "Volume"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"必要列 {col} が見つかりません。現在の列: {list(df.columns)}")

    out = pd.DataFrame({
        "Open":   to_1d_series(df["Open"]).astype(float),
        "High":   to_1d_series(df["High"]).astype(float),
        "Low":    to_1d_series(df["Low"]).astype(float),
        "Close":  to_1d_series(df["Close"]).astype(float),
        "Volume": to_1d_series(df["Volume"]).astype(float),
    }).dropna().reset_index(drop=True)

    return out

def decide_numpy(df: pd.DataFrame, ma_mid: int, ma_fast: int):
    if len(df) < max(ma_mid, ma_fast) + 10:
        return None, "データが不足しています（本数が少ない）"

    O = df["Open"].to_numpy(dtype=float)
    H = df["High"].to_numpy(dtype=float)
    L = df["Low"].to_numpy(dtype=float)
    C = df["Close"].to_numpy(dtype=float)

    MA_MID = sma_np(C, ma_mid)
    MA_FAST = sma_np(C, ma_fast)

    valid = ~np.isnan(MA_MID) & ~np.isnan(MA_FAST)
    if valid.sum() < 10:
        return None, "移動平均計算後のデータが不足しています"

    O = O[valid]; H = H[valid]; L = L[valid]; C = C[valid]
    MA_MID = MA_MID[valid]; MA_FAST = MA_FAST[valid]

    i = len(C) - 1
    close = float(C[i])
    maM = float(MA_MID[i])
    maF = float(MA_FAST[i])
    maM_prev = float(MA_MID[i-1])

    lookback = 20
    s = max(0, i - lookback + 1)
    recent_high = float(np.max(H[s:i+1]))
    recent_low  = float(np.min(L[s:i+1]))

    mid_up = maM > maM_prev
    mid_down = maM < maM_prev
    above_mid = close >= maM
    below_mid = close < maM

    j = max(0, i-2)
    no_reclaim_mid = bool(np.all(C[j:i+1] < MA_MID[j:i+1]))

    if mid_up and above_mid:
        regime = "🟢 上昇（買い側）"
        side = "BUY"
    elif mid_down and below_mid and no_reclaim_mid:
        regime = "🔴 下落（売り側）"
        side = "SELL"
    else:
        regime = "🟡 中立（様子見）"
        side = "NEUTRAL"

    prev_high = float(H[i-1])
    prev_close = float(C[i-1])

    rebound_confirm = (close > maF) or (close > prev_high)
    near_mid = abs(close - maM) / maM <= 0.01
    pullback_zone = (close < maF) and (close >= maM * 0.995)
    falling_now = close < prev_close

    pullback_to_mid_sell = (close <= maM) and (close >= maM * 0.98)

    phase = "—"
    action = "待ち"
    stop = maM
    tp1 = recent_high
    reason = ""

    if side == "BUY":
        if rebound_confirm and above_mid:
            phase = "押し目③（反発確認）"
            action = "✅ 買い"
            stop = maM
            tp1 = recent_high
            reason = "反発確認（短期線回復 or 前日高値超え）"
        elif near_mid or pullback_zone:
            phase = "押し目②（押し目中）"
            action = "⏳ 待ち"
            stop = maM
            tp1 = recent_high
            reason = "中期線付近。反発確認待ち"
        elif falling_now:
            phase = "押し目①（押し目前）"
            action = "⏳ 待ち"
            stop = maM
            tp1 = recent_high
            reason = "下げ始め。支えまで待つ"
        else:
            phase = "上昇継続（押し目待ち）"
            action = "⏳ 待ち"
            stop = maM
            tp1 = recent_high
            reason = "押し目条件がまだ弱い"
    elif side == "SELL":
        tp1 = recent_low
        if pullback_to_mid_sell:
            phase = "売り②（戻り売り）"
            action = "✅ 売り"
            stop = maM
            reason = "中期線へ戻ったが、終値で上抜けできていない"
        else:
            phase = "売り待ち（戻り待ち）"
            action = "⏳ 待ち"
            stop = maM
            reason = "売りは“中期線への戻り”まで待つ"
    else:
        phase = "中立（見送り）"
        action = "⏳ 待ち"
        stop = maM
        tp1 = recent_high
        reason = "トレンドがはっきりするまで待つ"

    return {
        "regime": regime,
        "phase": phase,
        "action": action,
        "stop": stop,
        "tp1": tp1,
        "close": close,
        "maM": maM,
        "maF": maF,
        "recent_high": recent_high,
        "recent_low": recent_low,
        "reason": reason,
    }, None

# -----------------------------
# 記録（スクショ＋判定を保存）
# -----------------------------
def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)

def append_log(row: dict):
    df = pd.DataFrame([row])
    write_header = not LOG_PATH.exists()
    df.to_csv(LOG_PATH, mode="a", header=write_header, index=False, encoding="utf-8-sig")

# -----------------------------
# UI：スクショアップロード＆メモ
# -----------------------------
st.subheader("📝 記録（スクショ＋メモ）")
uploaded = st.file_uploader("チャートスクショ（png/jpg）", type=["png", "jpg", "jpeg"])
memo = st.text_area("メモ（任意）", placeholder="例）押し目③狙い。逆指値はMA25割れ。", height=80)

# -----------------------------
# 実行
# -----------------------------
if code:
    with st.spinner("株価データ取得中..."):
        raw = yf.download(code, period=period, interval="1d", progress=False)

    if raw is None or raw.empty:
        st.error("データ取得に失敗しました（銘柄コードを確認してください）")
        st.stop()

    try:
        df_norm = normalize_yf(raw, code)
    except Exception as e:
        st.error(f"データ整形に失敗しました：{e}")
        st.stop()

    result, err = decide_numpy(df_norm, ma_mid, ma_fast)
    if err:
        st.error(err)
        st.stop()

    # ---- 判定の最小表示 ----
    st.subheader("✅ 判定結果（スイング最小表示）")
    st.write(f"**局面**：{result['regime']}")
    st.write(f"**段階**：{result['phase']}")
    st.write(f"**売買判断**：{result['action']}")
    st.write(f"**逆指値（終値）**：{result['stop']:.0f} 円")
    st.write(f"**第一利確**：{result['tp1']:.0f} 円")

    with st.expander("理由・数値（詳細）"):
        st.write(result["reason"])
        st.write(f"終値={result['close']:.1f} / 中期線={result['maM']:.1f} / 短期線={result['maF']:.1f}")
        st.write(f"直近高値(20日)={result['recent_high']:.1f} / 直近安値(20日)={result['recent_low']:.1f}")

    # ---- スクショプレビュー ----
    if uploaded is not None:
        st.image(uploaded, caption="アップロードしたスクショ（記録用）", use_container_width=True)

    # ---- 保存ボタン ----
    col1, col2 = st.columns(2)
    with col1:
        save_clicked = st.button("💾 この判定を記録する", type="primary")
    with col2:
        st.caption(f"保存先：{LOG_PATH}")

    if save_clicked:
        # 画像保存（任意）
        img_path = ""
        if uploaded is not None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            ext = Path(uploaded.name).suffix.lower() or ".png"
            fname = f"{safe_name(code)}_{ts}{ext}"
            img_path = str(IMG_DIR / fname)
            with open(img_path, "wb") as f:
                f.write(uploaded.getbuffer())

        row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "ticker": code,
            "period": period,
            "ma_mid": ma_mid,
            "ma_fast": ma_fast,
            "regime": result["regime"],
            "phase": result["phase"],
            "action": result["action"],
            "stop_close": round(result["stop"], 2),
            "take_profit_1": round(result["tp1"], 2),
            "close": round(result["close"], 2),
            "memo": memo,
            "screenshot_path": img_path,
        }
        append_log(row)
        st.success("保存しました！")

# -----------------------------
# 既存ログ表示 & ダウンロード
# -----------------------------
st.divider()
st.subheader("📚 記録一覧（最新順）")

if LOG_PATH.exists():
    log_df = pd.read_csv(LOG_PATH, encoding="utf-8-sig")
    log_df = log_df.sort_values("timestamp", ascending=False)

    st.dataframe(log_df.head(50), use_container_width=True)

    csv_bytes = log_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button(
        label="⬇️ 記録CSVをダウンロード",
        data=csv_bytes,
        file_name="trade_log.csv",
        mime="text/csv",
    )
else:
    st.info("まだ記録がありません。上の「💾 この判定を記録する」で保存できます。")
