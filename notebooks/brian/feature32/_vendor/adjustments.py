"""Offline adjustment_table extracted unchanged from the frozen source."""
import pandas as pd

def adjustment_table(events: pd.DataFrame, codes=None) -> pd.DataFrame:
    """每檔每個事件日的**向後還原乘數**。

    回傳 (code, ex_date, cum_factor):把 `ex_date` **之前**(不含當天)的價格乘上 cum_factor
    就得到還原價。最後一段(最近一次事件之後)的乘數是 1.0,所以最新價格不會被動到。
    """
    empty = pd.DataFrame({"code": pd.Series(dtype="object"),
                          "ex_date": pd.Series(dtype="datetime64[ns]"),
                          "cum_factor": pd.Series(dtype="float64")})
    if events.empty:
        return empty
    ev = events if codes is None else events[events["code"].isin(set(codes))]
    if ev.empty:
        # 這幾檔在已抓到的區間內沒有事件 —— 正常情況(不是錯誤)。
        # 回空表讓 merge_asof 把還原乘數填 1.0,不要讓 pd.concat([]) 炸掉。
        return empty
    out = []
    for code, g in ev.sort_values("ex_date").groupby("code", sort=False):
        f = g["factor"].to_numpy()
        # 由後往前累乘:第 i 個事件日之前的價格要乘上 f[i] * f[i+1] * ... * f[-1]
        cum = f[::-1].cumprod()[::-1]
        out.append(pd.DataFrame({"code": code, "ex_date": g["ex_date"].to_numpy(), "cum_factor": cum}))
    return pd.concat(out, ignore_index=True)
