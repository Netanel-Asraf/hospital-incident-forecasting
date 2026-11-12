import numpy as np, pandas as pd, heapq

rng = np.random.default_rng(7)
H = 24 * 7 * 52
c = 4
b0, b_conf, b_wait, b_int = -6.0, 1.0, 0.35, 0.25

rows = []
free = [0.0] * c; heapq.heapify(free)
for h in range(H):
    hod, dow = h % 24, (h // 24) % 7
    lam = 6 * (1 + 0.6*np.sin(2*np.pi*(hod-14)/24)) * (0.9 if dow >= 5 else 1.0)
    n = rng.poisson(lam)
    for arr in np.sort(h + rng.random(n)):
        age = rng.normal(55, 20)
        p_conf = 1 / (1 + np.exp(-(-2.5 + 0.03*(age-55))))
        conf = rng.random() < p_conf
        svc = rng.lognormal(np.log(0.5 * (1.5 if conf else 1.0)), 0.5)
        s = heapq.heappop(free)
        start = max(s, arr); heapq.heappush(free, start + svc)
        wait = start - arr
        hazard = np.exp(b0 + b_conf*conf + b_wait*wait + b_int*conf*wait)
        violent = rng.random() < 1 - np.exp(-hazard * max(wait, 0.25))
        t_event = arr + rng.random() * max(wait, 0.25) if violent else np.nan
        rows.append((arr, wait, conf, age, violent, t_event))

pts = pd.DataFrame(rows, columns=["arrival","wait_h","confused","age","violent","t_event"])
pts["hour"] = pts.arrival.astype(int)
hourly = pts.groupby("hour").agg(arrivals=("wait_h","size"), mean_wait=("wait_h","mean"),
    max_wait=("wait_h","max"), n_confused=("confused","sum"),
    prop_confused=("confused","mean")).reindex(range(H), fill_value=0)
ev = pts.dropna(subset=["t_event"]).assign(eh=lambda d: d.t_event.astype(int))
hourly["violent_events"] = ev.groupby("eh").size().reindex(range(H), fill_value=0)
hourly.index = pd.date_range("2026-01-01", periods=H, freq="h")
hourly["hour_of_day"] = hourly.index.hour
hourly["day_of_week"] = hourly.index.dayofweek
hourly["prev_hour_mean_wait"] = hourly.mean_wait.shift(1)

pts.to_csv("/home/claude/sim/patients.csv", index=False)
hourly.to_csv("/home/claude/sim/hourly.csv")

pd.set_option("display.width", 200)
print("patients:", len(pts), " violent:", int(pts.violent.sum()), f"({pts.violent.mean():.2%})")
print("confused share:", f"{pts.confused.mean():.1%}", " mean wait (h):", round(pts.wait_h.mean(),2), " p95 wait:", round(pts.wait_h.quantile(.95),2))
print("\nViolence rate by confusion x wait bucket:")
pts["wait_bin"] = pd.cut(pts.wait_h, [-0.01,0.25,1,2,4,100], labels=["<15m","15m-1h","1-2h","2-4h",">4h"])
print(pts.groupby(["confused","wait_bin"], observed=True).violent.agg(["size","mean"]).round(4).unstack(0))
print("\nHourly series head:")
print(hourly.head(8).round(2))
print("\nHourly violent_events distribution:")
print(hourly.violent_events.value_counts().sort_index())
print("\nCorrelations with violent_events:")
print(hourly[["arrivals","mean_wait","max_wait","prop_confused","prev_hour_mean_wait","violent_events"]].corr()["violent_events"].round(3))
