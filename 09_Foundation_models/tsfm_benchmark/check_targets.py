"""For origins whose target cannot be rebuilt as the sum of the next four delta_w in the panel,
report whether an hour after t is missing as a row or present with a missing delta_w, and
compare the saved target with the weight difference w(t+4) - w(t) where weights exist."""
import numpy as np
import pandas as pd
import common as C

for w in ["early", "mid", "late"]:
    rows, _ = C.test_origins(w)
    frames = C.load_window(w)
    cols = [c for c in ["hive_id", "ts_hour", "delta_w"] if c in frames[0]]
    panel = pd.concat([f[cols] for f in frames]).drop_duplicates(["hive_id", "ts_hour"])
    panel = panel.set_index(["hive_id", "ts_hour"]).sort_index()
    kinds = {"missing_row": 0, "nan_delta_w": 0, "ok": 0}
    examples = []
    for h, ts, y in zip(rows.hive_id, rows.ts_hour, rows.y_true):
        nxt = [(h, ts + pd.Timedelta(hours=k)) for k in range(1, 5)]
        present = [k in panel.index for k in nxt]
        if not all(present):
            kinds["missing_row"] += 1
            if len(examples) < 3: examples.append((h, ts, y, present))
            continue
        vals = panel.loc[nxt, "delta_w"].to_numpy(float)
        if np.isnan(vals).any():
            kinds["nan_delta_w"] += 1
            if len(examples) < 3: examples.append((h, ts, y, list(vals)))
        else:
            kinds["ok"] += 1
    print(w, kinds)
    for e in examples: print("   ", e)
