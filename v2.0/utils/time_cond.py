"""Helpers for the optional time (decimal-year) conditioning of the decoder."""
import datetime as _dt
import torch


def decimal_year(start_time, days_ahead):
    """start_time: (B, 4) tensor [year, month, day, hour]; returns (B,) decimal year of start + days_ahead days."""
    out = []
    for y, m, d, h in start_time.tolist():
        t = _dt.datetime(int(y), int(m), int(d), int(h)) + _dt.timedelta(days=int(days_ahead))
        ylen = 366 if (t.year % 4 == 0 and (t.year % 100 != 0 or t.year % 400 == 0)) else 365
        out.append(t.year + (t.timetuple().tm_yday - 1 + t.hour / 24.0) / ylen)
    return torch.tensor(out, dtype=torch.float32)
