import unittest
import pandas as pd
import numpy as np
from network import screen_records, gap_series
class Tests(unittest.TestCase):
    def test_missing_and_sigma(self):
        dates=pd.date_range('2020-01-01', '2020-01-31').delete(10)
        d=pd.DataFrame({'date':dates, 'raw_mm':1., 'sigma_mm':2.})
        d.loc[0, 'sigma_mm']=20
        r, m=screen_records(d, 'TEST', '2020-01-01', '2020-01-31')
        self.assertEqual(r['missing_days'], 1)
        self.assertEqual(m.accepted.iloc[0], 29)
        self.assertAlmostEqual(r['accepted_fraction'], 29/31)
    def test_gap_and_detrend(self):
        dates=pd.date_range('2019-01-01', '2025-12-31')
        t=np.arange(len(dates))/365.2425
        y=3*t+5*np.cos(2*np.pi*t)+2
        d=pd.DataFrame({'date':dates, 'East_mm':y, 'North_mm':y, 'Up_mm':y}).drop(index=30)
        v=gap_series(d, dates[0], dates[-1], True)
        self.assertTrue(pd.isna(v.Up_mm.iloc[30]))
        self.assertAlmostEqual(v.Up_mm.iloc[0], 5, places=5)
