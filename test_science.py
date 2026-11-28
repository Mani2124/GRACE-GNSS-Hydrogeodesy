import unittest
import numpy as np
import pandas as pd
import science as s

class Tests(unittest.TestCase):
    def test_kernel(self):
        lat=np.arange(-89.5, 90, 1)
        lon=np.arange(.5, 360, 1)
        k=s.kernel(lat, lon, 90, 0, [0, -1])
        field=np.sin(np.deg2rad(lat))[:, None]*np.ones((1, len(lon)))
        self.assertAlmostEqual(float((k*field).sum()), -1000/5517, places=4)
        self.assertAlmostEqual(float(k.sum()), 0, places=10)
        self.assertAlmostEqual(float(s.cell_area(lat, lon).sum()*len(lon)), 4*np.pi, places=10)
    def test_metrics(self):
        date=pd.date_range('2019-01-01', '2025-12-01', freq='MS')
        t=(date-pd.Timestamp('2000-01-01')).days.to_numpy()/365.2425
        y=5*np.cos(2*np.pi*t)+2*t
        m=pd.DataFrame(dict(station='TEST', month=date, observed_mm=y))
        p=pd.DataFrame(dict(station='TEST', month=date, predicted_mm=y+100))
        metrics, _=s.validate(m, p)
        self.assertAlmostEqual(metrics.RMSE_mm[0], 0, places=8)
        self.assertAlmostEqual(metrics.observed_annual_mm[0], 5, places=8)
    def test_qc(self):
        date=pd.date_range('2019-01-01', '2025-12-31')
        t=np.arange(len(date))/365.2425
        y=5*np.cos(2*np.pi*t)+2*t
        y[50]=1000
        d=pd.DataFrame(dict(station='TEST', date=date, raw_mm=y, sigma_mm=2.))
        qc, m, detail=s.quality(d, date[0], date[-1])
        self.assertTrue(qc.eligible[0])
        self.assertEqual(len(m), 84)
        self.assertFalse(detail.accepted.iloc[50])
if __name__=='__main__':
    unittest.main()
