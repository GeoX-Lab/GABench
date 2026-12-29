"""Slow offline checks against the LFS data. Run separately from the small tests."""
import json
import os
from contextlib import chdir
from pathlib import Path
import tempfile
import unittest

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from PIL import Image

from test_reference_tasks import ROOT, tasks
from toolbox import Data, GeoAI, Raster, Spatial, Vector, Visual


def replay(tid):
    row = tasks()[tid]
    steps = json.loads(row["Toolchain JSON"])
    assert len(steps) == int(row["Toolchain Length"])
    Path("output").mkdir()
    for step in steps:
        name = step["tool"]
        args = step["arguments"]
        for key, value in args.items():
            if isinstance(value, str) and value.startswith("dataset/"):
                args[key] = str(ROOT / value)
        if name == "plot_group_metrics_layers":
            actual = pd.read_csv("output/group_statistics.csv")
            pd.testing.assert_frame_equal(actual, pd.DataFrame(args["analysis_results"]),
                                          rtol=1e-6, atol=1e-6)
        tool = next(getattr(m, name) for m in (Data, GeoAI, Raster, Spatial, Vector, Visual)
                    if hasattr(m, name))
        tool(**args)
    result = row["Result"]
    if result.endswith(".png"):
        with Image.open(Path("output") / result) as image:
            image.verify()
        if os.getenv("GABENCH_COMPARE_PIXELS") == "1":
            with Image.open(Path("output") / result) as new, Image.open(ROOT / "dataset/result" / result) as ref:
                np.testing.assert_array_equal(np.asarray(new.convert("RGB")), np.asarray(ref.convert("RGB")))


class RealData(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))

    def test_06(self):
        replay(6)
        points = gpd.read_file("output/elk_clusters.geojson")
        self.assertEqual(len(points), 150191)
        self.assertGreater(points.CLUSTER_ID.nunique(), 2)
        self.assertTrue((points.CLUSTER_ID == -1).any())

    def test_11(self):
        replay(11)
        groups = pd.read_csv("output/group_statistics.csv")
        self.assertEqual(len(groups), 13)
        self.assertAlmostEqual(groups.loc[groups.iloc[:, 0] == "black coral", "slope_mean"].item(),
                               3.3560203, places=5)

    def test_30(self):
        replay(30)
        buildings = gpd.read_file("output/Damage_Costs.geojson")
        self.assertEqual(len(buildings), 9068)
        self.assertEqual((buildings.DmgCost > 0).sum(), 2337)

    def test_37(self):
        replay(37)
        areas = pd.read_csv("output/impervious_area.csv")
        self.assertEqual(len(areas), 121)
        self.assertAlmostEqual(areas.impervious_area.sum(), 81533.636616, places=4)

    def test_40(self):
        predictions = []
        for trial in range(2):
            Path(str(trial)).mkdir()
            with chdir(str(trial)):
                replay(40)
                with rasterio.open("output/seagrass_predict2.tif") as ds:
                    band = ds.read(1, masked=True)
                    self.assertEqual(band.count(), 46237)
                    self.assertTrue(0 <= band.min() < band.max() <= 1)
                    predictions.append(band.filled(np.nan))
        np.testing.assert_array_equal(*predictions)

    def test_42(self):
        replay(42)
        self.assertIs(json.loads(Path("output/los_stats.json").read_text())["visible"], False)
