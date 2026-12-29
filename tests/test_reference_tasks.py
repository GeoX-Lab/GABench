"""Offline regression checks for the six corrected reference tasks."""
import csv
import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, Polygon, box

from toolbox import Raster, Spatial, Vector


ROOT = Path(__file__).resolve().parents[1]


def tasks():
    with (ROOT / "benchmark/benchmark.csv").open(encoding="utf-8-sig", newline="") as f:
        return {int(row["ID"]): row for row in csv.DictReader(f)}


def grid(name, values, transform, crs="EPSG:3310", nodata=None):
    data = np.asarray(values, dtype="float32")
    with rasterio.open(name, "w", driver="GTiff", count=1, width=data.shape[1],
                       height=data.shape[0], dtype=data.dtype, transform=transform,
                       crs=crs, nodata=nodata) as dst:
        dst.write(data, 1)


class ReferenceTasks(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))
        Path("output").mkdir()

    def test_06_canonical_partition(self):
        # Equal distances and duplicates exercise sensitivity to tie ordering.
        coords = [(dx + i, j) for dx in (0, 100) for i in range(5) for j in range(5)]
        coords.append(coords[0])
        g = gpd.GeoDataFrame({"id": range(len(coords))},
                             geometry=[Point(p) for p in coords], crs=4326)
        def labels(frame, name):
            frame.to_file(name + ".geojson")
            result = Spatial.density_clusters(name + ".geojson", 5, name + "_out.geojson")
            out = gpd.read_file(result["output_path"])
            self.assertEqual(out.id.tolist(), frame.id.tolist())
            return out.set_index("id").CLUSTER_ID.sort_index().to_numpy()
        ref = labels(g, "original")
        self.assertGreaterEqual(len(set(ref) - {-1}), 2)
        np.testing.assert_array_equal(ref, labels(g.sample(frac=1, random_state=9), "shuffled"))
        chain = json.loads(tasks()[6]["Toolchain JSON"])
        style = chain[-1]["arguments"]["layers"][-1]["style"]
        self.assertEqual((style["column"], style["noise_value"]), ("CLUSTER_ID", -1))

    def test_06_kde_uses_north_up_cell_centres(self):
        points = [Point(0, 0), Point(4, 4)] + [Point(0.5, 3.5)] * 5
        gpd.GeoDataFrame(geometry=points, crs=3310).to_file("kde.geojson")
        result = Spatial.compute_kernel_density("kde.geojson", 0.1, 4, "grid.tif")
        with rasterio.open(result["output_path"]) as ds:
            self.assertEqual(ds.xy(0, 0), (0.5, 3.5))
            self.assertEqual(ds.read(1).argmax(), 0)

    def test_11_gradient_and_sampling(self):
        # z increases east at one metre per metre, hence 45° with west aspect.
        grid("z.tif", [[0, 2, 4, 6]] * 3, from_origin(100, 300, 2, 5))
        slope = Raster.compute_slope("z.tif", "s.tif")["output_path"]
        aspect = Raster.compute_aspect("z.tif", "a.tif")["output_path"]
        with rasterio.open(slope) as ds:
            np.testing.assert_allclose(ds.read(1), 45)
        with rasterio.open(aspect) as ds:
            np.testing.assert_allclose(ds.read(1), 270)
        # The point extent differs from both raster extents.
        grid("values.tif", [[1, 2], [3, -99]], from_origin(100, 300, 4, 5), nodata=-99)
        gpd.GeoDataFrame(geometry=[Point(105, 299), Point(105, 292), Point(99, 298)],
                         crs=3310).to_file("p.geojson")
        result = Spatial.sample_slope_aspect_at_points("p.geojson", "values.tif", aspect, "out.csv")
        sampled = pd.read_csv(result["output_path"])
        np.testing.assert_allclose(sampled.slope, [2, np.nan, np.nan])
        np.testing.assert_allclose(sampled.aspect, [270, 270, np.nan])

    def test_11_circular_mean_and_flats(self):
        grid("flat.tif", [[1, 1], [1, 1]], from_origin(0, 2, 1, 1))
        with rasterio.open(Raster.compute_aspect("flat.tif", "a.tif")["output_path"]) as ds:
            self.assertTrue(ds.read(1, masked=True).mask.all())
        pd.DataFrame({"cat": ["a", "a", "b", "b"], "slope": [1, 3, 3, 4],
                      "aspect": [350, 10, 0, 180]}).to_csv("points.csv", index=False)
        result = Spatial.calculate_group_statistics("points.csv", "means.csv", "cat")
        means = pd.read_csv(result["output_path"])
        np.testing.assert_allclose(means.aspect_mean, [0, np.nan], atol=1e-6)
        np.testing.assert_allclose(means.slope_mean, [2, 3.5])

    def test_30_field_contract(self):
        grid("depth.tif", [[100, 0], [100, 0]], from_origin(0, 2, 1, 1), nodata=0)
        gpd.GeoDataFrame(geometry=[box(0, 0, 1, 2), box(1, 0, 2, 2)],
                         crs=3310).to_file("buildings.geojson")
        stats = Raster.zonal_statistics(raster_path="depth.tif", polygons_path="buildings.geojson",
                                        output_name="stats.geojson", stats=["mean"])
        path = stats["output_path"]
        with self.assertRaisesRegex(ValueError, "mean"):
            Vector.calculate_flood_damage_costs(path, "bad.geojson", mean_field="mean")
        kwargs = json.loads(tasks()[30]["Toolchain JSON"])[-2]["arguments"]
        costs = Vector.calculate_flood_damage_costs(**dict(kwargs, buildings_stats_path=path))
        np.testing.assert_allclose(gpd.read_file(costs["output_path"]).DmgCost,
                                   [1.4502 * 271 * 2 / 1e6, 0])

    def test_37_mask_and_units(self):
        grid("cover.tif", [[1, 255], [0, 1]], from_origin(0, 2, 1, 1), "EPSG:2246", 255)
        # Bottom right is outside the L. Top right is a positive NoData value.
        parcel = Polygon([(0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (0, 2)])
        gpd.GeoDataFrame({"Parcel_ID": [7]}, geometry=[parcel], crs=2246).to_file("lot.geojson")
        result = Spatial.calculate_area_above_threshold("lot.geojson", "cover.tif", "out.csv")
        self.assertAlmostEqual(pd.read_csv(result["output_path"]).impervious_area[0], (1200/3937)**2)

    def test_40_local_seed_and_exact_count(self):
        gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1), box(3, 3, 5, 5)],
                         crs=3310).to_file("parts.geojson")
        def sample(seed, name):
            result = Vector.generate_random_points("parts.geojson", 50, name, random_state=seed)
            self.assertEqual(result["generated_count"], 50)
            return gpd.read_file(result["output_path"]).geometry.to_wkt().tolist()
        state = np.random.get_state()
        first = sample(42, "first.geojson")
        self.assertEqual(first, sample(42, "again.geojson"))
        self.assertNotEqual(first, sample(43, "other.geojson"))
        final = np.random.get_state()
        np.testing.assert_array_equal(state[1], final[1])
        self.assertEqual(state[2:], final[2:])

    def test_42_open_segment(self):
        # No vertex near the ray. Only a surface test detects this crossing.
        wall = [[5, -10, 0], [5, 10, 0], [5, 0, 20]]
        Path("wall.json").write_text(json.dumps({"crs": "EPSG:27700", "triangles": [wall]}))
        def visible(x, z, name):
            result = Spatial.check_line_of_sight([0, 0, z], [x, 0, z], "wall.json", name,
                                                  points_crs="EPSG:27700")
            return result["visible"]
        self.assertFalse(visible(10, 5, "blocked.json"))
        self.assertTrue(visible(10, 25, "clear.json"))
        self.assertTrue(visible(5, 5, "touch.json"))
        Path("empty.json").write_text("[]")
        with self.assertRaises(ValueError):
            Spatial.check_line_of_sight([0, 0, 0], [1, 1, 1], "empty.json", "none.json")

    def test_42_multipatch_and_reference(self):
        row = tasks()[42]
        args = [t["arguments"] for t in json.loads(row["Toolchain JSON"])]
        for step in args[2:4]:
            step["input_path"] = str(ROOT / step["input_path"])
        ends = Vector.extract_control_points(**args[2])
        np.testing.assert_allclose(ends["observer"], args[4]["observer"], rtol=0, atol=1e-6)
        np.testing.assert_allclose(ends["target"], args[4]["target"], rtol=0, atol=1e-6)
        surface = Vector.extract_obstacle_vertices(**args[3])
        self.assertEqual(surface["count"], 1724)
        result = Spatial.check_line_of_sight(**args[4])
        self.assertIs(result["visible"], False)
        self.assertEqual(row["Result"], "CHECK:JSON_VALUE:los_stats.json:visible:==False")
        stats = json.loads(Path(result["output_path"]).read_text())
        self.assertTrue(140 < stats["blocking_point"][2] < 150)
        expected = json.loads((ROOT / "dataset/result/los_stats.json").read_text())
        self.assertIs(stats["visible"], expected["visible"])
        self.assertEqual(stats["crs"], expected["crs"])
