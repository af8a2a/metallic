"""Synthetic feedback alignment and negative checks for the Full route comparison."""

import unittest

from CompareZorahFullPrefetch import compare


def fixture(predictive):
    rows = []
    for pose, source in enumerate((9, 10, 10, 12)):
        rows.append({
            "frame": 10 + pose, "pose": pose, "generation": 1, "feedbackFrame": source, "camera": [pose],
            "wallMilliseconds": 10 + pose, "geometryBytes": 1024, "loadFailures": 0,
            "trackedDeviceLocalBytes": 2048, "heapUsageBytes": 4096,
            "allocationFailures": 1, "allocationPageLimit": 0, "allocationByteLimit": 0,
            "allocationFragmentation": 1, "allocationEvictionSchedulingFailures": 0,
            "allocationStorageFailures": 0, "allocationAddressRangeOverflows": 0, "requestOverflows": 0,
            "demandQueueDeferrals": 3, "clasRejectedPages": 1,
            "prefetch": {"enabled": True, "predictiveEnabled": predictive, "gpuLimit": 2,
                         "gpuRequests": 3, "gpuDropped": 1, "forecastActive": predictive and pose == 0,
                         "queueBlocked": False, "memoryWatermarkBlocked": False,
                         "memoryDeferrals": 1, "queueDeferrals": 0,
                         "totalAdmitted": 50 + pose, "totalUsed": 2, "totalDeferred": 0},
            "lodTransitions": {"enabled": True, "ownPageBlockedGroups": source, "catchupSelectedClusters": 1}})
    return {"route": {"poses": len(rows), "prefetch": "predictive" if predictive else "static"},
            "status": "passed", "properties": {"predictivePrefetch": predictive},
            "runs": [{"route": rows, "retired": True, "sceneBinding": "asset"}],
            "source": "scene", "cache": "file", "cook": {"revision": 4}, "width": 960,
            "height": 540, "dlss": False, "validation": True, "switchFromMiniZorah": False}


class CompareRoutes(unittest.TestCase):
    def test_forecast_belongs_to_source_and_repeated_feedback_counts_once(self):
        result = compare(fixture(False), fixture(True))
        self.assertEqual(result["commonSourcePoses"], [0, 2])
        self.assertEqual(result["predictive"]["gpu"]["forecastIssuedPoses"], [0])
        self.assertEqual(result["predictive"]["gpu"]["issuedOnForecast"], 2)
        self.assertEqual(result["static"]["gpu"]["issuedOnForecast"], 0)
        self.assertEqual(result["static"]["gpu"]["blockedGroups"], 22)
        self.assertEqual(result["static"]["gpu"]["catchupClusters"], 2)
        self.assertEqual(result["static"]["cpu"]["totalAdmittedAfterPose0"], 3)

    def test_gate_and_quota_are_counted_in_their_own_frames(self):
        report = fixture(True)
        rows = report["runs"][0]["route"]
        rows[2]["prefetch"]["memoryWatermarkBlocked"] = True
        rows[3]["prefetch"].update(gpuRequests=0, gpuDropped=0)
        result = compare(fixture(False), report)["predictive"]
        self.assertEqual(result["gpu"]["quotaBlockedByMemory"], 2)
        self.assertEqual(result["gpu"]["issued"], 2)
        self.assertEqual(result["cpu"]["gates"]["memoryOnly"], 1)
        self.assertEqual(result["cpu"]["allocationFragmentation"], 4)

    def test_only_compare_shared_sources(self):
        report = fixture(True)
        report["runs"][0]["route"][3]["feedbackFrame"] = 11
        self.assertEqual(compare(fixture(False), report)["commonSourcePoses"], [0])

    def test_mismatched_runs(self):
        for field in ("camera", "warmup", "graph"):
            report = fixture(True)
            if field == "camera":
                report["runs"][0]["route"][1]["camera"] = [42]
            elif field == "warmup":
                report["route"]["warmupFrames"] = 1
            else:
                report["properties"]["lodPixelError"] = 2
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Different workloads"):
                compare(fixture(False), report)

    def test_invalid_feedback(self):
        for name, delta in (("gpuLimit", 1), ("gpuDropped", 4), ("gpuRequests", 2)):
            report = fixture(True)
            report["runs"][0]["route"][2]["prefetch"][name] = delta
            with self.subTest(field=name), self.assertRaises(ValueError):
                compare(fixture(False), report)


if __name__ == "__main__":
    unittest.main()
