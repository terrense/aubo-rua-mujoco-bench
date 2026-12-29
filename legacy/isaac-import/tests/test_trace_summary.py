"""Offline Nsight-style intervals. No driver, Kit or Nsight installation needed."""
import sqlite3
import unittest

from paired_isaac.trace_summary import duration, summarize, merged


class TraceSummary(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE StringIds(id PRIMARY KEY, value);
            INSERT INTO StringIds VALUES (1,'world.step'), (2,'solve'), (3,'cuLaunchKernel'),
                                          (4,'cudaLaunchKernel_v7000');
            CREATE TABLE ANALYSIS_DETAILS(duration);
            INSERT INTO ANALYSIS_DETAILS VALUES (300);
            CREATE TABLE NVTX_EVENTS(start,end,globalTid,text,textId);
            INSERT INTO NVTX_EVENTS VALUES (10,110,10,'world.step',NULL),(150,250,10,NULL,1);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,correlationId,globalPid,deviceId,shortName);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (30,70,1,0,0,2),(50,90,2,0,0,2),(200,220,3,0,0,2),
                (40,80,4,16777216,0,2);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,end,correlationId,globalTid,nameId);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                (10,40,1,10,3),(20,50,2,11,3),(150,170,3,10,4),(20,80,4,16777226,3);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,correlationId,globalPid,deviceId);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                (0,10,5,0,0),(70,95,6,0,0),(110,150,7,0,0),(250,270,8,0,0);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start,end,correlationId,globalPid,deviceId);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (90,100,9,0,0),(90,100,10,0,0);
        """)

    def test_independent_unions_times_and_process(self):
        report = summarize(self.db, 2)
        self.assertTrue(report["windows_complete_and_correlated"])
        self.assertIsNone(report["score"])
        first, second = report["steps"]
        for name, ns in dict(kernel=60, memcpy=25, memset=10, runtime=40, gpu=70,
                             gpu_gap=30, runtime_gap=60, gpu_and_runtime=20, neither=10).items():
            self.assertEqual(first[name+"_ms"], ns/1e6)
        self.assertEqual(first["kernel_count"], 2)
        self.assertEqual(first["memcpy_count"], 1)
        self.assertEqual(second["launch_count"], 1)
        self.assertEqual(second["memcpy_count"], 0)
        self.assertEqual(report["between_steps_ms"]["p50"], 40/1e6)
        self.assertEqual(report["launch_start_to_kernel_start_us"]["p50"], .03)
        self.assertEqual(report["top_kernels"], [dict(name="solve", calls=3, union_ms=80/1e6)])
        self.assertEqual(report["top_calls"][0]["union_ms"], 40/1e6)

    def test_clipping_and_correlation_mismatch_are_flagged(self):
        self.db.execute("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET start=100,end=160 WHERE correlationId=7")
        r = summarize(self.db)
        self.assertFalse(r["windows_complete_and_correlated"])
        self.assertEqual([s["clipped_count"] for s in r["steps"]], [1,1])
        self.assertEqual(r["steps"][1]["memcpy_ms"], 10/1e6)
        self.db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE correlationId=7")
        self.db.execute("UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET correlationId=9 WHERE correlationId=3")
        self.assertFalse(summarize(self.db)["windows_complete_and_correlated"])

    def test_ambiguous_or_incomplete_windows_rejected(self):
        with self.assertRaises(ValueError):
            summarize(self.db, 3)
        for new_end in ("NULL", "10", "160", "301"):
            self.db.execute(f"UPDATE NVTX_EVENTS SET end={new_end} WHERE start=10")
            with self.assertRaises(ValueError):
                summarize(self.db)
        self.db.execute("UPDATE NVTX_EVENTS SET end=110 WHERE start=10")
        self.db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET correlationId=2 WHERE correlationId=1")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize(self.db)

    def test_touching_and_nested(self):
        self.assertEqual(merged([(1,5),(0,2),(2,3),(5,7),(9,12)]), [(0,7),(9,12)])
        self.assertEqual(duration([]), 0)
        with self.assertRaises(ValueError):
            merged([(7,7)])
