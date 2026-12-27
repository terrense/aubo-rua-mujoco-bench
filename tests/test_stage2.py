"""Offline release checks. Deliberately never request a network client or model."""
import unittest
import json
from pathlib import Path
from collections import Counter

from benchmark.stage2.run import CODES, DEST, FAMILIES, SEEDS, engine, load, record_path
from benchmark.stage2.audit import audit_task


class ReleaseTest(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(len(CODES),48)
        self.assertEqual(Counter(c[0] for c in CODES), {f:6 for f in FAMILIES})
        tasks = [engine(c).TASKS[c] for c in CODES]
        self.assertEqual(len({t["goal"] for t in tasks}), 48)
        self.assertEqual(len({t["title"] for t in tasks}), 48)
        for t in tasks:
            self.assertIn(t["arms"].replace(" ",""), ("i10H","i5H","i10H+i5H"))
            self.assertIsInstance(t["agv"],bool)

    def test_qualification(self):
        published = load(DEST / "catalog.json")
        reviewed = []
        for code in CODES:
            with self.subTest(task=code):
                t = audit_task(DEST,code)
                reviewed.append(t)
                self.assertEqual([s["seed"] for s in t["cases"]],list(SEEDS))
                self.assertTrue(all(s["passed"] and s["rejected_by"] for s in t["cases"]))
                self.assertTrue(all(len(s["checks"]) >= 2 for s in t["cases"]))
                self.assertTrue(t["events"])
                self.assertEqual(t["events"],sorted(t["events"], key=lambda a:a[0]))
                for s in SEEDS:
                    r=load(record_path(DEST,code,s))
                    self.assertEqual(r["solver"],"rule")
        self.assertEqual(published["tasks"],reviewed)

    def test_gallery(self):
        import hashlib
        topology=load(DEST/"media.json")
        self.assertEqual([r["code"] for r in topology],list(CODES))
        for entry in topology:
            prefix=entry["code"]
            video=DEST/"videos"/(prefix+".mp4")
            digest=hashlib.sha256(video.read_bytes()).hexdigest()
            self.assertEqual(digest,entry["sha256"])
            self.assertTrue((DEST/"posters"/(prefix+".jpg")).stat().st_size>1000)
        self.assertNotIn("@@DATA@@",(DEST/"index.html").read_text(encoding="utf8"))
        chapters=load(DEST/"chapters.json")
        self.assertEqual([x["code"] for x in chapters],list(CODES))
        self.assertEqual(chapters[-1]["overview_s"]+chapters[-1]["length_s"],96)
