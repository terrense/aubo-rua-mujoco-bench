"""Offline gallery tests. No Isaac, CUDA, browser or real run data required."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from catalog import resolve
from factorybench import gallery as g


class GalleryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "report.html"
        self.runs = [self.root / "initial", self.root / "review"]
        self.films = [self.root / "films"]
        self.store_case(0, False)
        self.store_case(1, True)

    @staticmethod
    def put(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def store_case(self, i, passed):
        code = "B01"
        original = resolve(code, 0, 1000)
        info = dict(case_id=original["case_id"], sha256="a" * 64, shape="round")
        r = self.runs[i] / code
        r.mkdir(parents=True)
        self.put(r / "input.json", info)
        self.put(r.parent / "backend.json", dict(tasks=[code, "F01", "H04"], soft_tip=True,
                 point_pair=passed, contacts_at="step_start", compliant=True, local=r"C:\private"))
        if i == 0:
            self.put(r.parent / "legacy_camera.json", dict(legacy_camera=True))
        path = r / "physics.npz"
        np.savez(path, q=np.array([[float(i)]]), v=np.zeros((1,1)), ctrl=np.ones((1,1)),
                 contacts=np.zeros((1, 7 if passed else 4)))
        expert = dict(format="rua-factorybench/expert-1", code=code, layout=0, seed=1000,
                      case_id=original["case_id"], record_sha256=original["record_sha256"],
                      dt=g.DT, status="graded", checks=dict(placed=passed), passed=passed,
                      evidence={} if passed else dict(reason=r"Error at C:\private\info"),
                      **g.trace(path))
        self.put(r / "expert.json", expert)
        self.put(r / "end.json", dict(status="end", steps=1, contacts=1))
        if not passed:
            f = self.films[0] / code
            f.mkdir(parents=True)
            (f / "frame.png").write_bytes(g.PNG)
            (f / "film.mp4").write_bytes(b"fake clip")
            self.put(f / "manifest.json", dict(
                physics_sha256=g.sha(path), case_id=info["case_id"], scene_sha256=info["sha256"],
                physics_samples=1, dt_s=g.DT, task_grade=None, movies={"film.mp4":g.sha(f/"film.mp4")},
                poster_sha256=g.sha(f/"frame.png"), fps=10, frames=1))

    def data(self, *review):
        return g.collect(self.runs, self.films, self.out, review)

    @staticmethod
    def rows(data):
        return next(t for t in data["jobs"] if t["code"]=="B01")["attempts"]

    def test_historical_failure_keeps_own_video_and_settings(self):
        a, b = self.rows(self.data("review"))
        self.assertEqual((a["state"], b["state"]), ("fail", "pass"))
        self.assertEqual((a["review"], b["review"]), (False, True))
        self.assertEqual((len(a["videos"]), len(b["videos"])), (1, 0))
        self.assertIn("旧版", dict(a["settings"])["相机回放"])
        self.assertTrue(dict(a["settings"])["接触记录"].startswith("3"))
        self.assertTrue(dict(b["settings"])["接触记录"].startswith("6"))
        self.assertEqual(dict(b["settings"])["i10H 软压头"], "不适用")
        self.assertIn("backend.json", b["files"])
        self.assertFalse(any(x["review"] for x in self.rows(self.data())))
        self.assertTrue(self.rows(self.data(self.runs[1]))[1]["review"])
        with self.assertRaises(ValueError):
            self.data("unknown")

    def test_selective_configs(self):
        params = dict(g.settings(self.runs[1], "F01", {"brace":True}))
        self.assertIn("估计", params["i10H 软压头"])
        self.assertIn("已使用", params["压合支撑"])
        params = dict(g.settings(self.runs[1], "H04", {"compliance":{"stiffness_N_m":4000}}))
        self.assertEqual(params["导纳刚度"], "4000 N/m")
        self.assertEqual(params["i10H 软压头"], "不适用")
        self.assertEqual(dict(g.settings(self.root, "F01", {}))["i10H 软压头"], "未声明")

    def test_cli_no_absolute_paths(self):
        args=["gallery", "--run", *map(str,self.runs), "--films", str(self.films[0]),
              "--out", str(self.out), "--review-run", "review"]
        with patch("sys.argv", args), patch("builtins.print"):
            g.main()
        html = self.out.read_text(encoding="utf-8")
        self.assertNotIn("private", html)
        self.assertNotIn(self.root.name, html)
        self.assertIn('"review":true', html)
        self.assertIn("films/B01/film.mp4", html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is optional for the DOM smoke test")
    def test_hash_and_select(self):
        source = g.PAGE.split("<script>")[-1].split("</script>")[0]
        payload = json.dumps(dict(blob=self.data("review"), source=source)).encode()
        subprocess.run(["node", "-e", DOM_TEST], input=payload, check=True)


DOM_TEST = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert/strict');
const {source,blob}=JSON.parse(fs.readFileSync(0,'utf8'));
class E {
 constructor(t){this.t=t;this.children=[];this.classList={toggle(){}};this.hidden=false;this.value=''}
 append(...k){this.children.push(...k)}
 replaceChildren(...k){this.children=k}
 add(t){const e=new E(t);this.append(e);return e}
 createTHead(){return this.add('thead')}
 createTBody(){return this.add('tbody')}
 insertRow(){return this.add('tr')}
 insertCell(){return this.add('td')}
 pause(){} setAttribute(k,v){this[k]=v} scrollIntoView(){}
}
const n={records:{textContent:JSON.stringify(blob)}};
const document={getElementById:id=>n[id]||(n[id]=new E("div")),createElement:t=>new E(t)};
const location={hash:"#B01/1"},window={addEventListener(k,f){this[k]=f}},history={replaceState(a,b,v){location.hash=v}}; const ctx={location,history,window,document,assert,console};vm.createContext(ctx);vm.runInContext(source,ctx);
vm.runInContext(`
 assert.equal(jobs.length,48);
 assert.equal(active,'B01');
 assert.equal(selected,0);
 assert.equal(player.src,'films/B01/film.mp4');
 $('switch').children[2].onclick();
 assert.equal(selected,1);
 assert.equal(location.hash,'#B01/2');
 assert.equal(player,null);
 $('switch').children[0].onclick();
 assert.equal(selected,0);
 assert.equal(location.hash,'#B01/1');
 assert.equal(player.src,'films/B01/film.mp4');
 location.hash='#B01/999';window.hashchange();
 assert.equal($('detail').hidden,true);
 location.hash='#B01';window.hashchange();
 assert.equal(active,'B01');
 assert.equal(selected,null);
 assert.equal(player,null);
 const picker=$('switch').children[1];picker.value='0';picker.onchange();
 assert.equal(player.src,'films/B01/film.mp4');
 $('filter').value='pending';draw();assert.equal(player,null);
 location.hash='#b01/1';window.hashchange();
 assert.equal(active,'B01');
 assert.equal(player.src,'films/B01/film.mp4');
`,ctx);
"""


if __name__ == "__main__":
    unittest.main()
