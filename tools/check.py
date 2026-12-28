"""Run CPU-only regression suites in isolated module namespaces."""
import argparse
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
opts=argparse.ArgumentParser(description=__doc__)
opts.add_argument("--full",action="store_true")
opts.add_argument("--jobs",type=int,default=2)
args=opts.parse_args()
cmds=[["-m","unittest","catalog.test_catalog"],
      ["-m","unittest","discover","-s","tests"],
      ["-m","unittest","discover","-s","handoff"],
      ["-m","unittest","discover","-s","calibration"],
      ["-S","workshop/test_examples.py"],
      ["-m","factorybench.drift_review","evidence/drift"],
      ["-m","factorybench.qualify","--jobs",str(args.jobs)]+(["--replay","--decode"] if args.full else []),
      ["-m","factorybench.audit","--jobs",str(args.jobs)]+(["--full"] if args.full else [])]
for cmd in cmds:
    subprocess.run([sys.executable,"-B","-X","utf8",*cmd],cwd=root,check=True)
