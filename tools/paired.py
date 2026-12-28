"""Local Isaac entry point. Frozen v0.2.1 commands remain separate."""
import sys, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def main(args):
    if not args or args[0] in ("-h","--help"):
        print("tools/paired.py doctor|check-contract|run|regrade|compare|check-result|export|matrix|qualify-clock ...")
        return 0
    cmd,*tail=args
    if cmd in ("check-contract","check-result","export","compare"):
        from paired_isaac.exchange import main
        return main(args)
    if cmd=="run":
        from paired_isaac.schedule import main
        return main(tail)
    if cmd=="qualify-clock":
        from paired_isaac.readiness import main
        return main(tail)
    if cmd=="doctor":
        from paired_isaac.schedule import sample,versions,discover,digest,BASE
        from paired_isaac.launch import exchange_root
        import subprocess,platform,importlib.metadata
        from paired_isaac.host import platform_info
        def git(*x):
            try:
                return subprocess.check_output(["git",*x],text=True,stderr=subprocess.DEVNULL).strip()
            except (OSError,subprocess.CalledProcessError):
                return None
        info=dict(base=BASE,head=git("rev-parse","HEAD"),branch=git("branch","--show-current"),
                  dirty=git("status","--short"),cpu=platform.python_version(),
                  packages={k:importlib.metadata.version(k) for k in ("numpy","mujoco")},
                  code=digest(versions()),host=platform_info(),exchange=str(exchange_root()),contract=discover())
        try:info.update(gpu=sample())
        except (OSError,ValueError,subprocess.SubprocessError) as exc:info.update(gpu=None,issue=str(exc))
        print(json.dumps(info,ensure_ascii=False,indent=2))
        return 0
    if cmd=="regrade":
        from paired_isaac.report import main
        return main(tail)
    if cmd=="matrix":
        from paired_isaac.design import main
        return main(tail)
    raise SystemExit("unknown command "+cmd)

if __name__=="__main__":sys.exit(main(sys.argv[1:]))
