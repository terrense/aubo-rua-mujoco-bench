"""Process-local USD schema test using the existing Isaac 5.1 binaries. Does not start Kit."""
import os,sys,unittest
from pathlib import Path
from . import ROOT

def main(gpu):
    isaac=Path(gpu).resolve(strict=True).parents[1]/"Lib/site-packages/isaacsim"
    def one(pattern):
        hits=list((isaac/"extscache").glob(pattern))
        if len(hits)!=1:raise ValueError("expected a single "+pattern)
        return hits[0]
    lib,phys=one("omni.usd.libs-*"),one("omni.usd.schema.physx-*")
    paths=[lib/"bin",lib/"bin/deps",phys/"bin",isaac/"kit",isaac/"kit/kernel/plugins"]
    dll_handles=[os.add_dll_directory(str(p)) for p in paths if p.is_dir()]
    sys.path[:0]=[str(lib),str(phys),str(ROOT/"tests")]
    os.environ["PXR_PLUGINPATH_NAME"]=os.pathsep.join(map(str,(lib/"bin/usd",phys/"plugins",phys/"usd")))
    # SciPy is pinned in the GPU interpreter. Keep CPU site-packages first.
    sys.path.append(str(isaac.parent))
    from pxr import Plug
    for spec in (phys/"plugins").glob("*/resources/plugInfo.json"):
        Plug.Registry().RegisterPlugins(spec.as_posix())
    from pxr import Usd, UsdPhysics, PhysxSchema
    import test_line
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(test_line.LineUSD))
    return 0 if result.wasSuccessful() and not result.skipped else 1
if __name__=="__main__":sys.exit(main(sys.argv[1]))
