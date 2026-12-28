"""Session-local diagnostics. Called only by the unscored GPU runner."""
import os
import platform


def configure(args):
    import carb
    import omni.physx
    settings=carb.settings.get_settings()
    px=omni.physx.get_physx_interface()
    if args.dispatcher:
        settings.set_bool("/physics/physxDispatcher",True)
    if args.no_stats:
        settings.set_bool("/physics/exposeProfilerData",False)
    if args.threads is not None:
        px.set_thread_count(args.threads)
    return dict(platform=platform.platform(),cpu=os.cpu_count(),api=args.api,
                requested_threads=args.threads,thread_count=getattr(px,"get_thread_count",lambda:None)(),
                trace=args.trace,launch_blocking=os.getenv("CUDA_LAUNCH_BLOCKING"),
                settings=runtime_settings())


def runtime_settings():
    import carb
    settings=carb.settings.get_settings()
    names=("enableSynchronousKernelLaunches","physxDispatcher","exposeProfilerData",
           "updateToUsd","updateVelocitiesToUsd","suppressReadback")
    return {n:settings.get("/physics/"+n) for n in names}
