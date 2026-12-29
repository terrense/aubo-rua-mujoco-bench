"""Additional acquisition-only channels, upstream of independent judging."""
from unittest.mock import patch
import numpy as np

def attach(stack,expert,task):
    arrays=expert.arrays
    code=expert.key[0]
    if code=="H04":
        stage=task.Bench.stage
        arrays["hard_side"]=np.array([-1],dtype=np.int8)
        arrays["hard_tick"]=np.array([-1],dtype=np.int64)
        def record(s,text):
            if "hard" in s.metrics and arrays["hard_tick"][0]<0:
                side=int(s.metrics["hard"])
                arrays["hard_side"][0]=side
                arrays["hard_tick"][0]=expert.steps-1
                expert.channel.emit(expert.steps,"hardness_response",side,actor="reference_controller")
            return stage(s,text)
        stack.enter_context(patch.object(task.Bench,"stage",record))
    elif code=="C04":
        measure=task.Station.measure_mass
        arrays["scale_sample"]=np.zeros(expert.spec["deadline"],dtype=bool)
        def sample(s):
            start=expert.steps
            try:return measure(s)
            finally:arrays["scale_sample"][start:expert.steps]=True
        stack.enter_context(patch.object(task.Station,"measure_mass",sample))
