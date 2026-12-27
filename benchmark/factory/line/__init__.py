"""Ten logistics tasks with operation-specific contacts, process traces and terminal checks."""
from .routing import Diverter, Crossing, Weigh, Hoist

from .flow import Tipper, Meter, Parking

from .machines import Hitch, Indexer, Crane

TABLE = [
    (Diverter, "拨舌分流", "让蓝色工件经拨舌进入绿色目标车道。", "真实接触拨舌，越过分叉，在指定道停稳。", "碰撞分道鼻或走错道。"),
    (Crossing, "十字让行", "绿灯优先车先清空十字路口，再放行另一辆。", "两车按信号先后穿越并停稳。", "抢行、同时占用路口或车辆碰撞。"),
    (
        Weigh,
        "检重剔除",
        "称重稳定后把不超过 400 g 的包裹送入正 X 合格槽，超重送入负 X 回收槽。",
        "经称盘压缩量读重，推出后退回并在正确槽内停稳。",
        "读数未稳即移动或错分。",
    ),
    (Hoist, "跨层货梯", "先登梯，在指定楼层停平后驶入绿色月台。", "载车升起，到站后驶入月台并停稳。", "空载升梯、错层、未平层就驶离或跌落。"),
    (Tipper, "翻斗卸料空返", "满载出车，在右侧把货翻进收料斗，回平后空返。", "满载到站、翻卸、稳定落料、空车归零。", "翻倒过早、落料外溢、未卸先返。"),
    (Meter, "双闸单件放行", "两件先靠闸，只放行前件，下闸关闭后补位，并关闭上闸。", "一件送达，后一件接替前位，两闸闭合。", "双闸同开或两件追尾。"),
    (Parking, "绕障入位", "避开货架与封道区，将车身完整停进东侧绿色框。", "绕行后全车四角在界内并静止。", "车碰货架或封道设施。"),
    (Hitch, "牵引挂接", "降爪挂接被动挂车，向左牵引到绿色工位，脱开后单机退出。", "挂接后有牵引接触，挂车停稳并脱钩，牵引机退出。", "挂反或车辆相撞。"),
    (Indexer, "回转分度加工", "按工单顺序对同一工件执行 A 和 B 两道压制，转回零位。", "分度停稳，压头真实接触，按指定顺序加工并回零。", "压头走空、错序或带压旋转。"),
    (Crane, "桥吊防摆", "将悬吊物移到绿色工位并稳定驻留，摆角全程不超过 0.18 rad。", "穿越中线、负载到位、摆角和角速度连续稳定。", "任意时刻超摆。"),
]
TASKS = {
    f"L{i:02d}": dict(title=t, goal=g, success=s, failure=f)
    for i, (_, t, g, s, f) in enumerate(TABLE, 1)
}


def make(task_id, seed):
    task = TASKS[task_id]
    return TABLE[int(task_id[1:]) - 1][0](seed, task)
