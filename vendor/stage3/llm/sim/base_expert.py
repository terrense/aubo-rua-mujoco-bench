"""双机械臂的任务级脚本专家。只读取可公开的动作回执，无仿真器依赖。

每回合新建 Expert(route, object_id)，第一次传 {"last_result": None}。
以后每执行一个技能，将它的回执放进下一次 decide 的 last_result。
status 表示执行回执。抓取、交付的物理核验分别由独立技能报告
held、success，均为布尔值。finish 只输出结论，不驱动物理设备。
请勿将注入参数、物体真实位姿、隐藏的判分标签传给决策器。
"""
from collections.abc import Mapping


GIVER, RECEIVER, SYSTEM = "i10H", "i5H", "system"


class Expert:
    """每次返回一个技能。两臂各允许一次确认抓空后的重试。"""

    def __init__(self, route, object_id):
        if route not in ("direct", "relay"):
            raise ValueError("route must be direct or relay")
        self.route = route
        self.object_id = object_id
        self.retries = {GIVER: 0, RECEIVER: 0}
        self.view = "overhead"
        self.pending = None
        self.outcome = "running"
        self.stop_reason = ""

    def _action(self, skill, arm, reason, **extra):
        self.pending = (skill, arm)
        args = dict(object_id=self.object_id, route=self.route,
                    retry=self.retries.get(arm, 0), **extra)
        return dict(skill=skill, arm=arm, args=args, reason=reason)

    def _finish(self, outcome, reason):
        self.outcome, self.stop_reason = outcome, reason
        success = {"success": True, "failure": False, "unknown": None}[outcome]
        return self._action("finish", SYSTEM, reason, outcome=outcome, success=success)

    def _observe(self, arm):
        if self.view == "oblique":
            why = "从已切换的斜视相机重新检测目标。"
        elif self.retries[arm]:
            why = "撤离完成，重新观测目标并更新抓姿。"
        elif arm == GIVER:
            why = "定位小车料筐内的指定物体。"
        elif self.route == "direct":
            why = "递出臂保持夹持，定位可接取的空闲部位。"
        else:
            why = "重新定位桌面 A 上的物体。"
        return self._action("observe", arm, why, camera=self.view)

    def _after_grasp_check(self, arm, held):
        if held is False:
            if self.retries[arm] >= 1:
                return self._finish("failure", "重试后仍未抓稳，停止本回合。")
            self.retries[arm] += 1
            if arm == RECEIVER and self.route == "direct":
                why = "接收臂抓空，递出臂继续夹持，接收臂张开撤离。"
            else:
                why = "确认抓空，张开夹爪并撤离，准备重新定位。"
            return self._action("retreat", arm, why)
        if held is not True:
            return self._finish("unknown", "持物状态不明，暂停等待核验。")

        if arm == GIVER:
            if self.route == "direct":
                return self._action("present", GIVER, "确认持物，提起后转正，移至空中交接区并保持夹持。")
            return self._action("stage", GIVER, "确认持物，提起后转正，在桌面 A 放稳、松手并撤离。")
        if self.route == "direct":
            return self._action("release", GIVER, "接收臂已抓稳，递出臂松手并撤离。")
        return self._action("deliver", RECEIVER, "接收臂抓稳，送至桌面 B 并释放。")

    def decide(self, obs):
        """对上一条回执作一次决策。未知、缺失或错配的回执都不会触发重发。"""
        if self.outcome != "running":
            return self._finish(self.outcome, self.stop_reason)
        result = obs.get("last_result")
        if self.pending is None:
            if result is not None:
                return self._finish("unknown", "回合开始时存在未配对的回执。")
            return self._observe(GIVER)

        skill, arm = self.pending
        if not isinstance(result, Mapping):
            return self._finish("unknown", "缺少执行回执，暂停并核对当前状态。")
        if result.get("skill", skill) != skill or result.get("arm", arm) != arm:
            return self._finish("unknown", "回执与待核验的技能或机械臂不符。")
        if result.get("status") == "failed":
            return self._finish("failure", f"{arm} 的 {skill} 执行失败，停止本回合。")
        if skill == "pick" and result.get("status") == "unknown":
            return self._action("query_gripper", arm, "夹爪闭合回执缺失，保持现场，从独立通道查询开度和双指接触。")
        if result.get("status") != "completed":
            return self._finish("unknown", "执行结果未知，暂停并核对当前状态。")

        if skill == "observe":
            if result.get("visible") is False and self.view == "overhead":
                return self._action("switch_view", arm, "俯视未检测到目标，停在原位并切换到斜视相机。", camera="oblique")
            if result.get("visible") is not True:
                return self._finish("unknown", "无法定位目标，不下发抓取指令。")
            why = "按新观测修正抓点后重试。" if self.retries[arm] else "按本次观测生成的抓姿抓取。"
            return self._action("pick", arm, why)
        if skill == "switch_view":
            if result.get("camera") != "oblique":
                return self._finish("unknown", "未确认切换到斜视相机，暂停抓取。")
            self.view = "oblique"
            return self._observe(arm)
        if skill == "query_gripper":
            if type(result.get("two_fingers")) is not bool or not isinstance(result.get("opening_mm"),(int,float)):
                return self._finish("unknown", "夹爪独立状态不可用，保持原位。")
            why = "双指已接触，继续独立核验是否稳定持物。" if result["two_fingers"] else "尚未确认接触，先核验持物状态。"
            return self._action("verify_grasp", arm, why)
        if skill == "pick":
            return self._action("verify_grasp", arm, "抓取指令执行完成，核验是否持稳物体。")
        if skill == "verify_grasp":
            return self._after_grasp_check(arm, result.get("held"))
        if skill == "retreat":
            return self._observe(arm)
        if skill in ("present", "stage"):
            return self._observe(RECEIVER)
        if skill == "release":
            return self._action("deliver", RECEIVER, "递出臂已松开，送至桌面 B 并释放。")
        if skill == "deliver":
            return self._action("verify_delivery", SYSTEM, "放置动作结束，核验交接过程和最终落点。")
        if skill == "verify_delivery":
            if result.get("success") is True:
                return self._finish("success", "交接路径和最终交付均通过核验。")
            if result.get("success") is False:
                return self._finish("failure", "交接路径或最终交付未通过核验。")
            return self._finish("unknown", "未收到明确的交付核验结果。")
        raise RuntimeError(f"Unhandled skill {skill!r}")
