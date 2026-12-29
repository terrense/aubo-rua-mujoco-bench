"""One public skill call per simulation step. No expert decisions or model-supplied retry counters."""
import baseline


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


class BaseAdapter:
    def __init__(self, route: str, item: dict, seed: int, condition: str):
        _require(route in ("direct", "relay"), "未知递送路线")
        _require(condition in ("clean", "miss", "occluded", "uncertain", "compound"), "未知场景")
        self.route = route
        self.sim = baseline.Episode(baseline.model_for(item), item, route, condition, seed)
        self.sim.expert = None  # Episode constructs a legacy policy. Only its physics is used here.
        self.events = self.sim.events
        self.errors = self.sim.errors
        self.faults = []
        self._attempts = [0, 0]
        self._jaw = ["open", "open"]
        self._view = None
        self._area = "cart"
        self._verified = False
        self._unknown = False
        source = "空中交接区" if route == "direct" else "桌面 A"
        mode = "空中手递手，不借助中间支撑" if route == "direct" else "经桌面 A 中转，两臂不能同时夹持"
        self.task = (f"将小车料筐里的{item['label']}交付到桌面 B 并核验。"
                     f"i10H 递出，i5H 接收，要求{mode}。")
        self.caps = {"station.verify_delivery": "核验交接过程、双臂松开和桌面 B 的稳定落点"}
        for arm, location in (("i10h", "小车料筐"), ("i5h", source)):
            self.caps[arm + ".observe"] = f"用当前相机定位{location}的物体，并生成该臂抓点"
            self.caps[arm + ".pick"] = "按该臂当前抓点闭合夹爪，完成回执只确认指令执行"
            self.caps[arm + ".verify_grasp"] = "检查两侧指垫是否持续夹住物体"
            self.caps[arm + ".retreat"] = "抓空时张开夹爪并撤离，清除旧抓点"
        self.caps["i5h.switch_view"] = "将接取区相机从俯视切换到斜视"
        if route == "direct":
            self.caps["i10h.present"] = "提起物体并移到空中交接区，保持夹持"
            self.caps["i10h.release"] = "松开递出臂并撤离空中交接区"
        else:
            self.caps["i10h.stage"] = "将物体放稳在桌面 A，松开并撤离"
        self.caps["i5h.deliver"] = "将持有的物体移至桌面 B，松开并撤离"

    def public(self):
        # Publish only observations already acknowledged through the skill interface.
        # Neither raw contacts nor actual jaw positions resolve an unknown command here.
        data = {"camera": self.sim.camera}
        for arm, state in zip(("i10h", "i5h"), self._jaw):
            data[arm] = {"gripper": state}
        if self._view is not None:
            data["detection"] = dict(self._view)
        return data

    def _holding(self, i):
        return (self._jaw[i] == "holding" and self.sim.grip[i]
                and self.sim.counts["grip" + str(i)] * baseline.DT >= .10)

    def _check(self, i, skill):
        s = self.sim
        _require(not self._unknown, "执行结果不明，场景已锁定")
        _require(not s.errors, "场景存在物理异常，已锁定")
        if skill in ("observe", "pick", "switch_view"):
            _require(self._jaw[i] == "open", "该臂夹爪未处于空闲状态")
            if i == 0:
                _require(self._area == "cart" and s.surf == "cart", "料筐取物条件不满足")
            elif self.route == "direct":
                _require(self._area == "air" and self._holding(0) and s.surf == "air"
                         and "giver" in s.events, "空中接取区没有稳定交接物")
            else:
                _require(self._area == "table_A" and s.surf == "table_A" and s.quiet
                         and self._jaw[0] == "open" and "on_A" in s.events,
                         "中转区不满足稳定取物条件")
            if skill == "pick":
                _require(self._view and self._view["arm"] == baseline.ARMS[i]
                         and self._view["visible"] and s.contact is not None, "本臂没有有效抓点")
                _require(self._attempts[i] < 2, "已达到该臂的抓取次数上限")
            if skill == "switch_view":
                _require(s.camera == "overhead" and self._view
                         and self._view["arm"] == "i5H" and not self._view["visible"],
                         "当前视角未报告目标不可见")
        elif skill == "verify_grasp":
            _require(self._jaw[i] in ("unverified", "holding", "empty"), "该臂没有待核验的闭合动作")
        elif skill == "retreat":
            _require(self._jaw[i] == "empty" and not s.touch[i], "未确认该臂为空抓，禁止张开撤离")
        elif skill in ("present", "stage"):
            _require(self._area == "cart" and self._holding(0), "递出臂未在料筐稳定持物")
        elif skill == "release":
            _require(self._area == "air" and self._holding(0) and self._holding(1)
                     and "both" in s.events, "未确认双臂在交接区稳定共持，禁止松开")
        elif skill == "deliver":
            source = "receiver" if self.route == "direct" else "table_A"
            _require(self._area == source and self._holding(1) and self._jaw[0] == "open"
                     and not s.touch[0], "接收臂未独立稳定持物，禁止搬运")
        elif skill == "verify_delivery":
            _require(self._area == "table_B", "尚未发生终点放置")

    def apply(self, name: str):
        _require(isinstance(name, str) and name in self.caps, "该场景没有此技能")
        owner, skill = name.split(".")
        arm = {"i10h": "i10H", "i5h": "i5H", "station": "system"}[owner]
        i = int(owner == "i5h")
        self._check(i, skill)
        s = self.sim
        args = dict(retry=self._attempts[i], camera="oblique" if skill == "switch_view" else s.camera)
        s.symptom = None
        condition = s.condition
        if condition == "compound":
            s.condition = "occluded" if s.camera == "overhead" else "miss"
        try:
            result = s.execute(dict(arm=arm, skill=skill, args=args))
        except ValueError:
            s.error("motion execution failed")
            return dict(status="failed", arm=arm, skill=skill, message="运动执行异常"), False
        finally:
            s.condition = condition
        if skill == "pick" and result["status"] == "unknown":
            self._view = s.contact = None
            self._attempts[i] += 1
            self._unknown = True
            self._jaw[i] = "unknown"
            self.faults.append("uncertain")
            return result, None
        if s.errors:
            return dict(status="failed", arm=arm, skill=skill, message="物理约束异常"), False

        if skill == "observe":
            self._view = dict(arm=arm, visible=result["visible"])
            if not result["visible"] and "occluded" not in self.faults:
                self.faults.append("occluded")
            return result, result["visible"]
        if skill == "switch_view":
            self._view = None
            return result, result["camera"] == "oblique"
        if skill == "pick":
            self._view = None
            s.contact = None
            self._attempts[i] += 1
            self._jaw[i] = "unverified"
            return result, None
        if skill == "verify_grasp":
            self._jaw[i] = "holding" if result["held"] else "empty"
            if not result["held"] and "miss" not in self.faults:
                self.faults.append("miss")
            return result, result["held"]
        if skill == "retreat":
            self._jaw[i] = "open"
            return result, not s.touch[i]
        if skill == "present":
            self._area = "air"
            return result, bool(s.surf == "air" and self._holding(0) and "giver" in s.events)
        if skill == "stage":
            self._jaw[0] = "open"
            self._area = "table_A"
            return result, bool(s.surf == "table_A" and s.quiet and "on_A" in s.events)
        if skill == "release":
            self._jaw[0] = "open"
            self._area = "receiver"
            return result, bool(not s.touch[0] and self._holding(1) and "receiver" in s.events)
        if skill == "deliver":
            self._jaw[1] = "open"
            self._area = "table_B"
            return result, bool(s.final)
        if skill == "verify_delivery":
            self._verified = result["success"]
            return result, self.success()
        raise ValueError("未知技能")

    def success(self):
        s = self.sim
        return bool(self._verified and not self._unknown and not s.errors and s.final
                    and s.stage == len(s.sequence) and s.counts["placed"] * baseline.DT >= .50
                    and all(k in s.events for k in s.sequence))
