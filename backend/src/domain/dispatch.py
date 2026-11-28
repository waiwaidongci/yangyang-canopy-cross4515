"""装台班抽检发单引擎。

规则口径（与发单约定逐条对应）：

1. 用复核过的两套峰高估值（主效应、交叉方案）发抽检清单，起初按交叉方案的
   估计从大到小排，同分按缝位号（张挂顺序）。
2. 补测可以乱序到达。每条缝位属于固定批次与张挂顺序，晚到记录仍按已交接批
   的张挂顺序参与该批平均绝对误差计算，不按到达顺序重排。
3. 每批把「交叉比主效应多出的平均绝对误差」先扣 0.2 mm 容差，负数归零；各批
   该项在批次交接时累加为累计债。累计债一旦到 2 mm，排序改按主效应，并且持续
   生效（曾到 2 mm 即锁定，不回退）。
4. 缺测在 0～30 mm 内推演。两套复核估值各自裁到量程后作为补法；两种补法对
   「下一张单」的判法完全一致才照单发单，有任何分歧就停发新单，等实测入账。
5. 读数更正与发单并发时，以发单时刻已经入账的实测为准，之后才到的更正不追溯
   已发出的单。
"""

from collections.abc import Callable
from dataclasses import dataclass

from .features import CrossModel, Score, pair_of
from .records import MAX_WRINKLE_MM, SeamRecord
from .reporting import RECHECK_MM

# 交叉方案相对主效应，每批可白给的平均绝对误差容差（mm）。
DEBT_TOLERANCE_MM = 0.2
# 累计债达到该阈值（mm）后，排序永久改按主效应。
DEBT_SWITCH_MM = 2.0
# 容差边界的浮点噪声宽限，避免 2.2-2.0-0.2 这类舍入残差被当成正债务。
_EPS = 1e-9

CROSS_ORDER = "cross"
MAIN_ORDER = "main"

ACTION_PRIORITY = "优先复检"
ACTION_REGULAR = "常规复检"
ACTION_FALLBACK = "补抽该组合"

HALT_IMPUTE_DISAGREE = "缺测推演分歧，停发新单"
HALT_EMPTY_QUEUE = "待抽缝位已全部发单"


@dataclass(frozen=True)
class PendingSeam:
    """待抽缝位及其两套复核估值。position 即批内张挂顺序（从 1 起）。"""

    row: SeamRecord
    position: int
    score: Score

    @property
    def id(self) -> str:
        return self.row["id"]

    @property
    def lot_id(self) -> str:
        return self.row["lot_id"]


@dataclass(frozen=True)
class LotState:
    lot_id: str
    size: int
    measured: int
    handed_over: bool
    main_mae: float | None
    cross_mae: float | None
    debt_mm: float


@dataclass(frozen=True)
class OrderVerdict:
    mode: str
    seam_id: str
    lot_id: str
    position: int
    estimate_mm: float
    action: str
    used_cross: bool


@dataclass(frozen=True)
class DispatchSnapshot:
    mode: str
    debt_mm: float
    switched: bool
    halted: bool
    halt_reason: str | None
    next_order: OrderVerdict | None
    lots: tuple[LotState, ...]
    issued: tuple[str, ...]
    measured_ids: tuple[str, ...]
    imputation_methods: tuple[str, ...]


def _clip_physical(value: float) -> float:
    return min(MAX_WRINKLE_MM, max(0.0, value))


def lot_debt(main_mae: float, cross_mae: float) -> float:
    """单批债务：交叉 MAE 比主效应 MAE 多出的部分扣 0.2 mm，负数归零。"""
    excess = (cross_mae - main_mae) - DEBT_TOLERANCE_MM
    return excess if excess > _EPS else 0.0


def build_pending_seams(
    model: CrossModel,
    pending: list[SeamRecord],
    scorer: Callable[[SeamRecord], Score] | None = None,
) -> list[PendingSeam]:
    """按批次与缝位号恢复固定张挂顺序，编号同批内不重复。"""
    score_of = scorer if scorer is not None else (lambda row: model.predict(pair_of(row)))
    ordered = sorted(pending, key=lambda row: (row["lot_id"], row["id"]))
    seams: list[PendingSeam] = []
    position_by_lot: dict[str, int] = {}
    for row in ordered:
        position = position_by_lot.get(row["lot_id"], 0) + 1
        position_by_lot[row["lot_id"]] = position
        seams.append(PendingSeam(row, position, score_of(row)))
    return seams


class DispatchEngine:
    """按入账实测驱动的有状态发单机。

    引擎只信任 ``record_measurement`` / ``correct_measurement`` 入账时已经给出的
    实测；发单瞬间看到的账本即快照，迟到或并发的读数不会改动已发出的单。
    """

    def __init__(
        self,
        model: CrossModel,
        pending: list[SeamRecord],
        scorer: Callable[[SeamRecord], Score] | None = None,
    ):
        self.model = model
        self.seams: dict[str, PendingSeam] = {}
        self.lot_order: list[str] = []
        for seam in build_pending_seams(model, pending, scorer):
            if seam.id in self.seams:
                raise ValueError(f"缝位编号「{seam.id}」重复，无法构造发单队列。")
            self.seams[seam.id] = seam
            if seam.lot_id not in self.lot_order:
                self.lot_order.append(seam.lot_id)
        self.by_lot: dict[str, list[PendingSeam]] = {lot: [] for lot in self.lot_order}
        for seam in self.seams.values():
            self.by_lot[seam.lot_id].append(seam)
        for lot in self.lot_order:
            self.by_lot[lot].sort(key=lambda item: item.position)

        # 实测账本：缝位编号 -> 峰高（mm）。更正直接覆盖旧值。
        self.measurements: dict[str, float] = {}
        # 已交接批次的债务在交接时入账，键为批次号。
        self.debt_by_lot: dict[str, float] = {}
        self.handed_lots: set[str] = set()
        # 累计债曾达到 2 mm 即锁定主效应排序。
        self.switched = False
        self.issued: list[str] = []

    # ------------------------------------------------------------------ 入账

    def _validate(self, seam_id: str, value: object) -> float:
        if seam_id not in self.seams:
            raise LookupError(f"缝位编号「{seam_id}」不在待抽清单内。")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("实测峰高必须是数值。")
        amount = float(value)
        if not 0.0 <= amount <= MAX_WRINKLE_MM:
            raise ValueError(f"实测峰高必须在 0～{MAX_WRINKLE_MM:g} mm 内。")
        return amount

    def record_measurement(self, seam_id: str, value: float) -> None:
        """登记一条补测实测，允许乱序、允许覆盖（读数更正）。"""
        amount = self._validate(seam_id, value)
        self.measurements[seam_id] = amount
        self._settle_lots()

    def correct_measurement(self, seam_id: str, value: float) -> None:
        """并发读数更正：覆盖旧读数并重算批次债务，已发单不追溯。"""
        if seam_id not in self.measurements:
            raise LookupError(f"缝位编号「{seam_id}」尚无入账实测，无从更正。")
        self.record_measurement(seam_id, value)

    def _settle_lots(self) -> None:
        """按张挂顺序核对各批；整批到齐即交接并登记债务，乱序不影响归属。"""
        for lot in self.lot_order:
            members = self.by_lot[lot]
            values = [self.measurements.get(item.id) for item in members]
            complete = all(value is not None for value in values)
            if not complete:
                continue
            main_errors, cross_errors = [], []
            for item, actual in zip(members, values):
                main_errors.append(abs(actual - item.score.main_mm))
                cross_errors.append(abs(actual - item.score.cross_mm))
            main_mae = sum(main_errors) / len(members)
            cross_mae = sum(cross_errors) / len(members)
            self.debt_by_lot[lot] = lot_debt(main_mae, cross_mae)
            self.handed_lots.add(lot)
        if self.total_debt >= DEBT_SWITCH_MM:
            self.switched = True

    # ------------------------------------------------------------------ 状态

    @property
    def total_debt(self) -> float:
        return sum(self.debt_by_lot.values())

    @property
    def mode(self) -> str:
        return MAIN_ORDER if self.switched else CROSS_ORDER

    def lot_states(self) -> list[LotState]:
        states = []
        for lot in self.lot_order:
            members = self.by_lot[lot]
            measured = sum(item.id in self.measurements for item in members)
            if lot in self.handed_lots:
                values = [self.measurements[item.id] for item in members]
                main_mae = sum(abs(a - item.score.main_mm) for item, a in zip(members, values)) / len(members)
                cross_mae = sum(abs(a - item.score.cross_mm) for item, a in zip(members, values)) / len(members)
            else:
                main_mae = cross_mae = None
            states.append(LotState(
                lot, len(members), measured, lot in self.handed_lots,
                main_mae, cross_mae, self.debt_by_lot.get(lot, 0.0),
            ))
        return states

    def _estimate(self, seam: PendingSeam, mode: str) -> float:
        return seam.score.main_mm if mode == MAIN_ORDER else seam.score.cross_mm

    def _action(self, seam: PendingSeam, mode: str) -> str:
        # 命中交叉且交叉估计达到 8 mm 才优先；回退组合按既有口径补抽。
        if not seam.score.uses_cross:
            return ACTION_FALLBACK
        if seam.score.cross_mm >= RECHECK_MM:
            return ACTION_PRIORITY
        return ACTION_REGULAR

    def _queue(self, mode: str) -> list[PendingSeam]:
        # 已发单的缝位离开队列；是否已实测不影响，因为补测允许乱序、可先测后发。
        remaining = [item for item in self.seams.values() if item.id not in self.issued]
        return sorted(
            remaining,
            key=lambda item: (-self._estimate(item, mode), item.lot_id, item.position),
        )

    # ------------------------------------------------------------------ 缺测推演

    def _top_pick(self, estimate_attr: str) -> PendingSeam | None:
        """一种补法下，对全部未发单缝位用该法估值（已裁量程）排序，取首条。"""
        remaining = [item for item in self.seams.values() if item.id not in self.issued]
        if not remaining:
            return None
        return min(
            remaining,
            key=lambda item: (-_clip_physical(getattr(item.score, estimate_attr)),
                              item.lot_id, item.position),
        )

    def issue_order(self) -> DispatchSnapshot:
        """按发单时刻已入账实测判一张单；缺测推演有分歧则停发。"""
        # 主效应模式下两法都按主效应估值排，必然同判；交叉模式下两法分别用各自
        # 估值排，首条不一致即视为补法分歧。
        methods = ("主效应估值", "交叉方案估值")
        if self.mode == MAIN_ORDER:
            picks = [self._top_pick("main_mm"), self._top_pick("main_mm")]
        else:
            picks = [self._top_pick("main_mm"), self._top_pick("cross_mm")]

        if picks[0] is None:
            return self._snapshot(None, True, HALT_EMPTY_QUEUE, methods)

        if picks[0].id != picks[1].id:
            return self._snapshot(None, True, HALT_IMPUTE_DISAGREE, methods)

        # 两种补法同判，照判发单；发单后才到的读数不追溯本单。
        seam = picks[0]
        verdict = OrderVerdict(
            self.mode, seam.id, seam.lot_id, seam.position,
            self._estimate(seam, self.mode), self._action(seam, self.mode),
            seam.score.uses_cross,
        )
        self.issued.append(seam.id)
        return self._snapshot(verdict, False, None, methods)

    # ------------------------------------------------------------------ 快照

    def _snapshot(
        self,
        verdict: OrderVerdict | None,
        halted: bool,
        halt_reason: str | None,
        methods: tuple[str, ...] = (),
    ) -> DispatchSnapshot:
        return DispatchSnapshot(
            mode=self.mode,
            debt_mm=self.total_debt,
            switched=self.switched,
            halted=halted,
            halt_reason=halt_reason,
            next_order=verdict,
            lots=tuple(self.lot_states()),
            issued=tuple(self.issued),
            measured_ids=tuple(sorted(self.measurements)),
            imputation_methods=methods,
        )
