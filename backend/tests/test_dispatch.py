"""发单引擎规则自测，仅用标准库，可直接 ``python -m unittest`` 运行。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from domain.dispatch import (  # noqa: E402
    ACTION_FALLBACK,
    ACTION_PRIORITY,
    ACTION_REGULAR,
    CROSS_ORDER,
    DEBT_SWITCH_MM,
    DEBT_TOLERANCE_MM,
    DispatchEngine,
    HALT_EMPTY_QUEUE,
    HALT_IMPUTE_DISAGREE,
    MAIN_ORDER,
    lot_debt,
)
from domain.features import CrossModel, Score, SUPPORTED  # noqa: E402
from domain.records import PENDING, TRAIN, SeamRecord  # noqa: E402
from domain.fixtures import demo_rows  # noqa: E402
from domain.features import fit_cross_model  # noqa: E402


def seam(seam_id: str, lot: str, seam_type: str = "平缝",
         edge: str = "折边") -> SeamRecord:
    return {"id": seam_id, "lot_id": lot, "split": PENDING,
            "seam_type": seam_type, "edge_finish": edge, "wrinkle_mm": None}


def score(main: float, cross: float, supported: bool = True) -> Score:
    return Score(main, cross, SUPPORTED if supported else "训练未见组合")


def model() -> CrossModel:
    # 估值由测试通过 scorer 精确指定；模型本体只保留占位的词汇表。
    return CrossModel(
        intercept=0.0, seams={"平缝": 0.0}, edges={"折边": 0.0},
        support={}, offsets={}, min_rows=6, min_lots=2,
    )


def engine(rows: list[SeamRecord], scores: dict[str, Score]) -> DispatchEngine:
    return DispatchEngine(model(), rows, scorer=lambda row: scores[row["id"]])


# 两套估值排序一致的数据：主效应与交叉各自的从大到小次序相同，因此交叉模式下同判。
# 每条缝位交叉比主效应固定高 2 mm，实测取主效应时每批交叉 MAE 恰为 2、债务 1.8。
ALIGNED_ROWS = [
    seam("L1-01", "L1"), seam("L1-02", "L1"),
    seam("L2-01", "L2"), seam("L2-02", "L2"),
]
ALIGNED_SCORES = {
    "L1-01": score(9.0, 11.0),  # 两套都排第一
    "L2-01": score(8.0, 10.0),  # 两套都排第二
    "L1-02": score(4.0, 6.0),   # 两套都排第三
    "L2-02": score(3.0, 5.0),   # 两套都排第四
}


class DispatchRulesTest(unittest.TestCase):
    def test_initial_queue_uses_cross_estimates_desc_with_position_tiebreak(self):
        eng = engine(ALIGNED_ROWS, ALIGNED_SCORES)
        snap = eng.issue_order()
        self.assertEqual(snap.mode, CROSS_ORDER)
        self.assertEqual(snap.next_order.seam_id, "L1-01")  # 交叉 11.0 最大
        self.assertEqual(snap.next_order.estimate_mm, 11.0)
        self.assertEqual(snap.next_order.action, ACTION_PRIORITY)  # 命中交叉且 >= 8mm
        self.assertEqual(eng.issue_order().next_order.seam_id, "L2-01")  # 交叉 7.0
        self.assertEqual(eng.issue_order().next_order.seam_id, "L1-02")  # 交叉 6.0
        last = eng.issue_order()
        self.assertEqual(last.next_order.seam_id, "L2-02")  # 交叉 3.0
        empty = eng.issue_order()
        self.assertTrue(empty.halted)
        self.assertEqual(empty.halt_reason, HALT_EMPTY_QUEUE)
        self.assertIsNone(empty.next_order)

    def test_issued_seams_leave_queue_even_without_measurement(self):
        eng = engine(ALIGNED_ROWS, ALIGNED_SCORES)
        eng.issue_order()
        # 已发单的 L1-01 即便没有实测，也不再进入后续队列。
        queue_ids = [item.id for item in eng._queue(CROSS_ORDER)]
        self.assertNotIn("L1-01", queue_ids)
        self.assertEqual(queue_ids[0], "L2-01")

    def test_fallback_pair_is_marked_supplement_not_priority(self):
        rows = [seam("L1-01", "L1", "暗扣缝", "热切边")]
        eng = engine(rows, {"L1-01": score(9.5, 9.5, supported=False)})
        snap = eng.issue_order()
        self.assertEqual(snap.next_order.action, ACTION_FALLBACK)

    def test_regular_pair_below_threshold_gets_regular_action(self):
        rows = [seam("L1-01", "L1")]
        eng = engine(rows, {"L1-01": score(5.0, 6.0)})
        self.assertEqual(eng.issue_order().next_order.action, ACTION_REGULAR)

    def test_out_of_order_measurements_still_grouped_by_hanging_order(self):
        eng = engine(ALIGNED_ROWS, ALIGNED_SCORES)
        # 先到 L1 的第二条，再补第一条；批次归属与误差都按张挂顺序整批算。
        eng.record_measurement("L1-02", 6.0)
        states = {lot.lot_id: lot for lot in eng.lot_states()}
        self.assertFalse(states["L1"].handed_over)
        self.assertEqual(states["L1"].measured, 1)
        eng.record_measurement("L1-01", 11.0)
        lot = {lot.lot_id: lot for lot in eng.lot_states()}["L1"]
        self.assertTrue(lot.handed_over)
        # 主效应 MAE=(|11-9|+|6-4|)/2=2.0；交叉 MAE=(|11-11|+|6-6|)/2=0
        self.assertAlmostEqual(lot.main_mae, 2.0)
        self.assertAlmostEqual(lot.cross_mae, 0.0)
        # 交叉更好，债务扣完容差后归零，不产生累计债。
        self.assertEqual(lot.debt_mm, 0.0)
        self.assertEqual(eng.total_debt, 0.0)

    def test_debt_subtracts_tolerance_and_floors_negative_at_zero(self):
        self.assertEqual(lot_debt(main_mae=2.0, cross_mae=2.1), 0.0)
        self.assertEqual(lot_debt(main_mae=2.0, cross_mae=2.2), 0.0)
        self.assertAlmostEqual(lot_debt(main_mae=2.0, cross_mae=3.0), 0.8)
        self.assertAlmostEqual(lot_debt(main_mae=3.0, cross_mae=1.0), 0.0)

    def test_debt_accumulation_latches_main_effect_order_at_two_mm(self):
        # 对齐数据保证交叉模式下能发单；实测取主效应估值时主效应误差为 0，
        # 每条交叉误差恰为 2 mm，故每批交叉 MAE=2、债务=2-0.2=1.8。
        eng = engine(ALIGNED_ROWS, ALIGNED_SCORES)
        for item in eng.by_lot["L1"]:
            eng.record_measurement(item.id, item.score.main_mm)
        self.assertAlmostEqual(eng.total_debt, 1.8)
        self.assertFalse(eng.switched)
        for item in eng.by_lot["L2"]:
            eng.record_measurement(item.id, item.score.main_mm)
        self.assertGreaterEqual(eng.total_debt, DEBT_SWITCH_MM)
        self.assertAlmostEqual(eng.total_debt, 3.6)
        self.assertTrue(eng.switched)
        self.assertEqual(eng.mode, MAIN_ORDER)
        # 改按主效应排：主效应最大的 L1-01（9.0）排第一。
        snap = eng.issue_order()
        self.assertEqual(snap.next_order.seam_id, "L1-01")
        self.assertEqual(snap.next_order.estimate_mm, 9.0)

    def test_switch_is_sticky_after_correction_reduces_debt(self):
        eng = engine(ALIGNED_ROWS, ALIGNED_SCORES)
        for lot in ("L1", "L2"):
            for item in eng.by_lot[lot]:
                eng.record_measurement(item.id, item.score.main_mm)
        self.assertTrue(eng.switched)
        # 并发更正：把 L1 读数改成与交叉估值一致，L1 债务归零，但模式不回退。
        for item in eng.by_lot["L1"]:
            eng.correct_measurement(item.id, item.score.cross_mm)
        self.assertAlmostEqual(eng.total_debt, 1.8)
        self.assertTrue(eng.switched)
        self.assertEqual(eng.mode, MAIN_ORDER)

    def test_concurrent_correction_does_not_retroactively_change_issued_order(self):
        eng = engine(ALIGNED_ROWS, ALIGNED_SCORES)
        first = eng.issue_order()
        self.assertEqual(first.next_order.seam_id, "L1-01")
        second = eng.issue_order()
        self.assertEqual(second.issued, ("L1-01", "L2-01"))
        # 两批实测入账后触发模式切换；前两张单的次序不受影响。
        for lot in ("L1", "L2"):
            for item in eng.by_lot[lot]:
                eng.record_measurement(item.id, item.score.main_mm)
        third = eng.issue_order()
        self.assertEqual(third.mode, MAIN_ORDER)
        # 剩余 L1-02(主 4.0) 与 L2-02(主 3.0)，主效应次序 L1-02 在前。
        self.assertEqual(third.next_order.seam_id, "L1-02")
        self.assertEqual(third.issued, ("L1-01", "L2-01", "L1-02"))

    def test_imputation_agreement_issues_order_while_seams_missing(self):
        # 两套估值次序一致：缺测全部推演时两种补法的首张单相同，正常发单。
        rows = [seam("L1-01", "L1"), seam("L1-02", "L1")]
        scores = {"L1-01": score(2.0, 3.0), "L1-02": score(1.0, 2.0)}
        eng = engine(rows, scores)
        snap = eng.issue_order()
        self.assertFalse(snap.halted)
        self.assertEqual(snap.next_order.seam_id, "L1-01")
        self.assertEqual(snap.imputation_methods, ("主效应估值", "交叉方案估值"))

    def test_imputation_disagreement_halts_new_orders(self):
        # 主效应与交叉估值次序相反：两法首张单不同，停发。
        rows = [seam("L1-01", "L1"), seam("L1-02", "L1")]
        scores = {"L1-01": score(9.0, 1.0), "L1-02": score(1.0, 9.0)}
        eng = engine(rows, scores)
        snap = eng.issue_order()
        self.assertTrue(snap.halted)
        self.assertEqual(snap.halt_reason, HALT_IMPUTE_DISAGREE)
        self.assertIsNone(snap.next_order)
        self.assertEqual(snap.issued, ())
        # 一旦进入主效应模式，两法统一按主效应排，分歧消失，恢复发单。
        eng.switched = True
        snap = eng.issue_order()
        self.assertFalse(snap.halted)
        self.assertEqual(snap.next_order.seam_id, "L1-01")

    def test_measurements_must_stay_in_physical_range(self):
        eng = engine(ALIGNED_ROWS, ALIGNED_SCORES)
        with self.assertRaises(ValueError):
            eng.record_measurement("L1-01", 30.5)
        with self.assertRaises(LookupError):
            eng.record_measurement("NOPE-01", 5.0)

    def test_correction_requires_existing_reading(self):
        eng = engine(ALIGNED_ROWS, ALIGNED_SCORES)
        with self.assertRaises(LookupError):
            eng.correct_measurement("L1-01", 5.0)

    def test_tolerance_constant_matches_spec(self):
        self.assertEqual(DEBT_TOLERANCE_MM, 0.2)
        self.assertEqual(DEBT_SWITCH_MM, 2.0)


class FittedModelIntegrationTest(unittest.TestCase):
    def setUp(self):
        rows = demo_rows()
        train = [row for row in rows if row["split"] == TRAIN]
        pending = [row for row in rows if row["split"] == PENDING]
        self.model = fit_cross_model(train, min_rows=6, min_lots=2)
        self.engine = DispatchEngine(self.model, pending)

    def test_pending_positions_follow_lot_hanging_order(self):
        first_lot = self.engine.lot_order[0]
        members = self.engine.by_lot[first_lot]
        self.assertEqual([item.position for item in members], list(range(1, len(members) + 1)))
        self.assertEqual([item.id for item in members],
                         [f"{first_lot}-{i:02d}" for i in range(1, len(members) + 1)])

    def test_halt_or_issue_is_consistent_between_two_imputations(self):
        snap = self.engine.issue_order()
        main_pick = self.engine._top_pick("main_mm")
        cross_pick = self.engine._top_pick("cross_mm")
        if main_pick.id == cross_pick.id:
            self.assertFalse(snap.halted)
            self.assertEqual(snap.next_order.seam_id, cross_pick.id)
        else:
            self.assertTrue(snap.halted)
            self.assertEqual(snap.halt_reason, HALT_IMPUTE_DISAGREE)
            self.assertEqual(snap.issued, ())

    def test_measured_lot_settles_debt_without_requiring_dispatch_order(self):
        lot = self.engine.lot_order[0]
        # 乱序（逆张挂顺序）入账，交接结果仍按张挂顺序整批核算。
        for item in reversed(self.engine.by_lot[lot]):
            self.engine.record_measurement(item.id, item.score.main_mm)
        state = next(s for s in self.engine.lot_states() if s.lot_id == lot)
        self.assertTrue(state.handed_over)
        self.assertEqual(state.measured, state.size)
        self.assertEqual(state.main_mae, 0.0)
        self.assertGreaterEqual(state.debt_mm, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
