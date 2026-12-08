from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import patch

from core import RobotAgent
from open.config import AgentConfig


def _e(target, skill, destination=None):
    return (target, skill, destination)


SCENARIOS = [
    (
        "photo_then_vial_to_rack",
        "先用相机拍照记录当前六个物体的初始位置，然后把棕色样品瓶轻放到橙色试管架上，"
        "夹爪打开前确认稳定，且不要移动滑轨和移动底盘。",
        [_e("camera", "observe"), _e("amber_sample_vial_50ml", "move_object", "centrifuge_tube_rack_orange")],
    ),
    (
        "test_tube_to_rack",
        "请把带硅胶塞试管沿安全高度转移到橙色试管架，要求保持竖直、避开低型烧杯和带柄烧杯。",
        [_e("test_tube_15x150_silicone_stopper", "move_object", "centrifuge_tube_rack_orange")],
    ),
    (
        "dropper_near_handled_beaker",
        "把透明滴瓶作为可移动液体源先拿稳，再转移到带柄烧杯旁边的放置目标上，动作完成后回撤。",
        [_e("dropper_bottle_125ml", "move_object", "handled_beaker_250ml")],
    ),
    (
        "low_beaker_to_rack_avoid_vial",
        "将低型烧杯放到橙色试管架上方的安全暂存位置，保持杯口朝上，不要碰到棕色样品瓶。",
        [_e("low_form_beaker_250ml", "move_object", "centrifuge_tube_rack_orange")],
    ),
    (
        "vial_pour_to_handled_beaker",
        "先确认棕色样品瓶是液体源，然后把棕色样品瓶中的液体缓慢倒入带柄烧杯，倾倒完成后恢复竖直。",
        [_e("amber_sample_vial_50ml", "transfer_liquid", "handled_beaker_250ml")],
    ),
    (
        "dropper_pour_to_low_beaker",
        "请从透明滴瓶向低型烧杯倒入少量液体，接近目标后再倾斜，结束后回到安全高度。",
        [_e("dropper_bottle_125ml", "transfer_liquid", "low_form_beaker_250ml")],
    ),
    (
        "test_tube_pour_to_handled_beaker",
        "将带硅胶塞试管中的样品倒进带柄烧杯，要求手臂选择按物体所在区域决定，并且失败立即停止。",
        [_e("test_tube_15x150_silicone_stopper", "transfer_liquid", "handled_beaker_250ml")],
    ),
    (
        "low_beaker_pour_to_handled_beaker",
        "把低型烧杯里的液体倒到带柄烧杯里面，倒液时保持杯身稳定，完成后退回。",
        [_e("low_form_beaker_250ml", "transfer_liquid", "handled_beaker_250ml")],
    ),
    (
        "dropper_dispense_to_test_tube",
        "用透明滴瓶向带硅胶塞试管加液，先对准试管口，再短暂停留，最后关闭滴加并撤回。",
        [_e("dropper_bottle_125ml", "transfer_liquid", "test_tube_15x150_silicone_stopper")],
    ),
    (
        "dropper_dispense_to_handled_beaker",
        "请使用透明滴瓶给带柄烧杯加液，靠近后再开启泵阀，不允许在移动途中加液。",
        [_e("dropper_bottle_125ml", "transfer_liquid", "handled_beaker_250ml")],
    ),
    (
        "clean_low_beaker",
        "清洗低型烧杯：先倒掉残液，再加入清洗液，保持杯口安全，最后倒出清洗液并停止。",
        [_e("low_form_beaker_250ml", "clean_container recipe")],
    ),
    (
        "clean_handled_beaker",
        "请完整清洗带柄烧杯，优先考虑把手抓取，执行过程中不要让带硅胶塞试管参与。",
        [_e("handled_beaker_250ml", "clean_container recipe")],
    ),
    (
        "clean_vial",
        "对棕色样品瓶执行清洗流程，先倒掉内部残留，再加入清洗液，最后倒出并回到安全姿态。",
        [_e("amber_sample_vial_50ml", "clean_container recipe")],
    ),
    (
        "twist_vial_cap",
        "把棕色样品瓶的螺口盖拧开，角度约九十度，限制扭矩，如果姿态异常就停止。",
        [_e("amber_sample_vial_50ml", "twist_control")],
    ),
    (
        "photo_transfer_pour",
        "先用相机拍照，然后把带硅胶塞试管放到橙色试管架；接着把透明滴瓶的液体倒入低型烧杯；"
        "最后不要移动底盘。",
        [
            _e("camera", "observe"),
            _e("test_tube_15x150_silicone_stopper", "move_object", "centrifuge_tube_rack_orange"),
            _e("dropper_bottle_125ml", "transfer_liquid", "low_form_beaker_250ml"),
        ],
    ),
    (
        "transfer_clean_pour",
        "先把棕色样品瓶放到橙色试管架上暂存；然后清洗低型烧杯；最后把透明滴瓶中的液体倒入带柄烧杯。",
        [
            _e("amber_sample_vial_50ml", "move_object", "centrifuge_tube_rack_orange"),
            _e("low_form_beaker_250ml", "clean_container recipe"),
            _e("dropper_bottle_125ml", "transfer_liquid", "handled_beaker_250ml"),
        ],
    ),
    (
        "clean_dispense_transfer",
        "先清洗带柄烧杯；接着用透明滴瓶向带柄烧杯加液；最后把棕色样品瓶放到橙色试管架上。",
        [
            _e("handled_beaker_250ml", "clean_container recipe"),
            _e("dropper_bottle_125ml", "transfer_liquid", "handled_beaker_250ml"),
            _e("amber_sample_vial_50ml", "move_object", "centrifuge_tube_rack_orange"),
        ],
    ),
    (
        "photo_pour_clean_transfer",
        "先用相机拍照记录；然后将棕色样品瓶中的液体倒入低型烧杯；接着清洗带柄烧杯；"
        "最后把带硅胶塞试管转移到橙色试管架。",
        [
            _e("camera", "observe"),
            _e("amber_sample_vial_50ml", "transfer_liquid", "low_form_beaker_250ml"),
            _e("handled_beaker_250ml", "clean_container recipe"),
            _e("test_tube_15x150_silicone_stopper", "move_object", "centrifuge_tube_rack_orange"),
        ],
    ),
    (
        "transfer_dispense_twist",
        "先把透明滴瓶放到低型烧杯附近；再用透明滴瓶向带硅胶塞试管加液；最后拧开棕色样品瓶的盖子。",
        [
            _e("dropper_bottle_125ml", "move_object", "low_form_beaker_250ml"),
            _e("dropper_bottle_125ml", "transfer_liquid", "test_tube_15x150_silicone_stopper"),
            _e("amber_sample_vial_50ml", "twist_control"),
        ],
    ),
    (
        "photo_clean_transfer",
        "先用相机拍照；然后清洗棕色样品瓶；接着把棕色样品瓶放到橙色试管架；最后不要触碰透明滴瓶。",
        [
            _e("camera", "observe"),
            _e("amber_sample_vial_50ml", "clean_container recipe"),
            _e("amber_sample_vial_50ml", "move_object", "centrifuge_tube_rack_orange"),
        ],
    ),
    (
        "stationary_slide_agv_pour_clean",
        "在不移动滑轨和移动底盘的前提下，先把低型烧杯里的液体倒入带柄烧杯；然后清洗低型烧杯。",
        [_e("low_form_beaker_250ml", "transfer_liquid", "handled_beaker_250ml"), _e("low_form_beaker_250ml", "clean_container recipe")],
    ),
    (
        "transfer_pour_dispense",
        "先把带硅胶塞试管放进橙色试管架；再把棕色样品瓶的试剂倒入带柄烧杯；最后用透明滴瓶给低型烧杯加液。",
        [
            _e("test_tube_15x150_silicone_stopper", "move_object", "centrifuge_tube_rack_orange"),
            _e("amber_sample_vial_50ml", "transfer_liquid", "handled_beaker_250ml"),
            _e("dropper_bottle_125ml", "transfer_liquid", "low_form_beaker_250ml"),
        ],
    ),
    (
        "photo_clean_pour",
        "先用相机拍照确认；然后将带柄烧杯清洗干净；接着把透明滴瓶里的液体倒到带柄烧杯；最后回撤所有动作。",
        [
            _e("camera", "observe"),
            _e("handled_beaker_250ml", "clean_container recipe"),
            _e("dropper_bottle_125ml", "transfer_liquid", "handled_beaker_250ml"),
        ],
    ),
    (
        "clean_then_transfer_test_tube",
        "请先清洗带硅胶塞试管；然后把它转移到橙色试管架；接着不要移动底盘，也不要移动滑轨。",
        [
            _e("test_tube_15x150_silicone_stopper", "clean_container recipe"),
            _e("test_tube_15x150_silicone_stopper", "move_object", "centrifuge_tube_rack_orange"),
        ],
    ),
    (
        "twist_pour_clean_vial",
        "先把棕色样品瓶的盖子拧开；然后把棕色样品瓶里的液体倒入低型烧杯；最后清洗棕色样品瓶。",
        [
            _e("amber_sample_vial_50ml", "twist_control"),
            _e("amber_sample_vial_50ml", "transfer_liquid", "low_form_beaker_250ml"),
            _e("amber_sample_vial_50ml", "clean_container recipe"),
        ],
    ),
    (
        "dispense_pour_clean_handled_beaker",
        "先用透明滴瓶向带柄烧杯加液；再将带柄烧杯中的液体倒入低型烧杯；最后清洗带柄烧杯。",
        [
            _e("dropper_bottle_125ml", "transfer_liquid", "handled_beaker_250ml"),
            _e("handled_beaker_250ml", "transfer_liquid", "low_form_beaker_250ml"),
            _e("handled_beaker_250ml", "clean_container recipe"),
        ],
    ),
    (
        "photo_two_transfers_clean",
        "用相机拍照后，先把棕色样品瓶放到橙色试管架；再把带硅胶塞试管放到橙色试管架；最后清洗低型烧杯。",
        [
            _e("camera", "observe"),
            _e("amber_sample_vial_50ml", "move_object", "centrifuge_tube_rack_orange"),
            _e("test_tube_15x150_silicone_stopper", "move_object", "centrifuge_tube_rack_orange"),
            _e("low_form_beaker_250ml", "clean_container recipe"),
        ],
    ),
    (
        "transfer_pour_clean",
        "先把透明滴瓶放到带柄烧杯旁边；然后从透明滴瓶向带柄烧杯倒液；接着清洗低型烧杯。",
        [
            _e("dropper_bottle_125ml", "move_object", "handled_beaker_250ml"),
            _e("dropper_bottle_125ml", "transfer_liquid", "handled_beaker_250ml"),
            _e("low_form_beaker_250ml", "clean_container recipe"),
        ],
    ),
    (
        "photo_twist_pour_dispense",
        "请先用相机拍照；然后对棕色样品瓶拧盖；接着将棕色样品瓶的液体倒进带柄烧杯；"
        "最后用透明滴瓶给带硅胶塞试管加液。",
        [
            _e("camera", "observe"),
            _e("amber_sample_vial_50ml", "twist_control"),
            _e("amber_sample_vial_50ml", "transfer_liquid", "handled_beaker_250ml"),
            _e("dropper_bottle_125ml", "transfer_liquid", "test_tube_15x150_silicone_stopper"),
        ],
    ),
    (
        "two_cleans_then_pour",
        "先清洗低型烧杯；然后清洗带柄烧杯；接着把透明滴瓶中的液体倒到低型烧杯；最后不要碰橙色试管架。",
        [
            _e("low_form_beaker_250ml", "clean_container recipe"),
            _e("handled_beaker_250ml", "clean_container recipe"),
            _e("dropper_bottle_125ml", "transfer_liquid", "low_form_beaker_250ml"),
        ],
    ),
]


class UsageLanguageScenarioTest(unittest.TestCase):
    def test_long_usage_language_scenarios_require_llm(self):
        with patch.dict("os.environ", {}, clear=True):
            config = replace(AgentConfig.from_env(dry_run=True), deepseek_api_key=None)
        for name, instruction, expected in SCENARIOS:
            with self.subTest(name=name):
                result = RobotAgent(config).run(instruction)
                calls = [] if not result.plan else result.plan.get("calls", [])
                self.assertFalse(result.ok)
                self.assertEqual(calls, [])
                self.assertIn("LLM planner unavailable", result.plan["unmapped_requests"][0]["reason"])
                self.assertEqual(result.executed, [])


if __name__ == "__main__":
    unittest.main()
