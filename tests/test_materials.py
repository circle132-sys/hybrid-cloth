# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the fabric presets. Run with any Python 3.11+: ``python test_materials.py``."""

import importlib.util
import json
import math
import os
import sys
import unicodedata
import unittest

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hybrid_cloth", "materials.py")
_SPEC = importlib.util.spec_from_file_location("hc_materials", _PATH)
materials = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = materials
_SPEC.loader.exec_module(materials)
guess = materials.guess

KEYS = {"default", "silk", "cotton", "denim", "leather", "rubber", "wool_coat", "chiffon"}


class Presets(unittest.TestCase):
    def test_all_materials_exist(self):
        self.assertEqual(set(materials.PRESETS), KEYS)
        for key, material in materials.PRESETS.items():
            self.assertEqual(material.key, key)
            self.assertTrue(material.label.isascii())

    def test_both_sides_have_the_same_parameters(self):
        for side in ("blender", "zozo"):
            reference = set(getattr(materials.PRESETS["default"], side))
            for material in materials.PRESETS.values():
                self.assertEqual(set(getattr(material, side)), reference)

    def test_values_are_plain_and_in_range(self):
        for material in materials.PRESETS.values():
            json.dumps(material.zozo)
            json.dumps(material.blender)
            for value in (*material.blender.values(), *material.zozo.values()):
                if not isinstance(value, str):
                    self.assertTrue(math.isfinite(value) and value >= 0)
            self.assertLessEqual(material.blender["tension_damping"], 50)
            self.assertLessEqual(material.blender["air_damping"], 10)
            self.assertGreater(material.density, 0)
            self.assertLess(material.thickness, 0.01)

    def test_risky_solver_parameters_stay_out(self):
        for material in materials.PRESETS.values():
            self.assertFalse({"strain-limit", "allow-rest-proximity"} & set(material.zozo))

    def test_default_keeps_the_proven_solver_values(self):
        zozo = materials.PRESETS["default"].zozo
        self.assertEqual(
            (zozo["young-mod"], zozo["density"], zozo["bend"], zozo["bending-damping"], zozo["friction"]),
            (1500, 0.3, 50, 0.01, 0.2),
        )


class Layering(unittest.TestCase):
    def test_standard_is_the_preset(self):
        for key, preset in materials.PRESETS.items():
            self.assertEqual(materials.resolve(key), preset)

    def test_order_and_limits(self):
        for key in KEYS:
            soft, standard, layered = (materials.resolve(key, name) for name in materials.LAYERINGS)
            self.assertLess(soft.thickness, standard.thickness)
            self.assertLess(standard.thickness, layered.thickness)
            self.assertLessEqual(layered.thickness, 0.005)
            for side, name in (("blender", "bending_stiffness"), ("zozo", "bend")):
                values = [getattr(m, side)[name] for m in (soft, standard, layered)]
                self.assertEqual(values, sorted(set(values)))

    def test_silk_and_chiffon_stay_limp(self):
        for key in ("silk", "chiffon"):
            layered = materials.resolve(key, "layered")
            self.assertLess(layered.blender["bending_stiffness"], 1)
            self.assertLess(layered.zozo["bend"], 5)
            self.assertLessEqual(layered.thickness, 0.0015)

    def test_layered_cloth_is_stiff_enough(self):
        for key in ("default", "cotton", "denim", "leather", "wool_coat"):
            self.assertGreaterEqual(materials.resolve(key, "layered").blender["bending_stiffness"], 5)

    def test_presets_are_not_changed(self):
        before = dict(materials.PRESETS["cotton"].zozo)
        materials.resolve("cotton", "layered").zozo["bend"] = 1e9
        self.assertEqual(materials.PRESETS["cotton"].zozo, before)

    def test_bad_input(self):
        self.assertEqual(materials.resolve("no such fabric").key, "default")
        with self.assertRaises(ValueError):
            materials.resolve("cotton", "thick")


class Guess(unittest.TestCase):
    def check(self, key, *names):
        for name in names:
            with self.subTest(name=name):
                self.assertEqual(guess([name]), key)

    def test_english(self):
        self.check("silk", "Silk", "red_silk_01", "SatinRibbon", "textures/satin.png")
        self.check("cotton", "Cotton", "linen-shirt")
        self.check("denim", "Denim", "BlueJeans", "jean_short")
        self.check("leather", "Leather", "blackleather01", "LeatherSkirt", "suede")
        self.check("rubber", "rubber", "Latex_Suit")
        self.check("wool_coat", "Wool", "coat", "LongCoat", "trench_coat.tga", "Tweed")
        self.check("chiffon", "chiffon", "lace_trim", "tulle", "Veil")

    def test_japanese(self):
        self.check("silk", "シルク", "ｼﾙｸ", "絹の帯", "サテン")
        self.check("cotton", "コットン", "木綿")
        self.check("denim", "デニム", "デニムスカート", "ジーンズ")
        self.check("leather", "レザー", "革ベルト", "黒革", "皮", "レザースカート")
        self.check("rubber", "ゴム", "ラバースーツ")
        self.check("wool_coat", "コート", "コート裏", "ウール")
        self.check("chiffon", "シフォン", "レース", "チュール")
        self.check("denim", unicodedata.normalize("NFD", "デニム"))

    def test_chinese(self):
        self.check("silk", "絲綢", "丝绸裙")
        self.check("cotton", "棉", "純棉上衣")
        self.check("denim", "牛仔裙", "牛仔裤")
        self.check("leather", "皮革", "皮裙", "漆皮")
        self.check("rubber", "橡膠", "橡胶")
        self.check("wool_coat", "大衣", "羊毛", "风衣")
        self.check("chiffon", "薄紗", "薄纱", "雪紡", "蕾絲")

    def test_not_a_fabric(self):
        self.check("default", "スカート", "skirt", "Skirt_01", "裙子", "衣装", "服", "dress", "")

    def test_skin_is_not_leather(self):
        self.check("default", "skin", "Skin_Body", "スキン", "皮膚", "皮肤", "肌", "頭皮")

    def test_false_friends(self):
        self.check("default", "cape", "Cape_Outer", "ケープ", "escape", "clearcoat", "clear_coat", "Undercoat",
                   "petticoat", "coated", "coating", "シルクハット", "牛仔帽", "革命", "改革", "海綿", "necklace",
                   "placement", "shoelace", "レースクイーン", "bluejeanne", "Woolf", "千紗", "螺絲", "毛皮", "cotta")

    def test_folder_names_are_ignored(self):
        self.check("default", "D:\\leather\\skirt.png", "models/silk/tex_01.png")

    def test_conflicts(self):
        self.assertEqual(guess(["leather_coat"]), "leather")
        self.assertEqual(guess(["coat", "coat_inner", "denim"]), "denim")
        self.assertEqual(guess(["silk", "leather", "革"]), "leather")
        self.assertEqual(guess(["silk", "leather"]), "silk")
        self.assertEqual(guess(["leather", "silk"]), "leather")
        self.assertEqual(guess(["レザーとシルク"]), "leather")

    def test_odd_input(self):
        self.assertEqual(guess([]), "default")
        self.assertEqual(guess(None), "default")
        self.assertEqual(guess([None, "", "denim"]), "denim")
        self.assertEqual(guess("denim"), "denim")


if __name__ == "__main__":
    unittest.main()
