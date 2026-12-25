# SPDX-License-Identifier: GPL-3.0-or-later
"""Fabric presets for both solvers, and a guess of the fabric from material names.

Pure Python: this module never imports ``bpy``. How the numbers were obtained is
described in ``docs/materials.md``; ``tests/calibrate_materials.py`` measures them.
"""

import re
import unicodedata
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Material:
    """One fabric.

    ``density`` is in kg/m^2. ``thickness`` (m) is the thickness of the finished garment,
    lining and hems included, not of the bare weave.
    ``blender`` maps ``bpy.types.ClothSettings`` attributes to values and ``zozo`` maps
    parameter names of a solver triangle object to values.
    """

    key: str
    label: str
    density: float
    thickness: float
    blender: dict = field(default_factory=dict)
    zozo: dict = field(default_factory=dict)


def _blender(mass, stretch, bend, damping, air=1.0):
    return {
        "bending_model": "ANGULAR",
        "mass": mass,
        "tension_stiffness": stretch,
        "compression_stiffness": stretch,
        "shear_stiffness": stretch,
        "bending_stiffness": bend,
        "tension_damping": damping,
        "compression_damping": damping,
        "shear_damping": damping,
        "bending_damping": 0.5,
        "air_damping": air,
    }


def _zozo(density, young, bend, bend_damping, stretch_damping, friction):
    return {
        "density": density,
        "young-mod": young,
        "bend": bend,
        "bend-rest-from-geometry": 1,
        "bending-damping": bend_damping,
        "deformation-damping": stretch_damping,
        "friction": friction,
        "contact-gap": 5e-4,
    }


_ALL = (
    Material("default", "Default", 0.30, 0.0020,
             _blender(0.30, 7.5, 15.0, 5.0),
             _zozo(0.30, 1500.0, 50.0, 0.01, 0.0, 0.20)),
    Material("silk", "Silk", 0.15, 0.0010,
             _blender(0.15, 5.0, 0.15, 0.0),
             _zozo(0.15, 1800.0, 1.0, 0.01, 0.06, 0.15)),
    Material("cotton", "Cotton", 0.20, 0.0020,
             _blender(0.30, 15.0, 8.0, 5.0),
             _zozo(0.20, 3000.0, 27.0, 0.01, 0.015, 0.30)),
    Material("denim", "Denim", 0.40, 0.0025,
             _blender(1.0, 40.0, 200.0, 25.0),
             _zozo(0.40, 2400.0, 240.0, 0.01, 0.0, 0.40)),
    Material("leather", "Leather", 0.60, 0.0030,
             _blender(0.40, 80.0, 150.0, 25.0),
             _zozo(0.60, 7000.0, 360.0, 0.01, 0.001, 0.40)),
    Material("rubber", "Rubber", 0.60, 0.0020,
             _blender(3.0, 15.0, 60.0, 25.0),
             _zozo(0.60, 280.0, 24.0, 0.01, 0.0, 0.60)),
    Material("wool_coat", "Wool coat", 0.45, 0.0040,
             _blender(0.50, 25.0, 50.0, 15.0),
             _zozo(0.45, 3000.0, 75.0, 0.01, 0.003, 0.35)),
    Material("chiffon", "Chiffon", 0.10, 0.0008,
             _blender(0.10, 5.0, 0.02, 0.0, air=2.0),
             _zozo(0.10, 3000.0, 1.0, 0.01, 0.06, 0.15)),
)

PRESETS = {material.key: material for material in _ALL}

LAYERINGS = ("soft", "standard", "layered")

# (thickness factor, bending factor) per layering. The same bending factor is used on both
# sides, because equal ratios keep the two solvers alike.
_LAYERING = {"soft": (0.6, 0.4), "standard": (1.0, 1.0), "layered": (1.5, 2.5)}

# Silk and chiffon have to stay limp, and at 2.5 leather stands out like a board.
_LAYERED = {"silk": (1.25, 2.0), "chiffon": (1.25, 2.0), "leather": (1.5, 1.6)}
_MAX_THICKNESS = 0.005


def resolve(key, layering="standard"):
    """Return the preset ``key`` adjusted to ``layering``; the preset itself is not changed.

    ``"standard"`` is the preset as measured. ``"layered"`` is thicker and holds its folds,
    ``"soft"`` is thinner and limper. An unknown key gives the default fabric.
    """
    if layering not in _LAYERING:
        raise ValueError(f"layering must be one of {LAYERINGS}, not {layering!r}")
    material = PRESETS.get(key, PRESETS["default"])
    thicker, stiffer = _LAYERING[layering]
    if layering == "layered":
        thicker, stiffer = _LAYERED.get(material.key, (thicker, stiffer))
    blender, zozo = dict(material.blender), dict(material.zozo)
    blender["bending_stiffness"] = round(blender["bending_stiffness"] * stiffer, 4)
    zozo["bend"] = round(zozo["bend"] * stiffer, 4)
    thickness = round(min(material.thickness * thicker, _MAX_THICKNESS), 5)
    return replace(material, thickness=thickness, blender=blender, zozo=zozo)


# --- Guessing -----------------------------------------------------------------------
#
# Fabric words say what something is made of. Garment words only hint at it and are used
# when no name contains a fabric word, so "leather_coat" is leather. "Skirt", "cape" and
# other garments that come in every fabric are deliberately absent.

_FABRIC = {
    "silk": "silk satin シルク サテン 絹 丝绸 絲綢 真丝 真絲 蚕丝 蠶絲 綢緞 绸缎 緞面 缎面",
    "cotton": "cotton linen コットン リネン 木綿 綿 棉 亞麻 亚麻 純棉",
    "denim": "denim jean jeans デニム ジーンズ ジーパン 牛仔 丹寧 丹宁",
    "leather": "leather suede レザー スエード エナメル 革 皮 漆皮 麂皮",
    "rubber": "rubber latex neoprene vinyl ゴム ラテックス ラバー 橡膠 橡胶 乳膠 乳胶",
    "wool_coat": "wool woolen woollen tweed cashmere ウール ツイード カシミヤ カシミア 羊毛 毛呢 呢絨 呢绒",
    "chiffon": "chiffon tulle organza lace sheer シフォン チュール オーガンジー レース "
               "薄紗 薄纱 雪紡 雪纺 輕紗 轻纱 頭紗 头纱 紗裙 纱裙 蕾絲 蕾丝 歐根紗 欧根纱",
}

_GARMENT = {
    "wool_coat": "coat overcoat topcoat trenchcoat greatcoat longcoat peacoat コート 大衣 風衣 风衣",
    "chiffon": "veil ヴェール ベール",
}

# Removed before matching: they contain a fabric word but mean something else.
_NOT_FABRIC = (
    "皮膚 皮肤 皮下 表皮 真皮層 真皮层 頭皮 头皮 眼皮 嘴皮 唇皮 肚皮 臉皮 脸皮 毛皮 樹皮 树皮 鐵皮 铁皮 草皮 "
    "調皮 调皮 俏皮 頑皮 顽皮 皮卡 革命 改革 変革 變革 变革 沿革 海綿 海绵 海棉 石綿 石棉 棉花糖 綿菓子 綿飴 "
    "シルクハット シルクロード シルクスクリーン ペチコート テニスコート コートジボワール クリアコート "
    "消しゴム 輪ゴム ゴムボール レースカー レースゲーム レースクイーン オベール 牛仔帽 真絲襪"
).split()
_NOT_FABRIC_ASCII = re.compile(r"\b(?:clear|top|under|base|spray|petti)[ _-]?coat(?:ing)?\b|\bsilk ?(?:screen|worm)\b|\blace ?up\b")

# Long unmistakable words are also found inside a run-together name ("blackleather01").
_INSIDE = ("leather", "denim", "chiffon", "rubber", "cotton", "cashmere", "organza", "tweed", "neoprene")


def _split(words):
    """Separate a word list into ASCII words and words of scripts without spaces."""
    words = words.split()
    return [w for w in words if w.isascii()], [w for w in words if not w.isascii()]


_FABRIC_WORDS = {key: _split(words) for key, words in _FABRIC.items()}
_GARMENT_WORDS = {key: _split(words) for key, words in _GARMENT.items()}


def _normalise(name):
    """Drop folders and the extension, split camelCase and digits, lower the case."""
    name = unicodedata.normalize("NFKC", str(name))
    name = re.split(r"[\\/]", name)[-1]
    name = re.sub(r"\.(?:png|jpe?g|tga|bmp|dds|tiff?|psd|webp|exr|sph|spa)$", "", name, flags=re.I)
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower()
    name = re.sub(r"[_\W\d]+", " ", name)
    name = _NOT_FABRIC_ASCII.sub(" ", name)
    for word in _NOT_FABRIC:
        name = name.replace(word, " ")
    return name


def _find(name, table):
    """Return the key whose word appears first in an already normalised name."""
    best = None
    for key, (ascii_words, other_words) in table.items():
        spots = [m.start() for w in ascii_words for m in re.finditer(rf"\b{w}\b", name)]
        spots += [name.find(w) for w in ascii_words if w in _INSIDE and w in name]
        spots += [name.find(w) for w in other_words if w in name]
        if spots and (best is None or min(spots) < best[0]):
            best = (min(spots), key)
    return best and best[1]


def guess(names):
    """Guess the preset key from material and texture names (Chinese, Japanese, English).

    Rules, in order:

    1. A fabric word beats a garment word: "leather coat" is leather, a plain "coat" is
       ``wool_coat``. Garments without a typical fabric (skirt, cape, dress) say nothing.
    2. Within one name the first fabric word counts.
    3. Every name has one vote. The most votes win; on a tie the earliest name wins.
    4. Garment words are only looked at when no name contains a fabric word.
    5. Nothing recognised: ``"default"``.
    """
    if isinstance(names, str):
        names = [names]
    cleaned = [_normalise(name) for name in names or () if name]
    for table in (_FABRIC_WORDS, _GARMENT_WORDS):
        votes = {}
        for name in cleaned:
            key = _find(name, table)
            if key:
                votes[key] = votes.get(key, 0) + 1
        if votes:
            return max(votes, key=votes.get)
    return "default"
