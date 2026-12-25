# SPDX-License-Identifier: GPL-3.0-or-later
"""Interface translations. English strings are the keys."""

import re

import bpy

# Blender already translates words such as "Soft"; this context keeps ours apart.
CONTEXT = "HybridCloth"

ZH_HANT = {
    # panel
    "Hybrid Cloth (Beta)": "Hybrid Cloth 混合布料（測試版）",
    "1. Select the character": "1. 選取角色",
    "2. Choose the fabric": "2. 選布料材質",
    "3. Start": "3. 開始",
    "%d faces": "%d 面",
    "Advanced": "進階",
    "Passed the quality check": "品質檢查通過",
    "Did not pass the quality check": "品質檢查沒過",
    "Problem score: %.4g → %.4g": "問題分數：%.4g → %.4g",
    "ZOZO solver not set: Blender Cloth does all the work": "沒設定 ZOZO 解算器：全部用 Blender 內建布料計算",
    "ZOZO solver not set: Start will report an error": "沒設定 ZOZO 解算器：按「開始」會出現錯誤",
    "Original motion": "原本的動作",
    "Blender Cloth": "Blender 布料",
    "ZOZO solver": "ZOZO 解算器",
    "skirt": "裙子",
    "coat": "外套",
    "generic": "布料",
    # fabrics
    "Default": "預設",
    "Silk": "絲綢",
    "Cotton": "棉布",
    "Denim": "牛仔布",
    "Leather": "皮革",
    "Rubber": "橡膠",
    "Chiffon": "雪紡",
    "Wool coat": "毛呢大衣",
    # operators
    "Detect Clothing": "偵測衣服",
    "Find skirts, coats and similar cloth on the selected character": "在選取的角色身上找出裙子、外套之類的布料",
    "Select a character mesh or its armature": "請先選取角色的網格或骨架",
    "No clothing found. Select its faces in Edit Mode, then press Use Selected Faces under Advanced":
        "找不到衣服。請在編輯模式選取衣服的面，再按進階裡的「使用選取的面」",
    "Use Selected Faces": "使用選取的面",
    "Add the faces selected in Edit Mode as a garment. With none selected, the whole mesh is used":
        "把編輯模式中選取的面當成衣服；沒有選取時使用整個網格",
    "Start": "開始",
    "Simulate the ticked clothing and put the result on the character": "計算打勾的衣服，並把結果套到角色身上",
    "Detect the clothing first and tick at least one garment": "請先偵測衣服，並至少勾選一件",
    "The mesh changed after detection. Run Detect again": "偵測之後網格改過了，請重新偵測",
    "Cancel": "取消",
    "Stop the running simulation": "停止目前的計算",
    "Remove Result": "移除結果",
    "Take the simulated cloth off and return to the original motion": "拿掉計算好的布料，回到原本的動作",
    "Apply Anyway": "仍要套用",
    "Use the result although it did not pass the quality check": "品質檢查沒過也套用這次的結果",
    "Test Solver": "測試解算器",
    "Check that the solver folder works and which devices it can use": "檢查解算器資料夾能不能用、支援哪些裝置",
    "Choose the solver folder first": "請先選擇解算器資料夾",
    "Hybrid Cloth finished": "混合布料計算完成",
    "Hybrid Cloth cancelled": "混合布料已取消",
    "The result did not pass the quality check and was not applied": "結果沒通過品質檢查，因此沒有套用",
    "The original motion has no clipping to fix": "原本的動作沒有需要處理的穿模",
    # settings
    "Simulate": "計算",
    "Simulate this garment": "計算這件衣服",
    "Fabric": "布料材質",
    "Fabric preset; Detect fills in a guess": "布料材質預設；偵測時會自動猜一個",
    "Layering": "堆疊感",
    "How much body folds and stacked layers have": "皺褶與多層布料的厚實程度",
    "Soft": "柔軟",
    "Thinner and limper, folds lie flat": "較薄較軟，皺褶會貼平",
    "Standard": "標準",
    "The fabric as it is": "照布料材質原本的樣子",
    "Thick Layers": "厚實堆疊",
    "Thicker and firmer, folds stay apart. Slower": "較厚較挺，皺褶不會塌在一起，也比較慢",
    "Real Thickness": "實體厚度",
    "Add a Solidify modifier to the garment, using the fabric's thickness": "依布料材質的厚度，替衣服加上實體化修改器",
    "Solver": "解算器",
    "Automatic": "自動",
    "Blender Cloth and ZOZO, whichever does better in each range": "Blender 布料和 ZOZO 都用，每段取較好的",
    "Blender Cloth only": "只用 Blender 布料",
    "Needs no extra download": "不必另外下載東西",
    "ZOZO only": "只用 ZOZO",
    "Simulate every problem range with ZOZO's Contact Solver": "有問題的區段都用 ZOZO's Contact Solver 計算",
    "Priority": "優先順序",
    "How Automatic uses the two solvers": "「自動」怎麼運用兩個解算器",
    "Quality First": "品質優先",
    "Solve problem ranges with both and keep the better one": "有問題的區段兩邊都算，留較好的",
    "Fast": "速度優先",
    "Use the second solver only where the first one falls short": "第一個解算器沒算好的地方才用第二個",
    "Whole Scene Range": "整個場景範圍",
    "Use the scene's start and end frames": "使用場景的起始與結束影格",
    "Quality": "品質",
    "Draft": "草稿",
    "Fast preview": "快速預覽",
    "Normal": "一般",
    "Good for most characters": "適合大部分角色",
    "High": "高",
    "More steps and a denser cloth mesh, slower": "步數較多、布料網格較密，也比較慢",
    "Body": "身體",
    "Extra collision mesh. Leave empty to use every mesh on the same armature":
        "額外的碰撞網格。留空就使用同一副骨架上的所有網格",
    "Pin Group": "固定群組",
    "Optional vertex group that keeps following the original motion": "可不填；群組裡的頂點會繼續跟著原本的動作",
    "ZOZO Solver Folder": "ZOZO 解算器資料夾",
    "Folder of an unpacked ZOZO's Contact Solver release. Optional":
        "ZOZO's Contact Solver 解壓縮後的資料夾，可不填",
    "ZOZO Device": "ZOZO 計算裝置",
    "Best device the solver reports": "使用解算器回報的最佳裝置",
    "Slow": "較慢",
    "Optional: works without it, using Blender Cloth": "可不填：沒有它也能用 Blender 布料計算",
    # progress
    "Checking the ZOZO solver": "檢查 ZOZO 解算器",
    "Reading the animation": "讀取動畫（這段時間畫面會停住）",
    "Looking for problem ranges": "找出會穿模的區段",
    "Solving with ZOZO": "ZOZO 計算中",
    "Solving with Blender Cloth": "Blender 布料計算中",
    "Checking the result": "檢查結果",
    "Applying the result": "套用結果",
    "Stopping": "正在停止",
    "Done": "完成",
}

# Messages with numbers in them. They are stored in English and translated when drawn.
_N = r"([-\d.]+)"
MESSAGES_ZH_HANT = [(re.compile(pattern), text) for pattern, text in (
    (r"No simulated frame is better than the original motion, there is nothing to apply\.",
     r"沒有任何一格算得比原動作好，不需要套用。"),
    (r"Short ranges did not pass the check, so the whole clip was simulated",
     r"只算有問題的區段沒通過檢查，所以改成整段都模擬"),
    (r"The original motion has very little clipping and no simulation was better, so it was kept",
     r"原動作本來就幾乎不穿模，模擬也沒有更好，所以保留原動作"),
    (rf"Some cloth is pulled into spikes, an edge grew by {_N} cm\.",
     r"有布料被拉成尖刺，單邊伸長 \1 公分。"),
    (rf"Body intersections {_N} to {_N} per frame, cloth against itself {_N} to {_N}\.",
     r"平均每格的布料穿進身體：\1 → \2 處；布料互穿：\3 → \4 處。"),
    (rf"Intersections increased from {_N} to {_N} per frame\.", r"平均每格穿模變多：\1 → \2 處。"),
    (rf"The worst frame got worse: {_N} body intersections at frame {_N}, the original peak was {_N}\.",
     r"最嚴重的一格更糟：第 \2 格有 \1 處穿模，原本最多 \3 處。"),
    (rf"The cloth cuts through itself more often: {_N} before, {_N} after\.",
     r"布料互穿變多：\1 → \2 處。"),
    (rf"The cloth is stretched to {_N} times its rest length\.", r"布料被拉長到原本的 \1 倍。"),
    (rf"The cloth moved {_N} cm away from the original motion\.", r"布料偏離原本的動作 \1 公分。"),
    (rf"The cloth shakes by {_N} mm, the original by {_N} mm\.", r"布料抖動 \1 公釐，原本是 \2 公釐。"),
    (rf"The cloth jumps at frame ([\d., ]+?) \({_N} cm in one frame\)\.",
     r"布料在第 \1 格突然跳動（一格移動 \2 公分）。"),
    (r"hanging bone chains with cloth-like names", "名稱像布料的懸垂骨頭"),
    (r"hanging bone chains", "懸垂的骨頭"),
    (r"bones driven by rigid bodies", "由剛體物理帶動的骨頭"),
    (r"; wraps around the hips", "，圍在腰臀周圍"),
    (r"; long part hanging from the torso", "，從軀幹垂下的長片"),
    (r"; hanging part, pinned at one end", "，一端固定的懸垂部分"),
    (rf"\({_N} bones, {_N} faces\)", r"（\1 根骨頭、\2 面）"),
    (r"the object already has a Cloth modifier", "物件已經有布料修改器"),
    (r"cloth-like material names: ", "材質名稱像布料："),
    (r"Chosen by hand", "手動選取"),
    (r"Blender Cloth only: ZOZO solver folder is not set", r"沒設定 ZOZO 解算器，只用 Blender 布料計算"),
    (r"Blender Cloth only: ", r"只用 Blender 布料計算："),
    (rf"ZOZO could not finish {_N} range\(s\); Blender Cloth took over\.",
     r"ZOZO 有 \1 段算不出來，改由 Blender 布料接手。"),
    (rf"ZOZO could not finish {_N} range\(s\)\. Automatic would hand them to Blender Cloth\.",
     r"ZOZO 有 \1 段算不出來。改選「自動」就會交給 Blender 布料。"),
    (rf"Blender Cloth could not finish {_N} range\(s\)", r"Blender 布料有 \1 段算不出來"),
)]


def message(text):
    """Translate a stored report line for the current interface language."""
    view = bpy.context.preferences.view
    if bpy.app.translations.locale == "zh_HANT" and view.use_translate_interface:
        for pattern, replacement in MESSAGES_ZH_HANT:
            text = pattern.sub(replacement, text)
    return text


def _table():
    entries = {}
    for text, translated in ZH_HANT.items():
        for context in ("*", "Operator", CONTEXT):
            entries[(context, text)] = translated
    return {"zh_HANT": entries}


def register():
    bpy.app.translations.register(__package__, _table())


def unregister():
    bpy.app.translations.unregister(__package__)
