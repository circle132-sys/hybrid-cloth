# Hybrid Cloth 混合布料（測試版）

幫動畫角色的衣服收拾穿模的 Blender 擴充套件。它會自己找出裙子或外套，找出身體穿出來的那幾段，再用 Blender 內建的布料，或 [ZOZO's Contact Solver](https://github.com/st-tech/ppf-contact-solver) 重新計算。

[English](README.md) · 版本 0.1.0 · GPL-3.0-or-later

> 這是非官方專案，和 ZOZO, Inc.、st-tech、Blender 基金會都沒有關係。ZOZO 解算器可裝可不裝，**這裡也沒有附**。

![示範場景，上排是原本的動作，下排是處理後](docs/before-after.png)

*`tests/scene.py` 的示範場景：上排是原本的動作，下排是處理後。*

## 能幫你做什麼

很多角色套上現成的舞蹈或走路動作後，裙子只靠幾根骨頭帶動，腿一抬就穿出來。要自己算布料，得先選布的面、準備碰撞用的身體、調參數，遇到布被夾住的姿勢還要重來。Hybrid Cloth 把這些步驟自動化：

1. 找出角色身上的衣服和身體；
2. 猜一個布料材質，你可以改；
3. 標出需要計算的區段，沒問題的影格不動；
4. 兩種解算器都試，留下比較好的那個。通常整段會用同一種，只有混用明顯更好時才會混用；
5. 選「速度優先」時先用 Blender 布料，還沒算乾淨的區段才交給 ZOZO；
6. 跟原本的動作比較；
7. 結果存成 PC2 點快取；如果沒有比原本好，就先不套用。

原本的網格、權重和動畫都不會被改。

## 跟 ZOZO 官方外掛有什麼不同

ZOZO 的專案本來就有自己的 Blender 外掛，可以連接解算器、有材質預設，物件、固定點和各項參數也都能自己控制。想親手設定場景，或要用到解算器的完整功能，請用官方外掛。

Hybrid Cloth 的用途比較窄：專門處理「已經有動作的角色」身上的衣服，盡量少設定。多出來的是自動選布、兩種解算器擇優、算不出來時的接手，以及最後的檢查。不用裝官方外掛也能使用。

## 安裝

需要 Blender 5.0 以上。

1. 到[發行頁面](https://github.com/circle132-sys/hybrid-cloth/releases)下載 `hybrid_cloth-*.zip`，不用解壓縮。
2. 在 Blender 開啟「編輯 > 偏好設定 > 取得擴充功能」，從右上角的選單選「從磁碟安裝」。
3. 在 3D 視圖按 `N`，切到「Hybrid Cloth」分頁。

這樣就能用 Blender 布料計算了。

**想用 ZOZO 解算器的話：** 到 [ZOZO's Contact Solver 頁面](https://github.com/st-tech/ppf-contact-solver)下載並解壓縮，在「進階」（或外掛的偏好設定）填入「ZOZO 解算器資料夾」，再按「測試解算器」，會列出能用的裝置。硬體需求請看該專案的說明。

## 三步驟

1. 選取角色（網格或骨架都行），按**偵測衣服**，最像的那件會先打勾。
2. 看一下**布料材質**對不對：預設、絲綢、雪紡、棉布、牛仔布、皮革、橡膠、毛呢大衣。
   下面還有兩個選項可以不動：「堆疊感」（柔軟、標準、厚實堆疊）決定皺褶和多層布料有多厚實；勾選「實體厚度」會依材質厚度加上實體化修改器。
3. 按**開始**。

面板上會顯示進度，隨時可以按**取消**。解算時 Blender 還能操作，只有讀取動畫時畫面會停住一陣子。算完會顯示檢查結果，以及哪幾格用了哪種解算器。按**移除結果**就回到原本的動作。

如果沒抓到衣服，進編輯模式選取衣服的面，再按「進階」裡的「使用選取的面」。解算器、影格範圍、品質、額外的碰撞身體和固定群組也都在「進階」裡。

建議先把 .blend 存檔，快取會放在旁邊的 `hybrid_cloth_cache` 資料夾。

### 手邊沒有角色也能試

`tests/scene.py` 會產生一個穿裙子的膠囊人，動作共 120 格：

```
blender -b --factory-startup -P tests/scene.py -- --save demo.blend
```

### 命令列

```
blender -b file.blend -P hybrid_cloth/cli.py -- --object Character \
    --start 1 --end 120 --material auto --backend auto \
    --solver /path/to/solver --out result.blend
```

`--backend` 可填 `auto`、`blender`、`zozo`；`--layering` 可填 `soft`、`standard`、`layered`；加上 `--solidify` 就有實體厚度。`--out` 填 .blend 就會存檔，填資料夾則只留快取。結束碼：0 已套用、1 失敗、2 參數錯誤或找不到衣服、3 檢查沒過所以沒套用、4 指定用 ZOZO 但無法使用。其他選項請看 `--help`。

## 限制

- 目前是測試版，請先備份檔案。
- 適合裙子、外套這類衣物；緊身衣、頭髮、打結和撕裂不在處理範圍。
- 如果是身體自己把布壓死，例如手直接插進裙子，還是可能留下一點穿模。
- 面數多的衣服會先簡化再計算，最後轉回原本的網格，所以細小皺褶受原本網格影響。
- 之後改了動作或網格，就要重算一次。
- 檢查看的是數字，不是美感，算圖前請自己播一遍。

## 測試狀況

只在 **Windows 上的 Blender 5.3** 測過。5.0～5.2、Linux、macOS 用 Blender 布料理論上可行，但沒有實測。

示範場景，120 格：

| 解算器 | 時間 | 處理前問題分數 | 處理後問題分數 |
| --- | --- | --- | --- |
| 自動 | 28.6 秒 | 45.0 | 0.0 |
| 只用 Blender 布料 | 6.8 秒 | 45.0 | 0.0 |
| 只用 ZOZO | 21.7 秒 | 45.0 | 0.15 |

另外用幾個私人的 MMD 跳舞角色測過，各 150 格、自動模式。問題分數是平均每格有幾對三角形互相穿過（布穿身體＋布穿布）：

| 衣服 | 處理前 | 處理後 | 說明 |
| --- | --- | --- | --- |
| 長大衣 | 19.6 | 0.01 | 採用 ZOZO |
| 百褶裙 | 284 | 7.5 | 採用 Blender 布料 |
| 開衩長裙（AI 生成的模型） | 172 | 29.6 | 髖部還留有一些穿模 |
| 多層裙 | 0.5 | 0.5 | 原本就乾淨，所以不動 |

測試電腦：Ryzen 9 5900X、64 GB 記憶體、GeForce RTX 5060 Ti 16 GB。每段只跑一次，當時電腦還有別的工作。更多比較見 [docs/blender-vs-zozo.md](docs/blender-vs-zozo.md)（英文）。

## 開發

```
blender -b --factory-startup --python-exit-code 1 -P tests/test_addon.py
python build.py --blender /path/to/blender
```

## 授權與致謝

Hybrid Cloth 採用 [GPL-3.0-or-later](LICENSE)，作者 隔壁小王。

ZOZO's Contact Solver 是 st-tech 的獨立專案，採 Apache License 2.0。本套件只是把它當成另一支程式啟動，沒有散布它的任何內容，詳見 [NOTICE](NOTICE)。

本專案由 AI（Claude）協助開發。
