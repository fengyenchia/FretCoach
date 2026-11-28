# FretCoach：吉他和弦指法即時矯正系統

政大 115-1 人機互動（HCI）期末專題。

FretCoach 用一台 webcam 拍攝吉他的琴頸與練習者的按弦手，並在畫面上提示要調整的手指、弦與格。Windows 桌面版與網頁版都能練習〈小手拉大手〉的副歌、整首和單一和弦。

| 功能 | 做法 |
| --- | --- |
| 手部追蹤 | MediaPipe Hand Landmarker（21 個關節點） |
| 指板定位 | 四點校正與透視轉換，琴格位置依十二平均律計算 |
| 判斷與回饋 | 兩版共用 Python 模組判斷弦格、平滑指尖座標，以及確認要不要顯示紅叉。 |
| 練習節奏 | 手動換和弦或自動跟拍，搭配指法圖、刷法提示與節拍聲。 |

## 在 Windows 啟動

第一次使用，先設定 Python 環境並下載模型。[Windows 安裝指南](demo/README.md#windows-安裝)

### 啟動程式

從專案根目錄開啟 PowerShell，執行：

```powershell
.\demo\.venv\Scripts\python.exe .\demo\webcam_demo.py
```

啟動後，點右上角顯示的目前模式名稱即可切換練法。

- **曲目範圍**：預設開啟副歌。手動練習和慢速跟拍都可以在畫面上方點 **副歌／整首** 切換。
- **快捷鍵**：開啟後先按 `C` 校正，`M` 切換鏡像，`Esc` 離開。各練習模式的快捷鍵提示都在上方資訊帶的右下方。
- **節拍聲**：手動練習和慢速跟拍都可加上 `--mute` 關閉節拍聲。
- **指位**：各模式的目前和弦在左上，指位回饋在左下。每根手指停穩且連續 3 幀判錯才會顯示紅叉。單一和弦測試的下方中央會顯示完整的逐指弦格。
- **其他設定**可查閱 [命令列參數與用法](demo/README.md#命令列參數與用法)。

---

## 網頁版

- **操作**：在電腦瀏覽器按「開啟攝影機」並允許存取，再按「校正指板」，依序點第 6、1 弦與琴枕的交點，以及第 6、1 弦與第 5 格品絲的交點。用右上角選單切換練法。
- **相機**：手部辨識、琴頸追蹤和指位回饋都在瀏覽器執行。網頁在開啟攝影機時載入 Pyodide 以執行共用規則，相機影像留在裝置上。

### 本機啟動

在包含 `demo` 和 `web` 的專案根目錄開啟 PowerShell，依序執行下列兩行。建置時會下載缺少的辨識套件、模型和 Pyodide。

```powershell
node .\web\build.mjs
.\demo\.venv\Scripts\python.exe -c "import mimetypes, runpy; mimetypes.init(); mimetypes.add_type('text/javascript', '.mjs'); runpy.run_module('http.server', run_name='__main__')" 4173 --bind localhost --directory .\web\dist
```

- 看到 `Serving HTTP` 後，開啟 [本機網頁](http://localhost:4173)。
- 使用時保持 PowerShell 開啟。結束時按 `Ctrl+C`。
- 若手部辨識或指位判定載入失敗，先確認建置有成功，再用上方指令重啟伺服器並重新整理網頁。指令會以 JavaScript 類型提供 `.mjs`，供 MediaPipe 與 Pyodide 載入。

### 部署到 Vercel

1. 將這一版原始碼和根目錄的 `vercel.json` 提交並推送到 GitHub。網頁建置需要同一份 repo 裡的 `web/` 和 `demo/`。本機的 `web/dist/`、`web/vendor/`、`demo/.venv/` 和 `demo/models/` 都可重新產生，Git 會忽略這些目錄。
2. 登入 Vercel，選 **Add New → Project**，匯入你的 FretCoach GitHub repo。**Root Directory 選專案根目錄 `.`**，讓建置可以讀取 `web/` 和 `demo/`。
3. 確認下列設定後按 **Deploy**。已提交的 `vercel.json` 會設定框架、建置指令和輸出目錄。首次建置會下載模型和執行環境。

| Vercel 欄位 | 設定 |
| --- | --- |
| Framework Preset | `Other` |
| Root Directory | `.` |
| Build Command | `node web/build.mjs` |
| Output Directory | `web/dist` |
| Install Command | 空白 |
| Environment Variables | 空白 |

部署顯示 **Ready** 後開啟 HTTPS 網址，允許攝影機，完成四點校正，再用「單獨練 D」確認指位回饋。後續推送到 Vercel 設定的 **Production Branch**，會觸發新的正式建置。[Vercel GitHub 部署說明](https://vercel.com/docs/git/vercel-for-github) · [Vercel 建置設定](https://vercel.com/docs/builds/configure-a-build)

## 共用資料與專案文件

| 要修改的內容 | 檔案與更新方式 |
| --- | --- |
| 弦格判斷、平均幀數、停穩時間與紅叉條件 | [共用 Python 模組](demo/finger_judgment.py)。桌面版直接讀取，網頁會在建置時複製，部署後套用。 |
| 曲譜與練習順序 | [曲譜 JSON](demo/scores/xiao-shou-la-da-shou.json)。桌面版讀取原檔，網頁在建置時複製。 |
| Vercel 建置入口 | [部署設定](vercel.json) 與 [網頁建置程式](web/build.mjs)。 |

- [Windows 使用與校正指南](demo/README.md)
- [HCI 互動設計規則](demo/README.md#hci-互動設計規則)
- [專案提案與實作摘要](FretCoach_Proposal.docx)
