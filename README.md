# FretCoach：吉他和弦指法即時矯正系統

政大 115-1 人機互動（HCI）期末專題。

FretCoach 用一台 webcam 拍攝吉他初學者的按弦手，即時指出手指該移到哪裡。目前可以手動或跟著慢速節拍練習〈小手拉大手〉副歌。

| 功能 | 做法 |
| --- | --- |
| 手部追蹤 | MediaPipe Hand Landmarker（21 個關節點） |
| 指板定位 | 四點校正與透視轉換，琴格位置依十二平均律計算 |
| 判斷與回饋 | 多畫面平均，手指停穩後再判斷。指尖補償可另外開啟測試。 |

## 在 Windows 啟動

第一次使用，先依 [Windows 安裝指南](demo/README.md#windows-安裝) 設定 Python 環境及下載模型。

### 常用範例

從專案根目錄開啟 PowerShell，複製表格中的一條完整指令執行。

| 想做什麼 | 怎麼換和弦 | 完整 PowerShell 指令 |
| --- | --- | --- |
| 入門下刷，慢慢練（預設） | 按空白鍵換 | `.\demo\.venv\Scripts\python.exe .\demo\webcam_demo.py` |
| 入門下刷，跟著節拍彈副歌 | 自動換 | `.\demo\.venv\Scripts\python.exe .\demo\webcam_demo.py --mode slow` |
| 正式上下刷，逐個和弦練 | 按空白鍵換 | `.\demo\.venv\Scripts\python.exe .\demo\webcam_demo.py --mode manual --strum standard` |
| **正式上下刷，連續彈一遍副歌（60 BPM）** | **自動換** | `.\demo\.venv\Scripts\python.exe .\demo\webcam_demo.py --mode slow --strum standard --bpm 60` |
| 用古典吉他靜音跟拍（60 BPM） | 自動換 | `.\demo\.venv\Scripts\python.exe .\demo\webcam_demo.py --guitar classical --mode slow --bpm 60 --mute` |
| 單獨練 D | 用上排數字鍵選和弦 | `.\demo\.venv\Scripts\python.exe .\demo\webcam_demo.py --chord D` |
| 比較 Am 原始指尖和補償點 | 從 Am 開始 | `.\demo\.venv\Scripts\python.exe .\demo\webcam_demo.py --chord Am --show-points --k 0.4` |
| 試調 Am 的換指反應和錯誤提示 | 從 Am 開始 | `.\demo\.venv\Scripts\python.exe .\demo\webcam_demo.py --chord Am --window 6 --dwell 0.8` |

開啟後先按 `C` 校正，`M` 切換鏡像，`Esc` 離開。快捷鍵顯示在上方。兩種副歌模式都可加上 `--mute` 關閉節拍聲。練副歌時，下方只顯示一條指位回饋、目前這句歌詞和右下角的刷弦標籤。要看完整的逐指弦格，請用單一和弦測試。預設值、完整參數及更多指令請見 [命令列參數與用法](demo/README.md#命令列參數與用法)。

## 專題資料

- [專題 proposal](FretCoach_Proposal.docx)
