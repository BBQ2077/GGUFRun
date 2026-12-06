# GGUFRun — Windows 本機 LLM／生圖控制台

GGUFRun 使用 Python 標準庫的 Tkinter 管理 [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server`；另有 Image 控制窗管理 [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) `sd-server`，以及用瀏覽器操作的繁中生圖頁面。**此公開版只有程式碼，不含模型、LoRA、執行檔或 CUDA DLL。** 兩個服務預設只監聽本機 `127.0.0.1`。

## 共通準備

安裝 [Windows 版 Python 3](https://www.python.org/downloads/windows/)（須包含 Tkinter）；執行 `py -3 -m tkinter` 確認可以開視窗。`start-ui.bat` 使用 `py -3` 或 PATH 上的 `python`；主程式只用 Python 標準庫，不需 pip 安裝。以下路徑皆相對於 GGUFRun 專案根目錄，缺少的資料夾可自行建立。**只使用 LLM 不必下載 Image 的模型／runtime；只用 Image 也不必下載 LLM 的。**

## LLM 模式：下載什麼、放哪裡

**1. llama.cpp 執行環境**：從 [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) 下載符合硬體的 **Windows 已編譯建置**（CPU 或適合顯卡的 CUDA 等版本），將 `llama-server.exe` 連同**同一個包內所需的 DLL** 放在 `RUNTIMES/llama-official/`。不要只下載 GitHub 的 Source code 壓縮檔，也不要混放不同建置的 DLL。

**2. 至少一個 LLM 主模型 GGUF**：點下面的檔案頁下載其中**一個**，放進 `LLM-MODELS/`。UI 會自動掃描該目錄的 `*.gguf`，無需額外的模型註冊步驟；也可從 UI 登記其他目錄的模型。

| 選擇示例 | 下載檔案 | runtime 注意事項 |
|---|---|---|
| Spark-X2.5-4B | [Spark-X2.5-4B-Q4_K_M.gguf](https://huggingface.co/abenzerps/Spark-X2.5-4B-GGUF/blob/main/Spark-X2.5-4B-Q4_K_M.gguf) | 模型頁要求 llama.cpp **b10828 或更新／相容建置**，舊版本可能不認得此架構。 |

其他 [GGUF 模型](https://huggingface.co/models?search=GGUF)也能用，但要先核對模型架構、runtime 版本及授權。草稿模型、LLM LoRA、視覺 mmproj 均非純文字聊天必備。雙擊 `start-ui.bat`（或 `py -3 gguf-ui.py`）選主模型和 runtime 啟動；預設網址是 `http://127.0.0.1:18435/`。命令列 `start-gguf.bat Spark-X2.5-4B-Q4_K_M.gguf dryrun` 可先預覽指令，去掉 `dryrun` 才會啟動；此批次檔**只使用 `llama-official/`**，Bonsai 請用 GUI 選專用 runtime。

**3. 載入後自動釋放 RAM**：mmap 載入時，放上 GPU 的權重會先從模型檔讀進 RAM 再複製到顯存，Windows 版 llama.cpp 之後不放掉這些頁面，顯存和 RAM 各留一份。GUI 在 server 第一次回報 RUNNING 時，對自己啟動的 llama-server 呼叫一次 `EmptyWorkingSet`（`lib/ram_release.py`），日誌顯示 `[RAM] 模型已載入：釋放已上顯存的模型檔頁面，working set X → Y GiB`；CPU 層（如 `--n-cpu-moe` 的專家）用到時自動從檔案快取讀回。實測 RX 9070 + 32 GB RAM 跑一個 68 GB 的 MoE GGUF（自動放置、`-c 32768`）：載入後的 14.4 GiB 已上顯存權重不再佔 RAM，跑完兩個請求後可用 RAM 由 0.3 GB 變成 7.4 GB，生成速度相同。`--no-mmap`、`--mlock`、載入模式 `mlock`／`mmap+mlock`／`none`／`dio` 不做釋放；外部接管的 server 與 EXL3 不處理。不需要時刪除 `lib/ram_release.py` 即可。

## LLM 控制台：畫面、每模型設定、參數模板

### 畫面配置

![LLM 控制台](assets/llm-console.png)

- **上半部**（整塊一起捲動）：
  - **模型卡**：主模型（➕ 添加／⟳ 重掃／🗑 刪除）、草稿 DF（➕ 添加／🗑 刪除）、執行檔與模式（Normal／投機解碼）；下面一行顯示模型大小、草稿配對結果、HIP Graph、視覺塔狀態。
  - **參數模板列**：模板下拉、與模板的差異、「💾 存回模板」「＋ 另存新模板」、🗑。
  - **儲存列**：「💾 存到此模型」「↺ 還原」、儲存狀態。
  - **常用設定**：Context、同時生成數、`-ngl`／`-ngld`、KV 型別 K／V、Flash-Attn／KV 放系統 RAM／Jinja、思考模式／強度／預算、視覺、埠。最下面「⚙ 進階設定…」按鈕旁列出進階設定目前有填的項目。
- **分隔線**：上下拖曳，日誌可以拉到幾乎整個視窗。視窗大小、位置、分隔線位置在關閉時記住，下次開啟還原。
- **啟動列**（固定在日誌上緣，永遠看得到）：▶ 啟動、■ 停止、🌐 開網頁（跟著「埠」欄位）、狀態；執行中右側顯示即時速度。
- **日誌**：見「LLM 日誌」。
- 每個參數只顯示一行短說明；滑鼠停在欄位或說明上 0.5 秒會顯示完整說明。欄位留空＝不送出該參數，改用 llama.cpp 內建預設。
- 滾輪平滑捲動，觸控板小幅滑動也會細緻移動。程式宣告高 DPI，150% 等縮放下文字清晰不模糊。

**⚙ 進階設定視窗**（另開一個視窗，可以和主視窗並排；關掉只是隱藏，設定不會消失）：

| 分頁 | 內容 |
|---|---|
| 取樣 | temp／top-p／top-k／min-p、重複懲罰、DRY、XTC／typical／dynatemp／mirostat |
| 投機解碼 | 草稿長度上下限、切分機率、最低機率、草稿抽樣方式（`--spec-draft-sampling`）、草稿批次（`--spec-draft-n-ubatch`）、附加 n-gram（`ngram-mod` 比對長度與最短草稿） |
| 記憶體與載入 | `-ncmoe`、MoE 顯卡快取、快取未命中給 CPU 比例（`--moe-cache-cpu-share`）、`-ub`、`-ncffn`、載入模式（`-lm`）、延遲讀取（`-lzm`）、前文快取（`--cache-ram`）、存檔點 |
| 聊天模板／LoRA | 聊天模板檔、LoRA 與強度 |
| 穩定性／自訂 | 停用 HIP Graph、崩潰後自動重啟、自訂參數、預覽完整指令、參數全部清空 |
| EXL3 | EXL3 runtime、DRAM／CPU 放置、加速／快取／草稿（只在主模型是 EXL3 資料夾時出現） |

![進階設定](assets/llm-console-advanced.png)

進階設定跟常用設定一樣屬於「這顆模型的設定」，視窗底部也有「💾 存到此模型」「↺ 還原」和儲存狀態，兩邊同步。

### 每顆模型一份設定

- **選主模型＝載入這顆模型存過的設定**：執行檔、草稿、模式、常用與進階設定、聊天模板檔、LoRA、穩定性開關都在內，也會選回這顆模型上次用的參數模板。還沒存過的模型使用程式預設值，日誌會提示。
- **欄位改動不會自動存**。儲存列即時顯示狀態：
  - `● 有未儲存的變更`：按「💾 存到此模型」才會寫入。
  - `✔ 與這顆模型存的設定相同`
  - `○ 這顆模型還沒存過設定`
- 「💾 存到此模型」寫入 `settings/profiles.json`，日誌列出這次更新了哪些項目；「↺ 還原」回到這顆模型上次存的內容。
- 有未存的變更時切換模型或關閉視窗會詢問：**是**＝先存再切換／關閉；**否**＝捨棄；**取消**＝留在原本的模型、不關閉。
- 「埠」所有模型共用。下次開啟 UI 會回到上次使用的模型。

### 參數模板

模板和模型是兩回事：**模型設定**記這顆模型平常怎麼跑，**模板**是一組可以重複使用的參數。同一顆模型可以在幾個模板之間切換（例如寫程式一套、聊天一套），同一個模板也可以給好幾顆模型用。所以有兩種儲存：

| 按鈕 | 存什麼 | 存到哪 |
|---|---|---|
| 💾 存到此模型 | 這顆模型的全部設定（執行檔、草稿、常用與進階參數、聊天模板檔、LoRA、穩定性開關），連同目前選的模板名稱 | `settings/profiles.json` 的這顆模型 |
| 💾 存回模板 | 只有參數，把模板改成畫面上的值 | `settings/profiles.json` 的這個模板 |

- 模板**只含參數**：Context、`-ngl`、KV、Flash-Attn、思考、取樣、投機解碼、MoE、載入模式、前文快取、自訂參數等。**不含**主模型、草稿、執行檔、聊天模板檔、LoRA、EXL3 runtime、穩定性開關。
- **下拉選模板＝立刻把模板參數填進來**（模型、草稿、執行檔不變）。選「**（不使用模板）**」參數不動，只是不再對應任何模板。兩者都算未儲存，按「💾 存到此模型」才記住，不要就按 ↺ 還原。
- 模型沒選過模板就是「（不使用模板）」，程式不會自動幫它配模板。
- 模板旁即時顯示 `✔ 跟模板相同` 或 `● 跟模板不同 N 項`；滑鼠停在上面列出每一項「模板 X｜畫面 Y」。
- 「**💾 存回模板**」（跟模板不同時才能按）：先列出「模板原本 → 改成」讓你確認，例如 `MoE 放 CPU 層數：22 → 25`。已經存過的各模型設定不會跟著變。
- 改了參數、還沒存回模板就切到別的模板時會詢問：**是**＝先存回原模板再切換；**否**＝不存回，直接切換；**取消**＝留在原模板，修改保留。
- 「**＋ 另存新模板**」把目前的參數存成新的具名模板（同名會詢問是否覆蓋）；🗑 刪除選的模板，不影響各模型已存的設定，原本用它的模型變成「（不使用模板）」。

### 添加與刪除模型

- **➕ 添加**：主模型列加主模型、草稿列加草稿模型（任何位置的 `.gguf`）。檔案不在 `LLM-MODELS/` 時會問要複製一份進來，或只記錄原路徑（記在 `settings/models.json`）。
- **清單自動更新**：打開主模型或草稿下拉時會重新掃描；檔案已刪除或移走的項目自動移出清單（日誌寫一行），不用手動處理。⟳ 重掃同時更新主模型與草稿。
- **🗑 刪除**：主模型列刪主模型、草稿列刪草稿，各刪各的：

| 項目 | 刪除方式 |
|---|---|
| 檔案已經不在 | 直接從清單移除 |
| 手動添加、檔案在別的資料夾 | 【是】移出清單並丟進資源回收桶／【否】只移出清單、檔案保留 |
| 在 `LLM-MODELS/`、`LLM-MODELS-EXL3/` 裡（自動掃描到的） | 丟進資源回收桶（可還原）；分卷 GGUF（`-00001-of-0000N`）全部分卷一起 |

- 刪主模型時，這顆模型存的設定一併刪除。草稿被刪後，用到它的模型載入時改成「自動配對」並標成未儲存，按 💾 把修正存回。
- 檔案正被 server 使用時無法刪除，會列出沒刪掉的檔案；先 ■ 停止再刪。

### 設定檔 `settings/profiles.json`

```json
{
  "version": 2,
  "last_model": "D:\\GGUFRun\\LLM-MODELS\\模型.gguf",
  "global": {"port": "18435"},
  "models": {
    "d:\\ggufrun\\llm-models\\模型.gguf": {
      "path": "D:\\GGUFRun\\LLM-MODELS\\模型.gguf",
      "mode": "dspark", "ctx": "84000", "runtime": "llama-…/", "drafter_path": "-",
      "adv": {"temp": "1", "ncmoe": "25", "hip_nograph": "1", "…": "…"}
    }
  },
  "templates": {"名稱": {"ctx": "…", "adv": {"…": "…"}}}
}
```

- 模型以完整路徑（不分大小寫）為索引；`drafter_path` 的 `-` 代表不用外掛 DF（使用主模型內建 MTP），空白代表自動配對。
- 寫檔採原子寫入（先寫暫存檔再取代），寫到一半斷電也不會留下半份檔案；檔案被防毒或同步軟體暫時鎖住時自動重試，存完再讀回比對。寫入失敗會跳出錯誤：換模型時留在原本的模型、關視窗時不關閉，畫面上的變更不會遺失。檔案讀不出來時改名為 `settings/profiles.json.bad-時間` 保留，UI 以預設值開啟。
- 第一次開啟時若只有 `presets.json`／`ui-settings.json`，會自動轉成 `settings/profiles.json`，原檔移到 `tools/backups/settings-v1-時間/`：每顆模型的設定依序取「綁定到它的模板」→「記錄主模型是它的模板」→「ui-settings.json」；執行檔若已不存在改用 `runtime_of` 記的那套；原本的模板全部轉成參數模板。
- `settings/models.json` 只記手動添加的模型與草稿，跟參數無關。
- 舊版放在根目錄的 `profiles.json`、`models.json`、`image-settings.json`、`image-presets.json`，開啟 UI 時自動搬進 `settings/`。

## LLM 日誌

- **畫面**：整理後的重點，最多保留 3000 行（超過從最舊的刪）。每一行開頭是時間（`18:31:05`）。預填與生成進度每約 2～3 秒往下加一行，完整保留過程。勾「顯示原始輸出」改看 llama-server 的全部原始行；「清除畫面」只清畫面。
- **檔案**：每次啟動一份 `logs/llama-日期-時間.log`（EXL3 為 `exl3-…`），內容完整保留，包含 `-lv 4` 的 `sched_graph_realloc` 等除錯行，出錯時可以追原因；每一行開頭有日期時間（`12-04 18:31:05.123`），換行統一成一行一筆，不會多出空白行。「📂 完整 log」開啟目前這份。
- **載入摘要**：模型載入完成時列出每顆模型的權重、KV、計算緩衝放在顯卡還是 RAM，最後是顯卡合計和剩餘顯存。
  - 主模型的 KV 型別來自 `-ctk`／`-ctv`。用主模型內建 MTP 或外掛草稿時，草稿另列一行，它的 KV 型別由 `-ctkd`／`-ctvd` 決定（沒填時是 f16），所以常見主模型 `q4_0/q4_0`、草稿 `f16/f16` 同時出現。
  - `ROCm_Host`、`CUDA_Host` 等 `*_Host` 緩衝是系統 RAM（顯卡可直接存取的鎖定記憶體），算在 RAM，不算顯存。`CPU_Mapped` 是模型檔的 mmap 映射，另列「檔案映射」，系統需要時可回收。
- **自動清理（實際刪檔）**：開 UI 時、每次啟動 server 時、之後每小時清理一次 `logs/`，保留最近 **15 份**、只留 **14 天**內、合計不超過 **50MB**，三個條件任一超過就從最舊的刪。正在寫的那份不刪。只處理上述兩種檔名，`logs/` 裡其他檔案不動。單一份超過 50MB 時停止寫檔，畫面照常顯示。

## LLM 崩潰與穩定性

server 不是按「■ 停止」而結束時，日誌會寫出：結束碼的意思、崩在哪個 DLL 的哪個函式、建議做法，以及最後 12 行原始輸出。

| 結束碼 | 意思 |
|---|---|
| `0xC0000005`（3221225477） | 記憶體存取違規 |
| `0xC0000409` | 內部檢查失敗後自行中止（`GGML_ASSERT`／abort） |
| `0xC00000FD` | 堆疊溢位 |
| `0xC0000374` | 記憶體堆積損毀 |
| `0xC000001D` | CPU 不支援執行檔用到的指令 |
| `0xC0000135`／`0xC0000139` | 缺 DLL／DLL 版本不符 |
| `1` | 載入或參數錯誤後自行結束（不算崩潰） |

**HIP Graph 崩潰（AMD ROCm／HIP 版）**：堆疊是 `amdhip64_*.dll` 的 `hipGraphLaunch()` → `ggml-hip.dll` → `ggml_backend_sched_graph_compute_async`，結束碼 `0xC0000005`。這是 HIP Graph 在 Windows／RDNA4 上的已知問題（llama.cpp [#24961](https://github.com/ggml-org/llama.cpp/issues/24961)、[#21967](https://github.com/ggml-org/llama.cpp/issues/21967)、[#23579](https://github.com/ggml-org/llama.cpp/issues/23579)），屬偶發，同一組設定重跑多半正常，與模型檔和取樣參數無關。

- **停用 HIP Graph（防崩潰）**：「⚙ 進階設定 → 穩定性／自訂」勾選，啟動時加環境變數 `GGML_CUDA_DISABLE_GRAPHS=1`，日誌會寫一行確認，「預覽完整指令」也會列出。代價是生成速度約慢幾 %。跟著每顆模型的設定一起存，預設不勾。
- **崩潰後自動重啟**：只在 Windows 例外結束（`0xC…`）時觸發，5 秒後用同一組設定重新啟動；10 分鐘內最多 3 次。等待中按「■ 停止」可取消；結束碼 `1` 這類設定錯誤不會重啟。

## 常見問題

**思考寫了 7 萬字，上下文卻只多 3 萬多？** 上下文以 token 計，不是字數。中文與程式碼混合時 1 個 token 平均約 2 字以上，71,287 字約等於 32,000 tokens，內容沒有遺失。log 的 `eval time = … / N tokens` 是這次實際生成的 token 數，下一輪請求的 `n_tokens`／prompt 會包含這些內容。

**回應在某個長度突然中斷？** 看 log 那個 task 的 `eval … / N tokens`：N 剛好等於用戶端請求的 `max_tokens`（例如 32000）就是撞到用戶端上限，llama-server 依請求停止生成。GGUFRun 不送 `-n`，這個上限要在呼叫 API 的程式那端調整。

## EXL3 模式（選配，AMD RX 9070 系列）

GGUFRun 也能啟動 [ExLlamaV3](https://github.com/turboderp-org/exllamav3) 的 EXL3 量化模型。執行環境另外發布在 **[BBQ2077/exl3-1.6.7-windows-gfx1201-inkling](https://github.com/BBQ2077/exl3-1.6.7-windows-gfx1201-inkling)**（ExLlamaV3 1.6.7，支援 Inkling 2 Mini、Qwen4-35B-A3B、MTP）：原生 Windows、免安裝，內附 Python／PyTorch ROCm 10.1 與預編譯核心，**只支援 gfx1201（RX 9070 XT／9070／9070 GRE、Radeon AI PRO R9700）**。不用 EXL3 就不必下載，一般 GGUF 不受影響。

1. 從該倉庫的 Releases 下載 A 包（Python 環境）與 B 包（程式），都解壓到 `RUNTIMES/exl3-gfx1201-inkling/`。A 包用 `v2026.11.30`，B 包抓最新。
2. EXL3 模型放 `LLM-MODELS-EXL3/<模型資料夾>/`，一個模型一個資料夾。例如 [turboderp/Qwen4-35B-A3B-exl3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) 的 `3.65bpw_h5_ng8` 分支（MoE，專家可放 CPU），或 [turboderp/Qwen3.8-27B-exl3](https://huggingface.co/turboderp/Qwen3.8-27B-exl3) 的 `SC_3.00bpw_H4_V4` 分支搭配 DFlash2 草稿 [parth-thakre/Qwen3.8-27B-DFlash2-EXL3-3.0bpw](https://huggingface.co/parth-thakre/Qwen3.8-27B-DFlash2-EXL3-3.0bpw)。
3. 主模型下拉選 `[EXL3] …` 即改用 EXL3 啟動；「常用設定」的 **視覺（看圖）** 可選 `off`／`gpu`／`ram`，`ram` 把視覺塔放系統 RAM，幾乎不佔顯存。

`RUNTIMES/` 下可以同時放多套 EXL3 環境：介面優先用 `exl3-gfx1201-inkling`，沒有時用第一套（例如舊的 `exl3-gfx1201-b`）。
「⚙ 進階設定 → EXL3」可調的項目會依該套 `server.py` 實際支援的參數自動顯示；舊版沒有的開關會自動略過，不會讓 server 啟動失敗。

**投機解碼**：模式選「投機解碼」時，草稿下拉選 EXL3 草稿或 BF16 的 DFlash2 資料夾（依 `dflash_config.target_layer_ids` 自動配對）。選「不使用外掛 DF」或沒有相容草稿、而主模型內建 MTP（config 的 `mtp_num_hidden_layers` 或 `mtp.*` 權重）時自動加 `-mtp`，草稿長度上限填 1 即 `-ndt 1`。

**專家放 CPU**（「⚙ 進階設定 → EXL3 → 放置（DRAM／CPU）」，專家需為 mul1 codebook）：`-mcl N` 前 N 層整層放 CPU；`-mcs K` 每層尾端 K 個專家放 CPU，GPU 與 CPU 同時算，預設動態調度常用專家回 GPU。勾「-mcs 專家位置固定（不動態調度）」時啟動加環境變數 `EXL3_MOE_CPU_SWAP=0`。RX 9070 實測 Qwen4-35B-A3B 3.65bpw、Context 98304、Q4 KV、`-mcs 80`＋MTP `-ndt 1`：生成 55～58 tok/s、填充 550 tok/s。

**同時生成多路**：新版 runtime 的 `--parallel` 讓多個對話同時生成（1～8 路，預設 2），每一路有自己的串流與取消。
每路 Context 分開設定；路數 × 每路 Context 就是總 KV 容量，顯存不夠時先降每路 Context 或路數。

**加速與快取**（「⚙ 進階設定 → EXL3」，皆為選配）：

| 項目 | 作用 |
|---|---|
| 多列快路徑 | 預設開，一次算 8～64 列；可改回 32 列上限或關閉比對。 |
| 自動草稿長度 `--auto-draft` | 依目前路數實測每種草稿深度的速度，自動挑最快的一檔（含暫停草稿）。 |
| 自動草稿（猜中率）`--auto-draft-accept` | 每一輪依最近各位置的草稿猜中率與每輪耗時挑草稿長度，換內容幾輪內就跟上；勾了就不用勾上一項。 |
| KV 型別 q3／q2 | 只在 EXL3：K、V 可分開選，例如 K `q4_0`＋V `q2`（`-cq 4,2`），每路 64K 時 2.20bpw 可開 3 路草稿或 4 路不開草稿。 |
| 前文快取 RAM／SSD | `-ccs` 把舊前文搬進系統 RAM；`-dcd`／`-dcs` 再往 SSD 存，重開 server 後仍可用。 |
| 重複內容長草稿 `-hdt` | 輸出照抄前文時一次驗證一大段，適合改程式碼、複述文件。 |
| 純 n-gram 草稿 `-ngram` | 沒載草稿模型時，從前文找相同片段當草稿。 |
| 實驗項 `#490`／`#517` | 草稿查表放 RAM、量化 KV 分段搬運；預設關閉，效果依顯卡而異。 |

RX 9070 16 GB 實測：Qwen3.8-27B 3.0bpw＋DFlash2，單路寫程式碼約 104～122 tok/s；2.20bpw 模型 8 路同時生成
（每路 8192 context、各 600 tokens）合計約 206～246 tok/s，開草稿深度 3 時最高。下載指令、顯存與常見問題見執行環境倉庫的 README。

## Image 模式：下載什麼、放哪裡

**1. stable-diffusion.cpp 執行環境**：從 [stable-diffusion.cpp Releases](https://github.com/leejet/stable-diffusion.cpp/releases) 下載符合硬體的 Windows **已編譯**包，將 `sd-server.exe` 與同版所需 DLL 放在 `RUNTIMES/stable-diffusion-cuda12-master-908-88411ef/`（程式預設值，對應 [master-908-88411ef](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-908-88411ef)）。若下載別的版本，可放 `RUNTIMES/<自訂名稱>/`，再在 Image 控制窗選對應 runtime。CUDA 建置需要相容 NVIDIA GPU／驅動；不同版本可能不支援部分加速選項。

**2. Qwen-Image-2.1 範例模型組合**：文字生圖需下載**前三項**；只有使用 Qwen Edit 參考圖指令修圖時才需第四項。每項點來源檔案頁下載，放在右欄位置：

| Image 控制窗欄位 | 要下載的檔案 | 預設放置位置 |
|---|---|---|
| 生圖模型（diffusion） | [qwen-image-2.1-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen-Image-2.1-GGUF/blob/main/qwen-image-2.1-Q4_K_M.gguf) | `IMAGE-MODELS/qwen-image/qwen-image-2.1-Q4_K_M.gguf` |
| LLM 文字編碼器 | [Qwen3VL-8B-Instruct-Q4_K_M.gguf](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/blob/main/Qwen3VL-8B-Instruct-Q4_K_M.gguf) | `IMAGE-MODELS/qwen-image/Qwen3VL-8B-Instruct-Q4_K_M.gguf` |
| VAE | [qwen_image_2.1_vae_bf16.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/vae/qwen_image_2.1_vae_bf16.safetensors) | `IMAGE-MODELS/qwen-image/qwen_image_2.1_vae_bf16.safetensors` |
| 視覺 mmproj（Qwen Edit 選配） | [mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/blob/main/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf) | `IMAGE-MODELS/qwen-image/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf` |

文字編碼器來源的實際檔名是 `Qwen3VL`（不是有連字號的 `Qwen3-VL`）；選擇其他檔名或放置目錄時，在 Image 控制窗改選**實際檔案路徑**，不要把不同權重只改名當作同一模型。生圖使用的 Qwen3VL 編碼器放在 `IMAGE-MODELS/qwen-image/`，不是 LLM 模式的 `LLM-MODELS/`。參數組合參考 [Unsloth 模型卡](https://huggingface.co/unsloth/Qwen-Image-2.1-GGUF)及 [stable-diffusion.cpp 文件](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/qwen_image_2.1.md)。換用其他生圖模型時依其說明選擇 checkpoint／CLIP-L／CLIP-G／T5XXL 等欄位，無需的欄位留白。

**3. 啟動**：執行 `py -3 image-ui.py`；核對 runtime 與各模型欄位、啟動 Image Server（預設 `127.0.0.1:18436`），**從 Image 控制窗的按鈕**打開繁中生圖頁面，讓自動存圖服務連接上。填提示詞、加入佇列並按「開始／繼續」，PNG 自動儲存在 `image-output/`。佇列依賴該瀏覽器頁面保持開啟，關頁不會在背景繼續生成。

下載後大致如下（目錄可自行建立，軟體不會自動下載）：

```text
GGUFRun/
  start-ui.bat  start-gguf.bat  gguf-ui.py  image-ui.py
  lib/                       UI 用到的輔助模組（llm_logview、llm_rocm、llm_exl3、ram_release、image_save_service）
  settings/                  使用者設定（第一次按儲存後產生）
    profiles.json            LLM 每模型設定與參數模板
    models.json              手動添加的 LLM 模型與草稿
    image-settings.json  image-presets.json   Image 控制窗設定與模板
  assets/                    image-web.html、README 截圖
  tests/  tools/             測試、轉換與建置工具
  logs/                      LLM server 完整原始輸出（自動清理）
  RUNTIMES/
    llama-official/           llama-server.exe + 同包 DLL（一般 LLM）
    llama-bonsai/            相容 fork 的 llama-server.exe + 同包 DLL（Bonsai 選配）
    stable-diffusion-cuda12-master-908-88411ef/  sd-server.exe + 同包 DLL（Image）
  LLM-MODELS/                自行下載的 LLM 主模型 GGUF
  IMAGE-MODELS/              生圖權重，一個模型家族一個資料夾（下拉選單會掃描子資料夾）
    qwen-image/              Qwen-Image 生圖模型、Qwen3VL 編碼器、mmproj、VAE
    moss-image/              MOSS 底模與 4／8 步衍生底模、Qwen3.5-9B、tokenizer、flux2 VAE
      4step/  8step-dmd/     各蒸餾版的 dataspace.safetensors／time_embedding.safetensors
    loras/                   所有 LoRA 平放在這層（sd-server --lora-model-dir）
    upscalers/               Hi-res 放大模型
  image-output/              圖片與 Image Server 日誌（執行後產生）
```

使用者設定都在 `settings/`：`profiles.json`（LLM 每模型設定與參數模板）、`models.json`、`image-settings.json`、`image-presets.json`（都只在按儲存時寫入）；生成圖片與 Image Server 日誌儲存在 `image-output/`。

## Image 參數模板與儲存

Image 控制窗與生圖頁都是**手動儲存**（跟 LLM 控制窗一樣）：改參數、套模板只影響這次，要留到下次開啟請按控制窗「💾 儲存參數」或生圖頁模板列的「💾 儲存」；未存時會顯示提示。只是測參數就不用存，關掉即還原。

控制窗內建三個**完整模板**（存在 `settings/image-presets.json`，第一次按儲存才寫檔），選了會一起換 runtime、全部模型欄位、額外指令與參考圖參數；選到對應的生圖模型檔也會自動套用。內建模板可改、可覆蓋，刪掉後不會再自動補回。自己另存模板時可選「完整模板」或只存「怎麼跑」（offload、取樣快取、VAE 分塊、Flash Attention…）。

| 內建模板 | runtime | 生圖模型 | LLM 編碼器 | VAE | 額外 |
|---|---|---|---|---|---|
| Qwen-Image-2.1-Turbo 官方 8 步 | `sd-master-532d2c1-bin-win-rocm-10.1.0-x64` | `qwen-image/qwen-image-2.1-turbo-Q4_K_M.gguf` | `Qwen3VL-8B-Instruct-Q4_K_M.gguf`（＋ mmproj） | `qwen_image_2.1_vae_bf16.safetensors` | 沿用你選的取樣快取 |
| MOSS-Image 4 步（data-space） | `sd-master-b13a482-moss4-gfx1201-rocm-10.1.0-x64` | `moss-image/moss_image_sft_4step_int8_convrot.safetensors` | `Qwen3.5-9B-Q4_K_M.gguf` | `flux2-vae_small.safetensors` | `--tokenizer IMAGE-MODELS/moss-image/tokenizer_qwen3.5.json` |
| MOSS-Image 8 步 DMD（data-space） | 同上 | `moss-image/moss_image_sft_8step_int8_convrot.safetensors` | 同上 | 同上 | 同上 |

生圖頁另有自己的模板列（內建「頁面預設」「Qwen Turbo 8 步」「MOSS 4 步」「MOSS 8 步 DMD」，可另存／刪除自訂模板），管的是步數、CFG、取樣器、加速排程、LoRA 勾選與強度等每張圖的參數。開頁時若載入的是 Qwen Turbo、MOSS 4 步或 MOSS 8 步模型，會自動套用對應模板（不寫入存檔）。

LLM 主視窗的設定方式（每顆模型一份設定＋只含參數的模板）見上方「LLM 控制台」。

## Qwen-Image-2.1-Turbo 官方 8 步（生圖頁「加速排程」）

[Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) 是官方 8 步加速版，權重自帶推薦排程（diffusers [PR #14950](https://github.com/huggingface/diffusers/pull/14950) 的 pipeline sigma）。生圖頁「加速排程」選「Qwen-Image-2.1-Turbo 官方 8 步」（模型檔名含 `turbo` 時自動選）後，每次請求固定 Euler、CFG 1、8 步，並以 `custom_sigmas` 送出官方清單：

```text
1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0
```

shift 1.0、不隨解析度位移；sigma 欄可自行微調，「還原官方」恢復。需要支援每次請求 `custom_sigmas` 的 sd-server（`sd-master-f0aac52` 起）。Hi-res 勾「第二輪沿用官方 turbo sigma」時，伺服器依第二輪去噪強度截取同一清單的尾段。本機 1024² 實測（RX 9070）：官方 sigma 與一般排程同樣 8 步，每步計算量相同（取樣約 19～23 秒），官方 sigma 的招牌與小黑板文字都正確、畫面較乾淨。

舊的 Viggle Turbo（LoRA／融合 GGUF、6 步排程）已移除，請改用官方 Turbo。舊存圖檔名的 `-6step`／`-turbo` 標籤仍可讀取；新圖改標 `-qwenturbo` 或 `-moss4`。

## MOSS-Image 4 步（實驗性，需 GGUFRun 自編 runtime）

[MOSS-Image-SFT-4-steps](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps) 是 [MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) 的 4 步蒸餾版：它不走一般 sigma 排程，而是在 data-space 迴圈（`x = z + Q·x0`、`v = T(x, step_code)`、`x0 = z − v`）跑 4 個學到的 step code，官方 stable-diffusion.cpp 沒有這個取樣器。

需要準備：

- runtime：`RUNTIMES/sd-master-b13a482-moss4-gfx1201-rocm-10.1.0-x64/`（stable-diffusion.cpp master `b13a482`＋同目錄 `ggufrun-moss-dataspace.patch`，ROCm 10.1.0、gfx1201；來源與 SHA-256 見 `rocm-runtime.json`）。
- 底模：`IMAGE-MODELS/moss-image/moss_image_sft_4step_int8_convrot.safetensors`，是 MOSS-Image-SFT int8 底模換上 4 步版 fp32 `time_embedding` 的衍生檔。
- `IMAGE-MODELS/moss-image/4step/dataspace.safetensors`（step code 與 latent mix Q），生圖頁每次請求以 `extra_sample_args` 帶 `dataspace=…` 啟用，只對 MOSS 模型生效，並自動關閉 spectrum 快取。
- LoRA：`IMAGE-MODELS/loras/MOSS-Image-SFT-4-steps-lora.safetensors`，**必須套用，沒套圖會整張糊掉**。生圖頁的「MOSS 4 步」模板（載入 MOSS 模型開頁時會自動套用）會在 LoRA 清單幫你勾好（強度 1，執行時套用、不合併進底模），要取消可自己取消；選 MOSS 4 步卻沒勾時，加入佇列會提醒。
- LLM `moss-image/Qwen3.5-9B-Q4_K_M.gguf`、VAE `moss-image/flux2-vae_small.safetensors`、`moss-image/tokenizer_qwen3.5.json`；控制窗選「MOSS-Image 4 步」模板即全部帶入。

本機 1024² 實測：取樣約 22 秒（含載入約 37 秒），黑板菜單文字正確。

**圖生圖**：MOSS 只發布文生圖，沒有指令編輯版本，LoRA 也補不了。runtime 有實作 SDEdit 式 Img2Img：以原圖為起點，只跑後段 step code（去噪強度 1／0.75／0.5／0.25 分別從第 1／2／3／4 個 code 開始）。可用但 4 步蒸餾每一步都重算整張圖，強度 0.5、0.25 幾乎重畫，0.1 能保留構圖、換光線但文字會糊。適合同構圖換風格；要忠實改圖請用 Qwen-Image-2.1 Turbo 的 Img2Img 或 Qwen Edit（MOSS 不支援 Qwen Edit 參考圖，網頁會阻擋）。

**自己重編 runtime**：`tools/moss4/build-sd.bat`（不動系統環境，需要 VS2022 C++ 工作負載、git、uv）。它會在 `tools/moss4/.work/` 用 uv 建 Python 3.12 venv、從 AMD 官方源 `https://stable.repo.amd.com/rocm/whl-next/` 裝 `rocm[libraries,devel]==10.1.0`（含 HIP／clang），抓 stable-diffusion.cpp `b13a482` 並套上 `ggufrun-moss-dataspace.patch`，仿官方 CI 以 `-DSD_HIPBLAS=ON -DGPU_TARGETS=gfx1201` 編譯，最後由 `package_runtime.py` 放進 `RUNTIMES/` 並寫好 SHA-256 清單。編完 `.work` 約 4.5 GB 可刪。執行時 PATH 需含 runtime 目錄與 `RUNTIMES/rocm-sdk-10.1.0/bin`（控制窗會自動設定）。

**自己做 4 步底模**：把 [akhaliq/MOSS-Image-SFT-4-steps](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps) 的 `time_embedding.safetensors` 放到 `IMAGE-MODELS/moss-image/4step/`，執行 `py -3 tools/moss4/make_moss_4step_base.py`，會從 `moss-image/moss_image_sft_int8_convrot.safetensors` 產生 `moss_image_sft_4step_int8_convrot.safetensors`（約 5.4 GB）。

## MOSS-Image 8 步 DMD（實驗性，同一套 moss4 runtime）

[lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd) 是 MOSS-Image-SFT（50 步、CFG 3）以 data-space DMD 蒸餾成 8 步、不用 CFG 的版本（EMA update 2600，作者標示仍在訓練中）。取樣迴圈與 4 步版相同，只是 `dataspace.safetensors` 帶 8 個 step code，moss4 runtime 直接支援，不用重編。模型卡註明訓練描述是精簡 JSON 的 `scene_graph`，一般文字提示也能用。

| 檔案 | 來源 | 放置位置 |
|---|---|---|
| `dataspace.safetensors`、`time_embedding.safetensors` | 模型倉庫根目錄 | `IMAGE-MODELS/moss-image/8step-dmd/` |
| `lora.safetensors`（建議強度 1） | 同上 | `IMAGE-MODELS/loras/MOSS-Image-SFT-8-steps-dmd-lora.safetensors` |
| `lora_latest.safetensors`（選配，建議強度 0.7） | 同上 | `IMAGE-MODELS/loras/MOSS-Image-SFT-8-steps-dmd-lora_latest.safetensors` |

`transformer/`（fp32 完整權重，約 20 GB）與 `generator.safetensors` 不需要。下載後執行 `py -3 tools/moss4/make_moss_4step_base.py 8` 產生 `IMAGE-MODELS/moss-image/moss_image_sft_8step_int8_convrot.safetensors`（約 5.4 GB）。控制窗選「MOSS-Image 8 步 DMD」模板、生圖頁選「MOSS 8 步」排程（或開頁時自動套用）即可；LoRA 由生圖頁模板勾好。存圖檔名標 `-moss8`。

本機 1024² 實測（RX 9070，模型載入後）：4 步每張約 11 秒、8 步約 20 秒。同提示同 seed 對照，大字、短句與中文招牌兩者都正確；多行小字的海報 8 步較穩（4 步換 seed 會出現錯字），皮膚、雨滴等細節與換 seed 的構圖變化也是 8 步較好。

## 可選功能與授權

Image 網頁支援文字生圖、Img2Img、Qwen Edit 多參考圖與選配 Hi-res；支援哪些功能取決於模型與 sd-server 建置。**本公開版不附任何模型、LoRA 或衍生權重**（含 MOSS 4 步底模）；Qwen-Image-2.1-Turbo、MOSS-Image 及其 4 步權重請依各自模型卡授權自行下載。請分別遵守模型、runtime、LoRA 的原始授權；本專案 [MIT 授權](LICENSE) 僅涵蓋本專案程式碼。

測試：`py -3 -m unittest discover -s tests -p 'test_*.py'`；瀏覽器佇列測試另需 Node.js：`node --test tests/test_image_queue.cjs`。正常使用不需要 Node.js。
