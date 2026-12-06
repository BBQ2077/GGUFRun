#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
llama-server GUI 控制台（本地模型管理｜可攜式：自動以本程式所在資料夾為基準）
- 自動掃描「LLM-MODELS/」的 *.gguf 當主模型；外部模型要用「➕ 添加模型」手動加
- 啟停本地 llama-server（自動偵測「RUNTIMES/」下的 llama runtime，可在 UI 切換）
- 模式：Normal / 投機解碼（草稿模型可「自動配對」，也可從下拉手動指定，含手動添加的 DF）
- 網頁按鈕：用瀏覽器開啟 http://127.0.0.1:<埠>/ （網址跟隨「埠」欄位變化）
- 每顆模型各自記住一份完整設定（profiles.json）：執行檔、草稿、模式、所有參數、聊天模板檔、LoRA；
  選模型就載入它的設定，「💾 存到此模型」才寫檔；參數模板只含參數，可套到任何模型
- 主畫面：模型卡＋常用設定（整塊捲動）｜啟動列＋日誌（分隔線可拉大）；其他參數在「⚙ 進階設定…」視窗
  留空 = 不送出該參數（用 llama.cpp 內建預設）
- 穩定性：可停用 HIP Graph（GGML_CUDA_DISABLE_GRAPHS=1）、崩潰時解讀結束碼並可自動重啟
- 防重複：開啟時靜默掃描、每次「啟動」強制預檢（接管／終止重啟／取消）
- 防孤兒：關閉視窗自動收掉 server，程式結束 atexit 保底清理（只用 exact PID）
- 日誌：畫面保留 3000 行、進度每次往下加一行；logs/ 保留 15 份、14 天、合計 50MB
只用標準庫 tkinter，不需額外安裝。建議用系統 python3 執行。
"""
import os, re, sys, subprocess, threading, time, socket, json, shutil, tempfile, queue, urllib.request, atexit, webbrowser
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog, font as tkfont

# 輔助模組放在 lib/。選配：沒有 llm_rocm.py／llm_exl3.py 也能跑一般 GGUF，只是少了 ROCm 預檢與 EXL3 支援
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
try:
    from llm_rocm import prepare_llama_launch
except ImportError:
    def prepare_llama_launch(command, base):
        return os.environ.copy(), ""
try:
    import ram_release
except ImportError:
    ram_release = None
try:
    import llm_logview          # server 輸出整理（載入摘要、預填進度、速度、草稿接受率）
except ImportError:
    llm_logview = None
try:
    import llm_exl3
except ImportError:
    class llm_exl3:  # noqa: N801  與真模組同名的替身：一律回報「不是 EXL3」
        MODEL_DIR_NAME = "LLM-MODELS-EXL3"
        VISION_MODES = ("off", "gpu", "ram")
        NA_REASONS, EXL3_NOTES, LLAMA_ONLY = {}, {}, ()
        GGUF_NA = {}
        PLACEMENT_FIELDS = ()
        ACCEL_FIELDS, ACCEL_KEYS, RUNTIME_HELP, ACCEL_SHORT = (), (), "", {}
        find_runtime = staticmethod(lambda base, prefer="": None)
        list_runtimes = staticmethod(lambda base: [])
        list_models = staticmethod(lambda base, draft=False: [])
        is_exl3 = staticmethod(lambda path: False)
        is_lilicorr = staticmethod(lambda path: False)
        has_vision = staticmethod(lambda path: False)
        find_servers = staticmethod(lambda runtime: [])

        @staticmethod
        def parallel_count(value):
            try:
                count = int(str(value).strip())
            except ValueError:
                raise ValueError("同時生成數必須是 1～8 的整數") from None
            if not 1 <= count <= 8:
                raise ValueError("同時生成數必須是 1～8 的整數")
            return count

try:                                    # 通用：以本程式所在資料夾為基準，不寫死路徑
    BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE = os.getcwd()
LLM_MODELS = os.path.join(BASE, "LLM-MODELS")
RUNTIME_ROOT = os.path.join(BASE, "RUNTIMES")


def find_runtimes():
    """Discover llama-server builds exclusively under RUNTIMES/<build>/.

    The official build is preferred; image runtimes are not exposed here.
    """
    out = []
    try:
        names = sorted(os.listdir(RUNTIME_ROOT), key=lambda n: (n != "llama-official", n.lower()))
        for n in names:
            p = os.path.join(RUNTIME_ROOT, n)
            if os.path.isdir(p) and os.path.isfile(os.path.join(p, "llama-server.exe")):
                out.append((n + "/", p))
    except OSError:
        pass
    return out


RUNTIMES = find_runtimes()
EXL3_RUNTIME = llm_exl3.find_runtime(BASE)   # EXL3 用獨立 Python runtime，不列在 llama-server 清單
SRV = (os.path.join(RUNTIMES[0][1], "llama-server.exe") if RUNTIMES
       else os.path.join(RUNTIME_ROOT, "llama-official", "llama-server.exe"))
# 本專案自己會用到的所有 runtime 目錄（判斷「殘留的測試 server」用）
RUNTIME_DIRS = tuple(os.path.normcase(d).lower() for _n, d in RUNTIMES) or \
               (os.path.normcase(os.path.dirname(SRV)).lower(),)
SETTINGS_DIR = os.path.join(BASE, "settings")     # 使用者設定（不進 git）
REGISTRY = os.path.join(SETTINGS_DIR, "models.json")     # 手動添加的模型清單（長久儲存）


def atomic_write_json(path, data):
    """在同一目錄完整寫好並 fsync 後原子替換；失敗時保留舊檔。"""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    tmp_path = ""
    try:
        os.makedirs(directory, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".", suffix=".tmp",
                                        dir=directory, text=True)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        for i in range(6):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                if i == 5:
                    raise
                time.sleep(0.1 * (i + 1))      # 防毒、索引、雲端同步短暫鎖檔
        tmp_path = ""
        return True
    except Exception:
        return False
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _to_recycle_bin(path):
    """把檔案丟進 Windows 資源回收桶（可還原）；成功回 True。

    優先走 Shell API（SHFileOperationW），這樣才真的進回收桶。
    失敗時回 False，由呼叫端決定要不要改成永久刪除。
    """
    try:
        import ctypes
        from ctypes import wintypes

        class SHFILEOPSTRUCTW(ctypes.Structure):
            _fields_ = [("hwnd", wintypes.HWND),
                        ("wFunc", wintypes.UINT),
                        ("pFrom", wintypes.LPCWSTR),
                        ("pTo", wintypes.LPCWSTR),
                        ("fFlags", ctypes.c_uint16),
                        ("fAnyOperationsAborted", wintypes.BOOL),
                        ("hNameMappings", ctypes.c_void_p),
                        ("lpszProgressTitle", wintypes.LPCWSTR)]

        FO_DELETE = 3
        FOF_ALLOWUNDO = 0x0040          # 進回收桶（可還原）
        FOF_NOCONFIRMATION = 0x0010
        FOF_SILENT = 0x0004
        FOF_NOERRORUI = 0x0400

        op = SHFILEOPSTRUCTW()
        op.hwnd = None
        op.wFunc = FO_DELETE
        # 這串最後要多一個 \0（雙重結尾）
        op.pFrom = os.path.abspath(path) + "\0\0"
        op.pTo = None
        op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI
        res = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
        if res == 0 and not op.fAnyOperationsAborted:
            return True
        return False
    except Exception:
        return False


def fix_path(p):
    """路徑修復：舊位置的 LLM 模型移動後，依檔名尋找 LLM-MODELS。

    資料夾搬移/改名之後，設定檔與 models.json 裡的舊路徑不必手改也能用。
    """
    if not isinstance(p, str) or not p:
        return p
    if os.path.exists(p):
        return p
    for candidate in (os.path.join(LLM_MODELS, os.path.basename(p)),
                      os.path.join(BASE, os.path.basename(p))):
        if os.path.exists(candidate):
            return candidate
    return p


_ALIAS_CACHE = {}
_GGUF_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_F = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


_GGUF_CACHE = {}


def gguf_meta(path, want, limit=64):
    """讀 GGUF 開頭的中介資料（只掃前 limit 筆，很快）。找不到回 None。"""
    full = os.path.normcase(os.path.abspath(path))
    try:
        st = os.stat(path)
        stamp = (st.st_size, st.st_mtime_ns)
    except OSError:
        stamp = (-1, -1)
    ck = (full, stamp, want)
    if ck in _GGUF_CACHE:
        return _GGUF_CACHE[ck]
    val = None
    try:
        import struct
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError("not gguf")
            struct.unpack("<I", f.read(4))
            struct.unpack("<Q", f.read(8))
            n = struct.unpack("<Q", f.read(8))[0]

            def rs():
                return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")

            def rv(t):
                if t == 8:
                    return rs()
                if t == 9:
                    et = struct.unpack("<I", f.read(4))[0]
                    cnt = struct.unpack("<Q", f.read(8))[0]
                    for _ in range(cnt):
                        if et == 8:
                            f.read(struct.unpack("<Q", f.read(8))[0])
                        else:
                            rv(et)
                    return ""
                return struct.unpack("<" + _GGUF_F[t], f.read(_GGUF_SZ[t]))[0]

            for _ in range(min(n, limit)):
                k = rs()
                t = struct.unpack("<I", f.read(4))[0]
                v = rv(t)
                if k == want:
                    val = v
                    break
    except Exception:
        val = None
    _GGUF_CACHE[ck] = val
    return val


def gguf_arch(path):
    """模型架構（general.architecture），例如 qwen35 / gemma4 / spark2_5 / k2-horizon。"""
    a = gguf_meta(path, "general.architecture")
    return a if isinstance(a, str) else ""


def gguf_mtp_layers(path):
    """模型 header 的 <arch>.nextn_predict_layers（內建 MTP 層數）；沒有回 0。

    有這個欄位 = 內建 MTP，可以用 --spec-type draft-mtp「不指定 -md」來啟用
    （實測：`creating MTP draft context against the target model`，不需要外掛檔案）。
    沒有這個欄位 = 內建 MTP 不存在；此時送 --spec-type draft-mtp 會直接載入失敗
    （實測錯誤：context type MTP requested but model doesn't contain MTP layers）。
    """
    a = gguf_arch(path)
    if not a:
        return 0
    v = gguf_meta(path, a + ".nextn_predict_layers", limit=120)
    try:
        return int(v)
    except Exception:
        return 0


# 本機實測結果（不是猜的）→ 主模型架構：能載它的 runtime 目錄名（空 tuple＝兩套都載不動）
#   spark2_5  : 官方 runtime/ 可正常載入並用 GPU（Prism v7 會 unknown architecture，已於 2026-09-17 移除）
#   k2-horizon: 目前實測連官方 runtime/ 也是 unknown model architecture
RUNTIME_ARCH = {"spark2_5": ("llama-official",), "k2-horizon": ()}


def model_alias(path):
    """--alias（網頁標題／對外模型名）：用模型檔名（跟 UI 下拉看到的一致）。

    檔名清不出安全字元時（例如全中文）才退回去讀 GGUF 的 general.name。
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    al = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-.")
    if al:
        return al
    key = os.path.normcase(os.path.abspath(path))
    if key in _ALIAS_CACHE:
        return _ALIAS_CACHE[key]
    name = gguf_meta(path, "general.name") or ""
    al = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.")
    _ALIAS_CACHE[key] = al or "local-model"
    return _ALIAS_CACHE[key]


# 檔名關鍵字（僅供「建議」用，真正的分類以 models.json 記住的 kind 為準）
#   DRAFT_STRONG：明確的外掛草稿/投機模型字樣
#   mtp         ：模糊——很多「主模型」本身就內建 MTP，所以不可以用它來排除主模型
DRAFT_HINT = ("dspark", "dflash", "draft", "mtp")
DRAFT_STRONG = ("dspark", "dflash", "draft")


# ---------- 手動添加清單（models.json 長久儲存）----------
def load_registry():
    """讀取手動添加的模型清單；檔壞掉/不存在一律回傳空清單。"""
    try:
        with open(REGISTRY, "r", encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return []
    lst = d.get("manual") if isinstance(d, dict) else None
    if not isinstance(lst, list):
        return []
    out = []
    for e in lst:
        if isinstance(e, dict) and isinstance(e.get("path"), str) and e["path"]:
            e = dict(e)
            e["path"] = fix_path(e["path"])
            if isinstance(e.get("drafter"), str) and e["drafter"]:
                e["drafter"] = fix_path(e["drafter"])
            out.append(e)
    return out


def save_registry(lst):
    """原子寫回 models.json（長久儲存）；成功回 True。"""
    return atomic_write_json(REGISTRY, {"manual": lst})


def prune_missing_registry():
    """models.json 裡檔案已經不存在的項目移出清單；回傳被移掉的路徑。"""
    reg = load_registry()
    keep = [e for e in reg if os.path.exists(e["path"])]
    gone = [e["path"] for e in reg if not os.path.exists(e["path"])]
    if gone and not save_registry(keep):
        return []
    return gone


_SPLIT = re.compile(r"^(.*-)(\d{5})-of-(\d{5})\.gguf$", re.I)


def model_files(path):
    """這個模型實際佔用的檔案：分卷 GGUF（-00001-of-0000N）回傳全部分卷；資料夾或單檔回傳自己。"""
    if not path or os.path.isdir(path):
        return [path] if path else []
    m = _SPLIT.match(os.path.basename(path))
    if not m:
        return [path]
    d, n = os.path.dirname(path), int(m.group(3))
    parts = [os.path.join(d, f"{m.group(1)}{i:05d}-of-{m.group(3)}.gguf") for i in range(1, n + 1)]
    return [x for x in parts if os.path.exists(x)] or [path]


def registry_kind(path):
    """這個路徑在 models.json 裡記住的 kind（"main"/"drafter"）；沒記過回 ""。"""
    for e in load_registry():
        if os.path.normcase(e["path"]) == os.path.normcase(path):
            k = e.get("kind")
            if k in ("main", "drafter"):
                return k
    return ""


SIDECAR_HINT = ("mtp", "assistant")   # 外掛 MTP 草稿常見檔名（小檔才算）


def is_mmproj(path):
    """視覺塔（多模態投影）檔：檔名含 mmproj。"""
    return "mmproj" in os.path.basename(path).lower()


def find_mmproj(model_path):
    """配對主模型的 mmproj：先找主模型同資料夾、再找 LLM-MODELS/。
    mmproj 的 clip.vision.projection_dim 必須等於主模型的 embedding_length（讀不到就不擋）；
    有多個符合時挑檔名字詞重疊最多的。找不到回 None。"""
    arch = gguf_arch(model_path)
    try:
        n_embd = int(gguf_meta(model_path, f"{arch}.embedding_length", limit=200)) if arch else 0
    except (TypeError, ValueError):
        n_embd = 0
    words = set(re.split(r"[-_. ]+", os.path.basename(model_path).lower()))
    best, seen = None, set()
    for d in (os.path.dirname(model_path), LLM_MODELS):
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for fn in names:
            fp = os.path.join(d, fn)
            if not fn.lower().endswith(".gguf") or not is_mmproj(fn) or os.path.normcase(fp) in seen:
                continue
            seen.add(os.path.normcase(fp))
            try:
                pd = int(gguf_meta(fp, "clip.vision.projection_dim", limit=80) or 0)
            except (TypeError, ValueError):
                pd = 0
            if n_embd and pd and pd != n_embd:
                continue
            score = len(words & set(re.split(r"[-_. ]+", fn.lower())))
            if best is None or score > best[0]:
                best = (score, fp)
    return best[1] if best else None


def draft_format_ok(main, draft):
    """草稿格式要跟主模型同一種：GGUF 主模型配 .gguf 檔；EXL3 主模型配 EXL3 資料夾。"""
    if not draft or draft == "-" or not main:
        return True
    if llm_exl3.is_exl3(main):
        return os.path.isdir(draft)
    return draft.lower().endswith(".gguf") and not os.path.isdir(draft)


def looks_like_sidecar(path):
    """粗略判斷某個 .gguf 是否像「外掛小檔」（草稿/投機模型）。

    真正的草稿模型通常遠小於完整主模型；這裡用檔案大小當粗略訊號：
    小於 1 GiB 視為外掛小檔（含 mtp 的 9B 主模型約 5 GiB，不會被誤判）。
    """
    try:
        return os.path.getsize(path) < 1 * 2 ** 30
    except Exception:
        return False


def list_models():
    """回傳 [(檔名, 顯示字串, 位元組大小)]：主模型候選。

    規則（記憶優先，檔名只當建議）：
      1. models.json 記成 drafter → 排除
      2. 未記過的檔名含 DRAFT_STRONG（draft/dspark/dflash）→ 排除（明顯是外掛草稿）
      3. 其餘全部收錄，包含檔名含 mtp 的（可能只是主模型內建 MTP）
    """
    out = []
    try:
        names = sorted(os.listdir(LLM_MODELS))
    except Exception:
        return out
    for fn in names:
        low = fn.lower()
        if not low.endswith(".gguf") or is_mmproj(fn):
            continue                                  # mmproj＝視覺塔，不是主模型
        p = os.path.join(LLM_MODELS, fn)
        k = registry_kind(p)
        if k == "drafter":
            continue                                  # 記過是草稿 → 不列主模型
        if not k:
            if any(h in low for h in DRAFT_STRONG):
                continue                              # 沒記過 + 明確草稿字樣 → 排除
            if any(h in low for h in SIDECAR_HINT) and looks_like_sidecar(p):
                continue                              # 沒記過 + mtp／assistant 小檔 → 像外掛草稿
        try:
            size = os.path.getsize(p)
        except Exception:
            continue
        hint = "   ← 主模型（內建 MTP）" if ("mtp" in low and size >= 1 * 2 ** 30) else ""
        out.append((fn, f"{fn}   {size / 2 ** 30:.2f} GiB{hint}", size))
    return out


def first_model_path():
    """本資料夾第一個可用主模型（取代寫死的檔名；沒有就回空字串）。"""
    ms = list_models()
    return os.path.join(LLM_MODELS, ms[0][0]) if ms else ""


DEFAULT_MODEL = first_model_path()
PORT = 18435


# ---------- 模型清單：自動掃描 + 手動添加（models.json 長久儲存）----------
def guess_drafter(model_path, extra=None):
    """依主模型配對草稿模型，回傳 (草稿路徑 or None, --spec-type 值 or None)。
    手動登錄若有指定則優先；否則依檔名自動配對（bonsai→dspark / gemma→mtp）。"""
    if isinstance(extra, dict) and extra.get("drafter") and os.path.exists(extra["drafter"]):
        return extra["drafter"], (extra.get("spec") or "draft-mtp")
    low = os.path.basename(model_path).lower()
    try:
        files = sorted(os.listdir(LLM_MODELS))
    except Exception:
        files = []

    def pick(*keys):
        for fn in files:
            fl = fn.lower()
            if fl.endswith(".gguf") and all(k in fl for k in keys):
                return os.path.join(LLM_MODELS, fn)
        return None

    if "bonsai" in low:
        d = pick("bonsai", "dspark", "dflash") or pick("bonsai", "dspark")
        return (d, "draft-dspark") if d else (None, None)
    if "gemma" in low:
        d = pick("mtp", "gemma") or pick("assistant", "gemma")
        return (d, "draft-mtp") if d else (None, None)
    return (None, None)


def build_model_list():
    """回傳 [(顯示字串, 完整路徑, 來源, 附加資料)]；來源 = auto（D 槽掃描）/ manual（手動）。"""
    out, seen = [], set()
    for fn, disp, _size in list_models():
        p = os.path.join(LLM_MODELS, fn)
        out.append((disp, p, "auto", None))
        seen.add(os.path.normcase(p))
    for e in load_registry():
        if e.get("kind") == "drafter":
            continue                     # 手動添加的草稿模型（DF）不列在主模型清單
        p = e["path"]
        if os.path.normcase(p) in seen:
            continue
        nm = e.get("label") or os.path.basename(p)
        try:
            sz = f"{os.path.getsize(p) / 2 ** 30:.2f} GiB"
        except Exception:
            sz = "檔案不存在"
        out.append((f"[手動] {nm}   {sz}", p, "manual", e))
        seen.add(os.path.normcase(p))
    for name, p, size in llm_exl3.list_models(BASE):     # LLM-MODELS-EXL3/ 的 EXL3 資料夾
        out.append((llm_exl3.label(name, size), p, "exl3", None))
    return out


def list_drafters():
    """回傳 [(檔名, 完整路徑, 位元組大小)]：本資料夾內看起來是草稿/投機模型的 .gguf。

    記憶優先：models.json 記成 main → 不收；記成 drafter → 一定收；
    沒記過的才依檔名判斷（draft/dspark/dflash，或 mtp 但檔案明顯偏小＝外掛草稿）。
    """
    out = []
    try:
        names = sorted(os.listdir(LLM_MODELS))
    except Exception:
        return out
    for fn in names:
        low = fn.lower()
        if not low.endswith(".gguf") or is_mmproj(fn):
            continue
        p = os.path.join(LLM_MODELS, fn)
        k = registry_kind(p)
        if k == "main":
            continue                                  # 記過是主模型 → 不列草稿
        if not k:
            if any(h in low for h in DRAFT_STRONG):
                pass                                  # 明確草稿字樣 → 收
            elif any(h in low for h in SIDECAR_HINT) and looks_like_sidecar(p):
                pass                                  # 含 mtp／assistant 但檔案偏小 → 像外掛草稿
            else:
                continue
        try:
            out.append((fn, p, os.path.getsize(p)))
        except Exception:
            continue
    return out


def spec_for_drafter(path, extra=None):
    """依草稿模型檔名推斷 --spec-type（手動登錄若有指定 spec 則優先）。
    本 build 可用：none / draft-simple / draft-eagle3 / draft-mtp / draft-dflash / draft-dspark。"""
    if isinstance(extra, dict) and extra.get("spec"):
        return extra["spec"]
    low = os.path.basename(path).lower()
    if "mtp" in low or "assistant" in low:
        return "draft-mtp"
    if "dflash" in low:
        return "draft-dflash"
    if "dspark" in low:
        return "draft-dspark"
    if "eagle" in low:
        return "draft-eagle3"
    return "draft-simple"


FAMILY_TOKENS = ("gemma", "bonsai", "qwen", "minicpm", "spark", "phi", "mistral", "glm", "llama")


# ---------- 「自訂指令」解析與投機旗標檢查 ----------
# 本 build `llama-server.exe --help` 實查的投機旗標別名
SPEC_FLAG_ALIASES = ("--spec-type", "-md", "--model-draft", "--spec-draft-model")


def split_extra_args(text):
    """把「自訂指令」拆成 argv；引號不成對等解析失敗時，整串當一個參數（與舊行為相同）。"""
    try:
        import shlex
        parts = shlex.split(text, posix=False)
        # posix=False 會保留引號，去掉成對的引號
        return [q[1:-1] if len(q) >= 2 and q[0] == q[-1] and q[0] in ("\"", "'") else q
                for q in parts if q]
    except Exception:
        return [text]


def extra_spec_flags(parts):
    """列出 argv 裡的投機旗標：[(索引, 旗標, 值)]；支援 `--flag 值` 與 `--flag=值` 兩種寫法。"""
    out = []
    for i, tok in enumerate(parts):
        name, eq, val = tok.partition("=")
        if name not in SPEC_FLAG_ALIASES:
            continue
        if not eq and i + 1 < len(parts):
            val = parts[i + 1]
        out.append((i, name, val))
    return out


def drafter_mismatch(main_path, drafter_path):
    """草稿模型必須與主模型同家族。回傳警告字串（'' ＝ 看起來相配）。
    實測：配錯的 DF 不會友善報錯，llama-server 會直接崩潰（0xC0000005）。"""
    ml = os.path.basename(main_path).lower()
    dl = os.path.basename(drafter_path).lower()
    mf = next((t for t in FAMILY_TOKENS if t in ml), "")
    df = next((t for t in FAMILY_TOKENS if t in dl), "")
    if not mf or not df:
        return (f"無法確認 {os.path.basename(drafter_path)} 是否與主模型同家族"
                f"（建議先用「自動（依主模型配對）」）")
    if mf != df:
        return (f"DF 家族不符（主模型像 {mf}、草稿模型像 {df}）"
                f"→ llama-server 可能無法建立上下文而直接崩潰")
    return ""


def build_drafter_list():
    """回傳 (下拉顯示清單, {顯示: 路徑})。特殊值："" = 自動配對、"-" = 不使用。"""
    auto, none = "自動（依主模型配對）", "不使用外掛 DF（＝用主模型內建 MTP）"
    vals, mp = [auto, none], {auto: "", none: "-"}
    for fn, p, size in list_drafters():
        d = f"{fn}   {size / 2 ** 30:.2f} GiB"
        vals.append(d)
        mp[d] = p
    for e in load_registry():                 # 手動添加的草稿模型（DF）
        if e.get("kind") != "drafter":
            continue
        p = e["path"]
        if any(os.path.normcase(v) == os.path.normcase(p) for v in mp.values()):
            continue
        try:
            sz = f"{os.path.getsize(p) / 2 ** 30:.2f} GiB"
        except Exception:
            sz = "檔案不存在"
        d = f"[手動] {e.get('label') or os.path.basename(p)}   {sz}"
        vals.append(d)
        mp[d] = p
    for name, p, size in llm_exl3.list_models(BASE, draft=True):   # EXL3 草稿（DFlash2）
        d = llm_exl3.label(name, size, draft=True)
        vals.append(d)
        mp[d] = p
    return vals, mp

# 進階取樣參數定義：(旗標, 變數key, 標籤, 提示, 預設值)
# 預設值取自本 build `llama-server.exe --help` 實查結果
ADV_CORE = [
    ("--temp",  "temp", "Temperature", "越高越有創意、越低越穩定。llama.cpp 內建預設 0.80", "0.8"),
    ("--top-p", "topp", "Top-P",       "只從累積機率前 P 的字挑。llama.cpp 內建預設 0.95，1.0=停用", "0.95"),
    ("--top-k", "topk", "Top-K",       "只從機率最高的 K 個字挑。llama.cpp 內建預設 40，0=停用", "40"),
    ("--min-p", "minp", "Min-P",       "丟掉機率低於「最高機率×P」的字。llama.cpp 內建預設 0.05，0=停用", "0.05"),
]
ADV_OPT = [
    ("--repeat-penalty",      "rpen",   "重複懲罰",              "懲罰重複出現的字詞，1.0=不罰。預設 1.00，1.0=停用"),
    ("--repeat-last-n",       "rlastn", "重複懲罰範圍",          "往前看幾個 token 做重複懲罰。預設 64，0=停用"),
    ("--presence-penalty",    "ppen",   "Presence penalty",     "鼓勵講新內容，正值=少重複。預設 0.00，0.0=停用"),
    ("--frequency-penalty",   "fpen",   "Frequency penalty",    "按出現次數加重懲罰，負值=鼓勵重複。預設 0.00，0.0=停用"),
    ("--dry-multiplier",      "drym",   "DRY 強度",             "DRY：抑制整段鬼打牆式重複。預設 0.00，0.0=停用"),
    ("--dry-base",            "dryb",   "DRY 底數",             "DRY 指數底數，越大罰越重。預設 1.75"),
    ("--dry-allowed-length",  "dryal",  "DRY 容忍長度",         "允許重複的最短長度。預設 2"),
    ("--dry-penalty-last-n",  "dryln",  "DRY 回溯範圍",         "DRY 只看最後 n 個 token。預設 64，0=停用"),
    ("--dry-sequence-breaker", "drybr", "DRY 斷句符號",         "決定重複片段怎麼切。預設無，常見值 \\n；需與強度併用"),
    ("--xtc-probability",     "xtcp",   "XTC 機率",             "隨機剔除最可能的字以增加多樣性。預設 0.00，0.0=停用"),
    ("--xtc-threshold",       "xtct",   "XTC 門檻",             "XTC 剔除的機率門檻。預設 0.10，1.0=停用"),
    ("--typical",             "typ",    "Typical 取樣 p",       "挑「最典型」的字，平衡穩定與變化。預設 1.00，1.0=停用"),
    ("--dynatemp-range",      "dtr",    "動態溫度範圍",         "依候選機率自動調溫，避免亂選。預設 0.00，0.0=停用"),
    ("--dynatemp-exp",        "dte",    "動態溫度指數",         "動態溫度的曲線形狀。預設 1.00"),
    ("--mirostat",            "mir",    "Mirostat 模式",        "自適應取樣，自動穩定困惑度。預設 0=停用；可填 1 或 2"),
    ("--mirostat-lr",         "mirlr",  "Mirostat 學習率 eta",  "Mirostat 收斂速度。預設 0.10"),
    ("--mirostat-ent",        "mirent", "Mirostat 目標熵 tau",  "Mirostat 想維持的隨機度。預設 5.00"),
]

# 投機解碼（草稿模型 DF）專用參數。留空 = 不送出，改用 llama.cpp 內建預設。
# 預設值取自本 build `llama-server.exe --help` 實查結果。
#   n-max 官方預設是 3（不是 4！）——實測在 VRAM 小的卡上 2~3 往往比 4 快，
#   因為草稿太長的額外成本會吃掉收益，硬體越受限越明顯。
ADV_SPEC = [
    ("--spec-draft-n-max",    "sdnmax",  "草稿長度上限 (n-max)",   "一次最多草稿幾個 token。llama.cpp 預設 3。太大在 VRAM 小的卡上反而變慢"),
    ("--spec-draft-n-min",    "sdnmin",  "草稿長度下限 (n-min)",   "最少用幾個草稿 token。llama.cpp 預設 0（= 不限制）"),
    ("--spec-draft-p-split",  "sdpsplit", "草稿切分機率 (p-split)", "草稿切分機率。llama.cpp 預設 0.10"),
    ("--spec-draft-p-min",    "sdpmin",  "草稿最低機率 (p-min)",   "貪婪解碼時的最低草稿機率。llama.cpp 預設 0.00"),
    ("--spec-draft-sampling", "sdsamp",  "草稿抽樣方式",
     "probabilistic＝草稿照請求的溫度抽樣，主模型用拒絕取樣驗證，輸出分佈不變｜greedy＝草稿只取最可能的字。"
     "llama.cpp 預設 greedy。\n"
     "temp 0 時兩者相同；temp 大於 0（例如 1.0）時 probabilistic 的草稿接近主模型實際抽到的字，接受率較高（llama.cpp #30663）。"),
    ("--spec-draft-n-ubatch", "sdnub",   "草稿批次 (n-ubatch)",
     "草稿 context 一次最多處理幾個 token，調小省顯存。llama.cpp 預設 0＝跟 -ub 一樣。\n"
     "草稿的運算暫存照這個值預留，詞表越大佔越多；DFlash2 一次只草稿一個 block（8 個位置），填 128 就夠。"),
]
SPEC_SAMPLING = ("", "greedy", "probabilistic")

# 附加 n-gram 草稿（從前文抄，對應 EXL3 的 -hdt／-ngram）：併進 --spec-type 的逗號清單，可與 MTP／DF 同時用。
# 實測 Gemma4-26B（改函式後完整輸出，1678 token）：MTP 單獨 61.2 tok/s → MTP＋ngram-mod 85.2 tok/s。
NGRAM_TYPES = ("", "ngram-mod", "ngram-simple", "ngram-map-k", "ngram-map-k4v")

# MoE 權重放置（專家層）相關參數。本 build 實查旗標：
#   -ncmoe N           / --n-cpu-moe N             主模型前 N 層的專家權重放 CPU
#   --spec-draft-ncmoe / -ncmoed                   草稿模型（DF）版（本 UI 不做）
#   -ncffn N / --n-cpu-ffn N                       密集型 FFN（非 MoE 模型用）
# 只在「主模型是 MoE」時才有意義；上限 = 該模型自己的層數（header 的 block_count）。
# 留空 = 不送出該參數，完全沿用 llama.cpp 內建行為（全部照 -ngl 放 GPU）。
# 模型載入模式相關（本 build 實查旗標）：
#   -lm  / --load-mode   模型載入方式（預設 auto）
#   -lzm / --lazy-mode   特定 tensor 是否延後從磁碟讀取（需要 mmap）
# ngram-mod 草稿的門檻／長度：只在 --spec-type 含 ngram-mod 時送出
ADV_NGRAM = [
    ("--spec-ngram-mod-n-match", "ngmatch", "ngram-mod 比對長度",
     "最近幾個 token 和前文完全一樣才開始抄。llama.cpp 預設 24"),
    ("--spec-ngram-mod-n-min", "ngmin", "ngram-mod 最短草稿",
     "抄出來的片段短於這個長度就不用（改用 MTP／DF）。llama.cpp 預設 48；專家放 RAM 時 16 讓短片段也能用"),
    ("--spec-ngram-mod-n-max", "ngmax", "ngram-mod 最長草稿",
     "一次最多抄幾個 token。llama.cpp 預設 64；長前文每多 1 個約多 9 ms 驗證，拉高收益很小"),
]

# 前文快取／存檔點／聊天模板（留空 = 用 llama.cpp 預設）
ADV_CACHE = [
    ("--cache-ram", "cacheram", "前文快取上限 MiB",
     "切換對話時把 KV 暫存在 RAM，回來不用重讀。llama.cpp 預設 8192；0＝關閉。RAM 吃緊可設 4096"),
    ("--ctx-checkpoints", "ctxckpt", "存檔點數量",
     "SWA 模型（Gemma）退回舊位置要靠存檔點，每個約數十 MiB RAM。llama.cpp 預設 32"),
    ("-cms", "cms", "存檔點最小間隔",
     "每隔多少 token 存一個存檔點。llama.cpp 預設 8192；2048＝編輯／重來舊訊息時重讀較少"),
]

ADV_LOAD = [
    ("--load-mode", "loadmode", "模型載入模式 (-lm)",
     "auto＝偵測不到就退回 mmap（預設）｜mmap＝記憶體映射｜mlock＝強制常駐 RAM｜mmap+mlock＝兩者"
     "｜dio＝DirectIO｜none＝不用特殊模式"),
    ("--lazy-mode", "lazymode", "延遲讀取模式 (-lzm)",
     "on＝大型 tensor（如 per-layer embedding）改成要用才從磁碟讀｜auto＝只對大於 4GiB 的 tensor 這樣做（預設）"
     "｜off＝一律常駐。需要 mmap"),
]

ADV_LORA = [
    ("--lora", "lora", "LoRA 適配檔路徑",
     "可搭配的 LoRA adapter（.gguf）。範例：OrcaBonsai 的 refusal-direction 消融檔。"),
]

ADV_EXTRA = [
    ("", "extra_args", "自訂指令",
     "直接附加到啟動指令最後。例：--lora-scaled x.gguf:1.5 -fa on\n"
     "投機旗標（--spec-type／-md）寫這裡＝以你寫的為準，UI 不重複送自己的判斷。\n"
     "主模型沒有內建 MTP 時，只要自己帶 -md <外掛 MTP 草稿> 就能用。"),
]

ADV_MOE = [
    ("--n-cpu-moe", "ncmoe", "MoE 放 CPU 層數 (-ncmoe)",
     "把前 N 層的專家（MoE）權重留在 CPU，其餘照 -ngl 上 GPU。\n"
     "VRAM 不夠時用來「少放幾層專家上卡」換取不爆顯存；調太大生成會明顯變慢。\n"
     "填 all＝全部專家放 RAM（送 --cpu-moe），通常搭配下面的 MoE 顯卡快取。\n"
     "只在 MoE 模型有意義，N 的上限就是該模型自己的層數。"),
    ("--moe-cache-mib", "moecache", "MoE 顯卡快取 MiB (--moe-cache-mib)",
     "放在 RAM 的專家，挑最常用的複製一份到顯卡當快取（單位 MiB）。\n"
     "只對「放 CPU 的專家」有效：要搭配 -ncmoe N 或 all。\n"
     "不是額外顯存：原本放專家層的顯存改成當快取，各層最常用的專家都能在顯卡上算。\n"
     "實測 Gemma4-26B（65536、KV q4_0、MTP）：-ncmoe 12 約 32 tok/s；all＋快取 9000 約 51 tok/s；\n"
     "快取太大會溢到共用記憶體反而變慢（11000 掉到 38）。留空／0＝不用快取。"),
    ("--ubatch-size", "ubatch", "預填批次 (-ub)",
     "一次預填多少 token（llama.cpp 預設 512）。\n"
     "專家放 RAM 時，每一批都要把專家經 PCIe 搬上顯卡一次：批次越大搬越少，長文預填越快。\n"
     "代價：顯卡運算暫存跟著變大，要從 MoE 顯卡快取讓出空間。超過 2048 會自動一併送 -b。\n"
     "實測 Gemma4-26B 128K、ncmoe 24：512 約 500 tok/s；1024 約 850；2048 約 1270（1.5 萬 token 長文）。留空＝預設 512。"),
    ("--n-cpu-ffn", "ncffn", "密集 FFN 放 CPU 層數 (-ncffn)",
     "把前 N 層的「密集」FFN 權重留在 CPU。\n"
     "這是給非 MoE（dense）模型用的；MoE 模型的專家權重請用上面的 -ncmoe。"),
    ("--moe-cache-cpu-share", "moeshare", "快取未命中給 CPU 比例 (--moe-cache-cpu-share)",
     "MoE 顯卡快取滿了以後，沒命中的專家有多少比例改由 CPU 直接用 RAM 裡的權重算（0～1），其餘照舊經 PCIe 搬上顯卡。\n"
     "llama.cpp 預設 0＝全部搬上顯卡。PCIe 慢、RAM 快，或專家沒釘選在 RAM（-lm mmap）時分給 CPU 可能較快；"
     "釘選（-lm none／mlock／dio）時上傳走滿 PCIe 速度，常沒幫助。要搭配 MoE 顯卡快取才有作用。"),
]

PROFILES_FILE = os.path.join(SETTINGS_DIR, "profiles.json")     # 每顆模型的設定＋參數模板＋全域設定
SETTINGS_FILE = os.path.join(BASE, "ui-settings.json")  # 舊版格式：只在第一次轉換時讀取
PRESETS_FILE = os.path.join(BASE, "presets.json")       # 舊版格式：只在第一次轉換時讀取
LEGACY_DIR = os.path.join(BASE, "tools", "backups")     # 轉換後舊檔移到這裡

# 每顆模型各自記住的欄位（adv＝常用設定與進階設定的其餘欄位，整包記）
PROFILE_KEYS = ("mode", "ctx", "ngl", "ngld", "ctk", "ctv", "rbud", "fa", "nkvo", "think", "jinja",
                "runtime", "drafter_path")
# 參數模板不帶的欄位：跟「哪顆模型／哪套執行檔」綁在一起，套到別顆模型沒有意義
TEMPLATE_SKIP = ("runtime", "drafter_path")
TEMPLATE_SKIP_ADV = ("chattpl", "lora", "lora_scale", "exl3_runtime", "hip_nograph", "auto_restart")
STORE_VERSION = 2


def model_key(path):
    """模型設定的索引鍵：完整路徑（不分大小寫）。"""
    return os.path.normcase(os.path.abspath(path)) if path else ""


def empty_store():
    return {"version": STORE_VERSION, "last_model": "", "global": {"port": str(PORT)},
            "models": {}, "templates": {}}


def template_from(profile):
    """從一份模型設定抽出參數模板：拿掉模型、草稿、執行檔、聊天模板檔、LoRA 這些模型專屬欄位。"""
    t = {k: profile[k] for k in PROFILE_KEYS if k in profile and k not in TEMPLATE_SKIP}
    adv = profile.get("adv") if isinstance(profile.get("adv"), dict) else {}
    t["adv"] = {k: v for k, v in adv.items() if k not in TEMPLATE_SKIP_ADV}
    return t


def _legacy_profile(src):
    p = {k: src[k] for k in PROFILE_KEYS if k in src}
    th = p.get("think")
    if isinstance(th, bool):
        p["think"] = "on" if th else "off"
    p["adv"] = dict(src["adv"]) if isinstance(src.get("adv"), dict) else {}
    return p


TPL_NONE = "（不使用模板）"

TOP_KEY_LABELS = {"mode": "模式", "ctx": "Context", "ngl": "-ngl 主模型層數", "ngld": "-ngld 草稿層數",
                  "ctk": "KV 型別 K", "ctv": "KV 型別 V", "rbud": "思考預算", "fa": "Flash-Attn",
                  "nkvo": "KV 放系統 RAM", "think": "思考模式", "jinja": "Jinja 聊天模板"}


def legacy_template_of(key, tpls, bind):
    """舊版裡這顆模型對應的模板名：綁定的模板優先，其次是記錄的主模型就是這顆的模板。"""
    for bk, name in bind.items():
        if isinstance(bk, str) and isinstance(name, str) and name.strip() in tpls                 and model_key(fix_path(bk)) == key:
            return name.strip()
    for name in sorted(tpls):
        mp = tpls[name].get("model_path") if isinstance(tpls[name], dict) else None
        if isinstance(mp, str) and mp and model_key(fix_path(mp)) == key and name.strip():
            return name.strip()
    return ""


def migrate_legacy(presets, settings, runtimes=()):
    """舊版 presets.json＋ui-settings.json → 新格式（profiles.json 的內容）。

    每顆模型的設定來源，依序取第一個有的：
      1. 綁定到這顆模型的模板
      2. 記錄的主模型就是這顆的模板
      3. ui-settings.json（上次存的那顆模型）
    執行檔：來源記的那套還在就用它，否則用 runtime_of 記的那套；聊天模板檔取 chattpl_of。
    舊模板全部保留成參數模板（拿掉模型專屬欄位）。"""
    presets = presets if isinstance(presets, dict) else {}
    settings = settings if isinstance(settings, dict) else {}

    def _dict(v):
        return v if isinstance(v, dict) else {}

    tpls, bind = _dict(presets.get("templates")), _dict(presets.get("bind"))
    rt_of, ct_of = _dict(presets.get("runtime_of")), _dict(presets.get("chattpl_of"))
    runtimes = set(runtimes or ())
    sources = {}   # key -> (優先序, 路徑, 來源)

    def offer(path, src, prio):
        if not isinstance(path, str) or not path or not isinstance(src, dict):
            return
        path = fix_path(path)
        k = model_key(path)
        if k not in sources or prio < sources[k][0]:
            sources[k] = (prio, path, src)

    for name in sorted(tpls):
        t = tpls[name]
        if isinstance(t, dict):
            offer(t.get("model_path"), t, 1)
    for bk, name in bind.items():
        t = tpls.get(name)
        if not isinstance(t, dict) or not isinstance(bk, str):
            continue
        if any(c in bk for c in ("\\", "/", ":")):
            mp = t.get("model_path") if isinstance(t.get("model_path"), str) else ""
            offer(mp if mp and model_key(fix_path(mp)) == model_key(fix_path(bk)) else bk, t, 0)
    offer(settings.get("model_path"), settings, 2)

    store = empty_store()
    for k, (_prio, path, src) in sources.items():
        prof = _legacy_profile(src)
        prof["path"] = path
        rt = prof.get("runtime")
        alt = rt_of.get(k)
        if runtimes and rt not in runtimes and isinstance(alt, str) and alt in runtimes:
            prof["runtime"] = alt
        elif not isinstance(rt, str) and isinstance(alt, str):
            prof["runtime"] = alt
        ct = ct_of.get(k)
        prof["adv"]["chattpl"] = ct if isinstance(ct, str) else ""
        tn = legacy_template_of(k, tpls, bind)
        if tn:
            prof["template"] = tn
        store["models"][k] = prof
    for name, t in tpls.items():
        if isinstance(t, dict) and isinstance(name, str) and name.strip():
            store["templates"][name.strip()] = template_from(_legacy_profile(t))
    mp = settings.get("model_path")
    store["last_model"] = fix_path(mp) if isinstance(mp, str) and mp else ""
    if isinstance(settings.get("port"), str) and settings["port"].strip():
        store["global"]["port"] = settings["port"].strip()
    return store


def normalize_store(d):
    """讀進來的 profiles.json 補齊結構；格式不對回 None。"""
    if not isinstance(d, dict) or d.get("version") != STORE_VERSION:
        return None
    s = empty_store()
    s["last_model"] = d["last_model"] if isinstance(d.get("last_model"), str) else ""
    if isinstance(d.get("global"), dict):
        s["global"].update({k: v for k, v in d["global"].items() if isinstance(k, str)})
    for part in ("models", "templates"):
        if isinstance(d.get(part), dict):
            s[part] = {k: v for k, v in d[part].items() if isinstance(k, str) and isinstance(v, dict)}
    return s


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except Exception:
        return False


def load_store():
    """讀 profiles.json；沒有就從舊版 presets.json／ui-settings.json 轉換。回傳 (store, 日誌訊息)。"""
    d = _read_json(PROFILES_FILE)
    if d is not None:
        s = normalize_store(d) if d is not False else None
        if s is not None:
            return s, ""
        bad = f"{PROFILES_FILE}.bad-{time.strftime('%Y%m%d-%H%M%S')}"
        try:
            os.replace(PROFILES_FILE, bad)
        except OSError:
            bad = PROFILES_FILE
        return empty_store(), f"[設定] ⚠ profiles.json 讀不出來，已改名保留為 {os.path.basename(bad)}，目前用預設值\n"
    presets, settings = _read_json(PRESETS_FILE), _read_json(SETTINGS_FILE)
    if not isinstance(presets, dict) and not isinstance(settings, dict):
        return empty_store(), ""
    store = migrate_legacy(presets, settings, [n for n, _d in RUNTIMES])
    if not atomic_write_json(PROFILES_FILE, store):
        return store, "[設定] ⚠ 舊設定已讀入，但寫不進 profiles.json（這次照常使用）\n"
    dst = os.path.join(LEGACY_DIR, "settings-v1-" + time.strftime("%Y%m%d-%H%M%S"))
    moved = []
    for f in (PRESETS_FILE, SETTINGS_FILE):
        if os.path.exists(f):
            try:
                os.makedirs(dst, exist_ok=True)
                shutil.move(f, os.path.join(dst, os.path.basename(f)))
                moved.append(os.path.basename(f))
            except OSError:
                pass
    return store, (f"[設定] 已轉換成每模型設定：{len(store['models'])} 顆模型、{len(store['templates'])} 個參數模板"
                   + (f"；舊檔 {'、'.join(moved)} 移到 {dst}" if moved else "") + "\n")


def save_store(store):
    return atomic_write_json(PROFILES_FILE, store)


# ---------- 程序結束碼解讀（崩潰說明） ----------
_NTSTATUS = {
    0xC0000005: ("記憶體存取違規（0xC0000005）",
                 "程式讀寫了不該碰的記憶體位置，被 Windows 強制結束。"),
    0xC0000409: ("程式自行中止（0xC0000409）",
                 "llama.cpp 內部檢查失敗（GGML_ASSERT／abort）後主動結束。"),
    0xC00000FD: ("堆疊溢位（0xC00000FD）", "呼叫層數太深或區域變數太大，把堆疊用完。"),
    0xC0000374: ("記憶體堆積損毀（0xC0000374）", "程式的記憶體管理資料被寫壞。"),
    0xC000001D: ("CPU 不支援的指令（0xC000001D）",
                 "這套執行檔用到這顆 CPU 沒有的指令集（例如 AVX-512）。"),
    0xC0000135: ("找不到 DLL（0xC0000135）", "執行檔旁邊缺少必要的 DLL（ROCm／HIP 執行環境不完整）。"),
    0xC0000139: ("DLL 版本不符（0xC0000139）", "DLL 裡找不到需要的函式，多半是混用了不同版本的 DLL。"),
    0xC0000017: ("記憶體不足（0xC0000017）", "系統記憶體不夠，程式無法再配置記憶體。"),
    0xC000013A: ("被中止（0xC000013A）", "程序收到 Ctrl+C／關閉訊號。"),
}
_FRAME = re.compile(r"([\w.\-]+\.dll)\([^)]*\)\s*\+\s*0x[0-9A-Fa-f]+ byte\(s\),\s*([^\s(]+)\(\)")


def exit_code_u32(code):
    try:
        return int(code) & 0xFFFFFFFF
    except (TypeError, ValueError):
        return None


def is_crash_code(code):
    """Windows 例外結束（0xC0000000 起跳），不含 Ctrl+C。設定錯誤（exit 1）不算崩潰。"""
    c = exit_code_u32(code)
    return c is not None and c >= 0xC0000000 and c != 0xC000013A


def explain_exit(code, lines=()):
    """結束碼＋最後幾行原始輸出 → 看得懂的說明。正常結束回 None。
    回傳 {"title", "reason", "advice": [...], "frames": [(dll, 函式)], "hip_graph": bool, "crash": bool}"""
    if code in (0, None):
        return None
    lines = [str(x) for x in lines]
    text = "\n".join(lines)
    c = exit_code_u32(code)
    m = re.search(r"Exception Code:\s*0x([0-9A-Fa-f]+)", text)
    if m:
        c = int(m.group(1), 16)
    if c in _NTSTATUS:
        title, reason = _NTSTATUS[c]
    elif c is not None and c >= 0xC0000000:
        title, reason = f"Windows 例外結束（0x{c:08X}）", "程式發生例外，被 Windows 強制結束。"
    else:
        title, reason = f"結束碼 {code}", "llama-server 回報錯誤後自己結束（多半是載入失敗：檔案、顯存或參數不合）。"
    frames = [(fm.group(1), fm.group(2)) for fm in (_FRAME.search(ln) for ln in lines) if fm]
    hip_graph = "hipGraph" in text
    gpu_dll = any(d.lower().startswith(("amdhip", "ggml-hip", "ggml-cuda", "rocblas", "hipblas"))
                  for d, _f in frames)
    low = text.lower()
    advice = []
    if hip_graph:
        reason += ("崩在 AMD HIP 執行環境的 hipGraphLaunch（重播計算圖時）。這是 HIP Graph 在 Windows／RDNA4 上的"
                   "已知問題（llama.cpp issue #24961、#21967），屬偶發，跟模型檔或取樣參數無關。")
        advice.append("到「⚙ 進階設定 → 穩定性／自訂」勾「停用 HIP Graph（防崩潰）」，按 💾 存到這顆模型後重新啟動"
                      "（環境變數 GGML_CUDA_DISABLE_GRAPHS=1，生成速度約慢幾 %）")
    elif gpu_dll:
        reason += "崩在顯卡執行環境（HIP／ROCm）裡。"
        advice.append("先試勾「停用 HIP Graph（防崩潰）」；還會崩就換一套執行檔，或調小 Context／-ngl")
    if any(k in low for k in ("out of memory", "erroroutofmemory", "failed to allocate", "unable to allocate")):
        advice.append("輸出裡有記憶體不足的訊息：調小 Context、KV 改 q4_0，或把更多 MoE 專家放 RAM（-ncmoe）")
    m = re.search(r"GGML_ASSERT\((.+?)\) failed", text)
    if m:
        reason += f"觸發的檢查：GGML_ASSERT({m.group(1)})。"
    if c in (0xC0000135, 0xC0000139):
        advice.append("換一套完整的執行檔資料夾（不要混用不同 build 的 DLL）")
    if c == 0xC000001D:
        advice.append("換一套沒有用到 AVX-512 等新指令的執行檔")
    if not advice:
        err = [ln.strip() for ln in lines if re.search(r"error|failed|abort|exception", ln, re.I)]
        if err:
            advice.append("關鍵訊息：" + err[-1][:200])
        advice.append("完整內容在「📂 完整 log」")
    return {"title": title, "reason": reason, "advice": advice, "frames": frames[:8],
            "hip_graph": hip_graph, "crash": is_crash_code(c)}


proc = None  # type: subprocess.Popen | None

# 本 UI 啟動過且仍可能存活的 Popen；退出時只清理仍存活的實際物件。
_SPAWNED = set()


def _cleanup_spawned():
    for child in list(_SPAWNED):
        try:
            if child.poll() is None:
                _run(["taskkill", "/F", "/PID", str(child.pid)], timeout=15)
        except Exception:
            pass
    _SPAWNED.clear()


atexit.register(_cleanup_spawned)


def _run(cmd, timeout=20):
    """執行外部指令並回傳合併輸出（失敗回空字串）。只用於唯讀查詢與 exact-PID 終止。"""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace")
        return (r.stdout or "") + (r.stderr or "")
    except Exception:
        return ""


def pids_listening_on(port):
    """回傳正在 LISTEN 指定 TCP 埠的 PID 集合（netstat -ano，唯讀）"""
    pids = set()
    for line in _run(["netstat", "-ano", "-p", "TCP"]).splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0].upper() == "TCP" and parts[3].upper() == "LISTENING":
            if parts[1].rsplit(":", 1)[-1] == str(port) and parts[4].isdigit():
                pids.add(int(parts[4]))
    return pids


def find_llama_servers():
    """回傳 {pid: 命令列}，列出系統上所有 llama-server.exe（唯讀）"""
    out = {}
    ps = ("Get-CimInstance Win32_Process -Filter \"name='llama-server.exe'\" | "
          "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress")
    raw = _run(["powershell", "-NoProfile", "-Command", ps], timeout=30).strip()
    if not raw:
        return out
    try:
        data = json.loads(raw)
    except Exception:
        return out
    if isinstance(data, dict):
        data = [data]
    for d in data:
        try:
            out[int(d.get("ProcessId"))] = d.get("CommandLine") or ""
        except Exception:
            pass
    return out


def kill_pid(pid, log=None):
    """只依 exact PID 終止（Process Safety Rule：絕不使用 taskkill /IM <名稱>）"""
    out = _run(["taskkill", "/F", "/PID", str(pid)])
    ok = ("成功" in out) or ("SUCCESS" in out.upper())
    if log:
        log(f"[清理] taskkill /F /PID {pid} -> {'OK' if ok else out.strip()[:120]}\n")
    return ok


def wait_port_free(port, timeout=25, log=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not port_open(port):
            return True
        time.sleep(0.8)
    if log:
        log(f"[清理] 警告：埠 {port} 在 {timeout}s 內仍未釋放\n")
    return False


# 全形 -> 半形對照（中文 IME 在中文模式下打 "." 會送全形 "。"）
_FW = {chr(0xFF10 + i): chr(48 + i) for i in range(10)}
_FW.update({"。": ".", "．": ".", "｡": ".", "，": ",", "－": "-", "—": "-", "–": "-",
            "＋": "+", "　": " ", "：": ":", "％": "%", "／": "/"})


def attach_numeric(var):
    """讓數字欄位吃全形輸入：全形數字/標點自動轉半形。
    解決中文 IME 下無法輸入小數點（會被送成 "。"）的問題。"""
    st = {"busy": False}

    def _cb(*_a):
        if st["busy"]:
            return
        s = var.get()
        t = "".join(_FW.get(c, c) for c in s)
        if t != s:
            st["busy"] = True
            var.set(t)
            st["busy"] = False

    var.trace_add("write", _cb)


# 中文輸入法常把 "." 這種標點整個吃掉：Tk 只收到「有 keysym、char 為空」的事件，
# 但貼上是走 <<Paste>>，繞過鍵盤 —— 這正是「能複製貼上、鍵盤打不出來」的真因。
# 這裡依 keysym 手動補回字元。（全形字元那條路仍由 attach_numeric 轉換）
_NUM_KEY = {"period": ".", "KP_Decimal": ".", "comma": ",", "minus": "-",
            "KP_Subtract": "-", "KP_Add": "+", "KP_Insert": "0"}
# Windows 虛擬鍵碼退路（Tk 在 Windows 的 event.keycode 就是 VK 碼）：
# 110=數字鍵盤 . ｜190=主鍵盤 . ｜188=, ｜189/- ｜109=數字鍵盤 - ｜107=數字鍵盤 + ｜96=數字鍵盤 0
_NUM_KEYCODE = {110: ".", 190: ".", 188: ",", 189: "-", 109: "-", 107: "+", 96: "0"}


def numeric_key_handler(e):
    """IME 吞掉按鍵（char 為空）時，依 keysym 手動插入對應字元。"""
    if e.char:
        # NumLock 關閉時，Windows 會把數字鍵盤的「.」送成 keysym=Delete + char='.'，
        # Tk 會把它當成 Delete 鍵、把游標後的字刪掉（＝小數點打不出來又吃掉字）。
        # 這裡改成直接插入該標點，並回傳 break 擋掉 Tk 的刪除行為。
        if e.keysym == "Delete" and e.char in (".", ",", "-", "+"):
            try:
                e.widget.insert("insert", e.char)
                return "break"
            except Exception:
                return None
        return None            # 正常字元：交給 Tk 預設處理 + attach_numeric 轉全形
    c = _NUM_KEY.get(e.keysym) or _NUM_KEYCODE.get(getattr(e, "keycode", None))
    if not c:
        return None
    try:
        e.widget.insert("insert", c)
    except Exception:
        return None
    return "break"


def bind_numeric_keys(w):
    w.bind("<KeyPress>", numeric_key_handler, add="+")
    return w


def bind_numeric_tree(widget):
    """遞迴把整個視窗內所有輸入框都接上 IME 補救。"""
    for ch in widget.winfo_children():
        if isinstance(ch, (ttk.Entry, ttk.Combobox)):
            bind_numeric_keys(ch)
        bind_numeric_tree(ch)


KV_GGUF = ["f16", "q8_0", "q4_0"]
KV_EXL3 = KV_GGUF + ["q3", "q2"]   # EXL3 的 -cq 吃 2～8 位元，K／V 可分開


class Tip:
    """滑鼠停 0.5 秒才顯示說明；移開、點擊、捲動立即收起。"""
    DELAY = 500
    _shown = None
    _pending = None
    _quiet_until = 0.0

    def __init__(self, widget, text):
        self.w, self.text, self.tip, self._job = widget, text, None, None
        self.extra = ""   # 依目前引擎附加的說明（例：EXL3 不適用的原因）
        widget.bind("<Enter>", self._enter, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _enter(self, _=None):
        self._cancel()
        try:
            self._job = self.w.after(self.DELAY, self._show)
            Tip._pending = self
        except tk.TclError:
            pass

    def _cancel(self):
        if self._job:
            try:
                self.w.after_cancel(self._job)
            except tk.TclError:
                pass
            self._job = None
        if Tip._pending is self:
            Tip._pending = None

    def _show(self):
        self._job = None
        if Tip._pending is self:
            Tip._pending = None
        if self.tip or time.monotonic() < Tip._quiet_until:
            return
        body = "\n\n".join(t for t in (self.extra, self.text) if t)
        if not body:
            return
        try:
            if not self.w.winfo_viewable():
                return
            Tip.hide_all()
            tw = tk.Toplevel(self.w)
            tw.withdraw()
            tw.wm_overrideredirect(True)
            tk.Label(tw, text=body, background="#ffffe0", relief="solid", borderwidth=1, justify="left",
                     padx=6, pady=3, wraplength=int(self.w.winfo_fpixels("5.5i"))).pack()
            tw.update_idletasks()
            sw, sh = self.w.winfo_screenwidth(), self.w.winfo_screenheight()
            tw_w, tw_h = tw.winfo_reqwidth(), tw.winfo_reqheight()
            x = self.w.winfo_rootx() + 16
            y = self.w.winfo_rooty() + self.w.winfo_height() + 4
            if x + tw_w > sw - 4:
                x = max(0, sw - tw_w - 4)
            if y + tw_h > sh - 4:
                y = max(0, self.w.winfo_rooty() - tw_h - 4)
            tw.wm_geometry(f"+{x}+{y}")
            tw.deiconify()
            self.tip = tw
            Tip._shown = self
        except tk.TclError:
            self.tip = None

    def _hide(self, _=None):
        self._cancel()
        if self.tip:
            try:
                self.tip.destroy()
            except tk.TclError:
                pass
            self.tip = None
        if Tip._shown is self:
            Tip._shown = None

    @classmethod
    def hide_all(cls, quiet=0.0):
        """收起顯示中與等待中的提示框；quiet＞0 時這段時間內不彈出（捲動中）。"""
        if quiet:
            cls._quiet_until = time.monotonic() + quiet
        for t in (cls._shown, cls._pending):
            if t is not None:
                t._hide()


_DEFAULT_RE = re.compile(r"預設\s*([^\s，,。；｜）)=＝]+)")


def short_desc(text, limit=40):
    """一行短說明：取第一句（太長再切到第一個分號）；原文有「預設 X」就補在後面。"""
    t = (text or "").split("\n")[0].strip()
    first = t.split("。")[0].strip()
    if len(first) > limit:
        first = first.split("；")[0].strip()
    m = _DEFAULT_RE.search(t)
    if m and "預設" not in first:
        first += f"（預設 {m.group(1)}）"
    return first


def parse_port(value):
    """解析 TCP 埠；只接受 1..65535。"""
    try:
        port = int(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError(f"埠必須是 1–65535 的整數：{value}") from None
    if not 1 <= port <= 65535:
        raise ValueError(f"埠超出範圍 1–65535：{value}")
    return port


def port_open(port):
    try:
        port = parse_port(port)
    except ValueError:
        return False
    s = socket.socket()
    s.settimeout(0.4)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
    except OSError:
        return False
    finally:
        s.close()


def http_get(path, timeout=3, port=None):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port or PORT}{path}", timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:
        return {"_err": str(e)}


def http_post(path, obj, timeout=5, port=None):
    """POST JSON（給 /lora-adapters 動態調 LoRA 強度用，繞開 Windows 路徑冒號問題）。"""
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port or PORT}{path}",
            data=json.dumps(obj).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:
        return {"_err": str(e)}


LOG_VIEW_MAX = 3000          # 日誌畫面最多保留幾行（完整內容在 logs/）
RESTART_LIMIT = (3, 600)     # 崩潰自動重啟：600 秒內最多 3 次
_MODE_NAMES = {"normal": "Normal", "dspark": "投機解碼"}


class App:
    def __init__(self, root):
        self.root = root
        self._ui_events = queue.Queue()
        self._closed = False
        self.active_port = None
        self._api_ready_key = None
        self._engine_widgets = []   # [(欄位 key, widget, Tip, 原本 state)]：EXL3 時變灰／加說明
        self._active_lora_path = None
        self._lora_restart_note = None
        self._applying = True       # 程式自己填欄位時為 True：不算使用者改動
        self._dirty = False
        self._has_profile = False
        self._cur_key, self._cur_path = "", ""
        self._baseline = None
        self._restart_times = []
        self._restart_after = None
        self._scroll_canvases = []
        self._key_labels = {}
        self._desc_labels = []
        self.external_pid = None    # 非本 UI 啟動、但被接管的 server PID
        self._external_kill_allowed = False
        root.title(f"llama-server 控制台 — {BASE}")
        # 螢幕縮放比例（程式宣告支援高 DPI 後，像素尺寸照比例放大）
        try:
            self._f = max(1.0, float(root.winfo_fpixels("1i")) / 96.0)
        except (tk.TclError, ValueError):
            self._f = 1.0
        try:
            _df = tkfont.nametofont("TkDefaultFont")
            self._wheel_step = 3 * _df.metrics("linespace")
            self._bold = tkfont.Font(root=root, **dict(_df.actual(), weight="bold"))
        except (tk.TclError, RuntimeError):
            self._wheel_step = int(60 * self._f)
            self._bold = ("", 9, "bold")
        _sw, _sh = root.winfo_screenwidth(), root.winfo_screenheight()
        _w = min(int(860 * self._f), _sw - 40)
        _h = min(int(680 * self._f), _sh - int(70 * self._f))
        root.geometry(f"{_w}x{_h}")
        if root.winfo_x() <= 1 and root.winfo_y() <= 1:      # 沒被指定位置才置中
            root.geometry(f"+{max(0, (_sw - _w) // 2)}+{max(0, (_sh - _h) // 4)}")
        root.minsize(int(640 * self._f), int(420 * self._f))
        try:
            self._bg = ttk.Style().lookup("TFrame", "background") or None
        except tk.TclError:
            self._bg = None

        self._build_vars()
        # 上半部（模型卡＋常用設定）整塊一起捲動；分隔線可以把日誌拉到幾乎整個視窗
        pane = ttk.PanedWindow(root, orient="vertical")
        pane.pack(fill="both", expand=True, pady=(2, 0))
        self.pane = pane
        top = ttk.Frame(pane)
        pane.add(top, weight=1)
        _cv, self._top_inner = self._scroll_area(top)
        self._build_model_card(self._top_inner)
        self._build_common(self._top_inner)
        bot = ttk.Frame(pane)
        pane.add(bot, weight=1)
        ttk.Separator(bot).pack(fill="x", padx=4)
        self._build_toolbar(bot)          # 啟動列固定在日誌上緣
        self._build_log(bot)
        self._build_adv_window()
        self._apply_engine_ui()
        self._apply_exdram()

        # 所有數值欄位都吃全形輸入（中文 IME 打 "." 會送成 "。"）
        for _v in (self.ctx, self.ngl, self.ngld, self.rbud, self.port, *self.adv.values()):
            attach_numeric(_v)
        # 程式預設值（沒存過設定的模型就用這份）
        self._defaults = self._collect_profile()
        self._adv_defaults = {k: v.get() for k, v in self.adv.items()}

        # 讀設定（profiles.json；第一次會從舊版 presets.json／ui-settings.json 轉換）
        self._store, _note = load_store()
        if _note:
            self._log(_note)
        for _n in self._pending_notes:
            self._log(_n)
        _port = self._store["global"].get("port")
        if isinstance(_port, str) and _port.strip():
            self.port.set(_port.strip())
        _last = self._store.get("last_model") or ""
        _hit = self._label_for(_last) if _last else ""
        if _hit:
            self.model.set(_hit)
        self._load_model_profile(self.model_path(), quiet=True)
        self._tpl_refresh_ui()

        # 狀態列跟著這些欄位重算
        for _v in (self.drafter, self.mode, self.jinja, self.runtime, self.adv["vision"]):
            _v.trace_add("write", lambda *_a: self._sync_model_status())
        for _v in (self.ctx, self.ctk, self.ctv, self.adv["parallel"]):
            _v.trace_add("write", lambda *_a: self._sync_model_status() if self.is_exl3() else None)
        for _key in [x[0] for x in llm_exl3.PLACEMENT_FIELDS] + ["exl3_embd", "exl3_mcs_static", "exl3_runtime"] + list(llm_exl3.ACCEL_KEYS):
            if _key in self.adv:
                self.adv[_key].trace_add("write", lambda *_a: self._apply_exdram())
        self.model.trace_add("write", self._on_model_change)
        for _v in self._persist_vars():
            _v.trace_add("write", self._mark_dirty)
        for _v in self.adv.values():
            _v.trace_add("write", self._refresh_adv_summary)
        self._applying = False
        self._update_dirty()
        self._refresh_adv_summary()
        for _cv, _inner, _sb in self._scroll_canvases:
            self._bind_wheel(_inner, _cv)
            self._bind_wheel(_cv, _cv)
            self._bind_wheel(_sb, _cv)
        self._restore_window()
        self.root.after_idle(self._restore_sash)

        # 所有輸入框都接上「IME 吞按鍵」的補救（char 為空時依 keysym 補回小數點等）
        bind_numeric_tree(root)
        self.root.bind_all("<MouseWheel>", self._on_wheel_any, add="+")
        self.root.after(100, self._drain_ui_events)
        self.root.after(1500, self._poll)
        self.root.after(300, self._startup_scan)
        self.root.after(2000, self._prune_logs_tick)
        # 關閉視窗時自動收掉自己啟動的 server，避免留下孤兒
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---------- 變數 ----------
    def _build_vars(self):
        self._pending_notes = [f"[模型] 檔案已不存在，移出清單：{x}\n" for x in prune_missing_registry()]
        self._models = build_model_list()                # [(顯示, 路徑, 來源, 附加)]
        self._model_map = {d: p for d, p, _src, _e in self._models}
        self.model = tk.StringVar(value=self._models[0][0] if self._models else "")
        self._drafters, self._drafter_map = build_drafter_list()
        self.drafter = tk.StringVar(value=self._drafters[0])
        self.runtime = tk.StringVar(value=RUNTIMES[0][0] if RUNTIMES else "")
        self.mode = tk.StringVar(value="dspark")
        self.ctx = tk.StringVar(value="65536")
        self.ngl = tk.StringVar(value="all")
        self.ngld = tk.StringVar(value="all")
        self.ctk = tk.StringVar(value="q4_0")
        self.ctv = tk.StringVar(value="q4_0")
        self.rbud = tk.StringVar(value="-1")
        self.fa = tk.BooleanVar(value=True)
        self.nkvo = tk.BooleanVar(value=False)
        self.think = tk.StringVar(value="auto")
        self.jinja = tk.BooleanVar(value=True)
        self.port = tk.StringVar(value=str(PORT))
        # 設定欄位：空字串＝不送出（用 llama.cpp 內建預設）
        self.adv = {}
        for _r in ADV_CORE:
            self.adv[_r[1]] = tk.StringVar(value=_r[4])
        for _group in (ADV_OPT, ADV_SPEC, ADV_NGRAM, ADV_CACHE, ADV_MOE, ADV_LOAD, ADV_LORA, ADV_EXTRA):
            for _r in _group:
                self.adv[_r[1]] = tk.StringVar(value="")
        for _k in ("sngram", "chattpl", "rea_effort", "lora_scale", "exl3_embd", "exl3_mcs_static", "exl3_runtime",
                   "hip_nograph", "auto_restart"):
            self.adv[_k] = tk.StringVar(value="")
        self.adv["vision"] = tk.StringVar(value="off")
        for _key, _label, _help in llm_exl3.PLACEMENT_FIELDS:
            self.adv[_key] = tk.StringVar(value="")
        for _key, *_rest in llm_exl3.ACCEL_FIELDS:
            self.adv[_key] = tk.StringVar(value="")
        self.adv["parallel"] = tk.StringVar(value="2")
        self.raw_view = tk.BooleanVar(value=False)
        self._raw_view = False
        self.raw_view.trace_add("write", lambda *_a: setattr(self, "_raw_view", bool(self.raw_view.get())))

    def _persist_vars(self):
        """會存進「這顆模型的設定」的變數（加上全域的埠）。"""
        return [self.mode, self.ctx, self.ngl, self.ngld, self.ctk, self.ctv, self.rbud,
                self.fa, self.nkvo, self.think, self.jinja, self.port, self.runtime,
                self.drafter] + list(self.adv.values())

    # ---------- 啟動列 ----------
    def _build_toolbar(self, parent):
        """啟動列：固定在日誌上緣；上面的設定怎麼捲、分隔線怎麼拉都看得到。"""
        bar = ttk.Frame(parent)
        bar.pack(fill="x", padx=8, pady=(6, 2))
        self.btn_start = ttk.Button(bar, text="▶ 啟動", command=self.start)
        self.btn_start.pack(side="left", padx=(0, 4))
        Tip(self.btn_start, "啟動 server（會先檢查埠與殘留程序）。\n用的是畫面上目前的設定，不必先儲存。")
        self.btn_stop = ttk.Button(bar, text="■ 停止", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=4)
        Tip(self.btn_stop, "終止本 UI 啟動的 server 並釋放埠")
        self.btn_web = ttk.Button(bar, text="🌐 開網頁", command=self.open_web)
        self.btn_web.pack(side="left", padx=4)
        Tip(self.btn_web, "用獨立小視窗開 llama-server 內建網頁（Chromium --app 模式＋獨立 profile、不載擴充功能）。\n"
                          "找不到 Chrome/Edge 時改用系統預設瀏覽器。")
        self.lbl = ttk.Label(bar, text="狀態：未執行", foreground="#b00")
        self.lbl.pack(side="left", padx=(14, 6))
        self.lbl_speed = ttk.Label(bar, text="", foreground="#06c")
        self.lbl_speed.pack(side="right", padx=4)

    # ---------- 模型卡：主模型／草稿／執行檔／模式／設定儲存／參數模板 ----------
    def _build_model_card(self, parent):
        card = ttk.LabelFrame(parent, text="模型（每顆模型各自記住一份完整設定）")
        card.pack(fill="x", padx=8, pady=(6, 0))
        card.columnconfigure(1, weight=1)

        ttk.Label(card, text="主模型").grid(row=0, column=0, sticky="w", padx=(8, 4), pady=(4, 2))
        self.cb_model = ttk.Combobox(card, textvariable=self.model, state="readonly",
                                     values=[d for d, _p, _s, _e in self._models])
        self.cb_model.grid(row=0, column=1, sticky="ew", padx=4, pady=(4, 2))
        Tip(self.cb_model, "要載入的主模型：自動掃描 LLM-MODELS／LLM-MODELS-EXL3，加上手動添加的（models.json）。\n"
                           "選了哪顆，所有設定就換成那顆模型存過的設定；沒存過的模型是預設值。")
        _f = ttk.Frame(card)
        _f.grid(row=0, column=2, sticky="w", padx=(2, 8), pady=(4, 2))
        _b = ttk.Button(_f, text="➕ 添加", width=7, command=lambda: self._add_model("main"))
        _b.pack(side="left", padx=1)
        Tip(_b, "手動添加任意位置的 .gguf 主模型（記在 models.json）。\n不在本資料夾時會問要不要複製一份進來。")
        _b = ttk.Button(_f, text="⟳ 重掃", width=7, command=self._rescan_all)
        _b.pack(side="left", padx=1)
        Tip(_b, "重新掃描主模型與草稿清單。\n打開下拉選單時也會自動更新：檔案已刪除的項目自動移出清單。")
        _b = ttk.Button(_f, text="🗑 刪除", width=7, command=self._delete_model)
        _b.pack(side="left", padx=1)
        Tip(_b, "刪除目前選的主模型：\n・手動添加、在別的資料夾的：可只移出清單，或連檔案丟進資源回收桶\n"
                "・在 LLM-MODELS／LLM-MODELS-EXL3 裡的：丟進資源回收桶（分卷模型全部分卷一起）\n"
                "・檔案已經不在的：直接移出清單\n這顆模型存的設定一併刪除。")

        ttk.Label(card, text="草稿 DF").grid(row=1, column=0, sticky="w", padx=(8, 4), pady=2)
        self.cb_drafter = ttk.Combobox(card, textvariable=self.drafter, state="readonly", values=self._drafters)
        self.cb_drafter.grid(row=1, column=1, sticky="ew", padx=4, pady=2)
        Tip(self.cb_drafter, "投機解碼用的草稿模型（DF / DSpark / MTP）。\n"
                             "「自動」＝依主模型家族配對外掛草稿；配不到而主模型內建 MTP 時改用內建 MTP。\n"
                             "「不使用外掛 DF」＝直接用主模型內建 MTP。\n"
                             "只在模式選「投機解碼」時生效；跟著這顆模型的設定一起存。")
        _df = ttk.Frame(card)
        _df.grid(row=1, column=2, sticky="w", padx=(2, 8), pady=2)
        _b = ttk.Button(_df, text="➕ 添加", width=7, command=lambda: self._add_model("drafter"))
        _b.pack(side="left", padx=1)
        Tip(_b, "手動添加草稿模型（任何位置的 .gguf），記在 models.json")
        _b = ttk.Button(_df, text="🗑 刪除", width=7, command=self._delete_drafter)
        _b.pack(side="left", padx=1)
        Tip(_b, "刪除目前選的草稿模型（DF）：\n・手動添加、在別的資料夾的：可只移出清單，或連檔案丟進資源回收桶\n"
                "・在 LLM-MODELS／LLM-MODELS-EXL3 裡的：丟進資源回收桶\n・檔案已經不在的：直接移出清單")
        self.cb_model.configure(postcommand=self._rescan_quiet)
        self.cb_drafter.configure(postcommand=self._rescan_quiet)

        ttk.Label(card, text="執行檔").grid(row=2, column=0, sticky="w", padx=(8, 4), pady=2)
        _rf = ttk.Frame(card)
        _rf.grid(row=2, column=1, columnspan=2, sticky="ew", padx=4, pady=2)
        self.cb_runtime = ttk.Combobox(_rf, textvariable=self.runtime, width=38, state="readonly",
                                       values=[n for n, _d in RUNTIMES])
        self.cb_runtime.pack(side="left")
        self._engine_reg("runtime", self.cb_runtime, Tip(self.cb_runtime,
                         "這顆模型要用哪一套 llama-server（掃描 RUNTIMES/ 底下含 llama-server.exe 的資料夾）。\n"
                         "不同 build 支援的模型架構不同；跟著這顆模型的設定一起存。"))
        ttk.Label(_rf, text="模式").pack(side="left", padx=(18, 4))
        for _val, _lab, _tip in (
                ("normal", "Normal", "只用主模型解碼，最單純、最省資源"),
                ("dspark", "投機解碼", "用草稿模型（外掛 DF 或主模型內建 MTP）先猜、主模型驗證，猜中就省時間。\n"
                                   "兩者都沒有時以純主模型解碼啟動並在日誌提醒")):
            _rb = ttk.Radiobutton(_rf, text=_lab, value=_val, variable=self.mode)
            _rb.pack(side="left", padx=3)
            Tip(_rb, _tip)

        self.lbl_model = ttk.Label(card, text="", foreground="#666", justify="left")
        self.lbl_model.grid(row=3, column=0, columnspan=3, sticky="ew", padx=8, pady=(2, 2))
        card.bind("<Configure>", lambda e: self.lbl_model.config(wraplength=max(300, e.width - 24)))

        ttk.Separator(card).grid(row=4, column=0, columnspan=3, sticky="ew", padx=6, pady=2)
        sv = ttk.Frame(card)
        sv.grid(row=6, column=0, columnspan=3, sticky="ew", padx=6, pady=(2, 6))
        self.btn_save = ttk.Button(sv, text="💾 存到此模型", command=self._manual_save)
        self.btn_save.pack(side="left", padx=(2, 2))
        Tip(self.btn_save, "把全部設定（執行檔、草稿、模式、常用設定、進階設定）存成這顆模型的設定，連同埠。\n"
                           "下次選到這顆模型、或下次開 UI，就是這份設定。\n欄位改動不會自動存。")
        self.btn_revert = ttk.Button(sv, text="↺ 還原", width=7, command=self._revert_profile)
        self.btn_revert.pack(side="left", padx=2)
        Tip(self.btn_revert, "放棄還沒儲存的修改，回到這顆模型上次存的設定")
        self.lbl_dirty = ttk.Label(sv, text="", foreground="#666")
        self._dirty_views = [(self.lbl_dirty, self.btn_revert)]

        _tf = ttk.Frame(card)
        _tf.grid(row=5, column=0, columnspan=3, sticky="ew", padx=6, pady=(2, 2))
        ttk.Label(_tf, text="參數模板").pack(side="left", padx=(2, 4))
        self.tpl = tk.StringVar(value="")
        self.cb_tpl = ttk.Combobox(_tf, textvariable=self.tpl, width=16, state="readonly", values=[])
        self.cb_tpl.pack(side="left", padx=2)
        self.cb_tpl.bind("<<ComboboxSelected>>", lambda _e: self._tpl_apply_selected())
        Tip(self.cb_tpl, "參數模板＝一組只有參數的設定（Context、KV、取樣、投機、MoE、載入模式…），可以套到任何一顆模型，\n"
                         "同一顆模型也可以在幾個模板之間切換。不含主模型、草稿、執行檔、聊天模板檔、LoRA。\n"
                         "選了就立刻把模板參數填進來；選「（不使用模板）」參數不動，只是不再對應任何模板。\n"
                         "按「💾 存到此模型」會連同目前選的模板一起存，下次選到這顆模型就是這份設定。")
        self.lbl_tpl_state = ttk.Label(_tf, text="", foreground="#666")
        self.lbl_tpl_state.pack(side="left", padx=(4, 4))
        self._tpl_tip = Tip(self.lbl_tpl_state, "")
        self.btn_tpl_save = ttk.Button(_tf, text="💾 存回模板", command=self._tpl_save_back, state="disabled")
        self.btn_tpl_save.pack(side="left", padx=2)
        Tip(self.btn_tpl_save, "把目前的參數寫進選的這個模板，模板原本的值改成畫面上的值。\n"
                               "按下會先列出「模板原本 → 改成」讓你確認。已經存過的各模型設定不會跟著變。")
        _b = ttk.Button(_tf, text="＋ 另存新模板", command=self._tpl_save_as)
        _b.pack(side="left", padx=2)
        Tip(_b, "把目前的參數存成一個新的具名模板")
        _b = ttk.Button(_tf, text="🗑", width=3, command=self._tpl_delete)
        _b.pack(side="left", padx=(2, 0))
        Tip(_b, "刪除選的模板（不影響各模型已存的設定）")
        self.lbl_dirty.pack(side="left", padx=(8, 4))      # 最後 pack：視窗窄時讓它縮，模板列保持完整

    # ---------- 常用設定（主畫面） ----------
    def _build_common(self, parent):
        p = ttk.LabelFrame(parent, text="常用設定")
        p.pack(fill="x", padx=8, pady=(6, 6))
        p.columnconfigure(2, weight=1)
        self._wrap_watch(p)
        _cb = ttk.Combobox(p, textvariable=self.ctx, width=12,
                           values=["4096", "8192", "16384", "32768", "65536", "98304", "131072"])
        self._field(p, "Context", _cb, "每一路可用的 token 數", key="ctx",
                    tip="-c：每一路各自可使用的 token 容量。\n總 KV 容量＝Context × 同時生成數。")
        self.cb_parallel = ttk.Combobox(p, textvariable=self.adv["parallel"], width=12, state="readonly",
                                        values=[str(n) for n in range(1, 9)])
        self._field(p, "同時生成數", self.cb_parallel, "同時處理幾個請求；每一路各有完整 Context",
                    tip="-np：1～8 路，權重共用。\n例：65536 × 2 路＝總 KV 131072 token。")
        _cb = ttk.Combobox(p, textvariable=self.ngl, width=12, values=["all", "auto", "999", "64", "48", "32"])
        self._field(p, "-ngl 主模型層數", _cb, "放 GPU 的層數；all／auto＝交給 llama.cpp", key="ngl",
                    tip="主模型放 GPU 的層數。\nall／auto＝不指定，由 llama.cpp 依顯存決定；填數字＝強制指定。")
        _cb = ttk.Combobox(p, textvariable=self.ngld, width=12, values=["all", "auto", "999", "32", "16", "0"])
        self._field(p, "-ngld 草稿層數", _cb, "草稿模型放 GPU 的層數（投機解碼才用）", key="ngld")
        _kv = ttk.Frame(p)
        self._kv_boxes = []
        for _i, _var in enumerate((self.ctk, self.ctv)):
            if _i:
                ttk.Label(_kv, text="/").pack(side="left", padx=4)
            _c = ttk.Combobox(_kv, textvariable=_var, width=6, state="readonly", values=KV_GGUF)
            _c.pack(side="left")
            self._kv_boxes.append(_c)
        self._field(p, "KV 型別 K / V", _kv, "q4_0 最省、f16 最精確",
                    tip="KV 快取格式（-ctk／-ctv）：q4_0 最省、q8_0 折衷、f16 最精確。\nEXL3 另有 q3／q2（例：K q4_0＋V q2）。")
        _of = ttk.Frame(p)
        for _key, _txt, _var, _tip in (
                ("fa", "Flash-Attn", self.fa, "-fa on：加速注意力計算並省記憶體，建議常開"),
                ("nkvo", "KV 放系統 RAM", self.nkvo, "-nkvo：KV 改放主記憶體，可跑大 Context，但生成變慢"),
                ("jinja", "Jinja 聊天模板", self.jinja,
                 "--jinja：用模型內建的 Jinja 聊天模板（Gemma 等新模型需要）。\n取消勾選＝送 --no-jinja")):
            _chk = ttk.Checkbutton(_of, text=_txt, variable=_var)
            _chk.pack(side="left", padx=(0, 14))
            self._engine_reg(_key, _chk, Tip(_chk, _tip))
        self._field(p, "選項", _of)
        _of.grid_configure(columnspan=2)
        _cb = ttk.Combobox(p, textvariable=self.think, width=12, state="readonly", values=["auto", "on", "off"])
        self._field(p, "思考模式", _cb, "auto＝依聊天模板｜on＝先思考｜off＝直接回答",
                    tip="-rea / --reasoning [on|off|auto]，本 build 預設 auto。")
        _cb = ttk.Combobox(p, textvariable=self.adv["rea_effort"], width=12,
                           values=["", "default", "minimal", "low", "medium", "high", "xhigh", "max"])
        self._field(p, "思考強度", _cb, "空白＝不送；模型的聊天模板要認得才有效",
                    tip="--reasoning-effort，可自由輸入（少數模型模板有自訂層級）。\n"
                        "跟「思考預算」不同：這是語意層級，預算是硬性 token 上限。")
        _cb = ttk.Combobox(p, textvariable=self.rbud, width=12,
                           values=["-1", "0", "64", "128", "256", "512", "1024", "2048", "4096"])
        self._field(p, "思考預算", _cb, "-1＝不限｜0＝不思考；越小回覆越快", key="rbud",
                    tip="--reasoning-budget：思考最多用幾個 token。\n-1＝不限，0＝立即結束思考。")
        _cb = ttk.Combobox(p, textvariable=self.adv["vision"], width=12, state="readonly",
                           values=list(llm_exl3.VISION_MODES))
        self._field(p, "視覺（看圖）", _cb, "off｜gpu＝放顯卡（快）｜ram＝放 RAM（省顯存）", key="vision",
                    tip="off＝不載入｜gpu＝視覺塔放顯卡（最快）｜ram＝放系統 RAM，看圖時才用（幾乎不佔顯存）\n"
                        "EXL3：--vision off|gpu|ram\nGGUF：自動找配這顆模型的 mmproj 檔 → --mmproj；ram 再加 --no-mmproj-offload")
        _e = ttk.Entry(p, textvariable=self.port, width=12)
        self._field(p, "埠", _e, "網頁／API 用的埠，全部模型共用",
                    tip="llama-server 監聽的埠：http://127.0.0.1:埠/\n網頁按鈕與用戶端都用這個埠。存檔時一起存，但不屬於個別模型。")
        r = p.grid_size()[1]
        ttk.Separator(p).grid(row=r, column=0, columnspan=3, sticky="ew", padx=6, pady=(4, 2))
        _af = ttk.Frame(p)
        _af.grid(row=r + 1, column=0, columnspan=3, sticky="ew", padx=6, pady=(2, 6))
        _b = ttk.Button(_af, text="⚙ 進階設定…", command=self._adv_show)
        _b.pack(side="left")
        Tip(_b, "另開視窗：取樣、投機解碼、記憶體與載入、聊天模板／LoRA、穩定性／自訂指令（EXL3 模型另有 EXL3 頁）。\n"
                "跟常用設定一樣存在這顆模型，按 💾 儲存。")
        self.lbl_adv_sum = ttk.Label(_af, text="", foreground="#666")
        self.lbl_adv_sum.pack(side="left", padx=10)

    # ---------- 進階設定視窗 ----------
    def _build_adv_window(self):
        w = tk.Toplevel(self.root)
        w.withdraw()
        w.title("進階設定")
        w.transient(self.root)
        w.protocol("WM_DELETE_WINDOW", self._adv_hide)
        w.bind("<Escape>", lambda _e: self._adv_hide())
        self.advwin = w
        self._adv_placed = False
        bar = ttk.Frame(w)
        bar.pack(side="bottom", fill="x", padx=8, pady=(4, 8))
        _b = ttk.Button(bar, text="💾 存到此模型", command=self._manual_save)
        _b.pack(side="left")
        Tip(_b, "跟主視窗的 💾 相同：把全部設定存成目前這顆模型的設定")
        _rv = ttk.Button(bar, text="↺ 還原", width=7, command=self._revert_profile)
        _rv.pack(side="left", padx=4)
        Tip(_rv, "放棄還沒儲存的修改，回到這顆模型上次存的設定")
        ttk.Button(bar, text="關閉", command=self._adv_hide).pack(side="right")
        _ld = ttk.Label(bar, text="", foreground="#666")
        _ld.pack(side="left", padx=8)
        self._dirty_views.append((_ld, _rv))
        self.lbl_adv_model = ttk.Label(w, text="", foreground="#06c")
        self.lbl_adv_model.pack(fill="x", padx=12, pady=(8, 0))
        nb = ttk.Notebook(w)
        nb.pack(fill="both", expand=True, padx=8, pady=(4, 2))
        self.nb = nb

        # 取樣
        p = self._page(nb, "取樣")
        self._section(p, "基本取樣（一定會送出；清空＝用 llama.cpp 預設）")
        self._adv_rows(p, ADV_CORE)
        self._section(p, "重複懲罰")
        self._adv_rows(p, [r for r in ADV_OPT if r[1] in ("rpen", "rlastn", "ppen", "fpen")])
        self._section(p, "DRY（強度和斷句符號都要填才會生效）")
        self._adv_rows(p, [r for r in ADV_OPT if r[1].startswith("dry")])
        self._section(p, "其他取樣")
        self._adv_rows(p, [r for r in ADV_OPT if r[1] in ("xtcp", "xtct", "typ", "dtr", "dte", "mir", "mirlr", "mirent")])
        r = p.grid_size()[1]
        _bf = ttk.Frame(p)
        _bf.grid(row=r, column=0, columnspan=3, sticky="w", padx=6, pady=(8, 6))
        _b = ttk.Button(_bf, text=f"清空可選 {len(ADV_OPT)} 項", command=self._clear_optional)
        _b.pack(side="left")
        Tip(_b, "清掉重複懲罰、DRY、其他取樣；保留基本取樣 4 項")

        # 投機解碼
        p = self._page(nb, "投機解碼")
        self._note(p, "只在模式選「投機解碼」時生效；空白＝llama.cpp 預設",
                   tip="n-max 官方預設 3；顯存小的卡 2～3 常比 4 快，可自己從 1 掃到 6 找最快值。")
        for _r in ADV_SPEC:
            if _r[1] == "sdsamp":
                _cb = ttk.Combobox(p, textvariable=self.adv["sdsamp"], values=list(SPEC_SAMPLING),
                                   state="readonly", width=14)
                self._field(p, _r[2], _cb, "temp 大於 0 建議 probabilistic（預設 greedy）", key=_r[1],
                            tip=f"{_r[0]}\n{_r[3]}")
            else:
                self._adv_rows(p, [_r])
        self._section(p, "附加 n-gram（從前文抄草稿，可和 MTP／DF 同時用）")
        _cb = ttk.Combobox(p, textvariable=self.adv["sngram"], values=list(NGRAM_TYPES), state="readonly", width=14)
        self._field(p, "附加 n-gram", _cb, "空白＝不用；建議 ngram-mod", key="sngram",
                    tip="--spec-type 併入 ngram-*：輸出和前文重複時（改程式、引用原文）直接抄一段當草稿。")
        for _r in ADV_NGRAM:
            self._field(p, _r[2], ttk.Entry(p, textvariable=self.adv[_r[1]], width=14),
                        _r[3], key=_r[1], tip=f"{_r[0]}\n{_r[3]}\n（附加 n-gram 選 ngram-mod 才送）")

        # 記憶體與載入
        p = self._page(nb, "記憶體與載入")
        self._section(p, "MoE 專家放置（只對 MoE 模型有意義）")
        self.ncmoe = ttk.Entry(p, textvariable=self.adv["ncmoe"], width=14)
        self._field(p, "MoE 放 CPU 層數", self.ncmoe, "前 N 層專家放 RAM｜all＝全部放 RAM",
                    key="ncmoe", tip=ADV_MOE[0][3])
        self.moecache = ttk.Entry(p, textvariable=self.adv["moecache"], width=14)
        self._field(p, "MoE 顯卡快取 MiB", self.moecache, "常用專家複製到顯卡（搭配 all 最有效）",
                    key="moecache", tip=ADV_MOE[1][3])
        self.moeshare = ttk.Entry(p, textvariable=self.adv["moeshare"], width=14)
        self._field(p, "快取未命中給 CPU 比例", self.moeshare, "0～1：沒命中的專家分給 CPU 算（預設 0）",
                    key="moeshare", tip=next(r[3] for r in ADV_MOE if r[1] == "moeshare"))
        self.ubatch = ttk.Entry(p, textvariable=self.adv["ubatch"], width=14)
        self._field(p, "預填批次 (-ub)", self.ubatch, "專家放 RAM 時越大預填越快（預設 512）",
                    key="ubatch", tip=ADV_MOE[2][3])
        self.ncffn = ttk.Entry(p, textvariable=self.adv["ncffn"], width=14)
        self._field(p, "密集 FFN 放 CPU 層數", self.ncffn, "給 dense 模型用；MoE 請用 -ncmoe",
                    key="ncffn", tip=ADV_MOE[3][3])
        self._section(p, "模型載入方式")
        for (_flag, _key, _lab, _hint), _vals, _short in zip(ADV_LOAD, (
                ["", "auto", "mmap", "mlock", "mmap+mlock", "dio", "none"], ["", "auto", "on", "off"]),
                ("mmap＝映射｜mlock＝常駐 RAM｜dio＝DirectIO（預設 auto）",
                 "on＝大型 tensor 要用才從磁碟讀；需要 mmap（預設 auto）")):
            self._field(p, _lab, ttk.Combobox(p, textvariable=self.adv[_key], values=_vals, width=12),
                        _short, key=_key, tip=f"{_flag}\n{_hint}")
        self._note(p, "-lm mmap 搭配 -lzm on：大型 tensor 不常駐，可明顯降低 RAM 佔用")
        self._section(p, "前文快取（多輪對話不用重讀前文）")
        self._adv_rows(p, ADV_CACHE)

        # 聊天模板與 LoRA
        p = self._page(nb, "聊天模板／LoRA")
        self._section(p, "聊天模板檔（只屬於這顆模型，不進參數模板）")
        self._file_field(p, "聊天模板檔", "chattpl", "選擇聊天模板檔",
                         [("Jinja 模板", "*.jinja"), ("所有檔案", "*.*")],
                         "空白＝用模型內建模板",
                         "--chat-template-file；空白＝用模型內建模板。\nGemma4 保留舊輪思考：用 "
                         "tools\\gemma4_keep_thinking.py <模型.gguf> 產生，放在 LLM-MODELS\\templates",
                         initialdir=os.path.join(LLM_MODELS, "templates"))
        self._section(p, "LoRA（只屬於這顆模型，不進參數模板）")
        self._file_field(p, "LoRA 適配檔", "lora", "選擇 LoRA 適配檔",
                         [("GGUF 適配檔", "*.gguf"), ("所有檔案", "*.*")],
                         "基底模型要相符才有效",
                         "--lora <路徑>；LoRA 綁在特定基底模型上，基底不符會載入報錯或完全無效")
        _cb = ttk.Combobox(p, textvariable=self.adv["lora_scale"], width=12,
                           values=["", "0.5", "1.0", "1.5", "2.0", "2.5", "3.0"])
        self._field(p, "LoRA 強度", _cb, "空白＝1.0；啟動後套用，不用重啟", key="lora_scale",
                    tip="0＝原始模型、1＝官方建議、2＝連頑固題材也翻、3+＝開始崩壞。\n"
                        "啟動後用 POST /lora-adapters 套用（--lora-scaled 的 FNAME:SCALE 在 Windows 會和「D:」衝突）。")

        # 穩定性與自訂
        p = self._page(nb, "穩定性／自訂")
        self._section(p, "穩定性（只影響 llama-server）")
        _chk = ttk.Checkbutton(p, text="停用 HIP Graph（防崩潰）", variable=self.adv["hip_nograph"],
                               onvalue="1", offvalue="")
        self._check_row(p, _chk, "避開 hipGraphLaunch 偶發崩潰；生成約慢幾 %")
        self._engine_reg("hip_nograph", _chk, Tip(_chk, "啟動時加環境變數 GGML_CUDA_DISABLE_GRAPHS=1。\n"
                                                       "避開 Windows／RDNA4 上 hipGraphLaunch 的偶發崩潰"
                                                       "（0xC0000005，llama.cpp #24961、#21967）。\n"
                                                       "勾了之後每次啟動都會在日誌寫一行確認；跟著這顆模型的設定一起存。"))
        _chk = ttk.Checkbutton(p, text="崩潰後自動重啟", variable=self.adv["auto_restart"], onvalue="1", offvalue="")
        self._check_row(p, _chk, f"5 秒後用同一組設定重啟；{RESTART_LIMIT[1] // 60} 分鐘內最多 {RESTART_LIMIT[0]} 次")
        Tip(_chk, "server 因 Windows 例外（0xC…）結束時才重啟。\n按「■ 停止」或設定錯誤（exit 1）不會重啟。\n"
                  "跟著這顆模型的設定一起存。")
        self._section(p, "自訂指令（附加在啟動指令最後面）")
        _e = ttk.Entry(p, textvariable=self.adv["extra_args"], width=64)
        r = p.grid_size()[1]
        ttk.Label(p, text="自訂參數").grid(row=r, column=0, sticky="w", padx=(8, 6), pady=3)
        _e.grid(row=r, column=1, columnspan=2, sticky="ew", padx=4, pady=3)
        self._engine_reg("extra_args", _e, Tip(_e, "原樣接在整條指令最後，用空白拆參數；含空白的路徑用雙引號包住。\n"
                                                    "打錯的旗標會讓 llama-server 啟動失敗（錯誤會顯示在日誌）。"))
        self._note(p, "例：--no-mmap。寫了 --spec-type／-md 就以你寫的為準",
                   tip="例：--no-mmap　或　--lora-scaled \"D:\\my loras\\x.gguf:1.5\"\n"
                       "投機旗標（--spec-type／-md）寫在這裡＝以你寫的為準。\n"
                       "主模型沒有內建 MTP 又沒帶 -md 卻寫 --spec-type draft-mtp 的組合一定失敗，啟動前會移除並說明。")
        self._section(p, "工具")
        r = p.grid_size()[1]
        _bf = ttk.Frame(p)
        _bf.grid(row=r, column=0, columnspan=3, sticky="w", padx=6, pady=(2, 8))
        _b = ttk.Button(_bf, text="預覽完整指令", command=self._preview_cmd)
        _b.pack(side="left", padx=(0, 6))
        Tip(_b, "用目前的設定組出啟動指令（含環境變數），不啟動")
        _b = ttk.Button(_bf, text="🧹 參數全部清空", command=self._clear_all)
        _b.pack(side="left")
        Tip(_b, "取樣、投機、MoE、載入模式、快取、LoRA、聊天模板、自訂指令全部清成空白（用 llama.cpp 內建預設）")

        # EXL3（只在主模型是 EXL3 時顯示）
        p = self._page(nb, "EXL3")
        self._exl3_outer = self._last_outer
        self._build_exl3_page(p)

    def _adv_show(self, tab=None):
        w = self.advwin
        if not self._adv_placed:
            self._adv_placed = True
            g = self._ui_saved().get("adv_geometry")
            if not (isinstance(g, str) and self._geometry_ok(g)):
                f = self._f
                ww = min(int(800 * f), self.root.winfo_screenwidth() - 40)
                hh = min(int(620 * f), self.root.winfo_screenheight() - int(80 * f))
                x = min(self.root.winfo_rootx() + int(80 * f), max(0, self.root.winfo_screenwidth() - ww - 20))
                y = max(0, min(self.root.winfo_rooty() + int(40 * f), self.root.winfo_screenheight() - hh - 60))
                g = f"{ww}x{hh}+{x}+{y}"
            w.geometry(g)
        self._update_adv_title()
        if tab is not None:
            try:
                self.nb.select(tab)
            except tk.TclError:
                pass
        w.deiconify()
        w.lift()
        w.focus_set()

    def _adv_hide(self):
        Tip.hide_all()
        self.advwin.withdraw()

    def _update_adv_title(self):
        lab = getattr(self, "lbl_adv_model", None)
        if lab is None:
            return
        mp = self.model_path()
        name = os.path.basename(mp.rstrip("\\/")) if mp else "（沒有選模型）"
        try:
            lab.config(text=f"套用在：{name}（跟常用設定一樣存在這顆模型）")
            self.advwin.title(f"進階設定 — {name}")
        except tk.TclError:
            pass

    # 進階設定摘要（主畫面「⚙ 進階設定…」旁邊）
    _ADV_GROUPS = (
        ("投機解碼", [r[1] for r in ADV_SPEC + ADV_NGRAM] + ["sngram"]),
        ("記憶體與載入", [r[1] for r in ADV_MOE + ADV_LOAD + ADV_CACHE]),
        ("聊天模板／LoRA", ["chattpl", "lora", "lora_scale"]),
        ("自訂指令", ["extra_args"]),
    )

    def _adv_summary(self):
        a = self.adv
        parts = []
        core = "、".join(f"{_f.lstrip('-')} {a[k].get().strip()}"
                        for _f, k, *_r in ADV_CORE if a[k].get().strip())
        opt = sum(1 for r in ADV_OPT if a[r[1]].get().strip())
        if core or opt:
            parts.append("取樣：" + (core or "全用預設") + (f"＋{opt} 項" if opt else ""))
        for name, keys in self._ADV_GROUPS:
            n = sum(1 for k in keys if k in a and a[k].get().strip())
            if n:
                parts.append(f"{name} {n} 項")
        flags = [t for k, t in (("hip_nograph", "停用 HIP Graph"), ("auto_restart", "崩潰自動重啟"))
                 if a[k].get().strip()]
        if flags:
            parts.append("、".join(flags))
        if self.is_exl3():
            n = sum(1 for k in [x[0] for x in llm_exl3.PLACEMENT_FIELDS] + list(llm_exl3.ACCEL_KEYS)
                    + ["exl3_embd", "exl3_mcs_static", "exl3_runtime"] if k in a and a[k].get().strip())
            if n:
                parts.append(f"EXL3 {n} 項")
        return "｜".join(parts) if parts else "全部用 llama.cpp 預設"

    def _refresh_adv_summary(self, *_a):
        if getattr(self, "_sum_job", None):
            return

        def _do():
            self._sum_job = None
            try:
                self.lbl_adv_sum.config(text=self._adv_summary())
            except (tk.TclError, AttributeError):
                pass
        self._sum_job = self.root.after_idle(_do)

    # ---------- 版面元件 ----------
    def _scroll_area(self, parent, padding=0):
        """可上下捲動的區域（Canvas＋捲軸）；回傳 (canvas, 內層 Frame)。內容比可視高度短時不捲。"""
        cv = tk.Canvas(parent, highlightthickness=0, borderwidth=0, yscrollincrement=1)
        if self._bg:
            cv.configure(background=self._bg)
        sb = ttk.Scrollbar(parent, orient="vertical", command=cv.yview)
        cv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        cv.pack(side="left", fill="both", expand=True)
        inner = ttk.Frame(cv, padding=padding)
        win = cv.create_window((0, 0), window=inner, anchor="nw")

        def _region(_e=None):
            try:
                h = max(inner.winfo_reqheight(), cv.winfo_height())
                cv.configure(scrollregion=(0, 0, cv.winfo_width(), h))
            except tk.TclError:
                pass

        def _cv_cfg(e):
            cv.itemconfigure(win, width=e.width)
            _region()
        inner.bind("<Configure>", _region, add="+")
        cv.bind("<Configure>", _cv_cfg)
        cv._target = None
        cv._anim = None
        self._scroll_canvases.append((cv, inner, sb))
        return cv, inner

    def _page(self, nb, title):
        """進階設定視窗的一頁；回傳內層 Frame（欄位用 grid：0 標籤、1 輸入、2 說明）。"""
        outer = ttk.Frame(nb)
        nb.add(outer, text=title)
        _cv, inner = self._scroll_area(outer, padding=(2, 4, 2, 4))
        inner.columnconfigure(2, weight=1)
        self._wrap_watch(inner)
        self._last_outer = outer
        return inner

    def _wrap_watch(self, page):
        def _cfg(e, page=page):
            if getattr(page, "_wrap_w", None) != e.width:
                page._wrap_w = e.width
                self.root.after_idle(self._rewrap, page)
        page.bind("<Configure>", _cfg, add="+")

    def _desc(self, page, text, row, col=2, span=1, tip=None):
        lab = ttk.Label(page, text=text, foreground="#666", justify="left", wraplength=int(560 * self._f))
        lab.grid(row=row, column=col, columnspan=span, sticky="w", padx=6, pady=2)
        self._desc_labels.append((lab, col))
        if tip:
            Tip(lab, tip)
        return lab

    def _section(self, page, text):
        r = page.grid_size()[1]
        ttk.Label(page, text=text, font=self._bold).grid(
            row=r, column=0, columnspan=3, sticky="w", padx=6, pady=(10 if r else 4, 2))

    def _note(self, page, text, tip=None):
        r = page.grid_size()[1]
        self._desc(page, text, r, col=0, span=3, tip=tip).grid_configure(padx=8)

    def _field(self, page, label, widget, desc="", key=None, tip=None):
        """一列：標籤＋輸入元件＋一行短說明；完整說明在提示框（滑鼠停 0.5 秒）。
        key 有給就登記到引擎切換（EXL3 不適用時變灰）。"""
        r = page.grid_size()[1]
        short = short_desc(desc) if desc else ""
        full = tip or (desc if desc and desc != short else None)
        ttk.Label(page, text=label).grid(row=r, column=0, sticky="w", padx=(8, 6), pady=3)
        widget.grid(row=r, column=1, sticky="w", padx=4, pady=3)
        if short:
            self._desc(page, short, r, tip=full)
        if key:
            self._key_labels.setdefault(key, label)
            return self._engine_reg(key, widget, Tip(widget, full) if full else None)
        if full:
            return Tip(widget, full)
        return None

    def _adv_rows(self, page, rows):
        for r in rows:
            _flag, _key, _lab, _hint = r[0], r[1], r[2], r[3]
            self._field(page, _lab, ttk.Entry(page, textvariable=self.adv[_key], width=14),
                        _hint, key=_key, tip=f"{_flag}\n{_hint}" if _flag else _hint)

    def _file_field(self, page, label, key, title, types, short, full, initialdir=None):
        r = page.grid_size()[1]
        ttk.Label(page, text=label).grid(row=r, column=0, sticky="w", padx=(8, 6), pady=3)
        f = ttk.Frame(page)
        f.grid(row=r, column=1, columnspan=2, sticky="ew", padx=4, pady=3)
        e = ttk.Entry(f, textvariable=self.adv[key], width=58)
        e.pack(side="left", fill="x", expand=True)

        def _pick():
            d0 = initialdir() if callable(initialdir) else initialdir
            p = filedialog.askopenfilename(title=title, filetypes=types,
                                           initialdir=d0 if d0 and os.path.isdir(d0) else None)
            if p:
                self.adv[key].set(os.path.normpath(p))
        b1 = ttk.Button(f, text="📂", width=3, command=_pick)
        b1.pack(side="left", padx=(4, 0))
        b2 = ttk.Button(f, text="✕", width=3, command=lambda: self.adv[key].set(""))
        b2.pack(side="left", padx=(2, 0))
        self._engine_reg(key, e, Tip(e, full))
        self._engine_reg(key, b1)
        self._engine_reg(key, b2)
        self._note(page, short, tip=full)

    def _build_exl3_page(self, p):
        self._note(p, "只在主模型是 EXL3 資料夾時使用；改動後重新啟動 server")
        _rt_names = ["自動（新版優先）"] + [n for n, _p in llm_exl3.list_runtimes(BASE)]
        self._rt_display = tk.StringVar()
        _rtf = ttk.Frame(p)
        _rt = ttk.Combobox(_rtf, textvariable=self._rt_display, values=_rt_names, width=26, state="readonly")
        _rt.pack(side="left")

        def _rt_from_var(*_a):
            v = self.adv["exl3_runtime"].get()
            self._rt_display.set(v if v in _rt_names else _rt_names[0])

        def _rt_to_var(*_a):
            v = self._rt_display.get()
            self.adv["exl3_runtime"].set("" if v == _rt_names[0] else v)
        _rt.bind("<<ComboboxSelected>>", _rt_to_var)
        self.adv["exl3_runtime"].trace_add("write", _rt_from_var)
        _rt_from_var()
        self._field(p, "EXL3 Runtime", _rtf)
        _rtf.grid_configure(columnspan=2)
        self._engine_reg("exl3_runtime", _rt, Tip(_rt, llm_exl3.RUNTIME_HELP))
        self._rt_now = ttk.Label(_rtf, foreground="#666")
        self._rt_now.pack(side="left", padx=10)
        self._section(p, "放置（DRAM／CPU）")
        for _key, _label, _help in llm_exl3.PLACEMENT_FIELDS:
            self._field(p, _label, ttk.Entry(p, textvariable=self.adv[_key], width=12),
                        _help.split("\n")[0], key=_key, tip=_help)
        _embd_help = "不把完整 token embedding 表常駐系統 RAM；每次 forward 從檔案映射讀所需列。未勾選＝runtime 預設。"
        _embd = ttk.Checkbutton(p, text="Embedding 逐次讀取 (-embd)", variable=self.adv["exl3_embd"], onvalue="1", offvalue="")
        self._check_row(p, _embd, short_desc(_embd_help))
        self._engine_reg("exl3_embd", _embd, Tip(_embd, _embd_help))
        _mcss = ttk.Checkbutton(p, text="-mcs 專家位置固定（不動態調度）", variable=self.adv["exl3_mcs_static"],
                                onvalue="1", offvalue="")
        self._check_row(p, _mcss, short_desc(llm_exl3.MCS_STATIC_HELP))
        self._engine_reg("exl3_mcs_static", _mcss, Tip(_mcss, llm_exl3.MCS_STATIC_HELP))
        self._section(p, "加速／快取／草稿")
        for _key, _label, _kind, _help in llm_exl3.ACCEL_FIELDS:
            _short = getattr(llm_exl3, "ACCEL_SHORT", {}).get(_key) or _help.split("\n")[0]
            if _kind == "check":
                _w = ttk.Checkbutton(p, text=_label, variable=self.adv[_key], onvalue="1", offvalue="")
                self._check_row(p, _w, short_desc(_short))
                self._engine_reg(_key, _w, Tip(_w, _help))
            elif _key == "exl3_dcd":
                _e = ttk.Entry(p, textvariable=self.adv[_key], width=48)
                self._field(p, _label, _e, key=_key, tip=_help)
                _e.grid_configure(columnspan=2)
                self._desc(p, short_desc(_short), p.grid_size()[1], col=0, span=3,
                           tip=_help).grid_configure(padx=(30, 6), pady=(0, 4))
            else:
                self._field(p, _label, ttk.Entry(p, textvariable=self.adv[_key], width=12),
                            _short, key=_key, tip=_help)

    def _check_row(self, p, w, desc):
        """勾選框占整列、說明縮排放下一行（勾選文字長時不會把說明欄擠到右邊）。"""
        r = p.grid_size()[1]
        w.grid(row=r, column=0, columnspan=3, sticky="w", padx=(8, 6), pady=(4, 0))
        self._desc(p, desc, r + 1, col=0, span=3).grid_configure(padx=(30, 6), pady=(0, 4))

    def _apply_exdram(self):
        """EXL3 頁頂端顯示實際會用的 runtime。"""
        lab = getattr(self, "_rt_now", None)
        if lab is None:
            return
        rt = self._exl3_rt() if hasattr(self, "adv") else EXL3_RUNTIME
        try:
            lab.config(text="目前使用：" + (os.path.basename(rt) if rt else "（沒有 EXL3 runtime）"))
        except tk.TclError:
            pass

    def _sync_exl3_tab(self, exl3):
        """EXL3 頁只在主模型是 EXL3 時出現。"""
        nb, o = getattr(self, "nb", None), getattr(self, "_exl3_outer", None)
        if nb is None or o is None:
            return
        try:
            if exl3:
                nb.add(o)
            else:
                nb.hide(o)
        except tk.TclError:
            pass

    def _rewrap(self, page):
        """說明文字依這一頁說明欄實際的起點和寬度換行，不被右邊裁掉。"""
        try:
            w = page.winfo_width()
            if w < 100:
                return
            for lab, col in self._desc_labels:
                if lab.master is page:
                    x = page.grid_bbox(col, 0)[0] if col else 0
                    pad = lab.grid_info().get("padx", 0)
                    if isinstance(pad, str):
                        pad = self.root.tk.splitlist(pad)
                    if isinstance(pad, (tuple, list)):
                        pad = pad[0] if pad else 0
                    x += int(float(str(pad)))
                    lab.config(wraplength=max(200, w - x - 16))
        except tk.TclError:
            pass

    # ---------- 日誌 ----------
    def _build_log(self, parent):
        logf = ttk.LabelFrame(parent, text="日誌")
        logf.pack(fill="both", expand=True, padx=8, pady=(2, 6))
        _bar = ttk.Frame(logf)
        _bar.pack(fill="x")
        _chk = ttk.Checkbutton(_bar, text="顯示原始輸出", variable=self.raw_view)
        _chk.pack(side="left", padx=4)
        Tip(_chk, "不勾：只顯示整理過的重點（載入摘要、預填／生成進度、速度、草稿接受率、錯誤）。\n"
                  "勾選：照 server 原樣顯示每一行。\n不論勾不勾，完整原始輸出都存在 logs/。")
        _b = ttk.Button(_bar, text="📂 完整 log", command=self._open_raw_log)
        _b.pack(side="left", padx=4)
        Tip(_b, "用記事本開啟這次 server 的完整原始輸出（logs/）")
        _b = ttk.Button(_bar, text="清除畫面", command=self._log_clear)
        _b.pack(side="left", padx=4)
        Tip(_b, "只清掉這個視窗裡的文字，logs/ 的檔案不動")
        _keep = ttk.Label(_bar, text=f"畫面保留最近 {LOG_VIEW_MAX} 行", foreground="#888")
        _keep.pack(side="right", padx=6)
        Tip(_keep, "畫面上超過 " + str(LOG_VIEW_MAX) + " 行就丟掉最舊的；每一行開頭是時間。\n"
            + ("logs/ 的檔案：開 UI 時、每次啟動 server 時、之後每小時自動清理，"
               f"只留最近 {llm_logview.LOG_KEEP} 份、{llm_logview.LOG_DAYS} 天內、"
               f"合計不超過 {llm_logview.LOG_MAX_BYTES // 2 ** 20}MB（正在寫的那份不刪）；"
               "每一行開頭有日期時間。" if llm_logview else "")
            + "\n拖曳日誌上方的分隔線可以把日誌拉大，下次開啟會記住。")
        self.log = scrolledtext.ScrolledText(logf, height=6, wrap="word")
        self.log.pack(fill="both", expand=True)
        self.log.tag_configure("ts", foreground="#888")

    # ---------- 版面記憶（視窗大小、分隔線、進階視窗位置） ----------
    def _ui_saved(self):
        g = self._store.get("global", {}).get("ui") if isinstance(self._store.get("global"), dict) else None
        return g if isinstance(g, dict) else {}

    def _geometry_ok(self, g):
        m = re.match(r"^(\d+)x(\d+)\+(-?\d+)\+(-?\d+)$", g or "")
        if not m:
            return False
        w, h, x, y = map(int, m.groups())
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        return w >= 300 and h >= 200 and -w + 120 < x < sw - 120 and -20 < y < sh - 80

    def _restore_window(self):
        ui = self._ui_saved()
        g = ui.get("geometry")
        if isinstance(g, str) and self._geometry_ok(g):
            self.root.geometry(g)
        if ui.get("zoomed") is True:
            try:
                self.root.state("zoomed")
            except tk.TclError:
                pass

    def _restore_sash(self, tries=0):
        """分隔線：用上次的位置；第一次開啟時讓上半部剛好放下模型卡＋常用設定。"""
        try:
            ph = self.pane.winfo_height()
            if ph < 100:
                if tries < 40:
                    self.root.after(50, self._restore_sash, tries + 1)
                return
            s = self._ui_saved().get("sash")
            if not isinstance(s, int):
                s = self._top_inner.winfo_reqheight() + 4
            s = max(int(60 * self._f), min(s, ph - int(140 * self._f)))
            self.pane.sashpos(0, s)
        except tk.TclError:
            pass

    def _ui_state(self):
        ui = dict(self._ui_saved())
        try:
            st = self.root.state()
            ui["zoomed"] = st == "zoomed"
            if st == "normal":
                ui["geometry"] = self.root.wm_geometry()
            ui["sash"] = int(self.pane.sashpos(0))
            if self._adv_placed and self.advwin.state() == "normal":
                ui["adv_geometry"] = self.advwin.wm_geometry()
        except tk.TclError:
            pass
        return ui

    # ---------- 滾輪（平滑捲動） ----------
    def _bind_wheel(self, w, cv):
        """捲動區內每個子元件都接滾輪（Tk 滾輪事件不冒泡；也擋掉下拉選單被滾輪改值）。"""
        try:
            w.bind("<MouseWheel>", lambda e, c=cv: self._wheel(c, e))
            for ch in w.winfo_children():
                self._bind_wheel(ch, cv)
        except tk.TclError:
            pass

    def _wheel(self, cv, e):
        """以像素為單位平滑捲動：每一格（delta 120）捲 3 行，觸控板的小 delta 照比例捲。"""
        Tip.hide_all(quiet=0.4)
        try:
            d = getattr(e, "delta", 0) or 0
            if not d:
                return "break"
            total = float(self.root.tk.splitlist(cv.cget("scrollregion"))[3])
            maxtop = max(0.0, total - cv.winfo_height())
            base = cv._target if cv._target is not None else cv.canvasy(0)
            cv._target = min(max(0.0, base - d / 120.0 * self._wheel_step), maxtop)
            if cv._anim is None:
                cv._anim = self.root.after(0, self._wheel_anim, cv)
            return "break"
        except (tk.TclError, IndexError, ValueError):
            return "break"

    def _wheel_anim(self, cv):
        cv._anim = None
        try:
            if cv._target is None:
                return
            cur = cv.canvasy(0)
            diff = cv._target - cur
            if abs(diff) < 1:
                cv._target = None
                return
            mv = diff * 0.4
            mv = int(round(mv)) or (1 if diff > 0 else -1)
            cv.yview_scroll(mv, "units")
            if cv.canvasy(0) == cur:
                cv._target = None
                return
            cv._anim = self.root.after(10, self._wheel_anim, cv)
        except tk.TclError:
            cv._target = None

    def _on_wheel_any(self, e):
        """縫隙處（沒有子元件的空白）也能捲：找出指標所在的捲動區。"""
        try:
            w = e.widget
            if isinstance(w, str):
                return None
            if w.winfo_toplevel() not in (self.root, getattr(self, "advwin", None)):
                return None
            while w is not None:
                if w is self.log:
                    return None
                for cv, inner, sb in self._scroll_canvases:
                    if w is cv or w is inner or w is sb:
                        return self._wheel(cv, e)
                w = getattr(w, "master", None)
        except (tk.TclError, AttributeError):
            pass
        return None

    # ---------- 模型狀態列 ----------
    def _resolve_drafter(self, mp=None):
        """回傳 (草稿路徑 or None, spec or None, 來源說明)。"""
        sel = self._drafter_map.get(self.drafter.get(), "")
        if sel == "-":
            return None, None, "已指定不使用"
        mp = mp or self.model_path()
        if sel and draft_format_ok(mp, sel):
            return sel, spec_for_drafter(sel, self._model_extra(sel)), "手動指定"
        if sel:                              # 選的草稿格式不符：不改選單，啟動時改用自動配對
            dr, spec = guess_drafter(mp, self._model_extra(mp))
            return (dr, spec, "所選草稿格式不符，啟動時改用自動配對") if dr else \
                   (None, None, "所選草稿格式不符，自動配對也找不到")
        dr, spec = guess_drafter(mp, self._model_extra(mp))
        return (dr, spec, "自動配對") if dr else (None, None, "自動配對：找不到")

    def _sync_model_status(self, *_a):
        self._apply_engine_ui()
        self._update_adv_title()
        if hasattr(self, "lbl_adv_sum"):
            self._refresh_adv_summary()
        p = self.model_path()
        if not p:
            self.lbl_model.config(text="（清單裡沒有模型：把 .gguf 放進 LLM-MODELS，或按「➕ 添加」）", foreground="#b00")
            return
        if not os.path.exists(p):
            self.lbl_model.config(text="!! 找不到這個模型檔", foreground="#b00")
            return
        _dsel = self._drafter_map.get(self.drafter.get(), "")
        _fmt_warn = "" if draft_format_ok(p, _dsel) else (
            f"｜⚠ 草稿 {os.path.basename(_dsel)} 不是{'EXL3 資料夾' if llm_exl3.is_exl3(p) else ' GGUF 檔'}，"
            "跟這個主模型不能搭；啟動時改用自動配對")
        if llm_exl3.is_exl3(p):
            _st = self._exl3_status(p)
            if _fmt_warn:
                _st = {"text": _st["text"] + _fmt_warn, "foreground": "#b70"}
            self.lbl_model.config(**_st)
            return
        dr, spec, how = self._resolve_drafter(p)
        gib = os.path.getsize(p) / 2 ** 30
        warn = ""
        if "gemma" in os.path.basename(p).lower() and not self.jinja.get():
            warn = "｜⚠ Gemma 需要 Jinja 聊天模板，請在「常用設定」勾 Jinja 聊天模板"
        _arch = gguf_arch(p)
        _allow = RUNTIME_ARCH.get(_arch)
        if _allow is not None and os.path.basename(self.server_dir()).lower() not in _allow:
            _hint = ("請把「執行檔」切到支援的那套" if _allow else
                     ("目前的執行檔都不支援" if len(RUNTIMES) > 1 else "目前這套執行檔不支援") + "，按啟動會直接失敗")
            warn += "｜⚠ 這顆模型是 " + _arch + " 架構：" + _hint
        warn += _fmt_warn
        _vis = self.adv["vision"].get()
        warn_vis = ""
        if _vis in ("gpu", "ram"):
            _mm = find_mmproj(p)
            warn_vis = (f"｜視覺：{'顯卡' if _vis == 'gpu' else 'RAM'}（{os.path.basename(_mm)}）" if _mm
                        else "｜⚠ 視覺：找不到配這顆模型的 mmproj 檔 → 只聊文字")
        if dr and not os.path.exists(dr):
            warn += "｜⚠ 指定的草稿模型檔不存在"
        elif dr:
            _mm = drafter_mismatch(p, dr)
            if _mm:
                warn += "｜⚠ " + _mm
        spec_on = self.mode.get() == "dspark"
        if not spec_on and _dsel and _dsel != "-":
            warn += "｜⚠ 目前是 Normal 模式，這個 DF 不會生效（要切「投機解碼」）"
        if dr:
            txt = f"✅ {gib:.2f} GiB｜DF：{os.path.basename(dr)}（{spec}）｜{how}"
        elif self.drafter.get() == self._drafters[1]:
            if spec_on:
                _nl = gguf_mtp_layers(p)
                txt = (f"✅ {gib:.2f} GiB｜不使用外掛 DF → 主模型內建 MTP（nextn_predict_layers={_nl}）" if _nl > 0
                       else f"✅ {gib:.2f} GiB｜不使用外掛 DF，且主模型沒有內建 MTP → 純主模型解碼")
            else:
                txt = f"✅ {gib:.2f} GiB｜不使用草稿模型 → 純主模型解碼（Normal）"
        else:
            _nl = gguf_mtp_layers(p)
            if spec_on and _nl > 0:
                txt = f"✅ {gib:.2f} GiB｜自動配對沒有外掛草稿 → 用主模型內建 MTP（nextn_predict_layers={_nl}）"
            else:
                txt = f"✅ {gib:.2f} GiB｜找不到可搭配的草稿模型 → 投機解碼會自動改用 Normal"
        if self.adv["hip_nograph"].get() == "1":
            txt += "｜HIP Graph 已停用"
        self.lbl_model.config(text=txt + warn_vis + warn,
                              foreground="#b70" if (warn or "⚠" in warn_vis) else "#2a7")

    @property
    def _sync_model_fn(self):
        return self._sync_model_status

    # ---------- 組參數 ----------
    def _model_extra(self, path):
        """回傳這個路徑在手動清單裡的附加資料（可指定 drafter / spec）。"""
        for e in load_registry():
            if os.path.normcase(e["path"]) == os.path.normcase(path):
                return e
        return None

    def _refresh_models(self, keep=None, quiet=False):
        """重新掃描主模型清單；keep = 想保留選取的模型路徑。"""
        for x in prune_missing_registry():
            self._log(f"[模型] 檔案已不存在，移出清單：{x}\n")
        cur = keep or self._model_map.get(self.model.get()) or ""
        models = build_model_list()
        vals = [d for d, _p, _s, _e in models]
        if quiet and vals == list(self.cb_model.cget("values")):
            return
        self._models = models
        self._model_map = {d: p for d, p, _src, _e in models}
        self.cb_model.config(values=vals)
        hit = next((d for d in vals
                    if os.path.normcase(self._model_map[d]) == os.path.normcase(cur)), "")
        if cur and not hit:
            self._log(f"[模型] 目前的主模型已不在清單（檔案被刪除或移走）：{os.path.basename(cur)}\n")
            self._cur_key, self._cur_path, self._dirty = "", "", False
        self.model.set(hit or (vals[0] if vals else ""))
        if not vals:
            self._load_model_profile("", quiet=True)
        self._log(f"[模型] 主模型清單已更新，共 {len(vals)} 個\n")

    def _refresh_drafters(self, keep=None, quiet=False):
        """重新掃描草稿模型（DF）清單；keep = 想保留選取的草稿模型路徑。"""
        cur = keep or self._drafter_map.get(self.drafter.get()) or ""
        vals, mp = build_drafter_list()
        if quiet and vals == list(self.cb_drafter.cget("values")):
            return
        self._drafters, self._drafter_map = vals, mp
        self.cb_drafter.config(values=self._drafters)
        if cur == "-":
            self.drafter.set(self._drafters[1])
        elif cur:
            hit = next((d for d, v in self._drafter_map.items()
                        if v and v != "-" and os.path.normcase(v) == os.path.normcase(cur)), "")
            if not hit:
                self._log(f"[模型] 選的草稿模型已不在（檔案被刪除或移走）：{os.path.basename(cur)}，改成自動配對"
                          "（這顆模型存的設定要改就按 💾）\n")
            self.drafter.set(hit or self._drafters[0])
        else:
            self.drafter.set(self._drafters[0])
        if not quiet:
            self._log(f"[模型] 草稿模型清單已更新，共 {len(self._drafters)} 項\n")

    def _rescan_all(self):
        self._refresh_models()
        self._refresh_drafters()

    def _rescan_quiet(self):
        """下拉選單打開前：清單有變（檔案新增／刪除）才更新，沒變不動。"""
        try:
            for x in prune_missing_registry():
                self._log(f"[模型] 檔案已不存在，移出清單：{x}\n")
            self._refresh_models(quiet=True)
            self._refresh_drafters(quiet=True)
        except Exception as e:
            self._log(f"[模型] 更新清單失敗：{e}\n")

    def _add_model(self, kind="main"):
        """手動添加主模型或草稿模型（DF）：可複製到本資料夾，或只記錄原路徑到 models.json。"""
        is_df = (kind == "drafter")
        what = "草稿模型（DF）" if is_df else "主模型"
        p = filedialog.askopenfilename(
            title=f"選擇要加入的 GGUF {what}", initialdir=LLM_MODELS,
            filetypes=[("GGUF 模型", "*.gguf"), ("所有檔案", "*.*")])
        if not p:
            return
        p = os.path.normpath(p)
        if not os.path.exists(p):
            messagebox.showerror("找不到檔案", p)
            return
        if not p.lower().endswith(".gguf"):
            messagebox.showinfo(
                "這裡只收 GGUF 檔",
                f"{os.path.basename(p)}\n\n「添加」只能加入 .gguf 檔（llama-server 用）。\n"
                f"EXL3 模型（含 EXL3 草稿）請把整個資料夾放進\n{llm_exl3.model_root(BASE)}\n會自動列在清單裡。")
            return
        low = os.path.basename(p).lower()
        # 已記過分類 → 直接用記憶，不再問（「不要每次重複手動」）
        memo = self._model_extra(p)
        if memo is not None and memo.get("kind") in ("main", "drafter"):
            kind = "drafter" if memo["kind"] == "drafter" else "main"
            is_df = (kind == "drafter")
            what = "草稿模型（DF）" if is_df else "主模型"
            self._log(f"[模型] 依記憶的分類加入（{what}，不再詢問）：{p}\n")
        else:
            looks_strong = any(h in low for h in DRAFT_STRONG)
            looks_mtp = any(h in low for h in SIDECAR_HINT)
            if not is_df and (looks_strong or (looks_mtp and looks_like_sidecar(p))):
                # 「是」= 改用 DF 身分加入；「否」= 照樣當主模型加入。
                # 不論選哪個都會記住，下次直接用記憶、不再問。
                _why = (f"檔名含 {('/'.join(DRAFT_STRONG))}"
                        if looks_strong else "檔名含 mtp 且檔案偏小（像外掛草稿）")
                if messagebox.askyesno(
                        "這看起來是草稿模型",
                        f"{os.path.basename(p)}\n\n{_why}，"
                        "通常是草稿/投機模型而不是主模型。\n\n"
                        "「是」= 用「草稿模型（DF）」身分加入\n"
                        "「否」= 仍要當主模型加入\n\n"
                        "（選過一次就會記住，下次不再問）"):
                    is_df = True
                    what = "草稿模型（DF）"
            elif is_df and not looks_strong and not looks_mtp:
                if not messagebox.askyesno(
                        "檔名不像草稿模型",
                        f"{os.path.basename(p)}\n\n檔名沒有 {('/'.join(DRAFT_HINT))} 這些關鍵字，"
                        "不確定是不是草稿模型。\n\n仍要當草稿模型（DF）加入嗎？\n\n"
                        "（選過一次就會記住，下次不再問）"):
                    return
        if os.path.normcase(os.path.dirname(p)) != os.path.normcase(LLM_MODELS):
            ans = messagebox.askyesnocancel(
                "要複製到本資料夾嗎？",
                f"這個檔案不在本資料夾：\n{p}\n\n"
                f"「是」= 複製一份到 {LLM_MODELS}（推薦：長久穩定，\n"
                "          原檔之後被移動或刪除都不影響）\n"
                "「否」= 只記錄原路徑（models.json 會記住，但原檔被移動就失效）\n"
                "「取消」= 不加入")
            if ans is None:
                return
            if ans:
                dst = os.path.join(LLM_MODELS, os.path.basename(p))
                if os.path.exists(dst):
                    if not messagebox.askyesno(
                            "本資料夾已有同名檔", f"本資料夾已經有：\n{dst}\n\n直接改用這一份？"):
                        return
                    p = dst
                else:
                    try:
                        self._log(f"[模型] 複製中（{os.path.getsize(p) / 2 ** 30:.2f} GiB）…\n")
                        self.log.update_idletasks()
                        shutil.copy2(p, dst)
                        self._log(f"[模型] 複製完成：{dst}\n")
                        p = dst
                    except Exception as e:
                        messagebox.showerror("複製失敗", str(e))
                        return
        inside = os.path.normcase(os.path.dirname(p)) == os.path.normcase(LLM_MODELS)
        # 一律登記「這個檔的分類」＝把使用者的選擇記住（下次不再問、不再被檔名綁架）。
        # 主模型若在本資料夾內本來就會被自動掃描到，但仍登記一次，這樣「分類記憶」才不會丟。
        reg = load_registry()
        prev = next((e for e in reg if os.path.normcase(e["path"]) == os.path.normcase(p)), None)
        new_kind = "drafter" if is_df else "main"
        if prev is None:
            ent = {"label": os.path.basename(p), "path": p, "kind": new_kind}
            if is_df:
                ent["spec"] = spec_for_drafter(p)
            reg.append(ent)
        elif prev.get("kind") != new_kind:
            prev["kind"] = new_kind           # 使用者改過分類 → 更新記憶
            if is_df:
                prev["spec"] = spec_for_drafter(p, prev)
            else:
                prev.pop("spec", None)
        if not save_registry(reg):
            messagebox.showerror("儲存失敗", f"無法寫入\n{REGISTRY}")
            return
        self._refresh_models(keep=None if is_df else p)
        self._refresh_drafters(keep=p if is_df else None)
        self._log(f"[模型] 已加入{'草稿模型（DF）' if is_df else '主模型'}：{p}\n")

    def _delete_model(self):
        """🗑（主模型列）：刪除目前選的主模型。"""
        lab = self.model.get()
        target = self._model_map.get(lab)
        if not target:
            messagebox.showinfo("沒有可刪的項目", "請先在主模型下拉選一顆模型。")
            return
        self._remove_item("主模型", target)

    def _delete_drafter(self):
        """🗑（草稿列）：刪除目前選的草稿模型。"""
        target = self._drafter_map.get(self.drafter.get(), "")
        if target in ("", "-"):
            messagebox.showinfo("沒有可刪的項目",
                                "「自動」和「不使用外掛 DF」不是檔案。\n請先在草稿 DF 下拉選要刪的草稿模型。")
            return
        self._remove_item("草稿模型（DF）", target)

    def _remove_item(self, kind, target):
        """刪除一個主模型或草稿：移出 models.json，視情況把檔案丟進資源回收桶。"""
        name = os.path.basename(target.rstrip("\\/"))
        exists = os.path.exists(target)
        in_reg = self._model_extra(target) is not None
        folder = os.path.normcase(os.path.dirname(os.path.abspath(target)))
        scanned = folder in (os.path.normcase(LLM_MODELS), os.path.normcase(llm_exl3.model_root(BASE)))
        files = model_files(target) if exists else []
        if not exists:
            if not messagebox.askokcancel(f"移除{kind}", f"{name}\n\n檔案已經不存在，要從清單移除嗎？"):
                return
            recycle = False
        elif not os.path.isdir(target) and not target.lower().endswith(".gguf"):
            # 例：被誤登記的 EXL3 資料夾內權重檔 —— 丟回收桶會毀掉整個 EXL3 模型，只移出清單
            if not messagebox.askokcancel(
                    f"移除{kind}",
                    f"{target}\n\n這不是 GGUF 檔（可能是 EXL3 模型資料夾裡的權重檔被誤加進清單）。\n"
                    "按「確定」只從清單移除，檔案不動。"):
                return
            recycle = False
        elif scanned or not in_reg:
            listing = "\n".join("  " + os.path.basename(f) for f in files[:8])
            if not messagebox.askokcancel(
                    f"刪除{kind}",
                    f"{name}\n\n它在 {os.path.dirname(target)} 裡，清單是掃描這個資料夾來的，"
                    "要讓它從清單消失就得把檔案移走。\n\n"
                    f"按「確定」把下列 {len(files)} 個項目丟進資源回收桶（可還原）：\n{listing}"):
                return
            recycle = True
        else:
            ans = messagebox.askyesnocancel(
                f"刪除{kind}",
                f"{name}\n\n手動添加的項目（檔案在 {os.path.dirname(target)}）。\n\n"
                "【是】從清單移除，並把檔案丟進資源回收桶（可還原）\n"
                "【否】只從清單移除，檔案保留\n【取消】不刪除")
            if ans is None:
                return
            recycle = bool(ans)
        if in_reg:
            reg = [e for e in load_registry() if os.path.normcase(e["path"]) != os.path.normcase(target)]
            if not save_registry(reg):
                messagebox.showerror("儲存失敗", f"無法寫入\n{REGISTRY}")
                return
        failed = []
        if recycle:
            for f in files:
                if _to_recycle_bin(f):
                    self._log(f"[模型] 已丟進資源回收桶（可還原）：{f}\n")
                else:
                    failed.append(f)
        if failed:
            messagebox.showerror("無法丟進資源回收桶",
                                 "下列檔案還在（可能正被 server 使用），請先停止 server 再刪：\n"
                                 + "\n".join(failed[:8]))
        else:
            self._log(f"[模型] 已從清單移除{kind}：{name}\n")
        is_main = kind == "主模型"
        if is_main and not failed:
            key = model_key(target)
            if key in self._store["models"]:
                store = json.loads(json.dumps(self._store))
                store["models"].pop(key, None)
                if store.get("last_model") and model_key(store["last_model"]) == key:
                    store["last_model"] = ""
                if save_store(store):
                    self._store = store
                    self._log(f"[設定] 已一併刪除「{name}」存的設定\n")
        if is_main and model_key(target) == self._cur_key:
            self._cur_key, self._cur_path, self._dirty = "", "", False
        self._refresh_models()
        self._refresh_drafters()

    def model_path(self):
        """目前選定的主模型完整路徑；沒有有效選項時明確回空字串。"""
        path = self._model_map.get(self.model.get())
        return fix_path(path) if path else ""

    def server_dir(self):
        """目前選定的 llama-server 所在目錄（預設＝自動偵測到的第一套）。"""
        rv = getattr(self, "runtime", None)
        return dict(RUNTIMES).get(rv.get() if rv is not None else "", "") or os.path.dirname(SRV)

    def server_exe(self):
        return os.path.join(self.server_dir(), "llama-server.exe")

    def _engine_reg(self, key, widget, tip=None):
        """登記會隨引擎（GGUF／EXL3）切換的欄位；登記當下就套用目前狀態。"""
        tip = tip or Tip(widget, "")
        try:
            state = str(widget.cget("state")) or "normal"
        except tk.TclError:
            state = "normal"
        self._engine_widgets.append((key, widget, tip, "normal" if state == "disabled" else state))
        self._apply_engine_ui(only=self._engine_widgets[-1:])
        return tip

    def _apply_engine_ui(self, only=None):
        """選到 EXL3：不適用欄位變灰，提示框寫原因；可用欄位附 EXL3 說明。換回 GGUF 恢復原狀。"""
        try:
            exl3 = self.is_exl3()
        except Exception:
            exl3 = False
        for _cb in getattr(self, "_kv_boxes", ()):
            try:
                _cb.configure(values=KV_EXL3 if exl3 else KV_GGUF)
            except tk.TclError:
                pass
        if not exl3:
            # 啟動時 _sync_model() 會在 KV 欄位（ctk/ctv）建立前先跑一次；那時跳過即可（預設就是 q4_0）。
            for _var in (getattr(self, "ctk", None), getattr(self, "ctv", None)):
                if _var is not None and _var.get() not in KV_GGUF:
                    _var.set("q4_0")
        alive = []
        for item in (only if only is not None else self._engine_widgets):
            key, widget, tip, state = item
            try:
                if not widget.winfo_exists():
                    continue
                na = exl3 and key in llm_exl3.NA_REASONS
                gguf_na = not exl3 and key in llm_exl3.GGUF_NA
                widget.configure(state="disabled" if na or gguf_na else state)
            except tk.TclError:
                continue
            tip.extra = ("⛔ EXL3 不使用這一項：" + llm_exl3.NA_REASONS[key]) if na else \
                        ("⛔ GGUF 不使用這一項：" + llm_exl3.GGUF_NA[key]) if gguf_na else \
                        (llm_exl3.EXL3_NOTES.get(key, "") if exl3 else "")
            alive.append(item)
        if only is None:
            self._engine_widgets = alive
            self._sync_exl3_tab(exl3)
        self._engine_is_exl3 = exl3

    def _exl3_rt(self):
        """目前選的 EXL3 runtime 目錄：EXL3 進階區有指定就用它，否則用啟動時找到的預設（新版優先）。"""
        var = self.adv.get("exl3_runtime") if hasattr(self, "adv") else None
        name = var.get().strip() if var is not None else ""
        if name:
            hit = llm_exl3.find_runtime(BASE, name)
            if hit and os.path.basename(hit) == name:
                return hit
        return EXL3_RUNTIME

    def is_exl3(self):
        """目前選的主模型是不是 EXL3 資料夾。"""
        return llm_exl3.is_exl3(self.model_path())

    def _exl3_status(self, p):
        """模型狀態列（EXL3）：相容性、顯存、草稿配對。"""
        level, why = llm_exl3.assess(p, self._exl3_rt())
        if level == "error":
            return {"text": "!! EXL3：" + why, "foreground": "#b00"}
        sel = self._drafter_map.get(self.drafter.get(), "")
        _mode = getattr(self, "mode", None)
        if _mode is not None and _mode.get() != "dspark":
            df = "Normal（只用主模型）"
        elif sel == "-":
            df = "不使用草稿"
        elif sel and not draft_format_ok(p, sel):
            d = llm_exl3.guess_draft(p, BASE)
            df = f"所選草稿不是 EXL3（啟動時改用自動配對{'：' + os.path.basename(d) if d else '，找不到'}）"
        elif sel:
            _ok, _why = llm_exl3.draft_supported(sel, self._exl3_rt())
            df = ("⚠ " + _why) if not _ok else ("DF：" + os.path.basename(sel)) if llm_exl3.draft_matches(p, sel) \
                else "⚠ 這個草稿看起來跟主模型不搭，照常啟動，以實際載入結果為準"
        else:
            d = llm_exl3.guess_draft(p, BASE)
            df = f"DF：{os.path.basename(d)}（自動配對）" if d else "沒有相容的 EXL3 草稿 → 純主模型解碼"
        warn = level == "warn" or df.startswith("⚠")
        vis = ""
        if llm_exl3.has_vision(p):
            _v = self.adv["vision"].get() if hasattr(self, "adv") else "off"
            vis = "｜視覺：" + {"gpu": "GPU", "ram": "RAM"}.get(_v, "關閉")
        vram = ""
        try:
            _spec = _mode is None or _mode.get() == "dspark"
            _d = "" if not _spec or sel == "-" else (sel or llm_exl3.guess_draft(p, BASE) or "")
            _par = self.adv["parallel"].get() if hasattr(self, "adv") and "parallel" in self.adv else "2"
            _vt, _vl, _vtext = llm_exl3.vram_check(p, self._exl3_rt(), self.ctx.get(), _par,
                                                   self.ctk.get(), self.ctv.get(), _d)
            if _vt and _vt > _vl:
                vram = f"｜⚠ {_vtext} 高於建議 {_vl / 2 ** 30:.1f}，Windows 可能把權重搬到 RAM 而變慢，請調小 Context 或路數"
                warn = True
            elif _vt:
                vram = "｜" + _vtext
        except Exception:
            vram = ""
        return {"text": f"✅ EXL3｜{why}｜{df}{vis}{vram}", "foreground": "#b70" if warn else "#2a7"}

    def _build_exl3_cmd(self, port):
        mp = self.model_path()
        sel = self._drafter_map.get(self.drafter.get(), "")
        _fmt_note = ""
        if not draft_format_ok(mp, sel):
            _fmt_note = f"[EXL3] ⚠ 所選草稿 {os.path.basename(sel)} 不是 EXL3 資料夾 → 本次改用自動配對\n"
            sel = ""
        cmd, note = llm_exl3.build_cmd(
            mp, self._exl3_rt(), BASE, port=port, ctx=self.ctx.get(), ctk=self.ctk.get(),
            ctv=self.ctv.get(), think=self.think.get(), effort=self.adv["rea_effort"].get(),
            speculative=self.mode.get() == "dspark", drafter=sel,
            sampling={k: v.get() for k, v in self.adv.items()}, draft_max=self.adv["sdnmax"].get(),
            vision=self.adv["vision"].get(),
            parallel=self.adv["parallel"].get() if "parallel" in self.adv else "2",
            placement={k: self.adv[k].get() for k in
                       [x[0] for x in llm_exl3.PLACEMENT_FIELDS] + ["exl3_embd", "exl3_mcs_static"] if k in self.adv},
            accel={k: self.adv[k].get() for k in llm_exl3.ACCEL_KEYS if k in self.adv})
        ignored = [k for k in llm_exl3.LLAMA_ONLY if k in self.adv and self.adv[k].get().strip()]
        if self.rbud.get().strip() not in ("", "-1"):
            ignored.append("思考預算")
        if ignored:
            note += "[EXL3] 這些 llama.cpp 專屬參數不適用，已略過：" + "、".join(ignored) + "\n"
        note = _fmt_note + note
        self._forced_fa = False
        self._spec_note = note
        return cmd

    def build_cmd(self):
        port = parse_port(self.port.get())
        if self.is_exl3():
            return self._build_exl3_cmd(port)
        p = str(port)
        mp = self.model_path()
        if not mp:
            raise FileNotFoundError("尚未選擇主模型。")
        if not os.path.exists(mp):
            raise FileNotFoundError(f"找不到模型檔：{mp}")
        parallel_var = self.adv.get("parallel")
        parallel = llm_exl3.parallel_count(parallel_var.get() if parallel_var is not None else "2")
        try:
            context = int(self.ctx.get().strip())
        except ValueError:
            raise ValueError("Context 必須是正整數") from None
        if context < 1:
            raise ValueError("Context 必須是正整數")
        cmd = [self.server_exe(), "-m", mp, "--alias", model_alias(mp),
               "--host", "127.0.0.1", "--port", p,
               "-c", str(context * parallel), "-np", str(parallel)]
        self._build_notes = []
        # 詳細等級 4：載入時才會印出各模型上 GPU 層數、權重／KV／MoE 快取放哪裡；
        # 生成時只多幾行統計（實測一次請求約 20 行），日誌區會整理成摘要。自訂指令有指定就照它的。
        _ev0 = self.adv["extra_args"].get() if "extra_args" in self.adv else ""
        if not re.search(r"(^|\s)(-lv|--verbosity|--log-verbosity|-v|--verbose|--log-verbose)(\s|=|$)", _ev0):
            cmd += ["-lv", "4"]
        # 取樣參數（在「⚙ 進階取樣設定」視窗調整；留空 = 不送出該參數）
        for _r in ADV_CORE:
            _v = self.adv[_r[1]].get().strip()
            if _v:
                cmd += [_r[0], _v]
        for _r in ADV_OPT:
            _v = self.adv[_r[1]].get().strip()
            if _v:
                cmd += [_r[0], _v]
        # MoE 權重放置（-ncmoe / -ncffn）：留空 = 不送，全部照 -ngl 上 GPU
        _ncmoe = self.adv["ncmoe"].get().strip().lower() if "ncmoe" in self.adv else ""
        for _r in ADV_MOE:
            _v = self.adv[_r[1]].get().strip() if _r[1] in self.adv else ""
            if not _v:
                continue
            if _r[1] == "ncmoe" and _v.lower() in ("all", "cpu", "全部"):
                cmd += ["--cpu-moe"]                 # 全部專家放 RAM
                continue
            if _r[1] == "moecache":
                if _v == "0":
                    continue
                if not _ncmoe or _ncmoe == "0":
                    self._build_notes.append("[MoE] ⚠ 有填 MoE 顯卡快取，但沒有專家放 RAM（-ncmoe 空白或 0）→ 快取不會生效；"
                                             "要用快取請把 -ncmoe 填 all 或層數")
            if _r[1] == "moeshare":
                _mc = self.adv["moecache"].get().strip() if "moecache" in self.adv else ""
                if not _mc or _mc == "0":
                    self._build_notes.append("[MoE] ⚠ 有填快取未命中給 CPU 比例，但沒開 MoE 顯卡快取 → 這項不會生效")
            if _r[1] == "ubatch" and _v.isdigit() and int(_v) > 2048:
                cmd += ["-b", _v]                    # -b 預設 2048，-ub 不能大於 -b
            cmd += [_r[0], _v]
        # 模型載入模式（-lm / -lzm）：留空 = 不送，用 llama.cpp 內建預設
        for _r in ADV_LOAD:
            _v = self.adv[_r[1]].get().strip()
            if _v:
                cmd += [_r[0], _v]
        # LoRA 適配檔（--lora）：留空 = 不送
        for _r in ADV_LORA:
            _v = self.adv[_r[1]].get().strip()
            if _v:
                cmd += [_r[0], _v]
        # 思考模式：-rea auto/on/off（本 build 預設 auto＝依 chat template 偵測）
        cmd += ["-rea", self.think.get() or "auto"]
        # 思考強度：--reasoning-effort（留空 = 不送，用官方預設 default）
        _eff = self.adv["rea_effort"].get().strip()
        if _eff:
            cmd += ["--reasoning-effort", _eff]
        # 思考預算：-1 不限 / 0 立即結束 / N>0 上限（留空 = 用 llama.cpp 預設）
        rbud = self.rbud.get().strip()
        if rbud:
            cmd += ["--reasoning-budget", rbud]
        # -ngl：all / auto（＝UI 預設值）→ 不送旗標，交給 llama.cpp 自己決定。
        #   這版預設就是 auto，會配合 --fit 依「實際可用顯存」自動算層數。
        #   實測：明確送 -ngl all 會讓 --fit 拒絕調整
        #   （log：failed to fit params to free device memory: n_gpu_layers already set
        #    by user, abort），顯存不夠時就沒得救。填數字仍照送＝明確指定。
        ngl = self.ngl.get().strip()
        if ngl and ngl.lower() not in ("all", "auto"):
            cmd += ["-ngl", ngl]
        # Jinja 聊天模板（本 build 預設已開；取消勾選＝明確關閉）
        cmd += ["--jinja"] if self.jinja.get() else ["--no-jinja"]
        # KV cache 型別（K / V 分開可選）
        cmd += ["-ctk", self.ctk.get(), "-ctv", self.ctv.get()]
        # V cache 量化必須搭配 flash attention，否則 llama.cpp 會拒絕啟動
        fa_on = self.fa.get()
        self._forced_fa = False
        if self.ctv.get() != "f16" and not fa_on:
            fa_on = True
            self._forced_fa = True
        if fa_on:
            cmd += ["-fa", "on"]
        # KV 放哪裡＝完全尊重勾選，不再依 ctx 大小偷偷強制。
        # （舊寫法：ctx > 32768 就自動補 -nkvo，沒勾也照送、而且一句提示都沒有。
        #   實測本機 llama.cpp build 11002 預設 --fit on 會先算顯存再決定，
        #   KV 也放得進顯存（4B/SWA 模型 ctx 65536 → KV 僅 648 MiB），
        #   硬編門檻既過度保守、又讓 UI 顯示與實際指令對不上。）
        if self.nkvo.get():
            cmd += ["-nkvo"]

        # 視覺塔（mmproj）：gpu＝放顯卡；ram＝--no-mmproj-offload（權重留 RAM、由 CPU 計算，不佔顯存）
        _ev_all = self.adv["extra_args"].get() if "extra_args" in self.adv else ""
        _vis = (self.adv["vision"].get() if "vision" in self.adv else "off") or "off"
        _vis = _vis.strip().lower()
        if _vis in ("gpu", "ram") and not re.search(r"(^|\s)(-mm|--mmproj)(\s|=)", _ev_all):
            _mm = find_mmproj(mp)
            if _mm:
                cmd += ["--mmproj", _mm] + (["--no-mmproj-offload"] if _vis == "ram" else [])
                self._build_notes.append(f"[視覺] {os.path.basename(_mm)}｜" + (
                    "放顯卡（看圖最快，佔約 1.1～1.3 GiB 顯存）" if _vis == "gpu" else
                    "放系統 RAM、CPU 計算（不佔顯存，看圖會慢一些）"))
            else:
                self._build_notes.append("[視覺] ⚠ 找不到配這顆模型的 mmproj 檔（LLM-MODELS/ 內檔名含 mmproj）→ 只聊文字")

        mode = self.mode.get()
        self._forced_normal = ""
        self._spec_note = ""
        self._spec_span = None              # 模式判斷自己送出的投機參數區段（起點, 終點）
        _spec_start = len(cmd)
        _fmt_note = ""
        if mode == "dspark":
            mp = self.model_path()

            def _mtp_flags(prefix):
                """主模型內建 MTP：只送 --spec-type draft-mtp、不指定 -md。
                （實測 log：creating MTP draft context against the target model；
                  沒有 nextn_predict_layers 的模型送這個會直接載入失敗，故先驗 GGUF header。）"""
                nonlocal cmd
                n = gguf_mtp_layers(mp)
                if n <= 0:
                    return False
                cmd += ["--spec-type", "draft-mtp"]
                for _r in ADV_SPEC:
                    _v = self.adv[_r[1]].get().strip()
                    if _v:
                        cmd += [_r[0], _v]
                self._spec_note = f"{prefix}（nextn_predict_layers={n}）\n"
                return True

            sel = self._drafter_map.get(self.drafter.get(), "")
            if not draft_format_ok(mp, sel):    # 選到 EXL3 草稿：只提示，本次改用自動配對
                _fmt_note = f"[投機] ⚠ 所選草稿 {os.path.basename(sel)} 不是 GGUF 檔，不能搭 GGUF 主模型 → 本次改用自動配對\n"
                sel = ""
            if sel == "-":                      # 明確不使用外掛 DF ＝ 用主模型內建 MTP
                if not _mtp_flags("[投機] 不使用外掛 DF：改用主模型內建 MTP"):
                    self._spec_note = (
                        "[注意] 投機模式但未選 DF，且主模型沒有內建 MTP（nextn_predict_layers）"
                        "→ 本次以純主模型解碼啟動\n")
            else:
                if sel:                          # 手動指定的 DF
                    dr, spec = sel, spec_for_drafter(sel, self._model_extra(sel))
                else:                            # 自動配對
                    dr, spec = guess_drafter(mp, self._model_extra(mp))
                if dr and spec and os.path.exists(dr):
                    cmd += ["-md", dr, "--spec-type", spec]
                    # 投機解碼參數：只有填了才送；沒填就讓 llama.cpp 用自己的預設
                    # （n-max 官方預設是 3，不是 4——寫死會讓小 VRAM 卡變慢）
                    for _r in ADV_SPEC:
                        _v = self.adv[_r[1]].get().strip()
                        if _v:
                            cmd += [_r[0], _v]
                    # 同上：all / auto 不送，讓 llama.cpp 自己依顯存算層數
                    ngld = self.ngld.get().strip()
                    if ngld and ngld.lower() not in ("all", "auto"):
                        cmd += ["-ngld", ngld]
                    self._spec_note = f"[投機] DF：{os.path.basename(dr)}（--spec-type {spec}）\n"
                elif dr:
                    raise FileNotFoundError(f"找不到指定的草稿模型檔：{dr}")
                else:
                    # 自動配對找不到外掛草稿 → 退一步用主模型內建 MTP（有的話）
                    if not _mtp_flags("[投機] 自動配對找不到外掛草稿：改用主模型內建 MTP"):
                        self._spec_note = (
                            f"[注意] {os.path.basename(mp)} 找不到可搭配的草稿模型，"
                            f"也沒有內建 MTP（nextn_predict_layers）"
                            f"→ 本次以純主模型解碼啟動\n")
        # 自訂指令：原樣附加到最後（進階視窗「自訂指令」分頁）
        # 投機旗標有兩條規矩：
        #   1. 主模型沒有內建 MTP、自訂指令指定 draft-mtp、又沒給外掛草稿檔（-md）→
        #      一定載入失敗（實測 log：context type MTP requested but model doesn't contain
        #      MTP layers → 直接退出），先把那個旗標移除並在日誌說明。
        #      ⚠ 但自訂指令只要帶了 -md 指到外掛 MTP 草稿頭（例：mtp-gemma-4-12B-it.gguf），
        #      主模型不必有 nextn_predict_layers 也能跑（實測 Gemma4 + mtp-gemma 草稿可正常
        #      載入，接受率 0.26～0.58），這種寫法要照使用者寫的原樣送出、不能攔。
        #   2. 自訂指令指定了投機旗標 → 以自訂指令為準，UI 不重複送自己那一組
        #      （否則會出現兩份 --spec-type，值不同時哪個生效看不出來）。
        # 附加 n-gram 草稿（抄前文）：併進本次的 --spec-type；沒有其他草稿時單獨送
        _ng = self.adv["sngram"].get().strip() if "sngram" in self.adv else ""
        if _ng and _ng in NGRAM_TYPES:
            _seg = cmd[_spec_start:]
            if "--spec-type" in _seg:
                _i = _spec_start + _seg.index("--spec-type") + 1
                if _ng not in cmd[_i].split(","):
                    cmd[_i] = cmd[_i] + "," + _ng
            else:
                cmd += ["--spec-type", _ng]
            self._spec_note += f"[投機] 附加 n-gram：{_ng}（輸出照抄前文時一次可接受一大段）\n"
        # ngram-mod 門檻／長度：本輪 --spec-type 含 ngram-mod 才送
        _st = cmd[cmd.index("--spec-type") + 1] if "--spec-type" in cmd[_spec_start:] else ""
        if "ngram-mod" in _st.split(","):
            for _r in ADV_NGRAM:
                _v = self.adv[_r[1]].get().strip() if _r[1] in self.adv else ""
                if _v:
                    cmd += [_r[0], _v]
        if _fmt_note:
            self._spec_note = _fmt_note + self._spec_note
        self._spec_span = (_spec_start, len(cmd)) if len(cmd) > _spec_start else None
        # 前文快取／存檔點
        for _r in ADV_CACHE:
            _v = self.adv[_r[1]].get().strip() if _r[1] in self.adv else ""
            if _v:
                cmd += [_r[0], _v]
        # 聊天模板檔（--chat-template-file）：空 = 用模型內建模板
        _ct = self.adv["chattpl"].get().strip() if "chattpl" in self.adv else ""
        if _ct:
            if not os.path.isfile(_ct):
                raise ValueError(f"找不到聊天模板檔：{_ct}")
            cmd += ["--chat-template-file", _ct]
        _extra = self.adv.get("extra_args")
        if _extra is not None:
            _ev = _extra.get().strip()
            if _ev:
                _parts = split_extra_args(_ev)
                _hits = extra_spec_flags(_parts)
                if _hits:
                    _mp = self.model_path()
                    _has_mtp = gguf_mtp_layers(_mp) > 0
                    # 自訂指令自己帶了草稿模型？（-md／--model-draft／--spec-draft-model）
                    _extra_draft = [_v for _i, _nm, _v in _hits if _nm != "--spec-type" and _v]
                    _wants_mtp = any(_nm == "--spec-type" and "mtp" in (_v or "").lower()
                                     for _i, _nm, _v in _hits)
                    _drop = set()
                    for _i, _nm, _val in _hits:
                        if _has_mtp or _extra_draft or "mtp" not in (_val or "").lower():
                            continue
                        _drop.add(_i)
                        if "=" not in _parts[_i] and _i + 1 < len(_parts):
                            _drop.add(_i + 1)   # `--spec-type` 與它的值一起拿掉
                    if _drop:
                        _parts = [x for _k, x in enumerate(_parts) if _k not in _drop]
                        self._spec_note += (
                            "[注意] 自訂指令的 --spec-type draft-mtp 已移除："
                            f"{os.path.basename(_mp)} 沒有內建 MTP（nextn_predict_layers），"
                            "又沒帶草稿檔（-md）→ 留著 llama-server 會直接載入失敗\n")
                    elif _wants_mtp and _extra_draft and not _has_mtp:
                        _d = _extra_draft[0]
                        self._spec_note += (
                            "[投機] 自訂指令指定了外掛 MTP 草稿："
                            f"{os.path.basename(_d)}（{os.path.basename(_mp)} 本身沒有內建 MTP，"
                            "由這顆草稿頭提供）→ 照你的指令送出\n")
                        if _d.lower().endswith(".gguf") and not (
                                os.path.isfile(_d)
                                or os.path.isfile(os.path.join(LLM_MODELS, os.path.basename(_d)))):
                            self._spec_note += f"[注意] 找不到這個草稿檔：{_d}\n"
                    _hits = extra_spec_flags(_parts)
                if _hits and self._spec_span:
                    _a, _b = self._spec_span
                    del cmd[_a:_b]
                    self._spec_span = None
                    # 模式判斷剛寫下的 [投機] 提示已不成立（那段參數被撤掉了），別留誤導訊息
                    _keep = [ln for ln in self._spec_note.splitlines()
                             if ln.strip() and not ln.startswith("[投機]")]
                    _keep.append("[投機] 自訂指令指定了投機旗標 → 本輪以自訂指令為準，"
                                 "UI 的 DF／內建 MTP 判斷與草稿長度參數不會另外補上")
                    self._spec_note = "\n".join(_keep) + "\n"
                cmd += _parts
        return cmd

    def _light_profile_dir(self):
        """輕量視窗專用的獨立 Chrome profile（不與日常分頁／擴充功能共用）。"""
        d = os.path.join(BASE, "tools", "_webview_profile")
        try:
            os.makedirs(d, exist_ok=True)
        except Exception:
            return ""
        return d

    def _find_browser(self):
        """找可用的 Chromium 系執行檔（Chrome 優先，其次 Edge）。回傳 exe 路徑或 ''。"""
        cands = [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        ]
        for c in cands:
            if os.path.exists(c):
                return c
        return ""

    def open_web(self):
        """開 llama-server 網頁介面。
        【輕量模式】用 Chromium 的 --app 開「單一視窗」＋獨立 profile＋關擴充功能。
        實測（同一頁、1100x780）：日常 Chrome 多分頁 2606 MB → 這樣開 585 MB。
        （WebView2 反而更重：660 MB，故不採用。）
        找不到 Chromium 時退回系統預設瀏覽器。"""
        raw = self.port.get().strip()
        try:
            port = parse_port(raw)
        except ValueError as e:
            messagebox.showerror("設定錯誤", str(e))
            return
        url = f"http://127.0.0.1:{port}/"
        if not port_open(port):
            if not messagebox.askyesno(
                    "server 似乎沒在跑",
                    f"埠 {port} 沒有回應（server 可能還沒啟動）。\n\n仍要開啟 {url} 嗎？"):
                return

        exe = self._find_browser()
        if exe:
            prof = self._light_profile_dir()
            cmd = [exe, f"--app={url}"]
            if prof:
                cmd.append("--user-data-dir=" + prof)
            cmd += ["--no-first-run", "--no-default-browser-check",
                    "--disable-extensions", "--disable-background-networking",
                    "--window-size=1100,780"]
            self._log(f"[網頁] 輕量視窗開啟（獨立 profile、無擴充功能）：{url}\n"
                      f"        {os.path.basename(exe)}\n")
            try:
                subprocess.Popen(cmd)
                return
            except Exception as e:
                self._log(f"[網頁] 輕量視窗啟動失敗（{e}），改用預設瀏覽器\n")

        self._log(f"[網頁] 開啟 {url}（系統預設瀏覽器）\n")
        try:
            webbrowser.open(url)
        except Exception as e:
            messagebox.showerror("開啟失敗", f"{e}\n\n請手動開啟：{url}")

    # ---------- 啟停 ----------
    def start(self):
        global proc
        if proc and proc.poll() is None:
            messagebox.showinfo("已執行", "server 已在執行中。")
            return
        try:
            port = parse_port(self.port.get())
        except ValueError as e:
            messagebox.showerror("設定錯誤", str(e))
            return
        if self.is_exl3():
            self._start_exl3(port)
            return
        # 每次啟動都強制執行重複檢查（埠佔用 / 殘留程序）
        if not self._preflight(port):
            return
        try:
            cmd = self.build_cmd()
        except Exception as e:
            messagebox.showerror("設定錯誤", str(e))
            return
        # 手動指定的 DF 若與主模型不同家族，先警告（實測會直接崩潰）
        if self.mode.get() == "dspark":
            _dr, _sp, _how = self._resolve_drafter()
            if _dr and _how == "手動指定":
                _mm = drafter_mismatch(self.model_path(), _dr)
                if _mm and not messagebox.askyesno(
                        "草稿模型可能不相容",
                        f"{os.path.basename(_dr)}\n\n{_mm}\n\n"
                        "實測：不相容的 DF 不會友善報錯，會讓 llama-server 直接崩潰。\n\n"
                        "仍要啟動嗎？（建議改用「自動（依主模型配對）」）"):
                    return
        # LoRA 與目前模型／執行環境對不上時先警告（可一鍵清空；要照原樣啟動也行）
        _lora_note = self._lora_mismatch_note()
        if _lora_note:
            self._log("[LoRA] ⚠ " + _lora_note.splitlines()[0] + "\n")
            if messagebox.askyesno(
                    "LoRA 可能不適用",
                    f"{os.path.basename(self.adv['lora'].get().strip())}\n\n{_lora_note}\n\n"
                    "要清空 LoRA 欄位（含強度）再啟動嗎？\n（選「否」＝照原樣啟動）"):
                self.adv["lora"].set("")
                self.adv["lora_scale"].set("")
                self._lora_applied = None
                cmd = self.build_cmd()
                self._log("[LoRA] 已清空 LoRA 設定，改用重新建好的指令啟動\n")
        try:
            launch_env, gpu_note = prepare_llama_launch(cmd, BASE)
        except Exception as e:   # 預檢只是提示，出錯也照常啟動
            launch_env, gpu_note = os.environ.copy(), f"[GPU 預檢] ⚠ 預檢沒跑完（{e}），照常啟動\n"
        if self.adv["hip_nograph"].get() == "1":
            launch_env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
        self._log("$ " + " ".join(cmd) + "\n")
        self._log(gpu_note)
        if launch_env.get("GGML_CUDA_DISABLE_GRAPHS") == "1":
            self._log("[穩定性] HIP Graph 已停用（GGML_CUDA_DISABLE_GRAPHS=1）：避開 hipGraphLaunch 崩潰，生成可能慢幾 %\n")
        if getattr(self, "_forced_fa", False):
            self._log("[注意] V cache 量化需要 Flash-Attn，已自動補上 -fa on\n")
        # KV 去哪裡＝講清楚（只提示，不改變行為）：ctx 大又沒勾 -nkvo 時，
        # KV 會盡量留顯存，真的塞不下再由 llama.cpp 自己降級。
        if not self.nkvo.get():
            try:
                if int(self.ctx.get()) > 32768:
                    self._log("[KV] 未勾 -nkvo（ctx %s）：KV 會盡量留在顯存；"
                              "塞不下時由 llama.cpp 自行降級（見下方啟動訊息）。\n" % self.ctx.get())
            except Exception:
                pass
        # GPU 層數未指定時講清楚（只提示，不改變行為）
        if self.ngl.get().strip().lower() in ("all", "auto", ""):
            self._log("[GPU] 未指定 -ngl → 由 llama.cpp 依實際可用顯存自動分配層數"
                      "（啟動訊息會印 fitting params …）\n")
        if getattr(self, "_spec_note", ""):
            self._log(self._spec_note)
        for _n in getattr(self, "_build_notes", ()):
            self._log(_n + "\n")
        self._vram_baseline()
        try:
            proc = subprocess.Popen(cmd, cwd=self.server_dir(), env=launch_env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0)
        except Exception as e:
            messagebox.showerror("啟動失敗", str(e))
            return
        threading.Thread(target=self._reader, args=(proc, "llama"), daemon=True).start()
        _SPAWNED.add(proc)
        self.active_port = port
        self._api_ready_key = None
        self._ram_release_cmd = list(cmd)
        self._ram_released_pid = None
        _launch_lora = self.adv["lora"].get().strip()
        self._active_lora_path = os.path.normcase(os.path.abspath(_launch_lora)) if _launch_lora else ""
        self._lora_restart_note = None
        # ★ 新 server 是全新行程：LoRA 強度送不進命令列（本 UI 只送 --lora 路徑，
        #   scale 靠啟動後 POST /lora-adapters），所以必須清掉「已套用」快取，
        #   否則同一個 lora+scale 重啟後不會重套 → 強度靜默變回 llama.cpp 預設 1.0。
        self._lora_applied = None
        self._lora_try_ts = 0
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.lbl.config(text="狀態：啟動中…", foreground="#b80")

    def _exl3_env(self):
        """EXL3 啟動要額外加的環境變數（目前只有 -mcs 固定專家位置）。"""
        return llm_exl3.launch_env({k: self.adv[k].get() for k in ("exl3_mcs", "exl3_mcs_static") if k in self.adv})

    def _start_exl3(self, port):
        """EXL3：獨立 runtime 的 OpenAI 相容 server。只會停掉這套 runtime 自己的殘留程序。"""
        global proc
        busy = pids_listening_on(port)
        if busy:
            ours = {}
            for _n, _rt in (llm_exl3.list_runtimes(BASE) or [("", EXL3_RUNTIME)]):
                ours.update(llm_exl3.find_servers(_rt))
            mine = sorted(p for p in busy if p in ours)
            if mine and len(mine) == len(busy):
                if not messagebox.askyesno(
                        "EXL3 殘留程序",
                        f"埠 {port} 已有上次留下的 EXL3 server（PID {', '.join(map(str, mine))}）。\n"
                        "要先停止它再啟動嗎？"):
                    return
                for p in mine:
                    kill_pid(p, self._log)
                if not wait_port_free(port, log=self._log):
                    messagebox.showerror("埠仍被佔用", f"埠 {port} 仍未釋放，已取消啟動。")
                    return
            else:
                messagebox.showerror(
                    "埠已被佔用",
                    f"埠 {port} 已有其他服務（PID {', '.join(map(str, sorted(busy)))}）。\n\n"
                    "EXL3 不會停止其他引擎；請先停止它，或把「埠」改成沒在用的號碼（例：18440）。")
                return
        try:
            cmd = self.build_cmd()
        except Exception as e:
            messagebox.showerror("EXL3 設定錯誤", str(e))
            return
        self._log("$ " + subprocess.list2cmdline(cmd) + "\n")
        self._log(self._spec_note)
        self._vram_baseline()
        extra_env = self._exl3_env()
        if extra_env:
            self._log("[EXL3] 環境變數：" + " ".join(f"{k}={v}" for k, v in extra_env.items()) + "\n")
        try:
            proc = subprocess.Popen(cmd, cwd=self._exl3_rt(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    env={**os.environ, **extra_env},
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception as e:
            messagebox.showerror("啟動失敗", str(e))
            return
        threading.Thread(target=self._reader, args=(proc, "exl3"), daemon=True).start()
        _SPAWNED.add(proc)
        self.active_port = port
        self._api_ready_key = None
        self.external_pid = None
        self._external_kill_allowed = False
        self._active_lora_path = ""
        self._lora_restart_note = None
        self._lora_applied = None
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.lbl.config(text="狀態：EXL3 載入中…", foreground="#b80")

    def stop(self):
        global proc
        self._cancel_auto_restart()
        if proc and proc.poll() is None:
            self._log("[停止] 終止 PID %d\n" % proc.pid)
            proc._user_stopped = True
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except Exception:
                kill_pid(proc.pid, self._log)
            _SPAWNED.discard(proc)
        elif getattr(self, "external_pid", None):
            if getattr(self, "_external_kill_allowed", False):
                if messagebox.askyesno(
                        "外部 server",
                        f"目前接管的是已驗證的外部 llama-server（PID {self.external_pid}）。\n要終止它嗎？"):
                    kill_pid(self.external_pid, self._log)
            else:
                self._log(f"[停止] 已解除接管 PID {self.external_pid}；程序身分未驗證，因此未終止\n")
        proc = None
        self.external_pid = None
        self._external_kill_allowed = False
        self.active_port = None
        self._api_ready_key = None
        self._active_lora_path = None
        self._lora_restart_note = None
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.lbl.config(text="狀態：已停止", foreground="#b00")

    def _vram_baseline(self):
        """啟動前量一次整張卡的顯存（背景執行，量完前模型通常還沒開始配置顯存）。"""
        self._vram_before = None
        if llm_logview is None:
            return
        threading.Thread(target=lambda: setattr(self, "_vram_before", llm_logview.vram_usage()), daemon=True).start()

    def _vram_after_ready(self, p):
        """載入完成後量一次顯存，和啟動前比較；共用記憶體變多＝溢出到系統 RAM（會變慢）。"""
        def run():
            time.sleep(3)
            if p.poll() is not None:
                return
            txt = llm_logview.vram_report(getattr(self, "_vram_before", None), llm_logview.vram_usage())
            if txt:
                self._log(txt + "\n")
        threading.Thread(target=run, daemon=True).start()

    def _prune_logs_tick(self):
        """logs/ 依保留規則清掉舊檔（正在寫的那份不刪）；開 UI 時跑一次，之後每小時一次。"""
        if getattr(self, "_closed", False) or llm_logview is None:
            return
        try:
            gone = llm_logview.prune_logs(os.path.join(BASE, "logs"),
                                          protect=[getattr(self, "_raw_log_path", "")])
            if gone:
                self._log(f"[日誌] logs/ 清掉 {len(gone)} 份舊 log（保留最近 {llm_logview.LOG_KEEP} 份、"
                          f"{llm_logview.LOG_DAYS} 天內、合計 {llm_logview.LOG_MAX_BYTES // 2 ** 20}MB）\n")
        except Exception as e:
            self._log(f"[日誌] ⚠ 清理 logs/ 失敗：{e}\n")
        try:
            self.root.after(3600 * 1000, self._prune_logs_tick)
        except tk.TclError:
            pass

    def _open_raw_log(self):
        path = getattr(self, "_raw_log_path", "")
        if path and os.path.exists(path):
            os.startfile(path)
        else:
            d = os.path.join(BASE, "logs")
            os.makedirs(d, exist_ok=True)
            os.startfile(d)

    def _reader(self, p, engine="llama"):
        """讀 server 輸出：完整原始內容存 logs/；日誌區顯示整理後的重點（可勾「顯示原始輸出」切換）。
        程序異常結束時解讀結束碼並給建議。"""
        digest = raw = tail = None
        cap = getattr(llm_logview, "LOG_MAX_BYTES", 50 * 2 ** 20)
        written = 0
        if llm_logview is not None:
            digest = llm_logview.Exl3Digest() if engine == "exl3" else llm_logview.LlamaDigest()
            tail = llm_logview.Tail(80)
            try:
                raw, path = llm_logview.open_raw_log(BASE, engine)
                self._raw_log_path = path
                self._log(f"[日誌] 完整原始輸出：{path}\n")
            except OSError:
                raw = None
        last, ready = None, False
        try:
            for b in p.stdout:
                line = b.decode("utf-8", "replace")
                if raw is not None:
                    try:
                        _now = time.time()
                        s = (time.strftime("%m-%d %H:%M:%S", time.localtime(_now))
                             + f".{int(_now * 1000) % 1000:03d}  " + line.rstrip("\r\n") + "\n")
                        raw.write(s)
                        raw.flush()
                        written += len(s.encode("utf-8", "replace"))
                        if written > cap:
                            raw.write(f"[日誌] 這份 log 已達 {cap // 2 ** 20}MB，之後的輸出只顯示在畫面上\n")
                            raw.close()
                            raw = None
                    except (OSError, ValueError):
                        raw = None
                if digest is None:
                    self._log(line)
                    continue
                tail.add(line)
                shown = digest.feed(line)
                if self._raw_view:
                    self._log(line)
                else:
                    for o in shown:
                        self._log(o + "\n")
                if digest.last is not last:
                    last = digest.last
                    self._ui_events.put(("speed", last))
                if not ready and getattr(digest, "loaded", False):
                    ready = True
                    self._vram_after_ready(p)
        finally:
            try:
                code = p.wait(timeout=10)
            except Exception:
                code = p.poll()
            if raw is not None:
                raw.close()
            user_stopped = getattr(p, "_user_stopped", False)
            p._exit_code = code
            p._crashed = (not user_stopped) and is_crash_code(code)
            if code not in (0, None) and not user_stopped:
                lines = list(tail.q) if tail is not None else []
                info = explain_exit(code, lines)
                msg = [f"[程序異常結束] exit={code}｜{info['title']}", "  原因：" + info["reason"]]
                if info["frames"]:
                    msg.append("  崩潰位置：" + " ← ".join(f"{f}（{d}）" for d, f in info["frames"][:4]))
                msg += ["  建議：" + a for a in info["advice"]]
                if info["hip_graph"] and self.adv["hip_nograph"].get() == "1":
                    msg.append("  （這次已經停用 HIP Graph 仍然崩潰：請換一套執行檔或回報 llama.cpp）")
                if lines and not self._raw_view:
                    msg.append("  最後幾行原始輸出：")
                    msg += ["    " + x[:220] for x in lines[-12:]]
                self._log("\n".join(msg) + "\n")
            self._log("[程序結束]\n")
            events = getattr(self, "_ui_events", None)
            if events is not None:
                events.put(("process_exit", p))

    def _log(self, s):
        """任何執行緒都可呼叫；記下當下時間，實際 Tk 寫入只在主執行緒的 drain 執行。"""
        events = getattr(self, "_ui_events", None)
        if events is not None:
            events.put(("log", (time.strftime("%H:%M:%S"), str(s))))

    def _log_insert(self, s, ts=None):
        """寫進日誌畫面（一律往下加）；每一行開頭加上時間。"""
        at_bottom = self.log.yview()[1] >= 0.999   # 往上翻舊紀錄時不拉回底部
        ts = ts or time.strftime("%H:%M:%S")
        for piece in s.splitlines(keepends=True):
            if getattr(self, "_log_bol", True) and piece.strip():
                self.log.insert("end", ts + "  ", "ts")
            self.log.insert("end", piece)
            self._log_bol = piece.endswith("\n")
        if at_bottom:
            self.log.see("end")

    def _log_clear(self):
        self.log.delete("1.0", "end")
        self._log_bol = True

    def _log_trim(self):
        n = int(self.log.index("end-1c").split(".")[0])
        if n > LOG_VIEW_MAX:
            self.log.delete("1.0", f"{n - LOG_VIEW_MAX + 1}.0")

    def _drain_ui_events(self):
        global proc
        if getattr(self, "_closed", False):
            return
        try:
            for _i in range(800):
                try:
                    kind, payload = self._ui_events.get_nowait()
                except queue.Empty:
                    break
                if kind == "log":
                    self._log_insert(payload[1], payload[0])
                elif kind == "speed":
                    if payload:
                        _t = f"上次請求：生成 {payload['tps']:.1f} tok/s"
                        if payload.get("pp_tps"):
                            _t += f"｜預填 {payload['pp_tps']:.0f} tok/s"
                        if payload.get("acc") is not None:
                            _t += f"｜草稿接受 {payload['acc']:.0%}"
                        self.lbl_speed.config(text=_t)
                elif kind == "process_exit":
                    child = payload
                    _SPAWNED.discard(child)
                    if proc is child:
                        proc = None
                        self.active_port = None
                        self._api_ready_key = None
                        self._active_lora_path = None
                        self._lora_restart_note = None
                        self.btn_start.config(state="normal")
                        self.btn_stop.config(state="disabled")
                        self.lbl.config(text=f"狀態：程序已結束（exit={child.poll()}）", foreground="#b00")
                        if getattr(child, "_crashed", False):
                            self._maybe_auto_restart()
            self._log_trim()
        except (tk.TclError, RuntimeError):
            return
        self.root.after(100, self._drain_ui_events)

    def _maybe_auto_restart(self):
        """崩潰後自動重啟（有勾才做）：同一組設定、5 秒後；RESTART_LIMIT 內次數用完就停。"""
        if self.adv["auto_restart"].get() != "1" or self._closed:
            return
        now = time.time()
        n_max, window = RESTART_LIMIT
        self._restart_times = [t for t in self._restart_times if now - t < window]
        if len(self._restart_times) >= n_max:
            self._log(f"[自動重啟] {window // 60} 分鐘內已重啟 {n_max} 次，這次不再自動重啟；請先看上面的原因與建議\n")
            return
        self._restart_times.append(now)
        self._log(f"[自動重啟] 5 秒後重新啟動（{window // 60} 分鐘內第 {len(self._restart_times)}/{n_max} 次；按「■ 停止」可取消）\n")
        self.lbl.config(text="狀態：崩潰，5 秒後自動重啟…", foreground="#b60")
        self._restart_after = self.root.after(5000, self._auto_restart_go)

    def _auto_restart_go(self):
        self._restart_after = None
        if self._closed or (proc and proc.poll() is None) or self.external_pid:
            return
        self._log("[自動重啟] 重新啟動中\n")
        self.start()

    def _cancel_auto_restart(self):
        if self._restart_after is not None:
            try:
                self.root.after_cancel(self._restart_after)
            except tk.TclError:
                pass
            self._restart_after = None
            self._log("[自動重啟] 已取消\n")

    # ---------- 狀態輪詢 ----------
    def _poll(self):
        alive = proc and proc.poll() is None
        p = self.active_port
        if p is None:
            try:
                p = parse_port(self.port.get())
            except ValueError:
                self.lbl.config(text="狀態：埠設定無效（請輸入 1–65535）", foreground="#b00")
                self.root.after(2000, self._poll)
                return
        if port_open(p):
            info = http_get("/props", timeout=2, port=p)
            if isinstance(info, dict) and info.get("backend") == "exllamav3":
                model = (info.get("alias") or "")[:40]
                nctx = info.get("default_generation_settings", {}).get("n_ctx", "?")
                st = info.get("status")
                if st == "ok":
                    self.lbl.config(text=f"狀態：RUNNING（EXL3）  port={p}  ctx={nctx}  {model}", foreground="#080")
                    self._log_api_ready(p, info)
                elif st == "error":
                    self._api_ready_key = None
                    self.lbl.config(text=f"狀態：EXL3 載入失敗：{str(info.get('error'))[:80]}", foreground="#b00")
                else:
                    self._api_ready_key = None
                    self.lbl.config(text=f"狀態：EXL3 載入模型中…  port={p}  {model}", foreground="#b80")
            elif isinstance(info, dict) and not info.get("_err"):
                model = os.path.basename(info.get("model_path", "") or "")[:40]
                nctx = info.get("default_generation_settings", {}).get("n_ctx", "?")
                self.lbl.config(text=f"狀態：RUNNING  port={p}  ctx={nctx}  {model}", foreground="#080")
                self._log_api_ready(p, info)
                self._release_loaded_copy()
                self._apply_lora_scale(p)
            else:
                self._api_ready_key = None
                self.lbl.config(text=f"狀態：port={p} 有服務，但不是可辨識的 llama-server", foreground="#b80")
        elif alive:
            self._api_ready_key = None
            self.lbl.config(text="狀態：啟動中（載入模型）…", foreground="#b80")
        else:
            self._api_ready_key = None
            self.lbl.config(text="狀態：未執行", foreground="#b00")
        self.root.after(2000, self._poll)

    def _log_api_ready(self, port, info):
        """服務就緒後列出可直接使用的 API 資訊，同一服務只顯示一次。"""
        key = (port, getattr(proc, "pid", None), getattr(self, "external_pid", None),
               info.get("model_path"), info.get("alias"))
        if getattr(self, "_api_ready_key", None) == key:
            return
        models = http_get("/v1/models", timeout=2, port=port)
        rows = models.get("data") if isinstance(models, dict) else None
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
            return
        model_id = rows[0].get("id")
        if not isinstance(model_id, str) or not model_id:
            return
        self._log("\n".join(("[API] OpenAI 相容介面已就緒",
                             f"Base URL：http://127.0.0.1:{port}/v1",
                             f"Model：{model_id}", "")))
        self._api_ready_key = key

    def _release_loaded_copy(self):
        """模型載入完成後做一次：把已複製進顯存的模型檔頁面交還 Windows（只處理本 UI 啟動的 mmap server）。"""
        child = proc
        if ram_release is None or not child or child.poll() is not None:
            return
        if getattr(self, "_ram_released_pid", None) == child.pid:
            return
        self._ram_released_pid = child.pid
        if not ram_release.eligible(getattr(self, "_ram_release_cmd", [])):
            self._log("[RAM] 載入模式不是 mmap（--no-mmap／mlock／none／dio），不釋放 working set\n")
            return

        def work():
            ok, before, after, err = ram_release.release(child.pid)
            if ok and before is not None and after is not None:
                self._log(f"[RAM] 模型已載入：釋放已上顯存的模型檔頁面，working set {before:.2f} → {after:.2f} GiB"
                          "（CPU 層用到時自動從檔案快取讀回）\n")
            else:
                self._log(f"[RAM] ⚠ 釋放 working set 沒成功：{err}\n")
        threading.Thread(target=work, daemon=True).start()

    def _apply_lora_scale(self, port):
        """server 就緒後，把 LoRA 強度以 API 套用（改值會即時重套，不必重啟）。
        用 POST /lora-adapters，繞開 --lora-scaled 在 Windows 的 FNAME:SCALE 冒號衝突。"""
        try:
            lora = self.adv["lora"].get().strip()
            if not lora:
                return
            configured = os.path.normcase(os.path.abspath(lora))
            launched = getattr(self, "_active_lora_path", None)
            if launched != configured:
                note = (launched, configured)
                if getattr(self, "_lora_restart_note", None) != note:
                    self._lora_restart_note = note
                    self._log("[LoRA] LoRA 路徑已在 server 啟動後變更；為避免把強度套到舊 adapter，請停止後重新啟動\n")
                return
            _raw = self.adv["lora_scale"].get().strip()
            try:
                scale = float(_raw) if _raw else 1.0
            except ValueError:
                return                      # 填了非數字 → 不套用（避免洗版）
            want = (lora, scale)
            if getattr(self, "_lora_applied", None) == want:
                return                      # 已套用過這個組合
            now = time.time()
            if now - getattr(self, "_lora_try_ts", 0) < 10:
                return                      # 失敗後節流，10 秒才重試一次
            self._lora_try_ts = now
            r = http_post("/lora-adapters", [{"id": 0, "scale": scale}],
                          timeout=5, port=port)
            if isinstance(r, dict) and r.get("_err"):
                self._log(f"[LoRA] 套用強度 {scale} 失敗：{r['_err']}\n")
                return
            cur = http_get("/lora-adapters", timeout=3, port=port)
            got = cur[0].get("scale") if isinstance(cur, list) and cur and isinstance(cur[0], dict) else None
            try:
                confirmed = abs(float(got) - scale) <= 1e-6
            except (TypeError, ValueError):
                confirmed = False
            if not confirmed:
                self._log(f"[LoRA] server 未確認強度 {scale}（回傳 scale={got!r}），稍後重試\n")
                return
            self._lora_applied = want
            self._log(f"[LoRA] 已確認套用強度 scale={got}（{os.path.basename(lora)}）\n")
        except Exception as e:
            self._log(f"[LoRA] 套用強度例外：{e}\n")

    def _lora_mismatch_note(self):
        """LoRA 檔若位於「別的執行環境」目錄底下（或檔案不存在）→ 回傳警告文字，否則 ""。

        為什麼要檢查：LoRA 是綁在特定基底模型上的，換了模型卻還掛著舊 LoRA，
        輕則完全無效（表面照跑，實際沒套用），重則載入報錯。
        """
        try:
            lora = self.adv["lora"].get().strip()
        except Exception:
            return ""
        if not lora:
            return ""
        lp = os.path.normcase(os.path.abspath(lora))
        cur = os.path.normcase(os.path.abspath(self.server_dir() or ""))
        for n, d in RUNTIMES:
            dp = os.path.normcase(os.path.abspath(d or ""))
            if not dp or dp == cur:
                continue
            if lp.startswith(dp + os.sep):
                return (f"這個 LoRA 檔位於「{n}」的執行環境目錄底下，"
                        f"但目前選的執行環境是「{self.runtime.get()}」。\n"
                        "LoRA 是綁在特定基底模型上的：基底不符會載入報錯，"
                        "或看起來有載入卻完全沒效果。")
        if not os.path.exists(lora):
            return f"找不到這個 LoRA 檔：{lora}"
        return ""


    # ---------- 每模型設定（profiles.json） ----------
    # 選哪顆模型，畫面就是哪顆模型存過的設定（執行檔、草稿、模式、全部參數、聊天模板檔、LoRA）。
    # 「💾 存到此模型」才寫檔；切換模型或關閉視窗時有未存的變更會先問。
    def _label_for(self, path):
        """模型路徑 → 下拉清單裡的顯示字串（找不到回空字串）。"""
        k = model_key(fix_path(path)) if path else ""
        return next((lab for lab, p in self._model_map.items() if model_key(p) == k), "") if k else ""

    def _collect_profile(self):
        d = {"mode": self.mode.get(), "ctx": self.ctx.get(), "ngl": self.ngl.get(), "ngld": self.ngld.get(),
             "ctk": self.ctk.get(), "ctv": self.ctv.get(), "rbud": self.rbud.get(),
             "fa": bool(self.fa.get()), "nkvo": bool(self.nkvo.get()), "think": self.think.get(),
             "jinja": bool(self.jinja.get()), "runtime": self.runtime.get(),
             "drafter_path": self._drafter_map.get(self.drafter.get(), ""),
             "adv": {k: v.get() for k, v in self.adv.items()}}
        return d

    def _state(self):
        """dirty 比對用：這顆模型的設定＋選的模板＋全域的埠。"""
        return self._collect_profile(), self.port.get().strip(), self._tpl_name()

    def _tpl_name(self):
        """目前選的模板名；「不使用模板」或模板已不存在回空字串。"""
        tv = getattr(self, "tpl", None)
        n = tv.get() if tv is not None else ""
        return n if n in self._store["templates"] else ""

    def _select_drafter_path(self, dp):
        """依路徑選草稿模型（"" = 自動、"-" = 不使用）；檔案還在但清單沒有的路徑補一項 [記憶]。"""
        if dp in ("", "-"):
            self.drafter.set(self._drafters[0] if dp == "" else self._drafters[1])
            return
        dp = fix_path(dp)
        hit = next((k for k, v in self._drafter_map.items()
                    if v and v != "-" and os.path.normcase(v) == os.path.normcase(dp)), "")
        if not hit:      # 記住的 DF 不在清單（改檔名／搬位置）→ 補一項，記憶不會消失
            label = "[記憶] " + os.path.basename(dp)
            if label not in self._drafters:
                self._drafters.append(label)
                self._drafter_map[label] = dp
                self.cb_drafter.config(values=list(self._drafters))
            hit = label
        self.drafter.set(hit)

    def _apply_fields(self, d, adv_keys):
        """把設定填進畫面。頂層欄位有才填；adv_keys 內的參數一律填（缺的用程式預設）。"""
        for var, key in ((self.mode, "mode"), (self.ctx, "ctx"), (self.ngl, "ngl"), (self.ngld, "ngld"),
                         (self.ctk, "ctk"), (self.ctv, "ctv"), (self.rbud, "rbud")):
            if isinstance(d.get(key), str):
                var.set(d[key])
        for var, key in ((self.fa, "fa"), (self.nkvo, "nkvo"), (self.jinja, "jinja")):
            if isinstance(d.get(key), bool):
                var.set(d[key])
        if d.get("think") in ("auto", "on", "off"):
            self.think.set(d["think"])
        adv = d.get("adv") if isinstance(d.get("adv"), dict) else {}
        for k in adv_keys:
            v = adv.get(k)
            self.adv[k].set(v if isinstance(v, str) else self._adv_defaults.get(k, ""))
        if not self.adv["vision"].get():
            self.adv["vision"].set("off")
        if not self.adv["parallel"].get():
            self.adv["parallel"].set("2")

    def _apply_profile(self, prof):
        """整份模型設定填進畫面（含執行檔、草稿）。回傳要寫進日誌的提醒。"""
        notes = []
        prof = {**self._defaults, **{k: v for k, v in prof.items() if k != "adv"},
                "adv": prof.get("adv") if isinstance(prof.get("adv"), dict) else {}}
        self._apply_fields(prof, list(self.adv))
        rt = prof.get("runtime")
        names = [n for n, _d in RUNTIMES]
        if isinstance(rt, str) and rt in names:
            self.runtime.set(rt)
        else:
            self.runtime.set(self._defaults["runtime"])
            if isinstance(rt, str) and rt:
                notes.append(f"記住的執行檔 {rt} 已不存在，改用 {self.runtime.get()}")
        dp = prof.get("drafter_path")
        dp = dp if isinstance(dp, str) else ""
        if dp not in ("", "-") and not os.path.exists(fix_path(dp)):
            notes.append(f"記住的草稿模型 {os.path.basename(dp)} 已不存在，改成自動配對")
            dp = ""
        self._select_drafter_path(dp)
        return notes

    def _load_model_profile(self, path, quiet=False):
        """畫面換成這顆模型的設定；沒存過就是程式預設值。"""
        key = model_key(path)
        prof = self._store["models"].get(key) if key else None
        prev = self._applying
        self._applying = True
        try:
            notes = self._apply_profile(prof if isinstance(prof, dict) else self._defaults)
        finally:
            self._applying = prev
        self._cur_key, self._cur_path = key, path
        self._has_profile = isinstance(prof, dict)
        if hasattr(self, "cb_tpl"):
            self.tpl.set(self._tpl_for_profile(prof))
            self._tpl_last = self._tpl_name()
        self._lora_applied = None
        self._lora_try_ts = 0
        self._baseline = self._state()
        self._dirty = False
        # 存的內容跟畫面對不上（執行檔／草稿已不在）→ 標成未儲存，按 💾 才把修正寫回
        self._force_dirty = bool(notes) and self._has_profile
        self._update_dirty()
        self._sync_model_status()
        name = os.path.basename(path) if path else ""
        for n in notes:
            self._log(f"[設定] ⚠ {name}：{n}\n")
        if not quiet and path:
            self._log(f"[設定] 已載入「{name}」的設定\n" if self._has_profile else
                      f"[設定] 「{name}」還沒存過設定，目前是預設值（可套用參數模板，調好後按 💾 存到這顆模型）\n")

    def _on_model_change(self, *_a):
        """使用者換主模型：有未存的變更先問，再載入新模型的設定。"""
        if self._applying:
            return
        new = self.model_path()
        if model_key(new) == self._cur_key:
            self._sync_model_status()
            return
        if self._dirty and self._cur_path:
            ans = messagebox.askyesnocancel(
                "切換模型前要儲存嗎？",
                f"「{os.path.basename(self._cur_path)}」的設定有未儲存的變更。\n\n"
                "【是】存到這顆模型後再切換\n【否】捨棄變更並切換\n【取消】留在目前的模型")
            if ans is None:
                back = self._label_for(self._cur_path)
                if back:
                    self._applying = True
                    try:
                        self.model.set(back)
                    finally:
                        self._applying = False
                    return
            elif ans and not self._save_profile_to(self._cur_key, self._cur_path):
                messagebox.showerror("儲存失敗", f"無法寫入：\n{PROFILES_FILE}\n\n留在目前的模型，變更沒有遺失。")
                back = self._label_for(self._cur_path)
                if back:
                    self._applying = True
                    try:
                        self.model.set(back)
                    finally:
                        self._applying = False
                return
        self._load_model_profile(new)
        self._remember_last_model()

    def _remember_last_model(self, layout=False):
        """下次開 UI 回到這顆模型（只記模型，不動任何已存的參數）；layout＝連視窗大小、分隔線一起記。"""
        changed = False
        mp = self.model_path()
        if mp and self._store.get("last_model") != mp:
            self._store["last_model"] = mp
            changed = True
        if layout:
            ui = self._ui_state()
            if ui != self._ui_saved():
                self._store.setdefault("global", {})["ui"] = ui
                changed = True
        if changed:
            save_store(self._store)

    def _mark_dirty(self, *_a):
        if self._applying:
            return
        self._update_dirty()

    def _update_dirty(self):
        if self._baseline is not None:
            self._dirty = self._state() != self._baseline or getattr(self, "_force_dirty", False)
        if self._dirty:
            txt, fg = "● 有未儲存的變更（按 💾 才會存到這顆模型）", "#b60"
        elif self._has_profile:
            txt, fg = "✔ 與這顆模型存的設定相同", "#2a7"
        else:
            txt, fg = "○ 這顆模型還沒存過設定（目前是預設值）", "#06c"
        for lbl, btn in getattr(self, "_dirty_views", ()):
            try:
                lbl.config(text=txt, foreground=fg)
                btn.config(state="normal" if self._dirty else "disabled")
            except tk.TclError:
                pass
        self._tpl_update_state()

    def _tpl_diff(self, name):
        """目前參數跟模板不同的欄位（模板沒有的參數以程式預設比較，跟套用時一致）；沒有這個模板回 None。"""
        t = self._store["templates"].get(name) if name else None
        if not isinstance(t, dict):
            return None
        cur = template_from(self._collect_profile())
        diff = [k for k in cur if k != "adv" and k in t and cur[k] != t[k]]
        ta = t.get("adv") if isinstance(t.get("adv"), dict) else {}
        diff += [k for k, v in cur["adv"].items() if ta.get(k, self._adv_defaults.get(k, "")) != v]
        return diff

    def _key_label(self, k):
        return self._key_labels.get(k) or TOP_KEY_LABELS.get(k) or k

    def _tpl_diff_vals(self, name, diff):
        """不同的項目：[(名稱, 模板的值, 畫面上的值)]。"""
        t = self._store["templates"].get(name) or {}
        ta = t.get("adv") if isinstance(t.get("adv"), dict) else {}
        cur = template_from(self._collect_profile())

        def show(v):
            return "空白" if v in ("", None) else ("勾" if v is True else "不勾" if v is False else str(v))
        out = []
        for k in diff or ():
            if k in cur["adv"]:
                now, was = cur["adv"][k], ta.get(k, self._adv_defaults.get(k, ""))
            else:
                now, was = cur.get(k), t.get(k)
            out.append((self._key_label(k), show(was), show(now)))
        return out

    def _tpl_update_state(self):
        lbl = getattr(self, "lbl_tpl_state", None)
        if lbl is None:
            return
        name = self._tpl_name()
        diff = self._tpl_diff(name)
        self._tpl_tip.text = (f"畫面上的值跟模板「{name}」不同的項目：\n" + "\n".join(
            f"{lab}：模板 {was}｜畫面 {now}" for lab, was, now in self._tpl_diff_vals(name, diff))
            + "\n\n按「💾 存回模板」把模板改成畫面上的值。") if diff else ""
        try:
            if diff is None:
                lbl.config(text="")
                self.btn_tpl_save.config(state="disabled")
            elif diff:
                lbl.config(text=f"● 跟模板不同 {len(diff)} 項", foreground="#b60")
                self.btn_tpl_save.config(state="normal")
            else:
                lbl.config(text="✔ 跟模板相同", foreground="#2a7")
                self.btn_tpl_save.config(state="disabled")
        except tk.TclError:
            pass

    def _save_profile_to(self, key, path):
        """把畫面上的設定存成 key 這顆模型的設定（連同全域的埠）。"""
        if not key:
            return False
        prof = self._collect_profile()
        prof["path"] = path
        prof["template"] = self._tpl_name()
        store = json.loads(json.dumps(self._store))
        store["models"][key] = prof
        store["global"]["port"] = self.port.get().strip() or str(PORT)
        store["last_model"] = path
        if not save_store(store):
            self._log(f"[設定] ⚠ 存檔失敗（無法寫入 {PROFILES_FILE}），設定還在畫面上，可以再按一次 💾\n")
            return False
        back = normalize_store(_read_json(PROFILES_FILE) or None)
        if not back or back["models"].get(key) != prof:
            self._log(f"[設定] ⚠ 存檔後讀回的內容不一致（{PROFILES_FILE}），請再按一次 💾\n")
            return False
        old = self._store["models"].get(key)
        self._store = store
        changed = []
        if isinstance(old, dict):
            for k in PROFILE_KEYS:
                if old.get(k) != prof.get(k):
                    changed.append(k)
            oa, na = old.get("adv") or {}, prof["adv"]
            changed += [k for k in na if oa.get(k, self._adv_defaults.get(k, "")) != na[k]]
        what = (f"更新 {len(changed)} 項（{'、'.join(changed[:8])}{'…' if len(changed) > 8 else ''}）" if changed
                else "內容沒有變" if isinstance(old, dict) else "第一次存")
        self._log(f"[設定] 已存到「{os.path.basename(path)}」：{what}\n")
        return True

    def save_now(self):
        """存目前這顆模型的設定。"""
        mp = self.model_path()
        if not mp:
            return False
        ok = self._save_profile_to(model_key(mp), mp)
        if ok:
            self._has_profile = True
            self._force_dirty = False
            self._baseline = self._state()
            self._update_dirty()
        return ok

    def _manual_save(self):
        if not self.model_path():
            messagebox.showwarning("沒有模型", "請先選一個主模型。")
            return
        if not self.save_now():
            messagebox.showerror("儲存失敗", f"無法寫入：\n{PROFILES_FILE}")

    def _revert_profile(self):
        """放棄未存的修改，回到這顆模型已存的設定（埠回到已存的值）。"""
        if not self._dirty:
            return
        prev = self._applying
        self._applying = True
        try:
            self.port.set(self._store["global"].get("port") or str(PORT))
        finally:
            self._applying = prev
        self._load_model_profile(self.model_path(), quiet=True)
        self._log("[設定] 已還原成這顆模型存的設定\n")

    # ---------- 參數模板 ----------
    # 只有參數，不含模型、草稿、執行檔、聊天模板檔、LoRA；套到目前這顆模型上，按 💾 才存。
    def _tpl_refresh_ui(self, select=None):
        names = sorted(self._store["templates"], key=str.lower)
        self.cb_tpl.config(values=[TPL_NONE] + names)
        cur = select if select is not None else self.tpl.get()
        self.tpl.set(cur if cur in names else TPL_NONE)
        self._tpl_last = self._tpl_name()
        self._tpl_update_state()

    def _tpl_for_profile(self, prof):
        """這顆模型存設定時選的模板；沒選或模板已刪掉＝不使用模板。"""
        name = prof.get("template") if isinstance(prof, dict) else None
        return name if isinstance(name, str) and name in self._store["templates"] else TPL_NONE

    def _tpl_save_back(self, name=None, ask=True):
        """把畫面上的參數寫進模板（模板原本的值 → 畫面上的值）。回傳是否寫入。"""
        name = name or self._tpl_name()
        diff = self._tpl_diff(name)
        if diff is None:
            messagebox.showinfo("參數模板", "先在下拉選一個模板，或按「＋ 另存新模板」建立。")
            return False
        if not diff:
            self._log(f"[模板] 「{name}」跟畫面上的參數相同，不用存\n")
            return True
        vals = self._tpl_diff_vals(name, diff)
        lines = [f"{lab}：{was} → {now}" for lab, was, now in vals]
        if ask and not messagebox.askyesno(
                "存回模板",
                f"把模板「{name}」改成畫面上的值？共 {len(diff)} 項（模板原本 → 改成）：\n\n"
                + "\n".join(lines[:15]) + ("\n…" if len(lines) > 15 else "")
                + "\n\n已經存過的各模型設定不會跟著變。"):
            return False
        store = json.loads(json.dumps(self._store))
        store["templates"][name] = template_from(self._collect_profile())
        if not save_store(store):
            messagebox.showerror("儲存失敗", f"無法寫入：\n{PROFILES_FILE}")
            return False
        self._store = store
        self._tpl_update_state()
        self._log(f"[模板] 已更新「{name}」：" + "、".join(lines[:8]) + ("…" if len(lines) > 8 else "") + "\n")
        return True

    def _tpl_apply_selected(self):
        """下拉選了模板：先處理舊模板上沒存的修改，再把新模板的參數填進來。"""
        new = self._tpl_name()
        old = getattr(self, "_tpl_last", "")
        if new == old and new:
            self._tpl_update_state()
            return
        diff = self._tpl_diff(old) if old else None
        if diff and self._dirty:
            ans = messagebox.askyesnocancel(
                "切換模板前要存回嗎？",
                f"畫面上的參數跟模板「{old}」不同 {len(diff)} 項（還沒存進模板）。\n\n"
                f"【是】先把這些修改存回「{old}」，再切換\n【否】不存回，直接切換\n【取消】留在「{old}」")
            if ans is None or (ans and not self._tpl_save_back(old, ask=False)):
                self.tpl.set(old or TPL_NONE)
                self._tpl_update_state()
                return
        self._tpl_last = new
        if not new:
            self._update_dirty()
            self._log("[模板] 改成不使用模板（參數不變）" + ("，按 💾 存到此模型才會記住" if self._dirty else "") + "\n")
            return
        tpl = self._store["templates"][new]
        keys = [k for k in self.adv if k not in TEMPLATE_SKIP_ADV]
        before = self._collect_profile()
        prev = self._applying
        self._applying = True
        try:
            self._apply_fields(tpl, keys)
            self._apply_engine_ui()
        finally:
            self._applying = prev
        after = self._collect_profile()
        n = sum(1 for k in after["adv"] if before["adv"].get(k) != after["adv"][k])
        n += sum(1 for k in PROFILE_KEYS if before.get(k) != after.get(k))
        self._update_dirty()
        self._sync_model_status()
        self._log(f"[模板] 已把「{new}」套到 {os.path.basename(self.model_path()) or '目前設定'}：改了 {n} 項"
                  + ("（按 💾 存到此模型，下次選到這顆模型就是這份）" if self._dirty else "") + "\n")

    def _tpl_save_as(self):
        from tkinter import simpledialog
        name = simpledialog.askstring("另存新模板", "新模板的名稱（跟現有模板同名會詢問是否覆蓋）",
                                      initialvalue="", parent=self.root)
        name = (name or "").strip()
        if not name:
            return
        if name in self._store["templates"] and not messagebox.askyesno(
                "覆蓋模板", f"模板「{name}」已存在，要用目前的參數覆蓋嗎？"):
            return
        store = json.loads(json.dumps(self._store))
        store["templates"][name] = template_from(self._collect_profile())
        if not save_store(store):
            messagebox.showerror("儲存失敗", f"無法寫入：\n{PROFILES_FILE}")
            return
        self._store = store
        self._tpl_refresh_ui(select=name)
        self._log(f"[模板] 已存成參數模板「{name}」\n")

    def _tpl_delete(self):
        name = self.tpl.get()
        if name not in self._store["templates"]:
            return
        if not messagebox.askyesno("刪除模板", f"要刪除參數模板「{name}」嗎？\n（各模型已存的設定不受影響）"):
            return
        store = json.loads(json.dumps(self._store))
        store["templates"].pop(name, None)
        if not save_store(store):
            messagebox.showerror("儲存失敗", f"無法寫入：\n{PROFILES_FILE}")
            return
        self._store = store
        self._tpl_refresh_ui(select="")
        self._update_dirty()
        self._log(f"[模板] 已刪除「{name}」\n")

    def _clear_lora_state(self):
        """清除 LoRA 欄位與執行中套用狀態快取。"""
        for key in ("lora", "lora_scale"):
            var = self.adv.get(key)
            if var is not None:
                var.set("")
        self._lora_applied = None
        self._lora_try_ts = 0

    # ---------- 重複檢查 ----------
    def _startup_scan(self):
        """UI 一開就靜默掃一次，先把重複狀況寫進日誌（不打擾使用者）。"""
        try:
            p = parse_port(self.port.get())
        except ValueError:
            p = PORT
        busy = pids_listening_on(p)
        servers = find_llama_servers()
        ours = RUNTIME_DIRS
        self._log(f"[設定] {os.path.basename(PROFILES_FILE)}：{len(self._store['models'])} 顆模型有存設定、"
                  f"{len(self._store['templates'])} 個參數模板（欄位改動不會自動存，按「💾 存到此模型」才寫入）\n")
        if busy:
            self._log(f"[開機掃描] 埠 {p} 已被佔用：PID {sorted(busy)}\n")
            self._log("            按「▶ 啟動」時會詢問【接管／終止並重啟／取消】\n")
        else:
            self._log(f"[開機掃描] 埠 {p} 目前可用\n")
        others = {pid: cl for pid, cl in servers.items()
                  if pid not in busy and any(o in (cl or "").lower() for o in ours)}
        if others:
            self._log(f"[開機掃描] 另有 {len(others)} 個殘留 llama-server：{sorted(others)}\n")

    def _preflight(self, port):
        """每次按「啟動」都強制執行。回傳 True=可啟動新的；False=中止或改為接管。"""
        busy = pids_listening_on(port)
        servers = find_llama_servers()
        ours = RUNTIME_DIRS

        if busy:
            detail = []
            unknown = []
            for p in sorted(busy):
                cl = servers.get(p)
                if cl:
                    detail.append(f"  • PID {p}（llama-server）\n    {cl[:220]}")
                else:
                    unknown.append(p)
                    detail.append(f"  • PID {p}（無法確認為 llama-server）")
            self._log(f"[預檢] 埠 {port} 已被佔用：PID {sorted(busy)}\n")
            if unknown:
                health = http_get("/props", timeout=2, port=port)
                if not isinstance(health, dict) or health.get("_err"):
                    messagebox.showerror(
                        "埠由其他程式佔用",
                        f"連接埠 {port} 由 PID {unknown} 使用，但無法確認是 llama-server。\n\n"
                        "為避免誤殺其他程式，本工具不會接管或終止它。請改用其他埠。")
                    return False
                if messagebox.askyesno(
                        "接管現有 llama-server",
                        f"連接埠 {port} 回應 llama-server API，但無法驗證程序身分。\n\n"
                        "只允許安全接管，不會提供終止重啟。要接管嗎？"):
                    self.external_pid = sorted(busy)[0]
                    self._external_kill_allowed = False
                    self.active_port = port
                    self._api_ready_key = None
                    self.btn_start.config(state="disabled")
                    self.btn_stop.config(state="normal")
                    self.lbl.config(text=f"狀態：外部 server  PID {self.external_pid}", foreground="#080")
                return False
            ans = messagebox.askyesnocancel(
                "埠已被佔用",
                f"連接埠 {port} 已被佔用：\n\n" + "\n".join(detail) + "\n\n"
                "【是】接管它（不重新啟動，直接連線使用）\n"
                "【否】先終止它，再啟動新的\n"
                "【取消】中止本次啟動")
            if ans is None:
                self._log("[預檢] 使用者取消啟動\n")
                return False
            if ans:
                self.external_pid = sorted(busy)[0]
                self._external_kill_allowed = True
                self.active_port = port
                self._api_ready_key = None
                self.btn_start.config(state="disabled")
                self.btn_stop.config(state="normal")
                self._log(f"[預檢] 接管既有 server（PID {self.external_pid}），不重新啟動\n")
                self.lbl.config(text=f"狀態：外部 server  PID {self.external_pid}", foreground="#080")
                return False
            self.external_pid = None
            for p in sorted(busy):
                if not kill_pid(p, self._log):
                    messagebox.showerror("終止失敗", f"無法終止 llama-server PID {p}，已取消啟動。")
                    return False
            if not wait_port_free(port, log=self._log):
                messagebox.showerror("埠仍被佔用", f"連接埠 {port} 尚未釋放，已取消啟動。")
                return False

        # 殘留：來自本專案目錄、但不在本埠的 llama-server
        leftovers = [(p, c) for p, c in servers.items()
                     if p not in busy and any(o in (c or "").lower() for o in ours)]
        if leftovers:
            lines = "\n".join(f"  • PID {p}" for p, _ in leftovers)
            self._log(f"[預檢] 發現 {len(leftovers)} 個殘留 llama-server：{sorted(p for p, _ in leftovers)}\n")
            ans = messagebox.askyesnocancel(
                "發現殘留程序",
                f"偵測到 {len(leftovers)} 個殘留的 llama-server（來自本專案目錄）：\n\n"
                f"{lines}\n\n"
                "【是】全部終止後再啟動\n"
                "【否】不管它，照樣啟動\n"
                "【取消】中止本次啟動")
            if ans is None:
                self._log("[預檢] 使用者取消啟動\n")
                return False
            if ans:
                for p, _ in leftovers:
                    kill_pid(p, self._log)
        return True

    def on_close(self):
        """關閉視窗＝自動關掉自己啟動的 server（防孤兒）。有未存的變更先問。"""
        global proc
        if self._dirty and self.model_path():
            ans = messagebox.askyesnocancel(
                "尚未儲存的變更",
                f"「{os.path.basename(self.model_path())}」的設定有未儲存的變更。\n\n"
                "【是】存到這顆模型後關閉\n【否】不儲存直接關閉\n【取消】不關閉")
            if ans is None:
                return
            if ans and not self.save_now():
                messagebox.showerror("儲存失敗", f"無法寫入：\n{PROFILES_FILE}\n\n視窗不關閉，變更沒有遺失。")
                return
        try:
            self._remember_last_model(layout=True)
        except Exception:
            pass
        self._cancel_auto_restart()
        if proc and proc.poll() is None:
            self._log("[關閉] 自動終止本 UI 啟動的 server PID %d\n" % proc.pid)
            proc._user_stopped = True
            try:
                proc.terminate()
                proc.wait(timeout=6)
            except Exception:
                pass
            if proc.poll() is None:
                kill_pid(proc.pid, self._log)
            _SPAWNED.discard(proc)
            proc = None
        elif getattr(self, "external_pid", None):
            if getattr(self, "_external_kill_allowed", False):
                if messagebox.askyesno(
                        "外部 server",
                        f"目前接管的是已驗證的外部 llama-server（PID {self.external_pid}）。\n要一起關閉嗎？"):
                    kill_pid(self.external_pid, self._log)
            self.external_pid = None
            self._external_kill_allowed = False
        self._closed = True
        self.root.destroy()

    def _clear_all(self):
        """清空全部參數（含「基本」「投機解碼」「MoE」「載入模式」）→ 啟動時用 llama.cpp 內建預設。"""
        _all = ADV_CORE + ADV_OPT + ADV_SPEC + ADV_NGRAM + ADV_CACHE + ADV_MOE + ADV_LOAD + ADV_LORA + ADV_EXTRA
        _n = len(_all)
        if not messagebox.askyesno(
                f"清空全部 {_n} 項參數",
                f"會把全部 {_n} 項（含「基本」的 temp / top-p / top-k / min-p、\n"
                "「投機解碼」、MoE 放 CPU 層數、載入模式、LoRA、自訂指令）清成空白，\n"
                "啟動時改用 llama.cpp 內建預設：\n"
                "    temp 0.80 / top-p 0.95 / top-k 40 / min-p 0.05 / n-max 3 …\n\n"
                "（清空只改畫面，按「💾 存到此模型」才會存）\n\n要繼續嗎？"):
            return
        n = 0
        for r in _all:
            self.adv[r[1]].set("")
            n += 1
        # 思考強度 / LoRA 強度有專屬 UI（不在清單內）→ 一起清
        for _extra in ("rea_effort", "lora_scale", "sngram", "chattpl"):
            if _extra in self.adv:
                self.adv[_extra].set("")
                n += 1
        self._lora_applied = None        # 清空後允許重新套用
        self._log(f"[參數] 已清空 {n} 項參數（可按「預覽完整指令」確認實際送出的內容）\n")

    def _clear_optional(self):
        """只清可選取樣參數，保留基本取樣 4 項。"""
        k = 0
        for r in ADV_OPT:
            if self.adv[r[1]].get():
                self.adv[r[1]].set("")
                k += 1
        self._log(f"[參數] 清掉 {k} 項可選取樣參數（重複懲罰／DRY／其他取樣）；基本取樣 4 項保留\n")

    def _preview_cmd(self):
        try:
            cmd = self.build_cmd()
        except Exception as e:
            messagebox.showerror("設定錯誤", str(e))
            return
        env = ""
        if not self.is_exl3() and self.adv["hip_nograph"].get() == "1":
            env = "環境變數：GGML_CUDA_DISABLE_GRAPHS=1\n\n"
        elif self.is_exl3() and self._exl3_env():
            env = "環境變數：" + " ".join(f"{k}={v}" for k, v in self._exl3_env().items()) + "\n\n"
        messagebox.showinfo("完整啟動指令", env + " ".join(cmd))

    def refresh_status(self):
        pass


def enable_dpi_awareness():
    """宣告支援高 DPI（系統層級）：字跟線條清楚，不被 Windows 放大糊掉。要在建立 Tk 之前呼叫。"""
    if os.name != "nt":
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def relocate_settings():
    """舊版放在根目錄的 models.json／profiles.json 搬到 settings/（新位置已有檔案就不動）。回傳搬了哪些。"""
    moved = []
    for new in (REGISTRY, PROFILES_FILE):
        old = os.path.join(BASE, os.path.basename(new))
        if os.path.normcase(os.path.abspath(old)) == os.path.normcase(os.path.abspath(new)):
            continue
        if os.path.isfile(old) and not os.path.exists(new):
            try:
                os.makedirs(os.path.dirname(new), exist_ok=True)
                os.replace(old, new)
                moved.append(os.path.basename(new))
            except OSError:
                pass
    return moved


if __name__ == "__main__":
    relocate_settings()
    enable_dpi_awareness()
    root = tk.Tk()
    App(root)
    root.mainloop()
