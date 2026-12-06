import importlib.util
import os
import pathlib
import sys
import tempfile
import time
import unittest
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("gguf_ui", ROOT / "gguf-ui.py")
gguf_ui = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gguf_ui)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'lib'))
import llm_logview  # noqa: E402


class Var:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class StoreTests(unittest.TestCase):
    """profiles.json：每顆模型一份設定＋只含參數的模板。"""

    A = r"D:\GGUFRun\LLM-MODELS\A.gguf"
    B = r"D:\GGUFRun\LLM-MODELS\B.gguf"

    def legacy(self):
        presets = {
            "templates": {
                "TA": {"model_path": self.A, "drafter_path": "-", "runtime": "rt-old/", "ctx": "4096",
                       "think": True, "adv": {"temp": "0.6", "chattpl": "x.jinja", "lora": "l.gguf"}},
                "TB": {"model_path": self.B, "runtime": "rt-new/", "ctx": "8192", "adv": {"temp": "0.9"}},
            },
            "bind": {self.A.lower(): "TA"},
            "runtime_of": {gguf_ui.model_key(self.A): "rt-new/"},
            "chattpl_of": {gguf_ui.model_key(self.B): "b.jinja"},
            "default_model": "",
        }
        settings = {"model_path": self.B, "ctx": "16384", "port": "18500", "runtime": "rt-new/",
                    "adv": {"temp": "1"}}
        return presets, settings

    def test_bound_template_wins_over_settings_and_runtime_falls_back(self):
        presets, settings = self.legacy()
        s = gguf_ui.migrate_legacy(presets, settings, ["rt-new/"])
        a = s["models"][gguf_ui.model_key(self.A)]
        self.assertEqual(a["ctx"], "4096")
        self.assertEqual(a["think"], "on")
        self.assertEqual(a["runtime"], "rt-new/")       # rt-old 已不存在 → 用 runtime_of
        self.assertEqual(a["adv"]["chattpl"], "")        # 聊天模板檔只取 chattpl_of
        self.assertEqual(a["drafter_path"], "-")

    def test_template_model_path_beats_settings(self):
        presets, settings = self.legacy()
        s = gguf_ui.migrate_legacy(presets, settings, ["rt-new/"])
        b = s["models"][gguf_ui.model_key(self.B)]
        self.assertEqual(b["ctx"], "8192")
        self.assertEqual(b["adv"]["chattpl"], "b.jinja")
        self.assertEqual(s["last_model"], self.B)
        self.assertEqual(s["global"]["port"], "18500")

    def test_each_model_remembers_its_legacy_template(self):
        presets, settings = self.legacy()
        s = gguf_ui.migrate_legacy(presets, settings, ["rt-new/"])
        self.assertEqual(s["models"][gguf_ui.model_key(self.A)]["template"], "TA")
        self.assertEqual(s["models"][gguf_ui.model_key(self.B)]["template"], "TB")

    def test_settings_used_when_no_template_for_model(self):
        s = gguf_ui.migrate_legacy({}, {"model_path": self.A, "ctx": "2048", "adv": {"temp": "1"}})
        self.assertEqual(s["models"][gguf_ui.model_key(self.A)]["ctx"], "2048")
        self.assertEqual(s["templates"], {})

    def test_templates_drop_model_specific_fields(self):
        presets, settings = self.legacy()
        s = gguf_ui.migrate_legacy(presets, settings, ["rt-new/"])
        t = s["templates"]["TA"]
        self.assertNotIn("runtime", t)
        self.assertNotIn("drafter_path", t)
        self.assertNotIn("model_path", t)
        self.assertEqual(t["adv"], {"temp": "0.6"})
        self.assertEqual(t["ctx"], "4096")

    def test_normalize_rejects_other_versions_and_fills_parts(self):
        self.assertIsNone(gguf_ui.normalize_store({"models": {}}))
        self.assertIsNone(gguf_ui.normalize_store([]))
        s = gguf_ui.normalize_store({"version": gguf_ui.STORE_VERSION, "models": {"k": {"ctx": "1"}, "bad": 3}})
        self.assertEqual(set(s["models"]), {"k"})
        self.assertEqual(s["templates"], {})
        self.assertEqual(s["global"]["port"], str(gguf_ui.PORT))

    def patched_files(self, td):
        return mock.patch.multiple(
            gguf_ui,
            PROFILES_FILE=os.path.join(td, "profiles.json"),
            PRESETS_FILE=os.path.join(td, "presets.json"),
            SETTINGS_FILE=os.path.join(td, "ui-settings.json"),
            LEGACY_DIR=os.path.join(td, "legacy"))

    def test_load_store_migrates_once_and_moves_legacy_files(self):
        with tempfile.TemporaryDirectory() as td, self.patched_files(td):
            presets, settings = self.legacy()
            gguf_ui.atomic_write_json(gguf_ui.PRESETS_FILE, presets)
            gguf_ui.atomic_write_json(gguf_ui.SETTINGS_FILE, settings)
            s, msg = gguf_ui.load_store()
            self.assertIn("已轉換", msg)
            self.assertEqual(len(s["models"]), 2)
            self.assertTrue(os.path.exists(gguf_ui.PROFILES_FILE))
            self.assertFalse(os.path.exists(gguf_ui.PRESETS_FILE))
            self.assertFalse(os.path.exists(gguf_ui.SETTINGS_FILE))
            s2, msg2 = gguf_ui.load_store()
            self.assertEqual(msg2, "")
            self.assertEqual(s2["models"].keys(), s["models"].keys())

    def test_corrupt_profiles_is_kept_aside(self):
        with tempfile.TemporaryDirectory() as td, self.patched_files(td):
            pathlib.Path(gguf_ui.PROFILES_FILE).write_text("{broken", encoding="utf-8")
            s, msg = gguf_ui.load_store()
            self.assertEqual(s["models"], {})
            self.assertIn(".bad-", msg)
            self.assertEqual(len(list(pathlib.Path(td).glob("profiles.json.bad-*"))), 1)


class CrashExplainTests(unittest.TestCase):
    HIP_LINES = [
        "srv  update_slots: decoding ...",
        "Exception Code: 0xC0000005",
        r"0x00007FFB1D2C1A2B, D:\GGUFRun\RUNTIMES\llama\amdhip64_7.dll(0x00007FFB1C000000) + 0x12C1A2B byte(s), "
        "hipGraphLaunch() + 0x33 byte(s)",
        r"0x00007FFB2A001234, D:\GGUFRun\RUNTIMES\llama\ggml-hip.dll(0x00007FFB2A000000) + 0x1234 byte(s), "
        "ggml_backend_cuda_graph_compute() + 0x99 byte(s)",
    ]

    def test_hip_graph_crash_is_explained(self):
        r = gguf_ui.explain_exit(3221225477, self.HIP_LINES)
        self.assertTrue(r["crash"])
        self.assertTrue(r["hip_graph"])
        self.assertIn("0xC0000005", r["title"])
        self.assertIn(("amdhip64_7.dll", "hipGraphLaunch"), r["frames"])
        self.assertTrue(any("HIP Graph" in a for a in r["advice"]))

    def test_signed_exit_code_is_same_crash(self):
        self.assertEqual(gguf_ui.exit_code_u32(-1073741819), 0xC0000005)
        self.assertTrue(gguf_ui.is_crash_code(-1073741819))

    def test_normal_and_error_exits(self):
        self.assertIsNone(gguf_ui.explain_exit(0, []))
        self.assertFalse(gguf_ui.is_crash_code(1))
        self.assertFalse(gguf_ui.is_crash_code(0xC000013A))
        r = gguf_ui.explain_exit(1, ["llama_model_load: error loading model: failed to open file"])
        self.assertFalse(r["crash"])
        self.assertTrue(any("failed to open" in a for a in r["advice"]))

    def test_oom_advice(self):
        r = gguf_ui.explain_exit(0xC0000409, ["ggml_backend_cuda_buffer_type_alloc_buffer: out of memory"])
        self.assertTrue(any("記憶體不足" in a for a in r["advice"]))


class LoadSummaryTests(unittest.TestCase):
    LINES = """\
I load_model: loading model 'D:\\M\\main.gguf'
I load_tensors: offloaded 42/42 layers to GPU
I load_tensors:        ROCm0 model buffer size = 10752.16 MiB
I load_tensors:    ROCm_Host model buffer size = 11805.44 MiB
I load_tensors:   CPU_Mapped model buffer size = 10986.57 MiB
I llama_kv_cache:      ROCm0 KV buffer size =   462.66 MiB
I llama_kv_cache: size =  462.66 MiB ( 84224 cells,  10 layers,  1/1 seqs), K (q4_0):  231.33 MiB, V (q4_0):  231.33 MiB
I llama_kv_cache: size =  115.66 MiB ( 84224 cells,  10 layers,  1/1 seqs), K (q4_0):  115.66 MiB, V (q4_0):    0.00 MiB
I common_speculative_init_result: creating MTP draft context against the target model 'D:\\M\\main.gguf'
I llama_kv_cache: size =  164.50 MiB ( 84224 cells,   1 layers,  1/1 seqs), K (f16):   82.25 MiB, V (f16):   82.25 MiB
I spec common_specu: - gpu_layers=-1, cache_k=f16, cache_v=f16, ctx_tgt=yes, ctx_dft=yes, devices=[default]
I srv  load_model: model loaded
"""

    def test_main_and_mtp_kv_are_separate_and_host_is_ram(self):
        d = llm_logview.LlamaDigest()
        out = []
        for line in self.LINES.splitlines():
            out += d.feed(line + "\n") or []
        text = "\n".join(out)
        main = next(x for x in out if "主模型：" in x)
        self.assertIn("KV q4_0/q4_0", main)
        self.assertIn("權重 顯卡 10.5 GiB", main.replace("10,752 MiB", "10.5 GiB"))
        self.assertIn("RAM 11,805 MiB", main)
        self.assertIn("檔案映射 10,987 MiB", main)
        self.assertNotIn("f16", main)
        self.assertIn("MTP 草稿", text)
        self.assertIn("KV f16/f16", next(x for x in out if "MTP 草稿" in x))


class LogRetentionTests(unittest.TestCase):
    def make_logs(self, d, n, size=10, start=1_800_000_000, step=3600):
        paths = []
        for i in range(n):
            ts = start + i * step
            p = pathlib.Path(d) / time.strftime("llama-%Y%m%d-%H%M%S.log", time.localtime(ts))
            p.write_bytes(b"x" * size)
            os.utime(p, (ts, ts))
            paths.append(p)
        return paths

    def test_keeps_newest_by_count(self):
        with tempfile.TemporaryDirectory() as td:
            paths = self.make_logs(td, 20)
            (pathlib.Path(td) / "notes.txt").write_text("keep")
            gone = llm_logview.prune_logs(td, keep=15, days=14, max_bytes=10 ** 9, now=paths[-1].stat().st_mtime)
            self.assertEqual(len(gone), 5)
            left = sorted(p.name for p in pathlib.Path(td).glob("*.log"))
            self.assertEqual(left, sorted(p.name for p in paths[-15:]))
            self.assertTrue((pathlib.Path(td) / "notes.txt").exists())

    def test_file_being_written_is_never_removed(self):
        with tempfile.TemporaryDirectory() as td:
            paths = self.make_logs(td, 4, size=100)
            cur = paths[0]                                # 最舊的那份正在寫
            gone = llm_logview.prune_logs(td, keep=2, days=10 ** 6, max_bytes=10 ** 9,
                                          now=paths[-1].stat().st_mtime, protect=[str(cur)])
            self.assertTrue(cur.exists())
            self.assertEqual(sorted(gone), sorted(str(p) for p in paths[1:3]))

    def test_drops_old_and_oversize(self):
        with tempfile.TemporaryDirectory() as td:
            paths = self.make_logs(td, 6, size=100, step=5 * 86400)
            gone = llm_logview.prune_logs(td, keep=15, days=14, max_bytes=250, now=paths[-1].stat().st_mtime)
            left = sorted(p.name for p in pathlib.Path(td).glob("*.log"))
            self.assertEqual(left, sorted(p.name for p in paths[-2:]))
            self.assertEqual(len(gone), 4)


class AppProfileTests(unittest.TestCase):
    """真的建 UI：選模型載入它的設定、改欄位算未儲存、模板只動參數。"""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        td = self.td.name
        self.models = pathlib.Path(td) / "LLM-MODELS"
        self.models.mkdir()
        self.other = pathlib.Path(td) / "elsewhere"
        self.other.mkdir()
        for n in ("alpha.gguf", "beta.gguf", "tiny-dspark-draft.gguf"):
            (self.models / n).write_bytes(b"GGUF")
        self.patch = mock.patch.multiple(
            gguf_ui,
            BASE=td,
            LLM_MODELS=str(self.models),
            REGISTRY=os.path.join(td, "models.json"),
            PROFILES_FILE=os.path.join(td, "profiles.json"),
            PRESETS_FILE=os.path.join(td, "presets.json"),
            SETTINGS_FILE=os.path.join(td, "ui-settings.json"),
            LEGACY_DIR=os.path.join(td, "legacy"))
        self.patch.start()
        self.ask = mock.patch.object(gguf_ui.messagebox, "askyesnocancel", return_value=False)
        self.ask_mock = self.ask.start()
        self.root = None
        self.new_app()

    def new_app(self):
        import tkinter as tk
        self.close_app()
        self.root = tk.Tk()
        self.root.withdraw()
        self.app = gguf_ui.App(self.root)
        self.labels = list(self.app.cb_model.cget("values"))
        return self.app

    def close_app(self):
        if self.root is not None:
            for job in self.root.tk.splitlist(self.root.tk.call("after", "info")):
                self.root.after_cancel(job)
            self.root.destroy()
            self.root = None

    def tearDown(self):
        self.close_app()
        self.ask.stop()
        self.patch.stop()
        self.td.cleanup()

    def pick(self, name):
        self.app.cb_model.set(next(v for v in self.labels if name in v))
        self.app.cb_model.event_generate("<<ComboboxSelected>>")
        self.root.update()

    def choose(self, name):
        """像使用者一樣在模板下拉選一項。"""
        self.app._tpl_refresh_ui()
        self.app.cb_tpl.set(name)
        self.app.cb_tpl.event_generate("<<ComboboxSelected>>")
        self.root.update()

    def stored(self):
        import json
        with open(gguf_ui.PROFILES_FILE, encoding="utf-8") as f:
            return json.load(f)

    def test_each_model_keeps_its_own_settings(self):
        app = self.app
        self.pick("alpha")
        app.ctx.set("4096")
        app.adv["temp"].set("0.3")
        self.assertTrue(app._dirty)
        app.save_now()
        self.assertFalse(app._dirty)
        self.pick("beta")
        self.assertNotEqual(app.ctx.get(), "4096")
        app.ctx.set("8192")
        app.save_now()
        self.pick("alpha")
        self.assertEqual(app.ctx.get(), "4096")
        self.assertEqual(app.adv["temp"].get(), "0.3")
        self.assertFalse(app._dirty)
        st = self.stored()
        self.assertEqual({os.path.basename(v["path"]) for v in st["models"].values()}, {"alpha.gguf", "beta.gguf"})

    def test_switching_with_unsaved_changes_asks_and_discards_on_no(self):
        app = self.app
        self.pick("alpha")
        app.save_now()
        app.ctx.set("1234")
        self.pick("beta")
        self.assertEqual(self.ask_mock.call_count, 1)
        self.pick("alpha")
        self.assertNotEqual(app.ctx.get(), "1234")

    def test_cancel_keeps_current_model(self):
        app = self.app
        self.pick("alpha")
        app.ctx.set("1234")
        self.ask_mock.return_value = None
        self.pick("beta")
        self.assertIn("alpha", app.model.get())
        self.assertEqual(app.ctx.get(), "1234")

    def test_template_applies_params_only(self):
        app = self.app
        self.pick("alpha")
        app._store["templates"]["T"] = {"ctx": "2048", "adv": {"temp": "0.2"}}
        rt, df = app.runtime.get(), app.drafter.get()
        app.tpl.set("T")
        app._tpl_apply_selected()
        self.assertEqual(app.ctx.get(), "2048")
        self.assertEqual(app.adv["temp"].get(), "0.2")
        self.assertEqual((app.runtime.get(), app.drafter.get()), (rt, df))
        self.assertIn("alpha", app.model.get())
        self.assertTrue(app._dirty)
        app._revert_profile()
        self.assertNotEqual(app.ctx.get(), "2048")
        self.assertFalse(app._dirty)

    def test_template_select_applies_immediately(self):
        app = self.app
        self.pick("alpha")
        app._store["templates"]["T"] = {"ctx": "2048", "adv": {"temp": "0.2"}}
        app._tpl_refresh_ui()
        app.cb_tpl.set("T")
        app.cb_tpl.event_generate("<<ComboboxSelected>>")
        self.root.update()
        self.assertEqual(app.ctx.get(), "2048")
        self.assertEqual(app.adv["temp"].get(), "0.2")
        self.assertIn("相同", app.lbl_tpl_state.cget("text"))
        self.assertEqual(str(app.btn_tpl_save.cget("state")), "disabled")

    def test_template_save_back_writes_template(self):
        app = self.app
        self.pick("alpha")
        app._store["templates"]["T"] = {"ctx": "2048", "adv": {"temp": "0.2"}}
        self.choose("T")
        app.adv["temp"].set("0.9")
        self.assertIn("不同 1 項", app.lbl_tpl_state.cget("text"))
        self.assertEqual(str(app.btn_tpl_save.cget("state")), "normal")
        with mock.patch.object(gguf_ui.messagebox, "askyesno", return_value=True):
            app._tpl_save_back()
        self.assertEqual(self.stored()["templates"]["T"]["adv"]["temp"], "0.9")
        self.assertIn("相同", app.lbl_tpl_state.cget("text"))
        self.assertTrue(app._dirty)                     # 模型本身還沒存

    def test_no_template_mode_is_kept(self):
        app = self.app
        app._store["templates"]["T"] = {"ctx": "2048", "adv": {"temp": "0.2"}}
        self.pick("alpha")
        self.assertEqual(app.tpl.get(), gguf_ui.TPL_NONE)
        self.assertIn(gguf_ui.TPL_NONE, app.cb_tpl.cget("values"))
        self.choose("T")
        app.save_now()
        self.choose(gguf_ui.TPL_NONE)
        self.assertEqual(app.ctx.get(), "2048")          # 參數不動
        self.assertTrue(app._dirty)                       # 改成不使用模板也算變更
        app.save_now()
        self.assertEqual(self.stored()["models"][app._cur_key]["template"], "")
        app = self.new_app()
        self.assertEqual(app.tpl.get(), gguf_ui.TPL_NONE)

    def test_template_not_auto_assigned(self):
        app = self.app
        self.pick("alpha")
        app.save_now()
        prof = app._collect_profile()
        app._store["templates"]["Same"] = gguf_ui.template_from(prof)
        app = self.new_app()
        self.assertEqual(app.tpl.get(), gguf_ui.TPL_NONE)

    def test_save_back_dialog_shows_template_old_to_new(self):
        app = self.app
        self.pick("alpha")
        app._store["templates"]["T"] = {"ctx": "2048", "adv": {"ncmoe": "22"}}
        self.choose("T")
        app.adv["ncmoe"].set("25")
        with mock.patch.object(gguf_ui.messagebox, "askyesno", return_value=False) as ask:
            app._tpl_save_back()
        self.assertIn("22 → 25", ask.call_args[0][1])
        self.assertIn("模板 22｜畫面 25", app._tpl_tip.text)

    def test_switch_template_with_unsaved_edits_asks(self):
        app = self.app
        app._store["templates"]["T"] = {"ctx": "2048", "adv": {"temp": "0.2"}}
        app._store["templates"]["U"] = {"ctx": "4096", "adv": {"temp": "0.5"}}
        self.pick("alpha")
        self.choose("T")
        app.adv["temp"].set("0.9")
        self.ask_mock.return_value = None                 # 取消：留在 T、修改還在
        self.choose("U")
        self.assertEqual(app.tpl.get(), "T")
        self.assertEqual(app.adv["temp"].get(), "0.9")
        self.ask_mock.return_value = True                 # 是：先存回 T 再切到 U
        self.choose("U")
        self.assertEqual(self.stored()["templates"]["T"]["adv"]["temp"], "0.9")
        self.assertEqual(app.tpl.get(), "U")
        self.assertEqual(app.adv["temp"].get(), "0.5")

    def test_log_lines_have_time(self):
        app = self.app
        app._log_clear()
        app._log_insert("第一行\n第二行\n", "12:34:56")
        app._log_insert("接著", "12:35:00")
        app._log_insert("同一行\n", "12:35:01")
        self.assertEqual(app.log.get("1.0", "end-1c"), "12:34:56  第一行\n12:34:56  第二行\n12:35:00  接著同一行\n")

    def test_model_remembers_its_template(self):
        app = self.app
        app._store["templates"]["T"] = {"ctx": "2048", "adv": {"temp": "0.2"}}
        app._store["templates"]["U"] = {"ctx": "4096", "adv": {"temp": "0.5"}}
        self.pick("alpha")
        self.choose("T")
        app.save_now()
        self.pick("beta")
        self.choose("U")
        app.save_now()
        self.pick("alpha")
        self.assertEqual(app.tpl.get(), "T")
        app = self.new_app()
        self.assertIn("alpha", app.model.get())
        self.assertEqual(app.tpl.get(), "T")
        self.assertEqual(app.ctx.get(), "2048")

    def test_layout_is_remembered(self):
        app = self.app
        self.root.deiconify()
        self.root.geometry("900x640+40+30")
        self.root.update()
        app.pane.sashpos(0, 200)
        self.root.update()
        for job in self.root.tk.splitlist(self.root.tk.call("after", "info")):
            self.root.after_cancel(job)
        app.on_close()
        self.root = None
        ui = self.stored()["global"]["ui"]
        self.assertEqual(ui["sash"], 200)
        self.assertTrue(ui["geometry"].startswith("900x640"))

    def test_hip_graph_switch_is_saved_per_model(self):
        app = self.app
        self.pick("alpha")
        app.adv["hip_nograph"].set("1")
        app.save_now()
        self.pick("beta")
        self.assertEqual(app.adv["hip_nograph"].get(), "")
        self.pick("alpha")
        self.assertEqual(app.adv["hip_nograph"].get(), "1")


    # ---------- 儲存：每個欄位存了、重開 UI 都要還在 ----------
    def test_every_field_survives_save_and_restart(self):
        app = self.app
        self.pick("beta")
        names = [n for n, _d in gguf_ui.RUNTIMES]
        if len(names) > 1:
            app.runtime.set(names[1] if app.runtime.get() == names[0] else names[0])
        app.mode.set("normal")
        for var, val in ((app.ctx, "12345"), (app.ngl, "33"), (app.ngld, "7"), (app.ctk, "q8_0"),
                         (app.ctv, "f16"), (app.rbud, "512")):
            var.set(val)
        app.fa.set(False)
        app.nkvo.set(True)
        app.jinja.set(False)
        app.think.set("off")
        app.drafter.set(app._drafters[1])
        special = {"vision": "gpu", "parallel": "3", "hip_nograph": "1", "auto_restart": "1",
                   "sngram": "ngram-mod", "loadmode": "mmap", "lazymode": "auto", "rea_effort": "high",
                   "chattpl": r"D:\x\t.jinja", "lora": r"D:\x\l.gguf", "extra_args": "--no-warmup"}
        for k, v in app.adv.items():
            v.set(special.get(k, "7"))
        app.port.set("18555")
        self.assertTrue(app._dirty)
        want = app._collect_profile()
        self.assertTrue(app.save_now())
        self.assertFalse(app._dirty)
        app = self.new_app()                          # 整個 UI 重建，只從 profiles.json 讀
        self.assertIn("beta", app.model.get())        # 回到上次用的模型
        self.assertEqual(app._collect_profile(), want)
        self.assertEqual(app.port.get(), "18555")
        self.assertFalse(app._dirty)

    def test_unsaved_changes_are_not_written(self):
        app = self.app
        self.pick("alpha")
        app.ctx.set("4096")
        app.save_now()
        app.ctx.set("9999")
        app._remember_last_model()
        app._tpl_save_as = None
        app = self.new_app()
        self.assertEqual(app.ctx.get(), "4096")

    def test_switch_yes_saves_old_model(self):
        app = self.app
        self.pick("alpha")
        app.ctx.set("2222")
        self.ask_mock.return_value = True
        self.pick("beta")
        self.pick("alpha")
        self.assertEqual(app.ctx.get(), "2222")

    def test_save_failure_keeps_model_and_reports(self):
        app = self.app
        self.pick("alpha")
        app.ctx.set("3333")
        self.ask_mock.return_value = True
        with mock.patch.object(gguf_ui, "save_store", return_value=False), \
                mock.patch.object(gguf_ui.messagebox, "showerror") as err:
            self.pick("beta")
            self.assertTrue(err.called)
        self.assertIn("alpha", app.model.get())
        self.assertEqual(app.ctx.get(), "3333")
        self.assertTrue(app._dirty)

    def test_close_with_failed_save_stays_open(self):
        app = self.app
        self.pick("alpha")
        app.ctx.set("3333")
        self.ask_mock.return_value = True
        with mock.patch.object(gguf_ui, "save_store", return_value=False), \
                mock.patch.object(gguf_ui.messagebox, "showerror"):
            app.on_close()
        self.assertFalse(getattr(app, "_closed", False))
        self.assertTrue(self.root.winfo_exists())

    def test_profile_missing_fields_do_not_inherit_previous_model(self):
        app = self.app
        app._store["models"][gguf_ui.model_key(str(self.models / "beta.gguf"))] = {
            "path": str(self.models / "beta.gguf"), "adv": {"temp": "0.5"}}
        self.pick("alpha")
        app.ctx.set("1111")
        app.save_now()
        self.pick("beta")
        self.assertEqual(app.ctx.get(), app._defaults["ctx"])
        self.assertEqual(app.adv["temp"].get(), "0.5")

    # ---------- 手動添加的模型／草稿：檔案刪掉要從清單消失，也要能刪 ----------
    def add_manual(self, path, kind):
        reg = gguf_ui.load_registry()
        reg.append({"label": os.path.basename(path), "path": str(path), "kind": kind})
        gguf_ui.save_registry(reg)

    def test_deleted_manual_drafter_disappears_from_list(self):
        df = self.other / "ext-dflash.gguf"
        df.write_bytes(b"GGUF")
        self.add_manual(df, "drafter")
        app = self.new_app()
        self.assertTrue(any("ext-dflash" in v for v in app.cb_drafter.cget("values")))
        df.unlink()
        app._rescan_quiet()                           # 打開下拉時會做的事
        self.assertFalse(any("ext-dflash" in v for v in app.cb_drafter.cget("values")))
        self.assertEqual(gguf_ui.load_registry(), [])

    def test_saved_drafter_whose_file_is_gone_is_not_listed(self):
        df = self.other / "ext-dflash.gguf"
        df.write_bytes(b"GGUF")
        self.add_manual(df, "drafter")
        app = self.new_app()
        self.pick("alpha")
        app.drafter.set(next(v for v in app.cb_drafter.cget("values") if "ext-dflash" in v))
        app.save_now()
        df.unlink()
        app = self.new_app()
        self.assertFalse(any("ext-dflash" in v for v in app.cb_drafter.cget("values")))
        self.assertEqual(app.drafter.get(), app._drafters[0])
        self.assertTrue(app._dirty)                   # 存的草稿已不在 → 提示要存
        app.save_now()
        self.assertFalse(app._dirty)

    def test_delete_manual_drafter_button(self):
        df = self.other / "ext-dflash.gguf"
        df.write_bytes(b"GGUF")
        self.add_manual(df, "drafter")
        app = self.new_app()
        app.drafter.set(next(v for v in app.cb_drafter.cget("values") if "ext-dflash" in v))
        self.ask_mock.return_value = False            # 只從清單移除
        app._delete_drafter()
        self.assertTrue(df.exists())
        self.assertFalse(any("ext-dflash" in v for v in app.cb_drafter.cget("values")))
        self.assertEqual(gguf_ui.load_registry(), [])

    def test_delete_scanned_drafter_goes_to_recycle_bin(self):
        app = self.app
        app.drafter.set(next(v for v in app.cb_drafter.cget("values") if "tiny-dspark" in v))
        gone = []

        def fake_bin(path):
            gone.append(path)
            os.remove(path)
            return True
        with mock.patch.object(gguf_ui.messagebox, "askokcancel", return_value=True), \
                mock.patch.object(gguf_ui, "_to_recycle_bin", fake_bin):
            app._delete_drafter()
        self.assertEqual([os.path.basename(x) for x in gone], ["tiny-dspark-draft.gguf"])
        self.assertFalse(any("tiny-dspark" in v for v in app.cb_drafter.cget("values")))

    def test_delete_main_model_removes_file_list_entry_and_profile(self):
        app = self.app
        self.pick("alpha")
        app.save_now()
        with mock.patch.object(gguf_ui.messagebox, "askokcancel", return_value=True), \
                mock.patch.object(gguf_ui, "_to_recycle_bin", lambda f: os.remove(f) is None):
            app._delete_model()
        self.assertFalse(any("alpha" in v for v in app.cb_model.cget("values")))
        self.assertIn("beta", app.model.get())
        self.assertNotIn(gguf_ui.model_key(str(self.models / "alpha.gguf")), self.stored()["models"])

    def test_missing_manual_main_model_removed_on_start(self):
        m = self.other / "gone.gguf"
        self.add_manual(m, "main")
        app = self.new_app()
        self.assertFalse(any("gone" in v for v in app.cb_model.cget("values")))
        self.assertEqual(gguf_ui.load_registry(), [])


class ModelFilesTests(unittest.TestCase):
    def test_split_gguf_lists_all_parts(self):
        with tempfile.TemporaryDirectory() as td:
            for i in (1, 2):
                (pathlib.Path(td) / f"M-0000{i}-of-00002.gguf").write_bytes(b"x")
            first = os.path.join(td, "M-00001-of-00002.gguf")
            self.assertEqual([os.path.basename(x) for x in gguf_ui.model_files(first)],
                             ["M-00001-of-00002.gguf", "M-00002-of-00002.gguf"])
            single = os.path.join(td, "S.gguf")
            self.assertEqual(gguf_ui.model_files(single), [single])


class PortValidationTests(unittest.TestCase):
    def test_valid_port(self):
        self.assertEqual(gguf_ui.parse_port("18435"), 18435)

    def test_rejects_out_of_range_and_non_numeric_ports(self):
        for value in ("", "abc", "0", "-1", "65536"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                gguf_ui.parse_port(value)


class AtomicJsonTests(unittest.TestCase):
    def test_replace_failure_preserves_original_file(self):
        with tempfile.TemporaryDirectory() as td:
            target = pathlib.Path(td) / "settings.json"
            target.write_text('{"old": true}\n', encoding="utf-8")
            with mock.patch.object(gguf_ui.os, "replace", side_effect=OSError("disk failure")):
                ok = gguf_ui.atomic_write_json(str(target), {"new": True})

            self.assertFalse(ok)
            self.assertEqual(target.read_text(encoding="utf-8"), '{"old": true}\n')
            self.assertEqual(list(pathlib.Path(td).glob("*.tmp")), [])


class ExtraArgsSpecTests(unittest.TestCase):
    """自訂指令（adv.extra_args）與投機旗標的互動規則（build_cmd 產生的指令）。"""

    NO_DF = "不使用外掛 DF（＝用主模型內建 MTP）"

    def make_app(self, mode="dspark", extra="", builtin_mtp=0):
        app = gguf_ui.App.__new__(gguf_ui.App)
        app._mp = os.path.abspath(__file__)          # 用測試檔本身當「存在的模型檔」
        app.model_path = lambda: app._mp
        app.server_exe = lambda: r"D:\GGUFRun\RUNTIMES\x\llama-server.exe"
        app._drafters = ["自動（依主模型配對）", self.NO_DF]
        app._drafter_map = {app._drafters[0]: "", self.NO_DF: "-"}
        app.drafter = Var(self.NO_DF)
        app.mode = Var(mode)
        app.port = Var("18499")
        app.ctx = Var("65536")
        app.ngl = Var("all")
        app.ngld = Var("all")
        app.ctk = Var("q4_0")
        app.ctv = Var("q4_0")
        app.rbud = Var("-1")
        app.fa = Var(True)
        app.nkvo = Var(False)
        app.think = Var("auto")
        app.jinja = Var(True)
        app.runtime = Var("llama-b11642-rocm-sdk-10.1.0-x64/")
        keys = {"rea_effort", "extra_args", "lora", "lora_scale"}
        for group in (gguf_ui.ADV_CORE, gguf_ui.ADV_OPT, gguf_ui.ADV_MOE,
                      gguf_ui.ADV_LOAD, gguf_ui.ADV_LORA, gguf_ui.ADV_SPEC):
            for row in group:
                keys.add(row[1])
        app.adv = {k: Var("") for k in keys}
        app.adv["rea_effort"].set("medium")
        app.adv["extra_args"].set(extra)
        app._builtin_mtp = builtin_mtp
        return app

    def build(self, extra, builtin_mtp=0, mode="dspark"):
        app = self.make_app(mode=mode, extra=extra, builtin_mtp=builtin_mtp)
        with mock.patch.object(gguf_ui, "gguf_mtp_layers", lambda _p: builtin_mtp):
            cmd = app.build_cmd()
        return cmd, app._spec_note

    @staticmethod
    def spec_values(cmd):
        return [cmd[i + 1] for i, t in enumerate(cmd) if t == "--spec-type"]

    def test_external_mtp_draft_is_kept_on_model_without_builtin_mtp(self):
        draft = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mtp-gemma-4-12B-it.gguf")
        pathlib.Path(draft).write_bytes(b"stub")
        try:
            cmd, note = self.build(f'-md "{draft}" --spec-type draft-mtp')
        finally:
            pathlib.Path(draft).unlink()

        self.assertEqual(self.spec_values(cmd), ["draft-mtp"])   # 沒有被 UI 靜靜關掉
        self.assertIn("-md", cmd)
        self.assertIn("外掛 MTP 草稿", note)
        self.assertNotIn("已移除", note)

    def test_draft_mtp_without_draft_file_is_removed(self):
        cmd, note = self.build("--spec-type draft-mtp")
        self.assertEqual(self.spec_values(cmd), [])
        self.assertIn("已移除", note)

    def test_equals_form_without_draft_file_is_removed(self):
        cmd, note = self.build("--spec-type=draft-mtp")
        self.assertEqual(self.spec_values(cmd), [])
        self.assertIn("已移除", note)

    def test_builtin_mtp_keeps_extra_draft_mtp(self):
        cmd, note = self.build("--spec-type draft-mtp", builtin_mtp=1)
        self.assertEqual(self.spec_values(cmd), ["draft-mtp"])
        self.assertNotIn("已移除", note)

    def test_extra_spec_replaces_ui_own_spec_block(self):
        cmd, note = self.build("-md x.gguf --spec-type draft-dflash", builtin_mtp=1)
        self.assertEqual(self.spec_values(cmd), ["draft-dflash"])   # 只有自訂指令那一份
        self.assertIn("以自訂指令為準", note)

    def test_missing_extra_draft_file_is_reported(self):
        cmd, note = self.build(r"-md D:\nope\missing-mtp.gguf --spec-type draft-mtp")
        self.assertIn("找不到這個草稿檔", note)
        self.assertEqual(self.spec_values(cmd), ["draft-mtp"])

    def test_draft_sampling_and_ubatch_go_with_ui_spec_block(self):
        app = self.make_app(builtin_mtp=1)
        app.adv["sdsamp"].set("probabilistic")
        app.adv["sdnub"].set("128")
        with mock.patch.object(gguf_ui, "gguf_mtp_layers", lambda _p: 1):
            cmd = app.build_cmd()
        self.assertEqual(cmd[cmd.index("--spec-draft-sampling") + 1], "probabilistic")
        self.assertEqual(cmd[cmd.index("--spec-draft-n-ubatch") + 1], "128")
        app.adv["extra_args"].set("-md x.gguf --spec-type draft-dflash")   # 自訂指令接管投機旗標
        with mock.patch.object(gguf_ui, "gguf_mtp_layers", lambda _p: 1):
            cmd = app.build_cmd()
        self.assertNotIn("--spec-draft-sampling", cmd)
        self.assertNotIn("--spec-draft-n-ubatch", cmd)
        app = self.make_app(mode="normal", builtin_mtp=1)
        app.adv["sdsamp"].set("probabilistic")
        cmd = app.build_cmd()
        self.assertNotIn("--spec-draft-sampling", cmd)

    def test_moe_cache_cpu_share(self):
        app = self.make_app(mode="normal")
        app.adv["ncmoe"].set("all")
        app.adv["moecache"].set("8000")
        app.adv["moeshare"].set("0.5")
        cmd = app.build_cmd()
        self.assertEqual(cmd[cmd.index("--moe-cache-cpu-share") + 1], "0.5")
        self.assertFalse(any("CPU 比例" in n for n in app._build_notes))
        app.adv["moecache"].set("")
        app.build_cmd()
        self.assertTrue(any("CPU 比例" in n for n in app._build_notes))


if __name__ == "__main__":
    unittest.main()
