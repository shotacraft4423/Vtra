"""
VRChat リアルタイム音声翻訳ツール v3
- 相手の声: Whisper認識 -> DeepL翻訳 -> ローカルウィンドウ表示
- 自分の声: Whisper認識 -> DeepL翻訳 -> VRChat OSCチャットボックスへ2言語送信
"""

import sys
import os
import json
import re
import threading
import traceback
import io
import wave
import time
import collections
from datetime import datetime

# PyInstallerでconsole=False（ウィンドウ表示のみ）にビルドしたexeでは、
# sys.stdout/sys.stderr がNoneになる。tqdm（Whisperのモデルダウンロード進捗表示等）
# のようにNoneチェックせずwrite()するライブラリがそのままクラッシュしてしまうため、
# 何もしないダミーの書き込み先で置き換えておく。
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

import tkinter as tk
from tkinter import scrolledtext, ttk, messagebox, filedialog, colorchooser
from tkinter import font as tkfont

# Pillow（背景画像のリサイズ/透過合成に使用。未インストールでも起動可能＝任意依存）
try:
    from PIL import Image, ImageTk
    _PIL_OK = True
except Exception:
    _PIL_OK = False

import numpy as np
import requests
import sounddevice as _sd
from pythonosc import udp_client

# ===== GPU(CUDA)処理サポート =====
def detect_gpu():
    """利用可能なGPU(CUDA)を検出。(利用可否, デバイス名)を返す"""
    try:
        import torch
        if torch.cuda.is_available():
            return True, torch.cuda.get_device_name(0)
    except Exception:
        pass
    return False, ""

def resolve_device(pref):
    """設定値(auto/cuda/cpu)から実際に使用するtorchデバイス文字列を決定"""
    pref = (pref or "auto").lower()
    if pref == "cpu":
        return "cpu"
    ok, _ = detect_gpu()
    if pref == "cuda":
        return "cuda" if ok else "cpu"
    # auto
    return "cuda" if ok else "cpu"

# ===== PyAudio互換レイヤー（sounddeviceで実装・コンパイル不要）=====
class _FakePyAudio:
    paInt16 = "int16"
    def get_device_count(self):
        return len(_sd.query_devices())
    def get_device_info_by_index(self, i):
        d = _sd.query_devices(i)
        return {"name": d["name"], "maxInputChannels": d["max_input_channels"],
                "maxOutputChannels": d["max_output_channels"],
                "defaultSampleRate": d["default_samplerate"], "index": i}
    def get_default_input_device_info(self):
        idx = _sd.default.device[0]
        if idx is None or idx < 0:
            for i, d in enumerate(_sd.query_devices()):
                if d["max_input_channels"] > 0:
                    return self.get_device_info_by_index(i)
            raise RuntimeError("入力デバイスが見つかりません")
        return self.get_device_info_by_index(idx)
    def is_format_supported(self, rate, input_device=None, input_channels=1, input_format=None):
        try:
            _sd.check_input_settings(device=input_device, channels=input_channels,
                                     dtype="int16", samplerate=rate)
            return True
        except Exception:
            return False
    def open(self, format=None, channels=1, rate=44100, input=False, output=False,
             input_device_index=None, frames_per_buffer=1024, **kw):
        return _SDStream(channels, rate, input, output, input_device_index, frames_per_buffer)
    def terminate(self):
        pass

class _SDStream:
    def __init__(self, channels, rate, inp, out, device, blocksize):
        import queue
        self._q = queue.Queue(maxsize=200)
        self._stream = None
        if inp:
            def _cb(indata, frames, t, status):
                try: self._q.put_nowait(bytes(indata))
                except Exception: pass
            self._stream = _sd.RawInputStream(samplerate=rate, channels=channels,
                dtype="int16", blocksize=blocksize, device=device, callback=_cb, latency="low")
            self._stream.start()
    def read(self, num_frames, exception_on_overflow=False):
        import queue
        try: return self._q.get(timeout=2)
        except queue.Empty: return b"\x00" * num_frames * 2
    def stop_stream(self):
        if self._stream:
            try: self._stream.stop()
            except Exception: pass
    def close(self):
        if self._stream:
            try: self._stream.close()
            except Exception: pass

class _PyAudioModule:
    paInt16 = "int16"
    def PyAudio(self): return _FakePyAudio()

pyaudio = _PyAudioModule()
# ===== PyAudio互換レイヤー ここまで =====

# PyInstallerで固めた場合、__file__は実行時に存在しないパス（アーカイブ内パス）に
# なることがあるため、frozen時はexe自身の場所を設定/ログの保存先として使う。
if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ===== エラーログ（バッファ付き・毎回open/closeしない）=====
LOG_FILE = os.path.join(BASE_DIR, "error_log.txt")
_log_lock = threading.Lock()
_log_buf  = []
_LOG_FLUSH_SIZE = 5  # この件数溜まったらまとめてwrite

def write_log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    exc = traceback.format_exc() if sys.exc_info()[0] else ""
    line = f"[{ts}] {msg}\n{exc}{'-'*40}\n"
    print(f"[{ts}] {msg}")
    with _log_lock:
        _log_buf.append(line)
        if len(_log_buf) >= _LOG_FLUSH_SIZE:
            _flush_log()

def _flush_log():
    """_log_lock保持中に呼ぶこと"""
    if not _log_buf:
        return
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.writelines(_log_buf)
    except Exception:
        pass
    _log_buf.clear()

def flush_log_final():
    """終了時に残ったログを書き出す"""
    with _log_lock:
        _flush_log()

# ===== 設定 =====
CONFIG_FILE = os.path.join(BASE_DIR, "config.json")

DEFAULTS = {
    "deepl_api_key": "",
    "gemini_api_key": "",
    "claude_api_key": "",
    "openai_api_key": "",
    "translate_engine": "deepl",   # "deepl" / "gemini" / "claude" / "openai"
    "whisper_model": "small",
    # 相手の声用は自分より軽いモデルを既定にする。同じモデル名にすると
    # インスタンスを共有してメモリを節約する代わりに、自分の声/相手の声の
    # デコード呼び出しが排他ロックで直列化され体感速度が悪化するため、
    # 既定では意図的に別モデルにして両者が並列に動くようにしている。
    "loopback_whisper_model": "base",
    "target_lang": "JA",
    "other_lang_from": "AUTO",
    "my_lang_from": "JA",
    "my_lang_to": "EN",           # 後方互換用（単独指定）
    "my_lang_to_list": ["EN"],    # 複数翻訳先リスト（こちらを優先）
    "vrc_ip": "127.0.0.1",
    "vrc_port": 9000,
    "silence_threshold": 250,
    "silence_duration": 1.5,
    "min_speech_duration": 0.5,
    "logprob_threshold": -0.5,
    "no_speech_threshold": 0.6,
    "loopback_threshold": 80,
    "input_device_index": None,
    "speaker_device_index": None,
    "ui_lang": None,
    "compute_device": "auto",       # "auto" / "cuda" / "cpu"  GPU処理設定
    "realtime_interval": 2.5,       # リアルタイム途中経過を送る間隔（秒）
    "realtime_enabled": True,       # 強制送信ではなく逐次リアルタイム翻訳を行うか
    "cross_context_enabled": False, # 自分の声/相手の声を発話時刻でマージして
                                     # 同じ会話の文脈として翻訳に使うか
                                     # (AI翻訳エンジンのみ。トークン消費が増えるため既定OFF)
    "bg_image_path": None,          # ユーザー指定の背景装飾画像（未設定時はNone＝従来通りの見た目）
    "bg_image_opacity": 0.32,       # 背景画像の濃さ（0.05〜0.95）
    "box_tint_opacity": 0.42,       # 会話ボックス内の背景写真の濃さ（本物のピクセルをそのまま描画）
    "accent_color": "#8b7cf6",      # UIアクセントカラー（ロゴ帯・強調テキストなど）
    "other_box_color": "#8888ff",   # 「相手の声」パネル見出し色
    "my_box_color": "#ff8888",      # 「自分の声」パネル見出し色
    "btn_bg_color": "#2b2f5c",      # ボタンの背景色
    "btn_fg_color": "#e0e0ff",      # ボタンの文字色
    "tab_bg_color": "#1b1e30",      # タブ（非選択時）の背景色
    "panel_bg_color": "#12131f",    # 背景画像未設定時のパネル基調色
    "log_fg_color": "#666688",      # ログ欄の文字色
    "ui_font_family": "Segoe UI",   # UI全体のフォント
}

LANG_NAMES = {
    "AUTO": "Auto",
    "JA": "Japanese", "EN": "English", "ZH": "Chinese", "KO": "Korean",
    "FR": "French", "DE": "German", "ES": "Spanish",
    "PT": "Portuguese", "RU": "Russian", "IT": "Italian",
}

# ===== UI多言語辞書 =====
# キー: 文字列ID  値: {言語コード: 表示文字列}
UI_STRINGS = {
    # --- 言語選択ダイアログ ---
    "dlg_title":        {"JA": "言語 / Language", "EN": "Language / 言語",
                         "ZH": "语言 / Language",  "KO": "언어 / Language",
                         "FR": "Langue / Language", "DE": "Sprache / Language",
                         "ES": "Idioma / Language", "PT": "Idioma / Language",
                         "RU": "Язык / Language",   "IT": "Lingua / Language"},
    "dlg_prompt":       {"JA": "UI言語を選択してください",
                         "EN": "Select UI language",
                         "ZH": "请选择界面语言",
                         "KO": "UI 언어를 선택하세요",
                         "FR": "Choisissez la langue de l'interface",
                         "DE": "Bitte UI-Sprache wählen",
                         "ES": "Seleccione el idioma de la interfaz",
                         "PT": "Selecione o idioma da interface",
                         "RU": "Выберите язык интерфейса",
                         "IT": "Seleziona la lingua dell'interfaccia"},
    # --- タイトル ---
    "app_title":        {"JA": "VRChat リアルタイム翻訳",
                         "EN": "VRChat Realtime Translator",
                         "ZH": "VRChat 实时翻译",
                         "KO": "VRChat 실시간 번역",
                         "FR": "VRChat Traducteur temps réel",
                         "DE": "VRChat Echtzeit-Übersetzer",
                         "ES": "VRChat Traductor en tiempo real",
                         "PT": "VRChat Tradutor em tempo real",
                         "RU": "VRChat Переводчик реального времени",
                         "IT": "VRChat Traduttore in tempo reale"},
    # --- ステータス ---
    "status_stopped":   {"JA": "停止中", "EN": "Stopped",
                         "ZH": "已停止", "KO": "중지됨",
                         "FR": "Arrêté", "DE": "Gestoppt",
                         "ES": "Detenido", "PT": "Parado",
                         "RU": "Остановлен", "IT": "Fermato"},
    "status_running":   {"JA": "動作中", "EN": "Running",
                         "ZH": "运行中", "KO": "실행 중",
                         "FR": "En cours", "DE": "Läuft",
                         "ES": "En ejecución", "PT": "Em execução",
                         "RU": "Работает", "IT": "In esecuzione"},
    # --- タブ ---
    "tab_main":         {"JA": "  翻訳画面  ", "EN": "  Translator  ",
                         "ZH": "  翻译  ", "KO": "  번역 화면  ",
                         "FR": "  Traduction  ", "DE": "  Übersetzer  ",
                         "ES": "  Traducción  ", "PT": "  Tradução  ",
                         "RU": "  Перевод  ", "IT": "  Traduzione  "},
    "tab_settings":     {"JA": "  設定  ", "EN": "  Settings  ",
                         "ZH": "  设置  ", "KO": "  설정  ",
                         "FR": "  Paramètres  ", "DE": "  Einstellungen  ",
                         "ES": "  Configuración  ", "PT": "  Configurações  ",
                         "RU": "  Настройки  ", "IT": "  Impostazioni  "},
    # --- メイン画面ラベル ---
    "lbl_other_box":    {"JA": " 👥 相手の声（翻訳結果）",
                         "EN": " 👥 Other's Voice (translated)",
                         "ZH": " 👥 对方的声音（翻译结果）",
                         "KO": " 👥 상대방 목소리 (번역 결과)",
                         "FR": " 👥 Voix de l'autre (traduite)",
                         "DE": " 👥 Andere Stimme (übersetzt)",
                         "ES": " 👥 Voz del otro (traducida)",
                         "PT": " 👥 Voz do outro (traduzida)",
                         "RU": " 👥 Голос собеседника (перевод)",
                         "IT": " 👥 Voce dell'altro (tradotta)"},
    "lbl_my_box":       {"JA": " 🎤 自分の声（VRC送信内容）",
                         "EN": " 🎤 My Voice (sent to VRC)",
                         "ZH": " 🎤 自己的声音（发送到 VRC）",
                         "KO": " 🎤 내 목소리 (VRC로 전송)",
                         "FR": " 🎤 Ma voix (envoyée à VRC)",
                         "DE": " 🎤 Meine Stimme (an VRC gesendet)",
                         "ES": " 🎤 Mi voz (enviada a VRC)",
                         "PT": " 🎤 Minha voz (enviada ao VRC)",
                         "RU": " 🎤 Моя речь (отправлено в VRC)",
                         "IT": " 🎤 La mia voce (inviata a VRC)"},
    "lbl_log":          {"JA": " 📋 ログ", "EN": " 📋 Log",
                         "ZH": " 📋 日志", "KO": " 📋 로그",
                         "FR": " 📋 Journal", "DE": " 📋 Protokoll",
                         "ES": " 📋 Registro", "PT": " 📋 Registro",
                         "RU": " 📋 Журнал", "IT": " 📋 Log"},
    # --- ボタン ---
    "btn_start":        {"JA": "▶ 開始", "EN": "▶ Start",
                         "ZH": "▶ 开始", "KO": "▶ 시작",
                         "FR": "▶ Démarrer", "DE": "▶ Starten",
                         "ES": "▶ Iniciar", "PT": "▶ Iniciar",
                         "RU": "▶ Старт", "IT": "▶ Avvia"},
    "btn_stop":         {"JA": "■ 停止", "EN": "■ Stop",
                         "ZH": "■ 停止", "KO": "■ 중지",
                         "FR": "■ Arrêter", "DE": "■ Stoppen",
                         "ES": "■ Detener", "PT": "■ Parar",
                         "RU": "■ Стоп", "IT": "■ Ferma"},
    "btn_clear":        {"JA": "🗑 クリア", "EN": "🗑 Clear",
                         "ZH": "🗑 清除", "KO": "🗑 지우기",
                         "FR": "🗑 Effacer", "DE": "🗑 Löschen",
                         "ES": "🗑 Limpiar", "PT": "🗑 Limpar",
                         "RU": "🗑 Очистить", "IT": "🗑 Cancella"},
    "btn_save":         {"JA": "💾 設定を保存", "EN": "💾 Save Settings",
                         "ZH": "💾 保存设置", "KO": "💾 설정 저장",
                         "FR": "💾 Sauvegarder", "DE": "💾 Speichern",
                         "ES": "💾 Guardar", "PT": "💾 Salvar",
                         "RU": "💾 Сохранить", "IT": "💾 Salva"},
    # --- Whisper状態 ---
    "whisper_unloaded": {"JA": "Whisper: 未ロード", "EN": "Whisper: not loaded",
                         "ZH": "Whisper: 未加载", "KO": "Whisper: 미로드",
                         "FR": "Whisper: non chargé", "DE": "Whisper: nicht geladen",
                         "ES": "Whisper: no cargado", "PT": "Whisper: não carregado",
                         "RU": "Whisper: не загружен", "IT": "Whisper: non caricato"},
    "whisper_loading":  {"JA": "Whisper: ロード中...", "EN": "Whisper: loading...",
                         "ZH": "Whisper: 加载中...", "KO": "Whisper: 로딩 중...",
                         "FR": "Whisper: chargement...", "DE": "Whisper: wird geladen...",
                         "ES": "Whisper: cargando...", "PT": "Whisper: carregando...",
                         "RU": "Whisper: загрузка...", "IT": "Whisper: caricamento..."},
    "whisper_error":    {"JA": "Whisper: エラー", "EN": "Whisper: error",
                         "ZH": "Whisper: 错误", "KO": "Whisper: 오류",
                         "FR": "Whisper: erreur", "DE": "Whisper: Fehler",
                         "ES": "Whisper: error", "PT": "Whisper: erro",
                         "RU": "Whisper: ошибка", "IT": "Whisper: errore"},
    # --- 設定セクション ---
    "sec_deepl":        {"JA": "🔑 DeepL API（翻訳）",
                         "EN": "🔑 DeepL API (translation)",
                         "ZH": "🔑 DeepL API（翻译）",
                         "KO": "🔑 DeepL API (번역)",
                         "FR": "🔑 DeepL API (traduction)",
                         "DE": "🔑 DeepL API (Übersetzung)",
                         "ES": "🔑 DeepL API (traducción)",
                         "PT": "🔑 DeepL API (tradução)",
                         "RU": "🔑 DeepL API (перевод)",
                         "IT": "🔑 DeepL API (traduzione)"},
    "lbl_apikey":       {"JA": "DeepL APIキー", "EN": "DeepL API Key",
                         "ZH": "DeepL API 密钥", "KO": "DeepL API 키",
                         "FR": "Clé API DeepL", "DE": "DeepL API-Schlüssel",
                         "ES": "Clave API DeepL", "PT": "Chave API DeepL",
                         "RU": "Ключ DeepL API", "IT": "Chiave API DeepL"},
    "note_deepl":       {"JA": "※ https://www.deepl.com/pro-api （無料: 50万字/月）",
                         "EN": "※ https://www.deepl.com/pro-api (free: 500k chars/month)",
                         "ZH": "※ https://www.deepl.com/pro-api （免费：50万字/月）",
                         "KO": "※ https://www.deepl.com/pro-api (무료: 50만 자/월)",
                         "FR": "※ https://www.deepl.com/pro-api (gratuit : 500k car/mois)",
                         "DE": "※ https://www.deepl.com/pro-api (kostenlos: 500k Zeichen/Monat)",
                         "ES": "※ https://www.deepl.com/pro-api (gratis: 500k chars/mes)",
                         "PT": "※ https://www.deepl.com/pro-api (grátis: 500k chars/mês)",
                         "RU": "※ https://www.deepl.com/pro-api (бесплатно: 500к симв/месяц)",
                         "IT": "※ https://www.deepl.com/pro-api (gratuito: 500k char/mese)"},
    "sec_whisper":      {"JA": "🤖 Whisper（音声認識）",
                         "EN": "🤖 Whisper (speech recognition)",
                         "ZH": "🤖 Whisper（语音识别）",
                         "KO": "🤖 Whisper (음성 인식)",
                         "FR": "🤖 Whisper (reconnaissance vocale)",
                         "DE": "🤖 Whisper (Spracherkennung)",
                         "ES": "🤖 Whisper (reconocimiento de voz)",
                         "PT": "🤖 Whisper (reconhecimento de voz)",
                         "RU": "🤖 Whisper (распознавание речи)",
                         "IT": "🤖 Whisper (riconoscimento vocale)"},
    "lbl_model":        {"JA": "モデル", "EN": "Model",
                         "ZH": "模型", "KO": "모델",
                         "FR": "Modèle", "DE": "Modell",
                         "ES": "Modelo", "PT": "Modelo",
                         "RU": "Модель", "IT": "Modello"},
    "note_model":       {"JA": "※ tiny=最速/低精度  base=推奨  small=高精度  medium=最高精度",
                         "EN": "※ tiny=fastest/low  base=recommended  small=better  medium=best",
                         "ZH": "※ tiny=最快/低精度  base=推荐  small=高精度  medium=最高精度",
                         "KO": "※ tiny=최고속/저정밀  base=권장  small=고정밀  medium=최고정밀",
                         "FR": "※ tiny=rapide/faible  base=recommandé  small=bon  medium=meilleur",
                         "DE": "※ tiny=schnell/gering  base=empfohlen  small=besser  medium=bestes",
                         "ES": "※ tiny=rápido/bajo  base=recomendado  small=mejor  medium=óptimo",
                         "PT": "※ tiny=rápido/baixo  base=recomendado  small=melhor  medium=ótimo",
                         "RU": "※ tiny=быстро/слабо  base=рекомендуется  small=лучше  medium=лучшее",
                         "IT": "※ tiny=veloce/basso  base=consigliato  small=migliore  medium=ottimo"},
    "sec_lang":         {"JA": "🌐 言語設定", "EN": "🌐 Language Settings",
                         "ZH": "🌐 语言设置", "KO": "🌐 언어 설정",
                         "FR": "🌐 Paramètres de langue", "DE": "🌐 Spracheinstellungen",
                         "ES": "🌐 Configuración de idioma", "PT": "🌐 Configurações de idioma",
                         "RU": "🌐 Настройки языка", "IT": "🌐 Impostazioni lingua"},
    "lbl_target":       {"JA": "相手の声 → 翻訳先", "EN": "Other's voice → translate to",
                         "ZH": "对方声音 → 翻译为", "KO": "상대방 목소리 → 번역 대상",
                         "FR": "Voix autre → traduit en", "DE": "Andere Stimme → übersetzen nach",
                         "ES": "Voz otro → traducir a", "PT": "Voz outro → traduzir para",
                         "RU": "Голос другого → перевод на", "IT": "Voce altro → traduci in"},
    "note_target":      {"JA": "※ 相手の声をこの言語に翻訳してウィンドウ表示",
                         "EN": "※ Other's voice will be translated into this language and shown",
                         "ZH": "※ 将对方声音翻译成此语言并显示在窗口",
                         "KO": "※ 상대방 목소리를 이 언어로 번역해 창에 표시",
                         "FR": "※ La voix de l'autre sera traduite dans cette langue",
                         "DE": "※ Die Stimme des anderen wird in diese Sprache übersetzt",
                         "ES": "※ La voz del otro se traducirá a este idioma y se mostrará",
                         "PT": "※ A voz do outro será traduzida para este idioma e exibida",
                         "RU": "※ Речь собеседника переводится на этот язык и отображается",
                         "IT": "※ La voce dell'altro viene tradotta in questa lingua"},
    "lbl_otherfrom":    {"JA": "相手の話す言語", "EN": "Other's spoken language",
                         "ZH": "对方使用的语言", "KO": "상대방이 말하는 언어",
                         "FR": "Langue parlée par l'autre", "DE": "Sprache des anderen",
                         "ES": "Idioma del otro", "PT": "Idioma do outro",
                         "RU": "Язык собеседника", "IT": "Lingua dell'altro"},
    "note_otherfrom":   {"JA": "※ AUTO=自動検出（推奨）　相手の言語が固定なら指定すると精度向上",
                         "EN": "※ AUTO=auto detect (recommended)  Set if other's language is fixed",
                         "ZH": "※ AUTO=自动检测（推荐）  固定语言可提高识别精度",
                         "KO": "※ AUTO=자동 감지(권장)  고정된 경우 지정하면 정확도 향상",
                         "FR": "※ AUTO=détection auto (recommandé)  Fixer améliore la précision",
                         "DE": "※ AUTO=automatisch (empfohlen)  Feste Sprache verbessert Genauigkeit",
                         "ES": "※ AUTO=detección auto (recomendado)  Fijar mejora la precisión",
                         "PT": "※ AUTO=detecção auto (recomendado)  Fixar melhora a precisão",
                         "RU": "※ AUTO=авто (рекомендуется)  Фиксация языка повышает точность",
                         "IT": "※ AUTO=rilevamento auto (consigliato)  Fissare migliora la precisione"},
    "lbl_myfrom":       {"JA": "自分が話す言語", "EN": "My spoken language",
                         "ZH": "我使用的语言", "KO": "내가 말하는 언어",
                         "FR": "Ma langue parlée", "DE": "Meine Sprache",
                         "ES": "Mi idioma", "PT": "Meu idioma",
                         "RU": "Мой язык", "IT": "La mia lingua"},
    "lbl_myto":         {"JA": "VRCチャット翻訳先", "EN": "VRC chatbox translate to",
                         "ZH": "VRC 聊天翻译目标", "KO": "VRC 채팅 번역 대상",
                         "FR": "Traduction vers VRC", "DE": "VRC-Chat übersetzen nach",
                         "ES": "VRC chat traducir a", "PT": "VRC chat traduzir para",
                         "RU": "Перевод чата VRC на", "IT": "VRC chat tradotto in"},
    "note_myto":        {"JA": "※ VRCチャットに「元言語\\n翻訳言語」の2行で表示",
                         "EN": "※ VRC chatbox shows both original and translated (2 lines)",
                         "ZH": "※ VRC 聊天框显示原文和译文（两行）",
                         "KO": "※ VRC 채팅에 원문과 번역문을 2줄로 표시",
                         "FR": "※ Affichage VRC : original + traduction sur 2 lignes",
                         "DE": "※ VRC-Chat zeigt Original und Übersetzung (2 Zeilen)",
                         "ES": "※ VRC chat muestra original y traducción (2 líneas)",
                         "PT": "※ VRC chat mostra original e tradução (2 linhas)",
                         "RU": "※ Чат VRC: оригинал + перевод (2 строки)",
                         "IT": "※ VRC chatbox mostra originale + traduzione (2 righe)"},
    "sec_device":       {"JA": "🎙 オーディオデバイス", "EN": "🎙 Audio Devices",
                         "ZH": "🎙 音频设备", "KO": "🎙 오디오 장치",
                         "FR": "🎙 Périphériques audio", "DE": "🎙 Audiogeräte",
                         "ES": "🎙 Dispositivos de audio", "PT": "🎙 Dispositivos de áudio",
                         "RU": "🎙 Аудиоустройства", "IT": "🎙 Dispositivi audio"},
    "lbl_mymic":        {"JA": "自分のマイク", "EN": "My microphone",
                         "ZH": "我的麦克风", "KO": "내 마이크",
                         "FR": "Mon microphone", "DE": "Mein Mikrofon",
                         "ES": "Mi micrófono", "PT": "Meu microfone",
                         "RU": "Мой микрофон", "IT": "Il mio microfono"},
    "dev_default":      {"JA": "既定", "EN": "Default",
                         "ZH": "默认", "KO": "기본값",
                         "FR": "Défaut", "DE": "Standard",
                         "ES": "Predeterminado", "PT": "Padrão",
                         "RU": "По умолчанию", "IT": "Predefinito"},
    "dev_default_tag":  {"JA": " [デフォルト]", "EN": " [Default]",
                         "ZH": " [默认]", "KO": " [기본값]",
                         "FR": " [Défaut]", "DE": " [Standard]",
                         "ES": " [Predeterminado]", "PT": " [Padrão]",
                         "RU": " [По умолчанию]", "IT": " [Predefinito]"},
    "note_device":      {"JA": "※ 相手の声はPC再生音を自動キャプチャします（設定不要）",
                         "EN": "※ Other's voice is captured from PC playback automatically",
                         "ZH": "※ 对方声音通过 PC 播放音频自动捕获（无需设置）",
                         "KO": "※ 상대방 목소리는 PC 재생 음으로 자동 캡처됩니다",
                         "FR": "※ La voix de l'autre est capturée automatiquement depuis le PC",
                         "DE": "※ Die andere Stimme wird automatisch von der PC-Wiedergabe aufgenommen",
                         "ES": "※ La voz del otro se captura automáticamente del audio del PC",
                         "PT": "※ A voz do outro é capturada automaticamente do áudio do PC",
                         "RU": "※ Голос другого захватывается автоматически из звука ПК",
                         "IT": "※ La voce dell'altro viene catturata automaticamente dall'audio del PC"},
    "sec_osc":          {"JA": "📡 VRChat OSC", "EN": "📡 VRChat OSC",
                         "ZH": "📡 VRChat OSC", "KO": "📡 VRChat OSC",
                         "FR": "📡 VRChat OSC", "DE": "📡 VRChat OSC",
                         "ES": "📡 VRChat OSC", "PT": "📡 VRChat OSC",
                         "RU": "📡 VRChat OSC", "IT": "📡 VRChat OSC"},
    "lbl_ip":           {"JA": "OSC IP", "EN": "OSC IP",
                         "ZH": "OSC IP", "KO": "OSC IP",
                         "FR": "OSC IP", "DE": "OSC IP",
                         "ES": "OSC IP", "PT": "OSC IP",
                         "RU": "OSC IP", "IT": "OSC IP"},
    "lbl_port":         {"JA": "OSC ポート", "EN": "OSC Port",
                         "ZH": "OSC 端口", "KO": "OSC 포트",
                         "FR": "Port OSC", "DE": "OSC-Port",
                         "ES": "Puerto OSC", "PT": "Porta OSC",
                         "RU": "Порт OSC", "IT": "Porta OSC"},
    "note_osc":         {"JA": "※ VRChat: Settings > OSC > Enable",
                         "EN": "※ VRChat: Settings > OSC > Enable",
                         "ZH": "※ VRChat: 设置 > OSC > 启用",
                         "KO": "※ VRChat: 설정 > OSC > 활성화",
                         "FR": "※ VRChat: Paramètres > OSC > Activer",
                         "DE": "※ VRChat: Einstellungen > OSC > Aktivieren",
                         "ES": "※ VRChat: Ajustes > OSC > Activar",
                         "PT": "※ VRChat: Configurações > OSC > Ativar",
                         "RU": "※ VRChat: Настройки > OSC > Включить",
                         "IT": "※ VRChat: Impostazioni > OSC > Abilita"},
    "sec_sensitivity":  {"JA": "⚙ 音声検出感度", "EN": "⚙ Voice Detection Sensitivity",
                         "ZH": "⚙ 语音检测灵敏度", "KO": "⚙ 음성 감지 감도",
                         "FR": "⚙ Sensibilité de détection vocale",
                         "DE": "⚙ Spracherkennungsempfindlichkeit",
                         "ES": "⚙ Sensibilidad de detección de voz",
                         "PT": "⚙ Sensibilidade de detecção de voz",
                         "RU": "⚙ Чувствительность обнаружения речи",
                         "IT": "⚙ Sensibilità rilevamento voce"},
    "lbl_thresh":       {"JA": "無音判定閾値 (RMS)", "EN": "Silence threshold (RMS)",
                         "ZH": "静音判定阈值 (RMS)", "KO": "무음 판정 임계값 (RMS)",
                         "FR": "Seuil silence (RMS)", "DE": "Stille-Schwelle (RMS)",
                         "ES": "Umbral silencio (RMS)", "PT": "Limiar silêncio (RMS)",
                         "RU": "Порог тишины (RMS)", "IT": "Soglia silenzio (RMS)"},
    "lbl_sdur":         {"JA": "無音継続時間 (秒)", "EN": "Silence duration (sec)",
                         "ZH": "静音持续时间（秒）", "KO": "무음 지속 시간 (초)",
                         "FR": "Durée silence (sec)", "DE": "Stilledauer (Sek.)",
                         "ES": "Duración silencio (seg)", "PT": "Duração silêncio (seg)",
                         "RU": "Длительность тишины (сек)", "IT": "Durata silenzio (sec)"},
    "note_sensitivity": {"JA": "※ 閾値を下げると敏感になります（推奨300〜800）",
                         "EN": "※ Lower threshold = more sensitive (recommended 300–800)",
                         "ZH": "※ 阈值越低越灵敏（推荐 300〜800）",
                         "KO": "※ 임계값이 낮을수록 민감해짐 (권장 300~800)",
                         "FR": "※ Seuil plus bas = plus sensible (recommandé 300–800)",
                         "DE": "※ Niedrigere Schwelle = empfindlicher (empfohlen 300–800)",
                         "ES": "※ Umbral más bajo = más sensible (recomendado 300–800)",
                         "PT": "※ Limiar mais baixo = mais sensível (recomendado 300–800)",
                         "RU": "※ Ниже порог — выше чувствительность (рекомендуется 300–800)",
                         "IT": "※ Soglia più bassa = più sensibile (consigliato 300–800)"},
    # --- ログメッセージ ---
    "log_started_key":  {"JA": "起動しました。DeepL APIキー設定済み(末尾:{tail})",
                         "EN": "Started. DeepL API key configured (ends: {tail})",
                         "ZH": "已启动。DeepL API 密钥已配置（末尾：{tail}）",
                         "KO": "시작되었습니다. DeepL API 키 설정됨 (끝: {tail})",
                         "FR": "Démarré. Clé API DeepL configurée (fin: {tail})",
                         "DE": "Gestartet. DeepL API-Schlüssel konfiguriert (Ende: {tail})",
                         "ES": "Iniciado. Clave API DeepL configurada (fin: {tail})",
                         "PT": "Iniciado. Chave API DeepL configurada (fim: {tail})",
                         "RU": "Запущено. Ключ DeepL API настроен (конец: {tail})",
                         "IT": "Avviato. Chiave API DeepL configurata (fine: {tail})"},
    "log_started_nokey":{"JA": "起動しました。⚠ DeepL APIキー未設定 → 設定タブで入力してください",
                         "EN": "Started. ⚠ DeepL API key not set → enter it in Settings tab",
                         "ZH": "已启动。⚠ 未设置 DeepL API 密钥 → 请在设置选项卡中输入",
                         "KO": "시작됨. ⚠ DeepL API 키 미설정 → 설정 탭에서 입력하세요",
                         "FR": "Démarré. ⚠ Clé API DeepL non définie → entrez-la dans Paramètres",
                         "DE": "Gestartet. ⚠ DeepL API-Schlüssel fehlt → in Einstellungen eingeben",
                         "ES": "Iniciado. ⚠ Clave API DeepL no configurada → ingrésela en Configuración",
                         "PT": "Iniciado. ⚠ Chave API DeepL não configurada → insira nas Configurações",
                         "RU": "Запущено. ⚠ Ключ DeepL API не задан → введите в Настройках",
                         "IT": "Avviato. ⚠ Chiave API DeepL non impostata → inserirla in Impostazioni"},
    "log_saved":        {"JA": "設定を保存しました", "EN": "Settings saved",
                         "ZH": "设置已保存", "KO": "설정이 저장되었습니다",
                         "FR": "Paramètres sauvegardés", "DE": "Einstellungen gespeichert",
                         "ES": "Configuración guardada", "PT": "Configurações salvas",
                         "RU": "Настройки сохранены", "IT": "Impostazioni salvate"},
    "log_stopped":      {"JA": "停止しました", "EN": "Stopped",
                         "ZH": "已停止", "KO": "중지되었습니다",
                         "FR": "Arrêté", "DE": "Gestoppt",
                         "ES": "Detenido", "PT": "Parado",
                         "RU": "Остановлено", "IT": "Fermato"},
    "log_mic_started":  {"JA": "マイク録音を開始 (device={dev})",
                         "EN": "Microphone recording started (device={dev})",
                         "ZH": "麦克风录音开始 (device={dev})",
                         "KO": "마이크 녹음 시작 (device={dev})",
                         "FR": "Enregistrement micro démarré (device={dev})",
                         "DE": "Mikrofonaufnahme gestartet (device={dev})",
                         "ES": "Grabación de micrófono iniciada (device={dev})",
                         "PT": "Gravação do microfone iniciada (device={dev})",
                         "RU": "Запись микрофона начата (device={dev})",
                         "IT": "Registrazione microfono avviata (device={dev})"},
    "log_other_started":{"JA": "相手の声キャプチャ開始（WASAPIループバック自動検出）",
                         "EN": "Other's voice capture started (WASAPI loopback auto-detect)",
                         "ZH": "开始捕获对方声音（WASAPI 环回自动检测）",
                         "KO": "상대방 목소리 캡처 시작 (WASAPI 루프백 자동 감지)",
                         "FR": "Capture voix autre démarrée (WASAPI loopback auto)",
                         "DE": "Andere Stimme gestartet (WASAPI-Loopback auto)",
                         "ES": "Captura de voz del otro iniciada (WASAPI loopback auto)",
                         "PT": "Captura de voz do outro iniciada (WASAPI loopback auto)",
                         "RU": "Захват голоса другого начат (WASAPI loopback авто)",
                         "IT": "Cattura voce altro avviata (WASAPI loopback auto)"},
    "log_no_mic":       {"JA": "マイクが見つかりません。設定タブで選択してください",
                         "EN": "No microphone found. Please select one in Settings tab",
                         "ZH": "未找到麦克风。请在设置选项卡中选择",
                         "KO": "마이크를 찾을 수 없습니다. 설정 탭에서 선택하세요",
                         "FR": "Aucun microphone trouvé. Sélectionnez dans Paramètres",
                         "DE": "Kein Mikrofon gefunden. Bitte in Einstellungen auswählen",
                         "ES": "No se encontró micrófono. Seleccione en Configuración",
                         "PT": "Nenhum microfone encontrado. Selecione em Configurações",
                         "RU": "Микрофон не найден. Выберите в Настройках",
                         "IT": "Nessun microfono trovato. Selezionare in Impostazioni"},
    # --- ヘッダー（翻訳ボックス）---
    "hdr_other":        {"JA": "👥 相手", "EN": "👥 Other",
                         "ZH": "👥 对方", "KO": "👥 상대방",
                         "FR": "👥 Autre", "DE": "👥 Anderer",
                         "ES": "👥 Otro", "PT": "👥 Outro",
                         "RU": "👥 Другой", "IT": "👥 Altro"},
    "hdr_me":           {"JA": "🎤 自分", "EN": "🎤 Me",
                         "ZH": "🎤 我", "KO": "🎤 나",
                         "FR": "🎤 Moi", "DE": "🎤 Ich",
                         "ES": "🎤 Yo", "PT": "🎤 Eu",
                         "RU": "🎤 Я", "IT": "🎤 Io"},
    # --- UI言語設定 ---
    "sec_uilang":       {"JA": "🖥 UI言語", "EN": "🖥 UI Language",
                         "ZH": "🖥 界面语言", "KO": "🖥 UI 언어",
                         "FR": "🖥 Langue interface", "DE": "🖥 UI-Sprache",
                         "ES": "🖥 Idioma interfaz", "PT": "🖥 Idioma interface",
                         "RU": "🖥 Язык интерфейса", "IT": "🖥 Lingua interfaccia"},
    "lbl_uilang":       {"JA": "表示言語", "EN": "Display language",
                         "ZH": "显示语言", "KO": "표시 언어",
                         "FR": "Langue d'affichage", "DE": "Anzeigesprache",
                         "ES": "Idioma de visualización", "PT": "Idioma de exibição",
                         "RU": "Язык отображения", "IT": "Lingua di visualizzazione"},
    "note_uilang":      {"JA": "※ 保存後に再起動すると反映されます",
                         "EN": "※ Restart after saving to apply changes",
                         "ZH": "※ 保存后重启以应用更改",
                         "KO": "※ 저장 후 재시작하면 적용됩니다",
                         "FR": "※ Redémarrez après avoir sauvegardé",
                         "DE": "※ Nach dem Speichern neu starten",
                         "ES": "※ Reinicie después de guardar",
                         "PT": "※ Reinicie após salvar para aplicar",
                         "RU": "※ Перезапустите после сохранения",
                         "IT": "※ Riavvia dopo il salvataggio per applicare"},
}

# UI言語のリスト（ダイアログ用）
UI_LANG_OPTIONS = [
    ("JA", "日本語"),
    ("EN", "English"),
    ("ZH", "中文"),
    ("KO", "한국어"),
    ("FR", "Français"),
    ("DE", "Deutsch"),
    ("ES", "Español"),
    ("PT", "Português"),
    ("RU", "Русский"),
    ("IT", "Italiano"),
]

def t(key, lang, **kwargs):
    """UI文字列を取得。langが未定義の場合はENフォールバック"""
    d = UI_STRINGS.get(key, {})
    s = d.get(lang) or d.get("EN") or key
    return s.format(**kwargs) if kwargs else s

WHISPER_LANG = {
    "AUTO": None,
    "JA": "ja", "EN": "en", "ZH": "zh", "KO": "ko",
    "FR": "fr", "DE": "de", "ES": "es", "PT": "pt",
    "RU": "ru", "IT": "it",
}

def load_cfg():
    cfg = DEFAULTS.copy()
    try:
        if os.path.exists(CONFIG_FILE):
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            cfg.update({k: saved[k] for k in DEFAULTS if k in saved})
    except Exception as e:
        write_log(f"設定読み込みエラー（デフォルト使用）: {e}")
    # 古いconfig.jsonの異常値をクランプ
    cfg["no_speech_threshold"] = max(0.5,  min(0.95, float(cfg.get("no_speech_threshold", 0.6))))
    cfg["logprob_threshold"]   = max(-2.0, min(-0.1, float(cfg.get("logprob_threshold",  -0.5))))
    cfg["loopback_threshold"]  = max(10,   min(500,  int(  cfg.get("loopback_threshold",   80))))
    # 後方互換: 旧configに my_lang_to_list がない場合は my_lang_to から移行
    if not cfg.get("my_lang_to_list"):
        single = cfg.get("my_lang_to", "EN")
        cfg["my_lang_to_list"] = [single] if single else ["EN"]
    return cfg

def save_cfg(cfg):
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception as e:
        write_log(f"設定保存エラー: {e}")

# ===== DeepL翻訳 =====
# DeepLのsource_langに渡せる言語コード（2文字大文字のみ受け付ける）
# ※ target_langはEN→EN-USなど4文字が必要なものがある
_DEEPL_SOURCE_CODES = {
    "JA", "EN", "ZH", "KO", "FR", "DE", "ES", "PT", "RU", "IT",
    "NL", "PL", "SV", "DA", "FI", "NB", "CS", "SK", "HU", "RO",
    "BG", "EL", "LT", "LV", "ET", "SL", "TR", "UK", "ID",
}
# DeepLのtarget_langは一部4文字コードが必要
_DEEPL_TARGET_MAP = {
    "EN": "EN-US",   # ENは EN-US か EN-GB を指定する必要がある
    "PT": "PT-BR",   # PTは PT-BR か PT-PT を指定する必要がある
    "ZH": "ZH-HANS", # ZH は ZH-HANS か ZH-HANT
}

def deepl_translate(text, target, source=None, api_key=""):
    if not api_key:
        write_log("DeepL: APIキー未設定")
        return "[APIキー未設定]"
    if not text.strip():
        return ""

    # 正規化: 大文字2文字に統一
    src = source[:2].upper() if source else None
    tgt_base = target[:2].upper() if target else "EN"

    # 同言語間は翻訳不要
    if src and src == tgt_base:
        return ""

    # source_lang: DeepLが受け付けるコードのみ渡す（それ以外は自動検出に任せる）
    src_param = src if src in _DEEPL_SOURCE_CODES else None

    # target_lang: DeepLが要求する形式に変換（EN→EN-US など）
    tgt_param = _DEEPL_TARGET_MAP.get(tgt_base, tgt_base)

    url = ("https://api-free.deepl.com/v2/translate"
           if api_key.endswith(":fx")
           else "https://api.deepl.com/v2/translate")
    headers = {"Authorization": f"DeepL-Auth-Key {api_key}"}
    body = {"text": [text], "target_lang": tgt_param}
    if src_param:
        body["source_lang"] = src_param

    try:
        r = requests.post(url, headers=headers, json=body, timeout=10)
        if r.status_code == 200:
            result = r.json()["translations"][0]["text"]
            write_log(f"DeepL OK: [{src_param}->{tgt_param}] {text[:20]} -> {result[:20]}")
            return result
        else:
            write_log(f"DeepL エラー: HTTP {r.status_code}: {r.text[:120]}")
            # source_langが原因の400エラーなら、source省略で再試行
            if r.status_code == 400 and src_param:
                body.pop("source_lang", None)
                r2 = requests.post(url, headers=headers, json=body, timeout=10)
                if r2.status_code == 200:
                    result = r2.json()["translations"][0]["text"]
                    write_log(f"DeepL OK(再試行・自動検出): [{tgt_param}] {text[:20]} -> {result[:20]}")
                    return result
            return ""
    except Exception as e:
        write_log(f"DeepL 接続エラー: {e}")
        return ""

# ===== 翻訳エンジン共通 =====
AI_LANG = {
    "JA": "Japanese", "EN": "English", "ZH": "Chinese", "KO": "Korean",
    "FR": "French", "DE": "German", "ES": "Spanish",
    "PT": "Portuguese", "RU": "Russian", "IT": "Italian",
    "AUTO": "auto-detect",
}

# 会話文脈バッファ（直近N件を保持して文脈付き翻訳に使う）
_CTX_MAX = 6
_ctx_lock = threading.Lock()
_ctx_my    = []   # 自分の発話履歴 [(timestamp, original, translated), ...]
_ctx_other = []   # 相手の発話履歴 [(timestamp, original, translated), ...]

def _add_ctx(buf, original, translated):
    with _ctx_lock:
        buf.append((time.time(), original, translated))
        if len(buf) > _CTX_MAX:
            buf.pop(0)

def _merged_context(own_buf, other_buf, own_tag, other_tag, cross_enabled,
                     window_sec=90):
    """own_buf(自分側の履歴)とother_buf(相手側の履歴)を時系列でマージする。

    cross_enabled=Falseの場合は従来通りown_bufの直近4件のみ（トークン消費を
    増やさない）。cross_enabled=Trueの場合は「相手の声」「自分の声」を
    キャプチャした時刻をもとに、同じ会話の一部と思われる直近の発話同士を
    時系列に並べてAIに渡すことで、代名詞や話題の繋がりを踏まえた
    自然な翻訳ができるようにする（トークン消費は増える）。
    """
    with _ctx_lock:
        items = [(ts, own_tag, o, tr) for (ts, o, tr) in own_buf]
        if cross_enabled and other_buf:
            items += [(ts, other_tag, o, tr) for (ts, o, tr) in other_buf]
    items.sort(key=lambda it: it[0])
    if not cross_enabled:
        return items[-4:]
    now = time.time()
    items = [it for it in items if now - it[0] <= window_sec]
    return items[-8:]

def _build_system_prompt(target_lang_name, source_lang_name, ctx_items, cross_enabled=False):
    """VRChat口語に特化したシステムプロンプトを生成"""
    ctx_lines = ""
    if ctx_items:
        if cross_enabled:
            ctx_lines = "\n".join(
                f"  [{i+1}] {tag}: {o} → {tr}"
                for i, (_ts, tag, o, tr) in enumerate(ctx_items)
            )
        else:
            ctx_lines = "\n".join(
                f"  [{i+1}] {o} → {tr}"
                for i, (_ts, _tag, o, tr) in enumerate(ctx_items)
            )
    ctx_section = f"""
Direct conversation history (use for context, do NOT retranslate):
{ctx_lines}""" if ctx_lines else ""

    return f"""You are a real-time voice translator for VRChat, a social VR game.
Source language: {source_lang_name}
Target language: {target_lang_name}
{ctx_section}

Translation rules:
- Output ONLY the translated text. No explanations, no quotes, no labels.
- This is casual spoken conversation between friends in a VR game.
- Preserve the speaker's tone: casual → casual, excited → excited, sleepy → sleepy.
- Keep gaming slang, onomatopoeia, and filler words natural (e.g. "草" → "lol", "あー" → "ahh").
- Short utterances like "おはよ" → "Morning!" not "Good morning."
- Never add formality that wasn't in the original.
- If the text is noise or unclear, return empty string."""

def gemini_translate(text, target, source=None, api_key="", ctx_items=None, cross_enabled=False):
    if not api_key:
        write_log("Gemini: APIキー未設定")
        return "[APIキー未設定]"
    if not text.strip():
        return ""
    if source and source not in ("AUTO", "") and source[:2].upper() == target[:2].upper():
        return ""
    tgt_name = AI_LANG.get(target, target)
    src_name = AI_LANG.get(source or "AUTO", "auto-detect")
    system = _build_system_prompt(tgt_name, src_name, ctx_items or [], cross_enabled)
    combined = f"{system}\n\nTranslate this: {text}"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
    body = {
        "contents": [{"parts": [{"text": combined}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 256},
    }
    try:
        r = requests.post(url, json=body, timeout=15)
        if r.status_code == 200:
            result = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            write_log(f"Gemini OK: [{source}->{target}] {text[:20]} -> {result[:20]}")
            return result
        else:
            write_log(f"Gemini エラー: HTTP {r.status_code}: {r.text[:120]}")
            return ""
    except Exception as e:
        write_log(f"Gemini 接続エラー: {e}")
        return ""

def claude_translate(text, target, source=None, api_key="", ctx_items=None, cross_enabled=False):
    """Anthropic Claude APIで翻訳（高品質・自然な口語）"""
    if not api_key:
        write_log("Claude: APIキー未設定")
        return "[APIキー未設定]"
    if not text.strip():
        return ""
    if source and source not in ("AUTO", "") and source[:2].upper() == target[:2].upper():
        return ""
    tgt_name = AI_LANG.get(target, target)
    src_name = AI_LANG.get(source or "AUTO", "auto-detect")
    system = _build_system_prompt(tgt_name, src_name, ctx_items or [], cross_enabled)
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    body = {
        "model": "claude-haiku-4-5-20251001",   # 最速・低コスト
        "max_tokens": 256,
        "system": system,
        "messages": [{"role": "user", "content": f"Translate this: {text}"}],
    }
    try:
        r = requests.post("https://api.anthropic.com/v1/messages",
                          headers=headers, json=body, timeout=15)
        if r.status_code == 200:
            result = r.json()["content"][0]["text"].strip()
            write_log(f"Claude OK: [{source}->{target}] {text[:20]} -> {result[:20]}")
            return result
        else:
            write_log(f"Claude エラー: HTTP {r.status_code}: {r.text[:120]}")
            return ""
    except Exception as e:
        write_log(f"Claude 接続エラー: {e}")
        return ""

def openai_translate(text, target, source=None, api_key="", ctx_items=None, cross_enabled=False):
    """OpenAI GPT-4oで翻訳"""
    if not api_key:
        write_log("OpenAI: APIキー未設定")
        return "[APIキー未設定]"
    if not text.strip():
        return ""
    if source and source not in ("AUTO", "") and source[:2].upper() == target[:2].upper():
        return ""
    tgt_name = AI_LANG.get(target, target)
    src_name = AI_LANG.get(source or "AUTO", "auto-detect")
    system = _build_system_prompt(tgt_name, src_name, ctx_items or [], cross_enabled)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {
        "model": "gpt-4o-mini",   # 速度とコストのバランス
        "max_tokens": 256,
        "temperature": 0.3,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": f"Translate this: {text}"},
        ],
    }
    try:
        r = requests.post("https://api.openai.com/v1/chat/completions",
                          headers=headers, json=body, timeout=15)
        if r.status_code == 200:
            result = r.json()["choices"][0]["message"]["content"].strip()
            write_log(f"OpenAI OK: [{source}->{target}] {text[:20]} -> {result[:20]}")
            return result
        else:
            write_log(f"OpenAI エラー: HTTP {r.status_code}: {r.text[:120]}")
            return ""
    except Exception as e:
        write_log(f"OpenAI 接続エラー: {e}")
        return ""

def translate(text, target, source=None, cfg=None,
              own_ctx_buf=None, other_ctx_buf=None, own_tag="", other_tag=""):
    """設定に応じた翻訳エンジンで翻訳する統合関数。

    own_ctx_buf/other_ctx_bufは自分の声・相手の声それぞれのキャプチャ履歴。
    cfgの"cross_context_enabled"がONの場合、両者を発話時刻でマージして
    「同じ会話」として文脈に含めることで、代名詞や話の流れを踏まえた
    より自然な翻訳にする（AI翻訳エンジンのみ・トークン消費が増える）。
    """
    cfg = cfg or {}
    cross_enabled = bool(cfg.get("cross_context_enabled", False))
    engine = cfg.get("translate_engine", "deepl")
    if engine == "deepl":
        # DeepLはプロンプト不可なので文脈なし（高精度）
        return deepl_translate(text, target, source, cfg.get("deepl_api_key", ""))

    ctx_items = _merged_context(own_ctx_buf or [], other_ctx_buf or [],
                                 own_tag, other_tag, cross_enabled)
    if engine == "gemini":
        return gemini_translate(text, target, source,
                                cfg.get("gemini_api_key", ""), ctx_items, cross_enabled)
    elif engine == "claude":
        return claude_translate(text, target, source,
                                cfg.get("claude_api_key", ""), ctx_items, cross_enabled)
    elif engine == "openai":
        return openai_translate(text, target, source,
                                cfg.get("openai_api_key", ""), ctx_items, cross_enabled)
    else:
        return deepl_translate(text, target, source, cfg.get("deepl_api_key", ""))

# ===== VRChat OSC =====
def osc_send(text, client):
    try:
        client.send_message("/chatbox/input", [text, True, False])
    except Exception as e:
        write_log(f"OSC送信エラー: {e}")

# ===== オーディオ処理 =====
WHISPER_RATE = 16000

def get_device_rate(pa, dev_idx, channels=None):
    """デバイスがサポートするサンプルレートを返す。channelsが指定された場合はそのchで確認する"""
    try:
        info = pa.get_device_info_by_index(dev_idx)
        dev_ch = channels or max(1, int(info["maxInputChannels"]))
    except Exception:
        dev_ch = channels or 1
    for rate in [48000, 44100, 16000, 22050, 8000]:
        try:
            if pa.is_format_supported(rate, input_device=dev_idx,
                                       input_channels=dev_ch,
                                       input_format=pyaudio.paInt16):
                return rate
        except Exception:
            continue
    try:
        return int(pa.get_device_info_by_index(dev_idx)["defaultSampleRate"])
    except Exception:
        return 44100

def get_default_input(pa):
    try:
        return int(pa.get_default_input_device_info()["index"])
    except Exception:
        pass
    for i in range(pa.get_device_count()):
        try:
            if pa.get_device_info_by_index(i)["maxInputChannels"] > 0:
                return i
        except Exception:
            continue
    return None

# リサンプル係数キャッシュ（同じレートの場合は毎回gcd計算しない）
_resample_cache: dict = {}

def frames_to_float32(frames, src_rate, channels=1):
    """録音フレーム -> float32 numpy mono, 16kHzにリサンプル（高品質・係数キャッシュ付き）"""
    raw = b"".join(frames)
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    # マルチチャンネルの場合モノラルにダウンミックス（先にダウンミックスしてからリサンプル）
    if channels > 1 and len(audio) % channels == 0:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if src_rate != WHISPER_RATE and len(audio) > 0:
        try:
            from scipy.signal import resample_poly
            import math
            if src_rate not in _resample_cache:
                g = math.gcd(WHISPER_RATE, src_rate)
                _resample_cache[src_rate] = (WHISPER_RATE // g, src_rate // g)
            up, down = _resample_cache[src_rate]
            audio = resample_poly(audio, up, down).astype(np.float32)
        except ImportError:
            n = int(len(audio) * WHISPER_RATE / src_rate)
            audio = np.interp(
                np.linspace(0, len(audio) - 1, n),
                np.arange(len(audio)),
                audio
            ).astype(np.float32)
    return np.asarray(audio, dtype=np.float32)

# ===== 録音スレッド =====
class Recorder:
    def __init__(self, dev_idx, threshold, silence_dur, min_dur, callback,
                 realtime_interval=2.5, realtime_enabled=True):
        self.dev_idx = dev_idx
        self.threshold = threshold
        self.silence_dur = silence_dur
        self.min_dur = min_dur
        self.callback = callback
        # リアルタイム途中経過送信の設定（強制送信の代わりに逐次翻訳するための間隔）
        self.realtime_interval = max(0.5, realtime_interval)
        self.realtime_enabled = realtime_enabled
        self._stop = threading.Event()

    def start(self):
        t = threading.Thread(target=self._run, daemon=True)
        t.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        pa = pyaudio.PyAudio()
        stream = None
        channels = 1
        rate = 48000

        # デバイスのデフォルト情報を取得（GHUB等の仮想デバイス対応）
        try:
            info = pa.get_device_info_by_index(self.dev_idx)
            max_ch = int(info["maxInputChannels"])
            default_rate = int(info["defaultSampleRate"])
            write_log(f"デバイス情報: [{self.dev_idx}] {info['name']} "
                      f"rate={default_rate} ch={max_ch}")
        except Exception:
            max_ch = 2
            default_rate = 48000

        try_channels = [2, 1] if max_ch >= 2 else [1]
        # デバイスのデフォルトレートを最優先（GHUB等の仮想デバイスは固定レートのことが多い）
        try_rates = [default_rate] + [r for r in [48000, 44100, 16000, 22050]
                                       if r != default_rate]
        for ch in try_channels:
            for try_rate in try_rates:
                try:
                    stream = pa.open(
                        format=pyaudio.paInt16, channels=ch,
                        rate=try_rate, input=True,
                        input_device_index=self.dev_idx,
                        frames_per_buffer=1024,
                    )
                    channels = ch
                    rate = try_rate
                    write_log(f"録音開始 device={self.dev_idx} rate={rate} ch={channels}")
                    break
                except Exception as e:
                    write_log(f"ストリームオープン失敗 device={self.dev_idx} "
                              f"ch={ch} rate={try_rate}: {e}")
                    stream = None
            if stream is not None:
                break

        if stream is None:
            pa.terminate()
            write_log(f"デバイス {self.dev_idx} を開けませんでした。設定タブで別のマイクを選んでください。")
            return

        chunk = 1024
        frames = []
        silent_n = 0
        speaking = False
        need_silent = max(1, int(self.silence_dur * rate / chunk))
        need_min   = max(1, int(self.min_dur   * rate / chunk))
        # 強制送信ではなく、話している最中に一定間隔で途中経過をリアルタイム翻訳する
        need_interim = max(1, int(self.realtime_interval * rate / chunk))
        interim_since = 0
        # しきい値をfloat32スケール(int16÷32768)に正規化
        rms_threshold = self.threshold / 32768.0
        # 安全弁: 極端に長い発話でメモリが肥大しないよう上限を設ける（強制打ち切りではなく確定送信）
        MAX_SAFETY_SEC = 25
        max_frames = int(MAX_SAFETY_SEC * rate / chunk)
        # 途中経過はセグメント全体ではなく直近だけをWhisperに渡す。
        # 全体を渡すと発話が長引くほど1回あたりの推論コストが増え続け、
        # 「聞き取りがどんどん遅くなる」原因になるため一定コストに抑える。
        INTERIM_WINDOW_SEC = 6.0
        interim_window_frames = max(1, int(INTERIM_WINDOW_SEC * rate / chunk))

        while not self._stop.is_set():
            try:
                data = stream.read(chunk, exception_on_overflow=False)
            except Exception:
                continue
            pcm = np.frombuffer(data, np.int16).astype(np.float32) / 32768.0
            if channels > 1:
                pcm = pcm.reshape(-1, channels).mean(axis=1)
            rms = float(np.sqrt(np.mean(pcm ** 2)))
            mono_data = (pcm * 32768.0).clip(-32768, 32767).astype(np.int16).tobytes()
            if rms > rms_threshold:
                speaking = True
                silent_n = 0
                frames.append(mono_data)
                interim_since += 1

                # リアルタイム途中経過送信（強制送信の代わり）
                if self.realtime_enabled and interim_since >= need_interim and len(frames) >= need_min:
                    interim_since = 0
                    try:
                        tail = frames[-interim_window_frames:]
                        audio = frames_to_float32(tail, rate, channels=1)
                        self.callback(audio, False)  # is_final=False（途中経過・直近のみ）
                    except Exception as e:
                        write_log(f"audio変換エラー(途中経過): {e}")

                # 安全弁: あまりに長い発話は一旦確定してバッファを解放
                if len(frames) >= max_frames:
                    write_log(f"マイク: 安全上限{MAX_SAFETY_SEC}秒で確定")
                    try:
                        audio = frames_to_float32(frames, rate, channels=1)
                        self.callback(audio, True)
                    except Exception as e:
                        write_log(f"audio変換エラー(安全上限): {e}")
                    frames = []
                    speaking = False
                    silent_n = 0
                    interim_since = 0
            elif speaking:
                silent_n += 1
                frames.append(mono_data)
                if silent_n >= need_silent:
                    if len(frames) >= need_min:
                        try:
                            audio = frames_to_float32(frames, rate, channels=1)
                            self.callback(audio, True)  # is_final=True（確定）
                        except Exception as e:
                            write_log(f"audio変換エラー: {e}")
                    frames = []
                    speaking = False
                    silent_n = 0
                    interim_since = 0

        stream.stop_stream()
        stream.close()
        pa.terminate()

# ===== WASAPIループバック録音（外部ツール不要）=====
class LoopbackRecorder:
    """
    PyAudioWPATCHのWASAPIループバックでPC再生音を直接キャプチャ。
    pyaudiowpatchが未インストールの場合はフォールバックとしてpyaudioを使う。
    """
    def __init__(self, threshold, silence_dur, min_dur, callback,
                 realtime_interval=2.5, realtime_enabled=True):
        self.threshold = threshold
        self.silence_dur = silence_dur
        self.min_dur = min_dur
        self.callback = callback
        # リアルタイム途中経過送信の設定（強制送信の代わりに逐次翻訳するための間隔）
        self.realtime_interval = max(0.5, realtime_interval)
        self.realtime_enabled = realtime_enabled
        self._stop = threading.Event()

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self._stop.set()

    def _run(self):
        # まずpyaudiowpatchでWASAPIループバックを試みる
        try:
            import pyaudiowpatch as pawp
            self._run_wasapi(pawp)
            return
        except ImportError:
            write_log("pyaudiowpatch未インストール → 通常録音デバイスにフォールバック")
        except Exception as e:
            write_log(f"WASAPIループバック失敗: {e} → フォールバック")

        # フォールバック: ステレオミキサーまたはデフォルト入力デバイスを探す
        self._run_fallback()

    def _run_wasapi(self, pawp):
        """pyaudiowpatchでWASAPIループバックキャプチャ"""
        pa = pawp.PyAudio()

        # Windowsの既定出力デバイスのループバックを直接取得（最も確実）
        loopback = None
        try:
            loopback = pa.get_default_wasapi_loopback()
            write_log(f"WASAPIデフォルトループバック: {loopback['name']}")
        except Exception as e:
            write_log(f"get_default_wasapi_loopback失敗: {e} → 候補から選択")

        # フォールバック: 候補一覧から選ぶ（開けるかだけ確認、readはしない）
        if loopback is None:
            for i in range(pa.get_device_count()):
                try:
                    dev = pa.get_device_info_by_index(i)
                    if not dev.get("isLoopbackDevice", False):
                        continue
                    ch = int(dev["maxInputChannels"])
                    rate = int(dev["defaultSampleRate"])
                    s = pa.open(
                        format=pawp.paInt16, channels=ch, rate=rate,
                        input=True, input_device_index=int(dev["index"]),
                        frames_per_buffer=1024,
                    )
                    s.stop_stream()
                    s.close()
                    loopback = dev
                    write_log(f"ループバック候補選択: {dev['name']}")
                    break
                except Exception:
                    continue

        if loopback is None:
            pa.terminate()
            raise RuntimeError("ループバックデバイスが見つかりません")

        rate = int(loopback["defaultSampleRate"])
        dev_idx = int(loopback["index"])
        channels = int(loopback["maxInputChannels"])
        write_log(f"WASAPIループバック決定: {loopback['name']} rate={rate} ch={channels}")

        # ストリームオープン（ch合わず失敗したらch=2で再試行）
        stream = None
        for try_ch in ([channels] if channels <= 2 else [channels, 2]):
            try:
                stream = pa.open(
                    format=pawp.paInt16,
                    channels=try_ch,
                    rate=rate,
                    input=True,
                    input_device_index=dev_idx,
                    frames_per_buffer=1024,
                )
                channels = try_ch
                break
            except Exception as e:
                write_log(f"WASAPI ch={try_ch}失敗: {e}")

        if stream is None:
            pa.terminate()
            raise RuntimeError("ループバックストリームを開けませんでした")

        self._record_loop(stream, rate, channels=channels)
        stream.stop_stream()
        stream.close()
        pa.terminate()

    def _run_fallback(self):
        """ステレオミキサーまたはデフォルト入力で録音"""
        pa = pyaudio.PyAudio()
        dev_idx = None
        # ステレオミキサーを探す
        for i in range(pa.get_device_count()):
            try:
                info = pa.get_device_info_by_index(i)
                name = info.get("name", "").lower()
                if info["maxInputChannels"] > 0 and (
                    "stereo mix" in name or "ステレオ ミキサー" in name
                    or "stereo mixer" in name or "what u hear" in name
                    or "cable output" in name
                ):
                    dev_idx = i
                    write_log(f"ステレオミキサー検出: {info['name']} (device={i})")
                    break
            except Exception:
                continue

        if dev_idx is None:
            write_log("ステレオミキサー未検出 → デフォルト入力を使用")
            dev_idx = get_default_input(pa)

        if dev_idx is None:
            pa.terminate()
            write_log("録音デバイスが見つかりません")
            return

        rate = get_device_rate(pa, dev_idx)
        info = pa.get_device_info_by_index(dev_idx)
        channels = min(2, int(info["maxInputChannels"]))
        write_log(f"フォールバック録音: {info['name']} rate={rate}")

        stream = pa.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=rate,
            input=True,
            input_device_index=dev_idx,
            frames_per_buffer=1024,
        )
        self._record_loop(stream, rate, channels=channels)
        stream.stop_stream()
        stream.close()
        pa.terminate()

    def _record_loop(self, stream, rate, channels=1):
        # ── パラメータ計算 ──────────────────────────────────────
        # ループバックは大きめのチャンクで処理（音声をまとめて取得）
        CHUNK_SEC   = 0.5          # 0.5秒ずつ録音してそのまま判定
        chunk_size  = int(rate * CHUNK_SEC)
        # 安全弁: 極端に長い発話でメモリが肥大しないよう上限を設ける（強制打ち切りではなく確定送信）
        MAX_SAFETY_SEC = 25
        max_chunks  = int(MAX_SAFETY_SEC / CHUNK_SEC)
        # 途中経過はセグメント全体ではなく直近だけをWhisperに渡す。
        # 全体を渡すと発話が長引くほど1回あたりの推論コストが増え続け、
        # 「聞き取りがどんどん遅くなる」原因になるため一定コストに抑える。
        INTERIM_WINDOW_SEC = 6.0
        interim_window_chunks = max(1, int(INTERIM_WINDOW_SEC / CHUNK_SEC))

        # 強制送信ではなく、話している最中に一定間隔で途中経過をリアルタイム翻訳する
        need_interim = max(1, int(self.realtime_interval / CHUNK_SEC))
        interim_since = 0

        # silence_durを越える無音でセグメント確定
        need_silent = max(1, int(self.silence_dur / CHUNK_SEC))
        # min_speech_dur: 短すぎるセグメントを捨てる
        need_min    = max(1, int(self.min_dur / CHUNK_SEC))

        # しきい値: int16スケール(0〜32768)→float32(0〜1)
        rms_thr = max(0.001, self.threshold / 32768.0)

        # ── デバッグ用 ─────────────────────────────────────────
        debug_max   = 0.0
        debug_ticks = 0
        DEBUG_EVERY = max(1, int(5.0 / CHUNK_SEC))   # 5秒ごと

        write_log(f"ループバック録音開始 rate={rate} ch={channels} "
                  f"chunk={chunk_size}samples rms_thr={rms_thr:.5f}")

        # ── 録音バッファ ───────────────────────────────────────
        seg_chunks  = []   # 現在の発話セグメント（0.5秒単位）
        silent_cnt  = 0
        in_speech   = False

        while not self._stop.is_set():
            # 0.5秒分ずつ読み込む（小さいchunkを繰り返すより確実）
            pcm_buf = []
            samples_needed = chunk_size * channels
            raw = b""
            while len(raw) < samples_needed * 2 and not self._stop.is_set():
                try:
                    raw += stream.read(min(1024, samples_needed * 2 - len(raw)),
                                       exception_on_overflow=False)
                except Exception as e:
                    write_log(f"ループバックread失敗: {e}")
                    break

            if len(raw) < 512:
                continue

            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if channels > 1 and len(pcm) % channels == 0:
                pcm = pcm.reshape(-1, channels).mean(axis=1)

            rms = float(np.sqrt(np.mean(pcm ** 2)))

            # ── デバッグログ ───────────────────────────────────
            debug_max = max(debug_max, rms)
            debug_ticks += 1
            if debug_ticks >= DEBUG_EVERY:
                status = "✓ 検出範囲内" if debug_max > rms_thr else "✗ 閾値未満"
                write_log(f"[ループバックRMS] 直近5秒の最大={debug_max:.5f} "
                          f"threshold={rms_thr:.5f} {status} "
                          f"| in_speech={in_speech} seg={len(seg_chunks)}chunks")
                debug_max   = 0.0
                debug_ticks = 0

            # ── 発話検出 ──────────────────────────────────────
            mono_bytes = (pcm * 32768.0).clip(-32768, 32767).astype(np.int16).tobytes()

            if rms > rms_thr:
                # 声あり
                in_speech  = True
                silent_cnt = 0
                seg_chunks.append(mono_bytes)
                interim_since += 1

                # リアルタイム途中経過送信（強制送信の代わり）: バッファはリセットせず継続蓄積
                if self.realtime_enabled and interim_since >= need_interim and len(seg_chunks) >= need_min:
                    interim_since = 0
                    try:
                        tail = seg_chunks[-interim_window_chunks:]
                        audio = frames_to_float32(tail, rate)
                        self.callback(audio, False)  # is_final=False（途中経過・直近のみ）
                    except Exception as e:
                        write_log(f"ループバックaudio変換エラー(途中経過): {e}")

                # 安全弁: あまりに長い発話は一旦確定してバッファを解放
                if len(seg_chunks) >= max_chunks:
                    write_log(f"ループバック: 安全上限{MAX_SAFETY_SEC}秒で確定")
                    try:
                        audio = frames_to_float32(seg_chunks, rate)
                        self.callback(audio, True)
                    except Exception as e:
                        write_log(f"ループバックaudio変換エラー(安全上限): {e}")
                    seg_chunks = []
                    in_speech  = False
                    silent_cnt = 0
                    interim_since = 0

            elif in_speech:
                # 発話中に無音が来た
                silent_cnt += 1
                seg_chunks.append(mono_bytes)   # 末尾の無音もセグメントに含める

                if silent_cnt >= need_silent:
                    # 十分な長さがあれば送信
                    if len(seg_chunks) >= need_min:
                        # セグメント全体のRMSを計算して実質無音を除外
                        try:
                            raw_all = b"".join(seg_chunks)
                            pcm_all = np.frombuffer(raw_all, dtype=np.int16).astype(np.float32) / 32768.0
                            seg_rms = float(np.sqrt(np.mean(pcm_all ** 2)))
                        except Exception:
                            seg_rms = rms_thr  # 計算失敗時はスルー

                        if seg_rms < rms_thr * 0.5:
                            write_log(f"ループバック: 実質無音でスキップ seg_rms={seg_rms:.5f}")
                        else:
                            write_log(f"ループバック: セグメント確定 "
                                      f"{len(seg_chunks)*CHUNK_SEC:.1f}秒 seg_rms={seg_rms:.5f}")
                            try:
                                audio = frames_to_float32(seg_chunks, rate)
                                self.callback(audio, True)  # is_final=True（確定）
                            except Exception as e:
                                write_log(f"ループバックaudio変換エラー: {e}")
                    else:
                        write_log(f"ループバック: 短すぎてスキップ "
                                  f"({len(seg_chunks)*CHUNK_SEC:.1f}秒 < {need_min*CHUNK_SEC:.1f}秒)")
                    seg_chunks = []
                    in_speech  = False
                    silent_cnt = 0
                    interim_since = 0


# ===== Whisper認識 =====
# Whisperが無音・環境音に対して生成しがちなハルシネーションフレーズ
# 部分一致で検出するため、語尾の違いや句読点の有無をカバーできる
_HALLUCINATION_FRAGMENTS = [
    # 日本語 - 動画・配信系の決まり文句（Whisperの学習データに多く含まれる）
    "ご視聴ありがとうございました",
    "チャンネル登録よろしくお願いします",
    "高評価・チャンネル登録",
    "字幕は自動字幕",
    "概要欄をご覧ください",
    "次の動画でお会いしましょう",
    "お会いしましょう",
    "見てください",
    "よろしくお願いします",
    # 日本語 - 汎用ハルシネーション
    "ご覧いただきありがとうございました",
    "ありがとうございました",
    "おやすみなさい",
    # 英語 - 動画系
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
    "see you in the next",
    "[music]",
    "[applause]",
    "[laughter]",
    "(music)",
    # 英語 - 汎用
    "you",   # 1単語のみの誤認識
]

def _is_hallucination(text):
    """繰り返しパターンやハルシネーション文字列を検出"""
    if not text or len(text) <= 1:
        return True

    t_lower = text.lower().strip("。、.!！?？ 　\n")

    # ハルシネーション頻出フレーズの部分一致チェック
    for frag in _HALLUCINATION_FRAGMENTS:
        if frag in t_lower:
            return True

    # 句読点・記号だけの文字列
    import unicodedata
    non_punct = [c for c in text if unicodedata.category(c) not in ("Po", "Zs", "Cc", "Cf")]
    if len(non_punct) <= 1:
        return True

    # 同じ文字が全体の70%以上を占める（「あんんんん」など）
    for ch in set(text):
        if text.count(ch) / len(text) > 0.7:
            return True

    # 短いフレーズの"連続"繰り返し（例:「ワンワンワンワン」など、Whisperの典型的な暴走ループ）
    # ※ 発音レッスン等で同じ単語・音を離れた箇所で何度も使う自然な発話まで誤検出しないよう、
    #   「同じ断片が間を空けずに連続して繰り返されている」場合のみハルシネーション扱いにする
    if re.search(r'(.{2,8})\1{2,}', text):
        return True

    return False

# Whisperが要求するサンプルレートと最大サンプル数
WHISPER_N_SAMPLES = 480000  # 16000Hz × 30秒（固定値・変更禁止）

def _resample(audio_f32, src_rate):
    """src_rateからWHISPER_RATE(16000Hz)にリサンプリング"""
    if src_rate == WHISPER_RATE:
        return audio_f32
    try:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(WHISPER_RATE, src_rate)
        return resample_poly(audio_f32, WHISPER_RATE // g, src_rate // g).astype(np.float32)
    except Exception:
        # scipy未使用時は単純な線形補間
        n_out = int(len(audio_f32) * WHISPER_RATE / src_rate)
        return np.interp(
            np.linspace(0, len(audio_f32) - 1, n_out),
            np.arange(len(audio_f32)),
            audio_f32
        ).astype(np.float32)

def transcribe(model, audio_f32, language=None, src_rate=None,
               logprob_thr=-0.5, no_speech_thr=0.6, rms_min=0.001, fp16=False):
    audio_f32 = np.asarray(audio_f32, dtype=np.float32)

    # サンプルレートが違う場合は先にリサンプリング（key/valueサイズ不一致の根本原因）
    if src_rate and src_rate != WHISPER_RATE:
        audio_f32 = _resample(audio_f32, src_rate)

    # 短すぎる音声はスキップ（0.8秒未満は誤認識しやすい）
    if len(audio_f32) < WHISPER_RATE * 0.8:
        return "", "?"

    # RMSが低すぎる（ほぼ無音）はWhisperに渡さない
    rms = float(np.sqrt(np.mean(audio_f32 ** 2)))
    if rms < rms_min:
        write_log(f"transcribe: RMS={rms:.5f} < {rms_min:.5f} でスキップ")
        return "", "?"

    # 音量正規化（ループバック等の低音量デバイス対応）
    # peak が低くても正規化して Whisper に渡す
    peak = float(np.max(np.abs(audio_f32)))
    if peak > 0.0001:
        audio_f32 = audio_f32 * min(4.0, 0.8 / peak)  # 最大4倍まで増幅

    # 30秒超はクリップ
    if len(audio_f32) > WHISPER_N_SAMPLES:
        audio_f32 = audio_f32[:WHISPER_N_SAMPLES]

    # pad_or_trim で必ず WHISPER_N_SAMPLES(=480000) に揃える
    # ※ これをしないと内部メルスペクトログラムのフレーム数が変わり
    #   attentionの key.size(1) != value.size(1) エラーが発生する
    try:
        import whisper as _w
        audio_f32 = _w.pad_or_trim(audio_f32, WHISPER_N_SAMPLES)
    except Exception:
        if len(audio_f32) < WHISPER_N_SAMPLES:
            audio_f32 = np.pad(audio_f32, (0, WHISPER_N_SAMPLES - len(audio_f32)))
        else:
            audio_f32 = audio_f32[:WHISPER_N_SAMPLES]

    # temperature はリストにしない（fallback処理がkey/valueサイズを変えるため）
    # beam_size=1(greedy) + temperature=0.0 が最も安定
    opts = {
        "fp16": bool(fp16),
        "beam_size": 1,
        "best_of": 1,
        "temperature": 0.0,
        # no_speech_threshold: 高いほど「無音判定」しやすくなる
        # 0.6以上推奨（低いとハルシネーションが通り抜ける）
        "no_speech_threshold": no_speech_thr,
        "logprob_threshold": logprob_thr,
        "compression_ratio_threshold": 1.8,
        "condition_on_previous_text": False,
    }
    if language:
        opts["language"] = language

    # 自分の声/相手の声で同じモデルインスタンスを共有している場合、
    # whisperのkv_cacheフックはモデル単位でグローバルなためスレッドセーフではなく、
    # 2つのワーカースレッドが同時にtranscribe()すると KeyError 等で失敗する。
    # ロード時に紐付けたロックで同一モデルへの呼び出しを直列化する。
    lock = getattr(model, "_vtra_lock", None)
    try:
        if lock is not None:
            with lock:
                result = model.transcribe(audio_f32, **opts)
        else:
            result = model.transcribe(audio_f32, **opts)
    except Exception as e:
        write_log(f"Whisper transcribeエラー: {e}")
        return "", "?"
    text = result.get("text", "").strip()
    lang = result.get("language", "?")

    # ハルシネーション・ノイズ判定（_is_hallucination内に全パターンを集約）
    if _is_hallucination(text):
        write_log(f"Whisperハルシネーション検出・スキップ: {text[:40]!r}")
        return "", lang

    # セグメント単位の信頼度チェック
    segs = result.get("segments", [])
    if segs:
        avg_logprob = sum(s.get("avg_logprob", 0) for s in segs) / len(segs)
        no_speech_prob = max(s.get("no_speech_prob", 0) for s in segs)
        if avg_logprob < logprob_thr:
            write_log(f"Whisper低信頼度スキップ (logprob={avg_logprob:.2f} < {logprob_thr}): {text[:30]!r}")
            return "", lang
        # no_speech_probはlogprobが十分なら無視（短い相槌「うん」等がスキップされる問題の対策）
        # avg_logprobが閾値を通過していれば認識結果を信頼する
        if no_speech_prob > no_speech_thr and avg_logprob < (logprob_thr + 0.3):
            write_log(f"Whisper無音判定スキップ (no_speech={no_speech_prob:.2f} logprob={avg_logprob:.2f}): {text[:30]!r}")
            return "", lang
    write_log(f"Whisper({lang}): {text[:50]}")
    return text, lang

# ===== メインアプリ =====
class _FinalSafeAudioQueue:
    """音声処理キュー。
    処理が音声取り込みに追いつかない（＝CPUモードで遅い等）場合でも、
    「確定(is_final=True)」の音声チャンクだけは絶対に取りこぼさない。

    途中経過(is_final=False)は「最新の1件」だけを保持する。
    リアルタイム途中経過はrealtime_interval秒ごとに、話している間ずっと
    蓄積中のバッファ全体を再度Whisperに投げ直す仕組みのため、CPUモード等で
    1回のtranscribe()がその間隔より長くかかると、古い途中経過が処理待ちの
    まま溜まり続けてしまう。溜まった古い途中経過を律儀に順番通り処理すると、
    その分だけ「確定」結果の表示が遅れ、体感の遅延が雪だるま式に悪化する。
    そのため途中経過は常に最新の1件で上書きし、かつ確定分があれば
    途中経過より確定分を優先して取り出すことで、無駄な再処理を避けて
    「入力してから結果が出るまで」の遅延を最小化する。
    """
    def __init__(self, maxsize=8):
        self._maxsize = maxsize
        self._finals = collections.deque()
        self._interim = None
        self._cv = threading.Condition()

    def put(self, item):
        _audio, is_final = item
        with self._cv:
            if is_final:
                if len(self._finals) >= self._maxsize:
                    self._finals.popleft()
                self._finals.append(item)
            else:
                # 古い途中経過は破棄し、常に最新の1件だけを保持する
                self._interim = item
            self._cv.notify()

    def get(self, timeout=1.0):
        with self._cv:
            if not self._finals and self._interim is None:
                if not self._cv.wait_for(
                        lambda: self._finals or self._interim is not None,
                        timeout=timeout):
                    raise TimeoutError
            # 確定分を優先して取り出す（途中経過より鮮度・重要度が高い）
            if self._finals:
                return self._finals.popleft()
            item, self._interim = self._interim, None
            return item


class PhotoLogBox(tk.Frame):
    """会話ログ表示用ウィジェット（Canvasベース）。
    通常のText/ScrolledTextは背景を単色でしか塗れないため、これまでは
    「その位置の写真の平均色で着色する」という近似でしか透過感を出せなかった。
    このウィジェットはCanvasに実際の背景写真をそのまま描画し、その"上に"
    文字を重ねて描画するため、本物のピクセル単位の透過表示になる。
    App側の _make_scroll_bg() で写真の切り出し・不透明度合成を行い、
    ここではその結果を貼り付けて文字を重ねるだけ。"""

    def __init__(self, master, app, hdr_c, orig_c, tr_c,
                 base_bg="#0a0b13", height=200, max_entries=150, **kw):
        super().__init__(master, bg=base_bg, **kw)
        self.app = app
        self.hdr_c, self.orig_c, self.tr_c = hdr_c, orig_c, tr_c
        self.base_bg = base_bg
        self.max_entries = max_entries
        self.entries = []   # [(ts, header, original, translated)]
        self._resize_job = None
        self._bg_photo = None  # GC対策（参照保持）

        self.canvas = tk.Canvas(self, bg=base_bg, height=height,
                                 highlightthickness=0, bd=0)
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vsb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<MouseWheel>", self._on_wheel_win)
        self.canvas.bind("<Button-4>", lambda e: self.canvas.yview_scroll(-2, "units"))
        self.canvas.bind("<Button-5>", lambda e: self.canvas.yview_scroll(2, "units"))

        self._font_h = ("Segoe UI", 9)
        self._font_o = ("Segoe UI", 12)
        self._font_t = ("Segoe UI", 13, "bold")

    def _on_wheel_win(self, evt):
        self.canvas.yview_scroll(int(-evt.delta / 40), "units")

    def _on_resize(self, _evt=None):
        if self._resize_job:
            try: self.after_cancel(self._resize_job)
            except Exception: pass
        self._resize_job = self.after(120, self._rebuild)

    def append(self, header, original, translated):
        ts = datetime.now().strftime("%H:%M")
        self.entries.append((ts, header, original, translated))
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]
        self._rebuild()

    def clear(self):
        self.entries = []
        self._rebuild()

    def refresh_bg(self):
        """背景画像の設定が変わった時に再描画する"""
        self._rebuild()

    def _wrap(self, text, fnt, max_w):
        f = tkfont.Font(font=fnt)
        if f.measure(text) <= max_w:
            return [text]
        words = text.split(" ")
        lines, cur = [], ""
        for w_ in words:
            trial = (cur + " " + w_) if cur else w_
            if f.measure(trial) <= max_w or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = w_
        if cur:
            lines.append(cur)
        return lines or [""]

    def _rebuild(self):
        try:
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
        except Exception:
            return
        if cw < 10:
            return
        pad = 8
        max_w = max(40, cw - pad * 2)
        fh = tkfont.Font(font=self._font_h)
        fo = tkfont.Font(font=self._font_o)
        ft = tkfont.Font(font=self._font_t)

        layout = []
        y = 6
        for ts, header, original, translated in self.entries:
            for ln in self._wrap(f"[{ts}] {header}", self._font_h, max_w):
                layout.append((y, ln, self._font_h, self.hdr_c)); y += fh.metrics("linespace") + 2
            for ln in self._wrap(f"  {original}", self._font_o, max_w):
                layout.append((y, ln, self._font_o, self.orig_c)); y += fo.metrics("linespace") + 2
            if translated:
                for ln in self._wrap(f"  \u2192 {translated}", self._font_t, max_w):
                    layout.append((y, ln, self._font_t, self.tr_c)); y += ft.metrics("linespace") + 2
            y += 10
        total_h = max(y + 6, ch)

        bg_result = None
        try:
            bg_result = self.app._make_scroll_bg(cw, total_h)
        except Exception as e:
            write_log(f"ボックス背景生成エラー: {e}")

        self.canvas.delete("all")
        if bg_result is not None:
            bgphoto, pair_h = bg_result
            self._bg_photo = bgphoto
            # 同じタイル画像をCanvas上で縦方向に繰り返し配置してtotal_hを覆う
            # （生成コストはタイル1組分のみで一定、会話の長さに影響されない）
            yy = 0
            while yy < total_h:
                self.canvas.create_image(0, yy, anchor="nw", image=bgphoto)
                yy += pair_h
        else:
            self._bg_photo = None
        for (yy, ln, fnt, color) in layout:
            self.canvas.create_text(pad, yy, anchor="nw", text=ln, font=fnt, fill=color)

        self.canvas.config(scrollregion=(0, 0, cw, total_h))
        self.canvas.yview_moveto(1.0)


# ===== Canvas描画ベースの軽量ウィジェット =====
# 背景画像を「隙間」ではなく画面のほぼ全域に本当に描画するため、
# 単色背景を塗るtk.Label/tk.Button/tk.Frameの代わりに、
# 背景画像が合成済みのCanvas上に直接テキストやボタンを描画する。
# 既存コードの self.xxx.config(text=, fg=, bg=, state=) 呼び出しをそのまま
# 使えるよう、tk.Label/tk.Buttonに近い最小限のAPIを持たせている。

class CanvasLabel:
    """canvas.create_textの薄いラッパー。tk.Labelの.config(text=, fg=)相当。"""
    def __init__(self, canvas, x, y, text="", fill="#e0e0ff",
                 font=("Segoe UI", 10), anchor="nw", width=None, justify="left"):
        self.canvas = canvas
        kw = {"anchor": anchor, "fill": fill, "font": font, "justify": justify}
        if width:
            kw["width"] = width
        self.id = canvas.create_text(x, y, text=text, **kw)

    def config(self, **kw):
        m = {}
        if "text" in kw: m["text"] = kw["text"]
        if "fg" in kw: m["fill"] = kw["fg"]
        if "font" in kw: m["font"] = kw["font"]
        if m:
            self.canvas.itemconfig(self.id, **m)

    def coords(self, x, y):
        self.canvas.coords(self.id, x, y)


class CanvasSwatch:
    """色見本用の小さな矩形。tk.Labelのbg=でのスウォッチ表示の代わり。"""
    def __init__(self, canvas, x, y, w, h, bg="#888888", text="", fg="#111122",
                 font=("Segoe UI", 9)):
        self.canvas = canvas
        self.rect = canvas.create_rectangle(x, y, x + w, y + h, fill=bg, outline="")
        self.text_id = None
        if text:
            self.text_id = canvas.create_text(x + w / 2, y + h / 2, text=text,
                                               fill=fg, font=font)

    def config(self, **kw):
        if "bg" in kw:
            self.canvas.itemconfig(self.rect, fill=kw["bg"])
        if "fg" in kw and self.text_id:
            self.canvas.itemconfig(self.text_id, fill=kw["fg"])


class CanvasButton:
    """矩形+テキストで描く簡易ボタン。tk.Buttonの
    .config(state=, text=, bg=, fg=) 相当のAPIを持つ。"""
    def __init__(self, canvas, x, y, w, h, text, command=None,
                 bg="#2b2f5c", fg="#e0e0ff", hover_bg=None,
                 font=("Segoe UI", 10, "bold"),
                 disabled_bg="#22232f", disabled_fg="#55566a", state="normal"):
        self.canvas = canvas
        self.command = command
        self.bg = bg
        self.fg = fg
        self.hover_bg = hover_bg or bg
        self.disabled_bg = disabled_bg
        self.disabled_fg = disabled_fg
        self._state = state
        self.rect = canvas.create_rectangle(x, y, x + w, y + h, outline="", width=0)
        self.label = canvas.create_text(x + w / 2, y + h / 2, text=text,
                                        font=font)
        for item in (self.rect, self.label):
            canvas.tag_bind(item, "<Button-1>", self._on_click)
            canvas.tag_bind(item, "<Enter>", self._on_enter)
            canvas.tag_bind(item, "<Leave>", self._on_leave)
        self._apply_visual()

    def _apply_visual(self, hover=False):
        if self._state == "disabled":
            self.canvas.itemconfig(self.rect, fill=self.disabled_bg)
            self.canvas.itemconfig(self.label, fill=self.disabled_fg)
        else:
            self.canvas.itemconfig(self.rect, fill=self.hover_bg if hover else self.bg)
            self.canvas.itemconfig(self.label, fill=self.fg)

    def _on_click(self, _evt):
        if self._state != "disabled" and self.command:
            self.command()

    def _on_enter(self, _evt):
        if self._state != "disabled":
            self._apply_visual(hover=True)
            self.canvas.config(cursor="hand2")

    def _on_leave(self, _evt):
        self._apply_visual(hover=False)
        self.canvas.config(cursor="")

    def config(self, **kw):
        if "state" in kw:
            self._state = kw["state"]
        if "text" in kw:
            self.canvas.itemconfig(self.label, text=kw["text"])
        if "bg" in kw:
            self.bg = kw["bg"]
        if "fg" in kw:
            self.fg = kw["fg"]
        self._apply_visual()

    def move(self, x, y, w, h):
        self.canvas.coords(self.rect, x, y, x + w, y + h)
        self.canvas.coords(self.label, x + w / 2, y + h / 2)


class _YCursor:
    """設定タブの行を上から積み上げていくための単純な縦位置カウンター。"""
    def __init__(self, y=16):
        self.y = y

    def advance(self, dy):
        self.y += dy


class App:
    def __init__(self, root):
        self.root = root
        self.root.geometry("1180x860")
        self.root.minsize(940, 700)
        self.root.configure(bg="#12131f")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.cfg = load_cfg()

        # UI言語の決定: 未設定なら選択ダイアログを表示
        if not self.cfg.get("ui_lang"):
            self.cfg["ui_lang"] = self._choose_ui_lang()
            save_cfg(self.cfg)
        self.lang = self.cfg["ui_lang"]

        self.root.title("ぶいとら！")
        self.whisper_model       = None   # マイク（自分の声）用
        self.whisper_model_other  = None   # ループバック（相手の声）用
        self.whisper_loading = False
        self.osc = None
        self.my_rec = None
        self.other_rec = None
        self.running = False
        self.compute_device_actual = "cpu"
        self.use_fp16 = False
        self._autosave_job = None

        # UIカスタマイズ（アクセントカラー・背景装飾画像）
        self.accent = self.cfg.get("accent_color") or "#8b7cf6"
        self.other_color = self.cfg.get("other_box_color") or "#8888ff"
        self.my_color = self.cfg.get("my_box_color") or "#ff8888"
        # 背景画像を敷いている各Canvas -> 使用中PhotoImageのリスト（GC対策）
        self._bg_tile_photos = {}
        # 追加でカスタマイズ可能なテーマ項目（ボタン/タブ/ログ文字色・フォント）
        self.btn_bg_color   = self.cfg.get("btn_bg_color")   or "#2b2f5c"
        self.btn_fg_color   = self.cfg.get("btn_fg_color")   or "#e0e0ff"
        self.tab_bg_color   = self.cfg.get("tab_bg_color")   or "#1b1e30"
        self.panel_bg_color = self.cfg.get("panel_bg_color") or "#12131f"
        self.log_fg_color   = self.cfg.get("log_fg_color")   or "#666688"
        self.ui_font_family = self.cfg.get("ui_font_family") or "Segoe UI"

        self._build_ui()
        self._init_osc()
        key = self.cfg.get("deepl_api_key", "")
        if key:
            self.log(t("log_started_key", self.lang, tail=key[-4:]), "ok")
        else:
            self.log(t("log_started_nokey", self.lang), "warn")

    def _choose_ui_lang(self):
        """起動時言語選択ダイアログ。選択されるまでブロック。"""
        result = {"lang": "EN"}
        dlg = tk.Toplevel(self.root)
        dlg.title("Language / 言語")
        dlg.configure(bg="#12131f")
        dlg.resizable(False, False)
        dlg.grab_set()

        self.root.withdraw()
        dlg.update_idletasks()
        w, h = 340, 420
        sw = dlg.winfo_screenwidth()
        sh = dlg.winfo_screenheight()
        dlg.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

        tk.Label(dlg, text="ぶいとら！",
                 font=("Meiryo UI", 20, "bold"),
                 bg="#12131f", fg="#ffffff").pack(pady=(20, 0))
        tk.Label(dlg, text="VRChat 音声翻訳",
                 font=("Segoe UI", 9),
                 bg="#12131f", fg="#8b7cf6").pack(pady=(2, 4))
        tk.Label(dlg, text="Select UI language / 言語を選択",
                 font=("Segoe UI", 10),
                 bg="#12131f", fg="#8888aa").pack(pady=(0, 16))

        btn_frame = tk.Frame(dlg, bg="#12131f")
        btn_frame.pack(fill="both", expand=True, padx=24)

        def pick(code):
            result["lang"] = code
            dlg.destroy()
            self.root.deiconify()

        for code, label in UI_LANG_OPTIONS:
            tk.Button(btn_frame, text=label,
                      font=("Segoe UI", 11),
                      bg="#1b1e30", fg="#e0e0ff",
                      activebackground="#2b2f5c",
                      relief="flat", pady=6, cursor="hand2",
                      command=lambda c=code: pick(c)
                      ).pack(fill="x", pady=3)

        dlg.protocol("WM_DELETE_WINDOW", lambda: pick("EN"))
        dlg.wait_window()
        return result["lang"]

    # ── OSC ──
    def _init_osc(self):
        try:
            self.osc = udp_client.SimpleUDPClient(
                self.cfg["vrc_ip"], self.cfg["vrc_port"]
            )
        except Exception as e:
            self.log(f"OSC init error: {e}", "error")

    # ── 背景装飾画像 ──
    def _make_bg_tile(self, w, opacity):
        """幅wの繰り返しタイル画像（通常タイル＋上下反転タイルの2枚組）を
        1組だけ生成して返す (photo, tile_h)。呼び出し側がこれを縦方向に
        繰り返し配置して任意の高さを覆う。

        タイル1組だけ生成して使い回すことで、生成コストを対象領域の
        高さによらず一定に保つ（会話が長くなっても/ウィンドウが大きくても
        処理が重くならない）。"""
        if not _PIL_OK or not getattr(self, "_bg_src_img", None):
            return None
        try:
            w = max(int(w), 10)
            src = self._bg_src_img
            sw, sh = src.size
            tile_h = max(1, int(w * sh / sw))
            tile = src.resize((w, tile_h), Image.LANCZOS)
            tile_flip = tile.transpose(Image.FLIP_TOP_BOTTOM)
            pair = Image.new("RGB", (w, tile_h * 2))
            pair.paste(tile, (0, 0))
            pair.paste(tile_flip, (0, tile_h))
            opacity = max(0.05, min(0.95, float(opacity)))
            overlay = Image.new("RGB", pair.size, (0x08, 0x09, 0x10))
            blended = Image.blend(overlay, pair, opacity)
            return ImageTk.PhotoImage(blended), tile_h
        except Exception as e:
            write_log(f"背景タイル生成エラー: {e}")
            return None

    def _make_scroll_bg(self, w, h):
        """PhotoLogBox（会話ボックス）用の背景タイル。濃さは box_tint_opacity。"""
        return self._make_bg_tile(w, self.cfg.get("box_tint_opacity", 0.42))

    def _paint_canvas_bg(self, canvas, w, h):
        """任意のCanvasの(0,0)-(w,h)全体に背景画像タイルを敷き詰める。
        ボタンや設定パネルもCanvas上に直接描画しているため、隙間だけでなく
        画面のほぼ全域に本物の写真ピクセルが透けて見える。
        未設定/Pillow未導入の場合はCanvas自体の単色背景のまま。"""
        canvas.delete("bgtile")
        self._bg_tile_photos.pop(canvas, None)
        if not _PIL_OK or not getattr(self, "_bg_src_img", None):
            return
        result = self._make_bg_tile(w, self.cfg.get("bg_image_opacity", 0.32))
        if result is None:
            return
        photo, tile_h = result
        self._bg_tile_photos[canvas] = photo  # GC対策（参照保持）
        y = 0
        while y < h:
            canvas.create_image(0, y, anchor="nw", image=photo, tags="bgtile")
            y += tile_h
        canvas.tag_lower("bgtile")

    def _apply_bg_image(self):
        """設定された背景画像を読み込み、アプリ全体のCanvas
        （タイトルバー・タブバー・翻訳画面・設定画面）と会話ボックスに反映する。
        未設定 or Pillow未導入の場合は単色テーマのまま。"""
        path = self.cfg.get("bg_image_path")
        if not path or not os.path.exists(path):
            self._bg_src_img = None
        elif not _PIL_OK:
            self.log("背景画像を使うには Pillow が必要です（pip install Pillow）", "warn")
            self._bg_src_img = None
        else:
            try:
                self._bg_src_img = Image.open(path).convert("RGB")
            except Exception as e:
                write_log(f"背景画像読み込みエラー: {e}")
                self.log(f"背景画像の読み込みに失敗しました: {e}", "warn")
                self._bg_src_img = None
        self._repaint_all_bg()

    def _repaint_all_bg(self):
        self.root.update_idletasks()
        for canvas in (getattr(self, "title_canvas", None),
                       getattr(self, "tabbar_canvas", None),
                       getattr(self, "main_canvas", None),
                       getattr(self, "cfg_canvas", None)):
            if canvas is None:
                continue
            w = max(canvas.winfo_width(), 10)
            h = max(getattr(canvas, "bg_height", 0), canvas.winfo_height(), 10)
            self._paint_canvas_bg(canvas, w, h)
        self._refresh_log_boxes()

    def _refresh_log_boxes(self):
        for box in (getattr(self, "other_box", None), getattr(self, "my_box", None)):
            if box is not None:
                try: box.refresh_bg()
                except Exception: pass

    def _on_root_resize(self, _evt=None):
        if getattr(self, "_bg_resize_job", None):
            try:
                self.root.after_cancel(self._bg_resize_job)
            except Exception:
                pass
        def _do():
            self._relayout_main()
            self._apply_bg_image()
        self._bg_resize_job = self.root.after(250, _do)

    # ── UI構築（Canvas描画ベース。ボタンや設定パネルも含め背景画像が
    # 隙間だけでなく画面のほぼ全域に本当に透けて見えるようにしている）──
    def _build_ui(self):
        L = self.lang
        self.root.bind("<Configure>", self._on_root_resize)

        # ── タイトルバー ──
        tc = tk.Canvas(self.root, height=54, bg="#09090f", highlightthickness=0)
        tc.pack(fill="x")
        tc.bg_height = 54
        self.title_canvas = tc

        tc.create_rectangle(0, 0, 4, 54, fill=self.accent, outline="")
        tc.create_text(20, 20, text="ぶいとら！", anchor="w",
                       font=("Meiryo UI", 18, "bold"), fill="#ffffff")
        tc.create_text(150, 15, text="VRChat", anchor="w",
                       font=("Segoe UI", 8), fill=self.accent)
        tc.create_text(150, 30, text="音声翻訳", anchor="w",
                       font=("Segoe UI", 8), fill="#4ecca3")

        self.dot = CanvasLabel(tc, 0, 27, text="◉", fill="#4a4a6a",
                               font=("Segoe UI", 11), anchor="e")
        self.stat_lbl = CanvasLabel(tc, 0, 27, text=t("status_stopped", L),
                                    fill="#4a4a6a", font=("Segoe UI", 9), anchor="e")

        def _position_title_right(_evt=None):
            w = tc.winfo_width()
            tc.coords(self.dot.id, w - 16, 27)
            tc.coords(self.stat_lbl.id, w - 30, 27)
        tc.bind("<Configure>", _position_title_right)

        # セパレーター
        tk.Frame(self.root, bg=self.accent, height=2).pack(fill="x")

        # ── タブバー ──
        tb = tk.Canvas(self.root, height=36, bg="#0c0d16", highlightthickness=0)
        tb.pack(fill="x")
        tb.bg_height = 36
        self.tabbar_canvas = tb

        self._tab_buttons = {}
        tx = 8
        for key, label in (("main", t("tab_main", L)), ("settings", t("tab_settings", L))):
            tw = 110
            btn = CanvasButton(tb, tx, 4, tw, 28, label.strip(),
                               command=lambda k=key: self._select_tab(k),
                               bg=self.tab_bg_color, fg="#aaaacc", hover_bg="#2b2f5c",
                               font=("Segoe UI", 10))
            self._tab_buttons[key] = btn
            tx += tw + 4

        # ── コンテンツ領域（タブごとに1枚のFrameを重ねてtkraiseで切り替え）──
        content = tk.Frame(self.root, bg=self.panel_bg_color)
        content.pack(fill="both", expand=True)

        main_tab = tk.Frame(content, bg=self.panel_bg_color)
        cfg_tab = tk.Frame(content, bg=self.panel_bg_color)
        for f in (main_tab, cfg_tab):
            f.place(x=0, y=0, relwidth=1, relheight=1)
        self.main_tab = main_tab
        self.cfg_tab = cfg_tab

        self._build_main(main_tab)
        self._build_settings(cfg_tab)

        self._select_tab("main")

        # タブが構築され実サイズが確定してから背景画像を敷く
        self.root.after(50, self._apply_bg_image)

    def _select_tab(self, key):
        self._active_tab = key
        for k, btn in self._tab_buttons.items():
            if k == key:
                btn.config(bg="#2b2f5c", fg=self.accent)
            else:
                btn.config(bg=self.tab_bg_color, fg="#aaaacc")
        (self.main_tab if key == "main" else self.cfg_tab).tkraise()

    def _build_main(self, p):
        L = self.lang
        c = tk.Canvas(p, bg=self.panel_bg_color, highlightthickness=0)
        c.pack(fill="both", expand=True)
        self.main_canvas = c

        self._hdr_other = c.create_text(0, 0, anchor="nw",
            text=t("lbl_other_box", L), fill=self.other_color,
            font=("Segoe UI", 10, "bold"))
        self.other_box = PhotoLogBox(
            c, app=self, hdr_c="#445566", orig_c="#ccddee", tr_c="#88ffcc",
            base_bg="#0a0b13", height=200)
        self._win_other = c.create_window(0, 0, window=self.other_box, anchor="nw")
        self.other_interim_lbl = CanvasLabel(c, 0, 0, text="", fill="#6f7a99",
                                             font=("Segoe UI", 10, "italic"))

        self._hdr_my = c.create_text(0, 0, anchor="nw",
            text=t("lbl_my_box", L), fill=self.my_color,
            font=("Segoe UI", 10, "bold"))
        self.my_box = PhotoLogBox(
            c, app=self, hdr_c="#664444", orig_c="#ffddaa", tr_c="#ffaa44",
            base_bg="#0a0b13", height=160)
        self._win_my = c.create_window(0, 0, window=self.my_box, anchor="nw")
        self.my_interim_lbl = CanvasLabel(c, 0, 0, text="", fill="#6f7a99",
                                          font=("Segoe UI", 10, "italic"))

        self._hdr_log = c.create_text(0, 0, anchor="nw",
            text=t("lbl_log", L), fill="#8888aa", font=("Segoe UI", 10, "bold"))
        self.log_box = scrolledtext.ScrolledText(
            c, bg="#0a0a10", fg=self.log_fg_color,
            font=("Consolas", 9), wrap="word", bd=0, state="disabled")
        self._win_log = c.create_window(0, 0, window=self.log_box, anchor="nw")

        self.btn_start = CanvasButton(
            c, 0, 0, 120, 40, t("btn_start", L), command=self.start,
            bg="#1a6b3c", fg="white", hover_bg="#25a05a", font=("Segoe UI", 12, "bold"))
        self.btn_stop = CanvasButton(
            c, 0, 0, 110, 40, t("btn_stop", L), command=self.stop,
            bg="#6b1a1a", fg="white", hover_bg="#a02525",
            font=("Segoe UI", 12, "bold"), state="disabled")
        self._btn_clear = CanvasButton(
            c, 0, 0, 90, 36, t("btn_clear", L), command=self.clear,
            bg=self.btn_bg_color, fg=self.btn_fg_color, hover_bg="#3a3d6a",
            font=("Segoe UI", 10))
        self.model_lbl = CanvasLabel(c, 0, 0, text=t("whisper_unloaded", L),
                                     fill="#888", font=("Segoe UI", 9), anchor="e")

        c.bind("<Configure>", self._relayout_main)
        self.root.after(30, self._relayout_main)

    def _relayout_main(self, _evt=None):
        """main_canvas上の各要素の位置・サイズを現在のウィンドウサイズに
        合わせて再計算する。背景タイルの再合成自体は行わない（軽量・
        リサイズ中も滑らかに動くようにするため）。実際の再合成は
        _on_root_resize経由でデバウンスされた_apply_bg_imageが行う。"""
        c = getattr(self, "main_canvas", None)
        if c is None:
            return
        W = max(c.winfo_width(), 300)
        H = max(c.winfo_height(), 200)
        pad = 10
        content_w = max(200, W - pad * 2)

        hdr_h, interim_h, log_hdr_h, log_h, btn_h, gap = 22, 18, 20, 64, 40, 6
        fixed = (hdr_h + interim_h) * 2 + log_hdr_h + log_h + btn_h + pad * 2 + gap * 5
        remaining = max(160, H - fixed)
        other_h = max(70, int(remaining * 0.58))
        my_h = max(60, remaining - other_h)

        y = pad
        c.coords(self._hdr_other, pad, y); y += hdr_h
        c.coords(self._win_other, pad, y)
        c.itemconfig(self._win_other, width=content_w, height=other_h)
        y += other_h + 2
        self.other_interim_lbl.coords(pad + 4, y)
        y += interim_h + gap

        c.coords(self._hdr_my, pad, y); y += hdr_h
        c.coords(self._win_my, pad, y)
        c.itemconfig(self._win_my, width=content_w, height=my_h)
        y += my_h + 2
        self.my_interim_lbl.coords(pad + 4, y)
        y += interim_h + gap

        c.coords(self._hdr_log, pad, y); y += log_hdr_h
        c.coords(self._win_log, pad, y)
        c.itemconfig(self._win_log, width=content_w, height=log_h)
        y += log_h + gap

        self.btn_start.move(pad, y, 120, btn_h)
        self.btn_stop.move(pad + 124, y, 110, btn_h)
        self._btn_clear.move(pad + 238, y, 90, btn_h - 4)
        self.model_lbl.coords(W - pad, y + btn_h / 2)

        c.configure(scrollregion=(0, 0, W, y + btn_h + pad))
        c.bg_height = y + btn_h + pad

    def _build_settings(self, p):
        L = self.lang
        c = tk.Canvas(p, bg=self.panel_bg_color, highlightthickness=0)
        sb = ttk.Scrollbar(p, orient="vertical", command=c.yview)
        c.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        c.pack(side="left", fill="both", expand=True)
        self.cfg_canvas = c

        def _on_wheel(evt):
            c.yview_scroll(int(-evt.delta / 40), "units")
        c.bind("<MouseWheel>", _on_wheel)
        c.bind("<Button-4>", lambda e: c.yview_scroll(-2, "units"))
        c.bind("<Button-5>", lambda e: c.yview_scroll(2, "units"))

        CONTENT_W = 880
        LABEL_W = 230
        VAL_X = CONTENT_W - 30
        FONT = self.ui_font_family
        Y = _YCursor(16)

        def sec(txt):
            Y.advance(14)
            c.create_rectangle(16, Y.y, CONTENT_W - 16, Y.y + 26,
                               fill="#2b2f5c", outline="")
            c.create_text(24, Y.y + 13, text=txt, fill="#8888ff",
                          font=(FONT, 10, "bold"), anchor="w")
            Y.advance(26 + 8)

        def note(txt):
            lines = txt.count("\n") + 1
            c.create_text(24, Y.y, text=txt, fill="#555577",
                          font=(FONT, 9), anchor="nw",
                          width=CONTENT_W - 48, justify="left")
            Y.advance(14 * lines + 10)

        def row(label, var, show=""):
            c.create_text(20, Y.y + 11, text=label, fill="#aaaacc",
                          font=(FONT, 10), anchor="w", width=LABEL_W)
            e = tk.Entry(c, textvariable=var, show=show, width=36,
                        bg="#1b1e30", fg="#e0e0ff", font=(FONT, 10),
                        insertbackground="white", relief="flat",
                        highlightthickness=1, highlightbackground="#34375c",
                        highlightcolor="#6666ff")
            c.create_window(20 + LABEL_W, Y.y, window=e, anchor="nw")
            Y.advance(32)

        def combo(label, var, vals):
            c.create_text(20, Y.y + 11, text=label, fill="#aaaacc",
                          font=(FONT, 10), anchor="w", width=LABEL_W)
            cb = ttk.Combobox(c, textvariable=var, values=vals,
                              width=28, state="readonly")
            c.create_window(20 + LABEL_W, Y.y, window=cb, anchor="nw")
            Y.advance(32)

        def slider_row(label, var, frm, to, res, color, fmt):
            c.create_text(20, Y.y + 11, text=label, fill="#aaaacc",
                          font=(FONT, 10), anchor="w", width=LABEL_W)
            val_lbl = CanvasLabel(c, VAL_X, Y.y + 11, text=fmt(var.get()),
                                  fill=color, font=(FONT, 10, "bold"), anchor="e")
            def _upd(v, _lbl=val_lbl, _fmt=fmt):
                _lbl.config(text=_fmt(float(v)))
            sc = tk.Scale(c, variable=var, from_=frm, to=to, resolution=res,
                         orient="horizontal", length=200, bg=self.panel_bg_color,
                         fg=color, troughcolor="#232540", highlightthickness=0,
                         showvalue=False, command=_upd)
            c.create_window(20 + LABEL_W, Y.y, window=sc, anchor="nw")
            Y.advance(32)
            return val_lbl

        def check_row(text, var):
            cb = tk.Checkbutton(c, text=text, variable=var,
                                bg=self.panel_bg_color, fg="#e0e0ff",
                                selectcolor="#1b1e30",
                                activebackground=self.panel_bg_color,
                                activeforeground="#aaaaff", font=(FONT, 10))
            c.create_window(20, Y.y, window=cb, anchor="nw")
            Y.advance(28)

        def color_row(label, var, picker_title):
            c.create_text(20, Y.y + 11, text=label, fill="#aaaacc",
                          font=(FONT, 10), anchor="w", width=LABEL_W)
            sw = CanvasSwatch(c, 20 + LABEL_W, Y.y, 30, 22, bg=var.get())
            def _pick():
                col = colorchooser.askcolor(color=var.get(), title=picker_title)
                if col and col[1]:
                    var.set(col[1])
                    sw.config(bg=col[1])
            CanvasButton(c, 20 + LABEL_W + 40, Y.y, 96, 22, "色を選択...",
                        command=_pick, bg=self.btn_bg_color, fg=self.btn_fg_color,
                        font=(FONT, 9))
            Y.advance(32)
            return sw

        # 翻訳エンジン選択
        sec("🔀 翻訳エンジン / Translation Engine")
        self.v_engine = tk.StringVar(value=self.cfg.get("translate_engine", "deepl"))
        combo("エンジン / Engine", self.v_engine, ["deepl", "gemini", "claude", "openai"])
        note("DeepL: 高精度/月50万字無料  |  Gemini: 無料枠あり/自然な口語\nClaude: 最も自然な会話翻訳  |  OpenAI: GPT-4o-mini/バランス型")

        # DeepL
        sec(t("sec_deepl", L))
        self.v_deepl = tk.StringVar(value=self.cfg.get("deepl_api_key", ""))
        row(t("lbl_apikey", L), self.v_deepl, show="*")
        note(t("note_deepl", L))

        # Gemini
        sec("🤖 Gemini API")
        self.v_gemini = tk.StringVar(value=self.cfg.get("gemini_api_key", ""))
        row("Gemini API Key", self.v_gemini, show="*")
        note("※ https://aistudio.google.com/app/apikey （無料枠あり）")

        # Claude (Anthropic)
        sec("🧠 Claude API（Anthropic）")
        self.v_claude = tk.StringVar(value=self.cfg.get("claude_api_key", ""))
        row("Claude API Key", self.v_claude, show="*")
        note("※ https://console.anthropic.com  |  Haiku使用（最速・低コスト）\nVRChat口語に最適化済み・会話文脈を保持して自然に翻訳")

        # OpenAI
        sec("💬 OpenAI API（GPT-4o-mini）")
        self.v_openai = tk.StringVar(value=self.cfg.get("openai_api_key", ""))
        row("OpenAI API Key", self.v_openai, show="*")
        note("※ https://platform.openai.com/api-keys  |  GPT-4o-mini使用")

        # Whisper
        sec(t("sec_whisper", L))
        self.v_model = tk.StringVar(value=self.cfg.get("whisper_model", "small"))
        combo(t("lbl_model", L), self.v_model,
              ["tiny", "base", "small", "medium"])
        note(t("note_model", L))

        # 相手の声用モデル
        self.v_model_other = tk.StringVar(
            value=self.cfg.get("loopback_whisper_model", "base"))
        combo("相手の声 Whisperモデル", self.v_model_other,
              ["tiny", "base", "small", "medium"])
        note("自分より小さいモデル推奨。同じモデルにすると自分/相手の認識が排他ロックで順番待ちになり遅くなります\nmediumを2つ使うとRAM不足で激遅になります")

        # GPU(CUDA)処理設定
        sec("⚡ 処理デバイス / Compute Device (GPU)")
        gpu_ok, gpu_name = detect_gpu()
        self.v_device = tk.StringVar(value=self.cfg.get("compute_device", "auto"))
        combo("処理デバイス / Device", self.v_device, ["auto", "cuda", "cpu"])
        if gpu_ok:
            note(f"✓ GPU検出: {gpu_name}\nauto/cuda選択でGPU処理を使用し高速化されます（fp16推論）")
        else:
            note("GPU(CUDA)が見つかりません。CUDA対応PyTorchを導入するとGPU処理が有効になります\n（未検出の場合は自動的にCPUで動作します）")

        # ===== 背景・UIカスタマイズ =====
        sec("🎨 背景・UIカスタマイズ / Background & UI Customization")

        self.v_bgpath = tk.StringVar(value=self.cfg.get("bg_image_path") or "")
        c.create_text(20, Y.y + 11, text="背景画像 / Background image",
                      fill="#aaaacc", font=(FONT, 10), anchor="w", width=LABEL_W)
        self.lbl_bgpath = CanvasSwatch(
            c, 20 + LABEL_W, Y.y, 160, 22, bg="#1b1e30",
            text=(os.path.basename(self.v_bgpath.get()) if self.v_bgpath.get() else "未設定"),
            fg="#e0e0ff", font=(FONT, 9))

        def _pick_bg_image():
            f = filedialog.askopenfilename(
                title="背景画像を選択",
                filetypes=[("画像ファイル", "*.png *.jpg *.jpeg *.bmp *.gif *.webp"), ("すべて", "*.*")])
            if not f:
                return
            self.v_bgpath.set(f)
            self.lbl_bgpath.config(text=os.path.basename(f))
            self.cfg["bg_image_path"] = f
            self._apply_bg_image()

        def _clear_bg_image():
            self.v_bgpath.set("")
            self.lbl_bgpath.config(text="未設定")
            self.cfg["bg_image_path"] = None
            self._apply_bg_image()

        CanvasButton(c, 20 + LABEL_W + 168, Y.y, 76, 22, "参照...",
                    command=_pick_bg_image, bg=self.btn_bg_color, fg=self.btn_fg_color,
                    font=(FONT, 9))
        CanvasButton(c, 20 + LABEL_W + 250, Y.y, 76, 22, "クリア",
                    command=_clear_bg_image, bg="#3a2030", fg="#ffbbcc", font=(FONT, 9))
        Y.advance(32)

        self.v_bgopacity = tk.DoubleVar(value=self.cfg.get("bg_image_opacity", 0.32))
        self.lbl_bgopacity = slider_row(
            "背景の濃さ / Opacity", self.v_bgopacity, 0.05, 0.95, 0.01,
            "#ff8899", lambda v: f"{v:.2f}")

        self.v_boxtint = tk.DoubleVar(value=self.cfg.get("box_tint_opacity", 0.42))
        self.lbl_boxtint = slider_row(
            "会話ボックスの透過率 / Box tint", self.v_boxtint, 0.0, 1.0, 0.01,
            "#88ddaa", lambda v: f"{v:.2f}")

        def _on_bgop_write(*_a):
            self.cfg["bg_image_opacity"] = float(self.v_bgopacity.get())
            if self.cfg.get("bg_image_path"):
                self._on_root_resize()  # 既存のデバウンス機構で背景を再合成
        self.v_bgopacity.trace_add("write", _on_bgop_write)

        def _on_boxtint_write(*_a):
            self.cfg["box_tint_opacity"] = float(self.v_boxtint.get())
            if self.cfg.get("bg_image_path"):
                self._refresh_log_boxes()
        self.v_boxtint.trace_add("write", _on_boxtint_write)

        self.v_accent = tk.StringVar(value=self.cfg.get("accent_color", "#8b7cf6"))
        self.sw_accent = color_row("アクセントカラー / Accent color", self.v_accent,
                                    "アクセントカラーを選択")

        self.v_othercolor = tk.StringVar(value=self.cfg.get("other_box_color", "#8888ff"))
        self.v_mycolor = tk.StringVar(value=self.cfg.get("my_box_color", "#ff8888"))
        c.create_text(20, Y.y + 11, text="パネル見出し色 / Panel colors",
                      fill="#aaaacc", font=(FONT, 10), anchor="w", width=LABEL_W)
        self.sw_other = CanvasSwatch(c, 20 + LABEL_W, Y.y, 40, 22,
                                     bg=self.v_othercolor.get(), text="相手", fg="#111122")
        def _pick_other():
            col = colorchooser.askcolor(color=self.v_othercolor.get(), title="「相手の声」パネルの色")
            if col and col[1]:
                self.v_othercolor.set(col[1]); self.sw_other.config(bg=col[1])
        CanvasButton(c, 20 + LABEL_W + 48, Y.y, 60, 22, "変更", command=_pick_other,
                    bg=self.btn_bg_color, fg=self.btn_fg_color, font=(FONT, 9))
        self.sw_my = CanvasSwatch(c, 20 + LABEL_W + 116, Y.y, 40, 22,
                                  bg=self.v_mycolor.get(), text="自分", fg="#111122")
        def _pick_my():
            col = colorchooser.askcolor(color=self.v_mycolor.get(), title="「自分の声」パネルの色")
            if col and col[1]:
                self.v_mycolor.set(col[1]); self.sw_my.config(bg=col[1])
        CanvasButton(c, 20 + LABEL_W + 164, Y.y, 60, 22, "変更", command=_pick_my,
                    bg=self.btn_bg_color, fg=self.btn_fg_color, font=(FONT, 9))
        Y.advance(32)

        # 追加のカスタムカラー（ボタン・タブ・パネル基調色・ログ文字色）と
        # フォント選択。ここまでは元々「相手/自分パネルの見出し色」と
        # 「アクセントカラー」しか変更できなかったが、GUIのほぼ全要素の
        # 色とフォントを変更できるようにしている。
        self.v_btncolor = tk.StringVar(value=self.cfg.get("btn_bg_color", "#2b2f5c"))
        color_row("ボタンの色 / Button color", self.v_btncolor, "ボタンの色を選択")
        self.v_tabcolor = tk.StringVar(value=self.cfg.get("tab_bg_color", "#1b1e30"))
        color_row("タブの色 / Tab color", self.v_tabcolor, "タブの色を選択")
        self.v_panelcolor = tk.StringVar(value=self.cfg.get("panel_bg_color", "#12131f"))
        color_row("パネル基調色 / Panel base color", self.v_panelcolor, "パネル基調色を選択")
        self.v_logcolor = tk.StringVar(value=self.cfg.get("log_fg_color", "#666688"))
        color_row("ログ文字色 / Log text color", self.v_logcolor, "ログ文字色を選択")

        self.v_font = tk.StringVar(value=self.cfg.get("ui_font_family", "Segoe UI"))
        combo("フォント / Font", self.v_font,
              ["Segoe UI", "Meiryo UI", "Yu Gothic UI", "Consolas", "Arial"])

        note("お好きな画像を背景に敷いたり、ボタン・タブ・パネル・ログなどほぼ全ての配色とフォントを変更できます\n"
             "（既存の翻訳/GPU設定などには影響しません。色・フォントの変更は次回起動時に反映されます）\n"
             "※背景画像の表示にはPillow（pip install Pillow）が必要です。未導入の場合は自動的にスキップされます\n"
             "※「相手の声」「自分の声」ボックスは実際の写真をそのままキャンバスに描画し、その上に文字を重ねています\n"
             "  （単なる色の近似ではなく、ピクセル単位で写真が透けて見える表示方式です）\n"
             "※「会話ボックスの透過率」はそのボックス内の写真の濃さです。ドラッグ中すぐに反映されます")

        # リアルタイム翻訳設定
        sec("🔴 リアルタイム翻訳 / Real-time Translation")
        self.v_realtime = tk.BooleanVar(value=self.cfg.get("realtime_enabled", True))
        check_row("発話中も一定間隔で逐次翻訳する（強制送信ではなくリアルタイム表示）",
                  self.v_realtime)

        self.v_rtinterval = tk.DoubleVar(value=self.cfg.get("realtime_interval", 2.5))
        self.lbl_rtinterval = slider_row(
            "途中経過の更新間隔(秒)", self.v_rtinterval, 1.0, 6.0, 0.5,
            "#ff8899", lambda v: f"{v:.1f}s")
        note("話している最中もこの間隔ごとに途中経過を翻訳・表示/送信します（20秒などでの強制打ち切りは行いません）\n短くするほど反応は速くなりますが処理負荷が増えます。推奨: 2.0〜3.0秒")

        # 会話文脈のクロス参照（自分の声/相手の声を発話時刻でマージ）
        self.v_crossctx = tk.BooleanVar(value=self.cfg.get("cross_context_enabled", False))
        check_row("相手の声と自分の声をまとめて会話の文脈として翻訳に使う（AI翻訳エンジンのみ）",
                  self.v_crossctx)
        note("ONにすると、発話した時刻をもとに「相手の声」と「自分の声」の直近のやり取りを時系列にまとめてAIに渡し、\n"
             "代名詞や話の流れを踏まえた自然な翻訳にします。DeepLには効果がありません。\n"
             "⚠ 1回の翻訳ごとに送るテキスト量が増えるため、APIのトークン消費（＝料金）が増加します")

        # 言語
        sec(t("sec_lang", L))
        lang_vals = [f"{k} ({v})" for k, v in LANG_NAMES.items()]

        self.v_target = tk.StringVar(
            value=f"{self.cfg['target_lang']} ({LANG_NAMES.get(self.cfg['target_lang'], '')})")
        combo(t("lbl_target", L), self.v_target, lang_vals)
        note(t("note_target", L))

        other_from_key = self.cfg.get("other_lang_from", "AUTO")
        self.v_otherfrom = tk.StringVar(
            value=f"{other_from_key} ({LANG_NAMES.get(other_from_key, 'Auto')})")
        combo(t("lbl_otherfrom", L), self.v_otherfrom, lang_vals)
        note(t("note_otherfrom", L))

        self.v_myfrom = tk.StringVar(
            value=f"{self.cfg['my_lang_from']} ({LANG_NAMES.get(self.cfg['my_lang_from'], '')})")
        combo(t("lbl_myfrom", L), self.v_myfrom, lang_vals)

        # 翻訳先: 複数選択チェックボックス
        c.create_text(20, Y.y + 6, text=t("lbl_myto", L), fill="#aaaacc",
                      font=(FONT, 10), anchor="w", width=LABEL_W)
        Y.advance(24)

        _current_targets = set(self.cfg.get("my_lang_to_list") or [self.cfg.get("my_lang_to", "EN")])
        self._myto_vars = {}  # {lang_code: BooleanVar}
        langs_for_cb = [(k, v) for k, v in LANG_NAMES.items() if k != "AUTO"]
        col_w = (CONTENT_W - 80) // 3
        for idx, (code, name) in enumerate(langs_for_cb):
            var = tk.BooleanVar(value=(code in _current_targets))
            self._myto_vars[code] = var
            cbw = tk.Checkbutton(
                c, text=f"{code} ({name})", variable=var,
                bg=self.panel_bg_color, fg="#e0e0ff", selectcolor="#1b1e30",
                activebackground=self.panel_bg_color, activeforeground="#aaaaff",
                font=(FONT, 10))
            col, row_i = idx % 3, idx // 3
            c.create_window(40 + col * col_w, Y.y + row_i * 26, window=cbw, anchor="nw")
        Y.advance(((len(langs_for_cb) - 1) // 3 + 1) * 26 + 4)
        note("※ VRCチャットに「元テキスト\\n翻訳1\\n翻訳2...」の形式で送信（合計144文字まで）")

        # デバイス
        sec(t("sec_device", L))
        devs = self._list_devices()
        dev_default = t("dev_default", L)
        dev_vals = [dev_default] + [f"{i}: {n}" for i, n in devs]

        self.v_mydev = tk.StringVar(value=dev_default)
        combo(t("lbl_mymic", L), self.v_mydev, dev_vals)
        note(t("note_device", L))

        # OSC
        sec(t("sec_osc", L))
        self.v_ip = tk.StringVar(value=self.cfg.get("vrc_ip", "127.0.0.1"))
        self.v_port = tk.StringVar(value=str(self.cfg.get("vrc_port", 9000)))
        row(t("lbl_ip", L), self.v_ip)
        row(t("lbl_port", L), self.v_port)
        note(t("note_osc", L))

        # 感度
        sec(t("sec_sensitivity", L))
        self.v_thresh = tk.StringVar(
            value=str(self.cfg.get("silence_threshold", 500)))
        self.v_sdur = tk.StringVar(
            value=str(self.cfg.get("silence_duration", 1.5)))
        row(t("lbl_thresh", L), self.v_thresh)
        row(t("lbl_sdur", L), self.v_sdur)
        note(t("note_sensitivity", L))

        # ループバック（相手の声）専用しきい値
        self.v_lbthr = tk.IntVar(value=self.cfg.get("loopback_threshold", 80))
        self.lbl_lbthr = slider_row(
            "相手の声 検出感度", self.v_lbthr, 10, 500, 10,
            "#88ffcc", lambda v: str(int(v)))
        note("相手の声が認識されない場合は下げる（10〜80推奨）\nerror_log.txtの [ループバックRMS] を見て threshold より max が小さければ下げてください")

        # Whisper信頼度フィルタ
        sec("🎯 Whisper 信頼度フィルタ / Confidence Filter")

        self.v_logprob = tk.DoubleVar(value=self.cfg.get("logprob_threshold", -0.5))
        self.lbl_logprob = slider_row(
            "認識信頼度しきい値", self.v_logprob, -2.0, 0.0, 0.1,
            "#88ccff", lambda v: f"{v:.1f}")
        note("高い（0に近い）ほど厳しく棄却。低すぎると誤認識が増える\n推奨: -0.5  |  より厳しく: -0.3  |  緩める: -0.8")

        self.v_nsp = tk.DoubleVar(value=self.cfg.get("no_speech_threshold", 0.6))
        self.lbl_nsp = slider_row(
            "無音判定しきい値", self.v_nsp, 0.3, 0.95, 0.05,
            "#88ccff", lambda v: f"{v:.2f}")
        note("高いほど積極的に無音判定。上げると幻覚テキスト（ご視聴ありがとう等）を抑制\n推奨: 0.60  |  より厳しく: 0.75  |  緩める: 0.40")

        # UI言語
        sec(t("sec_uilang", L))
        ui_lang_vals = [f"{code} ({label})" for code, label in UI_LANG_OPTIONS]
        cur_label = next((label for code, label in UI_LANG_OPTIONS if code == L), L)
        self.v_uilang = tk.StringVar(value=f"{L} ({cur_label})")
        combo(t("lbl_uilang", L), self.v_uilang, ui_lang_vals)
        note(t("note_uilang", L))

        Y.advance(10)
        CanvasButton(c, CONTENT_W / 2 - 90, Y.y, 180, 40, t("btn_save", L),
                    command=self._save, bg="#1a5080", fg="white", hover_bg="#2277bb",
                    font=(FONT, 11, "bold"))
        Y.advance(40 + 16)
        note("※ 設定は変更するたびに自動保存されます / Settings are auto-saved on every change")
        Y.advance(20)

        c.configure(scrollregion=(0, 0, CONTENT_W, Y.y))
        c.bg_height = Y.y

        # すべての設定変数を作成し終えた後に自動保存を配線する
        self._wire_autosave()

    def _list_devices(self):
        devs = []
        try:
            pa = pyaudio.PyAudio()
            default_idx = -1
            try:
                default_idx = int(pa.get_default_input_device_info()["index"])
            except Exception:
                pass
            for i in range(pa.get_device_count()):
                try:
                    info = pa.get_device_info_by_index(i)
                    if info["maxInputChannels"] > 0:
                        tag = t("dev_default_tag", self.lang) if i == default_idx else ""
                        rate = int(info.get("defaultSampleRate", 0))
                        ch   = int(info["maxInputChannels"])
                        # GHUB等の仮想デバイスも識別しやすいよう rate/ch を付記
                        devs.append((i, f"{i}: {info['name']}{tag} [{rate}Hz/{ch}ch]"))
                except Exception:
                    continue
            pa.terminate()
        except Exception as e:
            write_log(f"デバイス一覧エラー: {e}")
        return devs

    def _save(self, quiet=False):
        def code(v):
            return v.split(" ")[0]
        def dev(v):
            return None if v == t("dev_default", self.lang) else int(v.split(":")[0])

        self.cfg["deepl_api_key"]    = self.v_deepl.get().strip()
        self.cfg["gemini_api_key"]   = self.v_gemini.get().strip()
        self.cfg["claude_api_key"]   = self.v_claude.get().strip()
        self.cfg["openai_api_key"]   = self.v_openai.get().strip()
        self.cfg["translate_engine"] = self.v_engine.get().strip()
        self.cfg["whisper_model"]          = self.v_model.get().split(" ")[0]
        self.cfg["loopback_whisper_model"] = self.v_model_other.get().split(" ")[0]
        self.cfg["compute_device"] = self.v_device.get().strip() or "auto"
        self.cfg["realtime_enabled"] = bool(self.v_realtime.get())
        self.cfg["cross_context_enabled"] = bool(self.v_crossctx.get())
        self.cfg["bg_image_path"] = self.v_bgpath.get().strip() or None
        self.cfg["bg_image_opacity"] = round(float(self.v_bgopacity.get()), 2)
        self.cfg["box_tint_opacity"] = round(float(self.v_boxtint.get()), 2)
        self.cfg["accent_color"] = self.v_accent.get().strip() or "#8b7cf6"
        self.cfg["other_box_color"] = self.v_othercolor.get().strip() or "#8888ff"
        self.cfg["my_box_color"] = self.v_mycolor.get().strip() or "#ff8888"
        self.cfg["btn_bg_color"] = self.v_btncolor.get().strip() or "#2b2f5c"
        self.cfg["tab_bg_color"] = self.v_tabcolor.get().strip() or "#1b1e30"
        self.cfg["panel_bg_color"] = self.v_panelcolor.get().strip() or "#12131f"
        self.cfg["log_fg_color"] = self.v_logcolor.get().strip() or "#666688"
        self.cfg["ui_font_family"] = self.v_font.get().strip() or "Segoe UI"
        self.cfg["target_lang"] = code(self.v_target.get())
        self.cfg["other_lang_from"] = code(self.v_otherfrom.get())
        self.cfg["my_lang_from"] = code(self.v_myfrom.get())
        # 複数翻訳先: チェックされた言語コードのリストを保存
        selected_targets = [c for c, var in self._myto_vars.items() if var.get()]
        if not selected_targets:
            selected_targets = ["EN"]  # 最低1つは必要
        self.cfg["my_lang_to_list"] = selected_targets
        self.cfg["my_lang_to"] = selected_targets[0]  # 後方互換
        self.cfg["input_device_index"] = dev(self.v_mydev.get())
        self.cfg["vrc_ip"] = self.v_ip.get().strip()
        try:
            self.cfg["vrc_port"] = int(self.v_port.get())
            self.cfg["silence_threshold"] = int(self.v_thresh.get())
            self.cfg["silence_duration"] = float(self.v_sdur.get())
            self.cfg["logprob_threshold"] = round(float(self.v_logprob.get()), 1)
            self.cfg["no_speech_threshold"] = round(float(self.v_nsp.get()), 2)
            self.cfg["loopback_threshold"] = int(self.v_lbthr.get())
            self.cfg["realtime_interval"] = round(float(self.v_rtinterval.get()), 1)
        except ValueError:
            pass

        self.cfg["ui_lang"] = self.v_uilang.get().split(" ")[0]
        save_cfg(self.cfg)
        self._init_osc()
        if not quiet:
            self.log(t("log_saved", self.lang), "ok")

    # ── 設定の自動保存（値が変わるたびにデバウンスして保存） ──
    def _wire_autosave(self):
        def _on_change(*_args):
            self._schedule_autosave()
        for name, var in list(vars(self).items()):
            if name.startswith("v_") and hasattr(var, "trace_add"):
                try:
                    var.trace_add("write", _on_change)
                except Exception:
                    pass
        for var in getattr(self, "_myto_vars", {}).values():
            try:
                var.trace_add("write", _on_change)
            except Exception:
                pass

    def _schedule_autosave(self):
        if self._autosave_job:
            try:
                self.root.after_cancel(self._autosave_job)
            except Exception:
                pass
        self._autosave_job = self.root.after(800, self._autosave)

    def _autosave(self):
        self._autosave_job = None
        try:
            self._save(quiet=True)
        except Exception as e:
            write_log(f"自動保存エラー: {e}")

    # ── ログ・表示 ──
    def log(self, msg, level="info"):
        colors = {"info": "#6688aa", "ok": "#44aa66",
                  "error": "#cc5555", "warn": "#ccaa44"}
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}\n"
        write_log(msg)
        def _do():
            self.log_box.config(state="normal")
            self.log_box.insert("end", line, level)
            self.log_box.tag_config(level,
                                    foreground=colors.get(level, "#888"))
            self.log_box.see("end")
            self.log_box.config(state="disabled")
        self.root.after(0, _do)

    def _append_box(self, box, header, original, translated,
                    hdr_c=None, orig_c=None, tr_c=None):
        # hdr_c/orig_c/tr_c はPhotoLogBox生成時に既に設定済みのため、ここでは使わない
        # （呼び出し側との互換性のため引数は残している）
        self.root.after(0, lambda: box.append(header, original, translated))

    def _set_interim(self, label, text):
        """リアルタイム途中経過ラベルを更新（強制送信を待たずに逐次表示）"""
        def _do():
            try:
                label.config(text=text)
            except Exception:
                pass
        self.root.after(0, _do)

    def clear(self):
        for b in [self.other_box, self.my_box]:
            b.clear()

    def _set_ui(self, running):
        def _do():
            if running:
                self.dot.config(fg="#44ff88")
                self.stat_lbl.config(text=t("status_running", self.lang), fg="#44ff88")
                self.btn_start.config(state="disabled")
                self.btn_stop.config(state="normal")
            else:
                self.dot.config(fg="#555")
                self.stat_lbl.config(text=t("status_stopped", self.lang), fg="#888")
                self.btn_start.config(state="normal")
                self.btn_stop.config(state="disabled")
        self.root.after(0, _do)

    # ── 開始・停止 ──
    def start(self):
        if self.running or self.whisper_loading:
            return

        # Whisperをバックグラウンドでロード
        self.whisper_loading = True
        self.root.after(0, lambda: self.btn_start.config(state="disabled"))
        self.root.after(0, lambda: self.model_lbl.config(
            text=t("whisper_loading", self.lang), fg="#ffaa44"))
        threading.Thread(target=self._load_whisper_then_start,
                         daemon=True).start()

    def _load_whisper_then_start(self):
        try:
            import whisper as _whisper
            name       = self.cfg["whisper_model"]
            # 相手の声用は自分より軽いモデルを使う（デフォルトはsmall固定）
            # mediumを2つロードするとRAM不足で激遅になるため
            OTHER_SMALLER = {"medium": "small", "small": "base",
                             "base": "base", "tiny": "tiny"}
            other_name = self.cfg.get("loopback_whisper_model") or                          OTHER_SMALLER.get(name, "small")

            # GPU(CUDA)処理設定を解決
            device = resolve_device(self.cfg.get("compute_device", "auto"))
            self.compute_device_actual = device
            self.use_fp16 = (device == "cuda")
            if device == "cuda":
                ok, gpu_name = detect_gpu()
                self.log(f"GPU検出: {gpu_name} を使用 (CUDA)", "ok")
            else:
                self.log("CPUモードで実行します", "info")

            # 自分の声用モデル（GPUロード失敗時はCPUへ自動フォールバック）
            if self.whisper_model is None:
                self.log(f"Whisper [{name}] loading (mic, {device})...", "warn")
                try:
                    self.whisper_model = _whisper.load_model(name, device=device)
                except Exception as e:
                    write_log(f"GPUロード失敗、CPUにフォールバック: {e}")
                    device = "cpu"
                    self.compute_device_actual = "cpu"
                    self.use_fp16 = False
                    self.whisper_model = _whisper.load_model(name, device=device)
                # transcribe()の kv_cache フック機構はモデルインスタンス単位で
                # スレッドセーフではないため、同じモデルを使う呼び出し同士を
                # 直列化するロックをモデルに紐付けておく。
                self.whisper_model._vtra_lock = threading.Lock()
                self.log(f"Whisper [{name}] loaded ✓ (mic, {device})", "ok")

            # 相手の声用モデル（軽量モデルを使用）
            if self.whisper_model_other is None:
                if other_name == name:
                    # 同じモデルなら共有してメモリ節約。ロックも共有することで、
                    # 自分の声/相手の声の同時デコードによる競合（KeyError等）を防ぐ。
                    self.whisper_model_other = self.whisper_model
                    self.log(f"Whisper [{other_name}] shared (loopback)", "ok")
                else:
                    self.log(f"Whisper [{other_name}] loading (loopback, {device})...", "warn")
                    try:
                        self.whisper_model_other = _whisper.load_model(other_name, device=device)
                    except Exception as e:
                        write_log(f"GPUロード失敗(loopback)、CPUにフォールバック: {e}")
                        self.whisper_model_other = _whisper.load_model(other_name, device="cpu")
                    self.whisper_model_other._vtra_lock = threading.Lock()
                    self.log(f"Whisper [{other_name}] loaded ✓ (loopback, {device})", "ok")

            dev_tag = "GPU" if device == "cuda" else "CPU"
            self.root.after(0, lambda: self.model_lbl.config(
                text=f"Whisper: {name}/{other_name} ✓ [{dev_tag}]", fg="#44aa66"))

        except Exception as e:
            write_log(f"Whisperロードエラー: {e}")
            self.log(f"Whisper load error: {e}", "error")
            self.root.after(0, lambda: self.model_lbl.config(
                text=t("whisper_error", self.lang), fg="#cc5555"))
            self.whisper_loading = False
            self._set_ui(False)
            return

        self.whisper_loading = False
        self._start_recorders()

    def _start_recorders(self):
        # デバイス取得
        pa = pyaudio.PyAudio()
        my_dev = self.cfg.get("input_device_index")
        if my_dev is None:
            my_dev = get_default_input(pa)
        pa.terminate()

        if my_dev is None:
            self.log(t("log_no_mic", self.lang), "error")
            self._set_ui(False)
            return

        self.running = True
        self._set_ui(True)

        self._start_workers()  # キューワーカー起動

        self.my_rec = Recorder(
            my_dev,
            self.cfg["silence_threshold"],
            self.cfg["silence_duration"],
            self.cfg["min_speech_duration"],
            self._on_my_audio,
            realtime_interval=self.cfg.get("realtime_interval", 2.5),
            realtime_enabled=self.cfg.get("realtime_enabled", True),
        )
        self.my_rec.start()
        self.log(t("log_mic_started", self.lang, dev=my_dev), "ok")

        # 相手の声: WASAPIループバックで自動キャプチャ（外部ツール不要）
        self.other_rec = LoopbackRecorder(
            self.cfg.get("loopback_threshold", 80),
            self.cfg["silence_duration"],
            self.cfg["min_speech_duration"],
            self._on_other_audio,
            realtime_interval=self.cfg.get("realtime_interval", 2.5),
            realtime_enabled=self.cfg.get("realtime_enabled", True),
        )
        self.other_rec.start()
        self.log(t("log_other_started", self.lang), "ok")

    def stop(self):
        self.running = False
        for r in [self.my_rec, self.other_rec]:
            if r:
                r.stop()
        self.my_rec = None
        self.other_rec = None
        self._set_ui(False)
        self.log(t("log_stopped", self.lang), "info")

    # ── 音声処理（キューワーカー方式・スレッド無制限生成を防止）──
    def _start_workers(self):
        # 確定(final)分を取りこぼさない専用キューを使用
        self._my_q    = _FinalSafeAudioQueue(maxsize=4)
        self._other_q = _FinalSafeAudioQueue(maxsize=8)   # 相手の声は多めに積む
        threading.Thread(target=self._my_worker,    daemon=True).start()
        threading.Thread(target=self._other_worker, daemon=True).start()

    def _on_my_audio(self, audio_f32, is_final=True):
        try:
            self._my_q.put((audio_f32, is_final))
        except Exception as e:
            write_log(f"音声キューエラー(自分): {e}")

    def _my_worker(self):
        while True:
            try:
                audio_f32, is_final = self._my_q.get(timeout=1)
            except TimeoutError:
                if not self.running: break
                continue
            try:
                lang_code = WHISPER_LANG.get(self.cfg["my_lang_from"])
                # 自分の声専用モデルで認識（相手の声モデルと独立して並列実行可能）
                text, _ = transcribe(self.whisper_model, audio_f32, lang_code,
                                     logprob_thr=self.cfg.get("logprob_threshold", -0.5),
                                     no_speech_thr=self.cfg.get("no_speech_threshold", 0.6),
                                     fp16=self.use_fp16)
                if not text:
                    continue
                # 複数翻訳先に順次翻訳（並列実行して速度改善）
                targets = self.cfg.get("my_lang_to_list") or [self.cfg.get("my_lang_to", "EN")]
                translations = {}
                def _do_translate(tgt, results=translations):
                    result = translate(text, target=tgt,
                                       source=self.cfg["my_lang_from"],
                                       cfg=self.cfg,
                                       own_ctx_buf=_ctx_my, other_ctx_buf=_ctx_other,
                                       own_tag="You", other_tag="Friend")
                    results[tgt] = result
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as ex:
                    futs = {ex.submit(_do_translate, tgt): tgt for tgt in targets}
                    concurrent.futures.wait(futs)

                # VRC送信: 元テキスト + 各翻訳を改行で結合
                lines = [text]
                for tgt in targets:
                    tr = translations.get(tgt, "")
                    if tr and not tr.startswith("["):
                        lines.append(tr)
                vrc = "\n".join(lines)
                if len(vrc) > 144:
                    vrc = vrc[:144]

                # 画面表示: 翻訳結果を言語ごとに表示
                display_translated = "\n".join(
                    f"[{tgt}] {translations[tgt]}"
                    for tgt in targets
                    if translations.get(tgt) and not translations[tgt].startswith("[")
                )

                if is_final:
                    # 確定: 文脈バッファへ記録し、ボックスに追記、途中経過表示をクリア
                    first_translation = translations.get(targets[0], "") if targets else ""
                    write_log(f"翻訳結果(確定): original={text!r} translations={translations!r}")
                    _add_ctx(_ctx_my, text, first_translation)
                    osc_send(vrc, self.osc)
                    self._append_box(self.my_box, t("hdr_me", self.lang),
                                     text, display_translated, "#664444", "#ffddaa", "#ffaa44")
                    self._set_interim(self.my_interim_lbl, "")
                    short = display_translated[:40] if display_translated else "-"
                    self.log(f"{t('hdr_me', self.lang)}: {text[:30]}  →  {short}", "ok")
                else:
                    # 途中経過: 強制送信の代わりにリアルタイムでOSC/表示を更新（文脈バッファには追加しない）
                    osc_send(vrc, self.osc)
                    self._set_interim(self.my_interim_lbl,
                                       f"⋯ {text}  →  {display_translated or '...'}")
            except Exception as e:
                write_log(f"自分の声エラー: {e}")
                self.log(f"My voice error: {e}", "error")

    def _on_other_audio(self, audio_f32, is_final=True):
        try:
            self._other_q.put((audio_f32, is_final))
        except Exception as e:
            write_log(f"音声キューエラー(相手): {e}")

    def _other_worker(self):
        while True:
            try:
                audio_f32, is_final = self._other_q.get(timeout=1)
            except TimeoutError:
                if not self.running: break
                continue
            try:
                other_lang_key = self.cfg.get("other_lang_from", "AUTO")
                lang_hint = WHISPER_LANG.get(other_lang_key)
                # 相手の声専用モデルを使用（自分の声モデルとロック競合なし）
                # rms_min を低く設定（ループバックは音量が低いため）
                model = self.whisper_model_other or self.whisper_model
                text, lang = transcribe(model, audio_f32, language=lang_hint,
                                        logprob_thr=self.cfg.get("logprob_threshold", -0.5),
                                        no_speech_thr=self.cfg.get("no_speech_threshold", 0.6),
                                        rms_min=0.0005, fp16=self.use_fp16)
                if not text:
                    continue
                translated = translate(text, target=self.cfg["target_lang"],
                                       cfg=self.cfg,
                                       own_ctx_buf=_ctx_other, other_ctx_buf=_ctx_my,
                                       own_tag="Friend", other_tag="You")
                if is_final:
                    # 確定: 文脈バッファへ記録し、ボックスに追記、途中経過表示をクリア
                    _add_ctx(_ctx_other, text, translated)
                    self._append_box(self.other_box, f"{t('hdr_other', self.lang)} [{lang}]",
                                     text, translated, "#445566", "#ccddee", "#88ffcc")
                    self._set_interim(self.other_interim_lbl, "")
                    self.log(f"{t('hdr_other', self.lang)} ({lang}): {text[:40]}", "ok")
                else:
                    # 途中経過: 強制送信の代わりにリアルタイムで表示だけ更新（文脈バッファには追加しない）
                    self._set_interim(self.other_interim_lbl,
                                       f"⋯ {text}  →  {translated or '...'}")
            except Exception as e:
                self.log(f"Other voice error: {e}", "error")
                write_log(f"相手の声エラー: {e}")

    def on_close(self):
        self.stop()
        save_cfg(self.cfg)
        flush_log_final()
        # ワーカーが終了するのを少し待ってから閉じる（強制終了クラッシュ防止）
        self.root.after(300, self.root.destroy)


# ===== 起動 =====
def _enable_high_dpi():
    """高解像度ディスプレイでUIがぼやけないようDPI awarenessを有効化（Windows）"""
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-Monitor v2
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass  # Windows以外では無視

def main():
    _enable_high_dpi()
    root = tk.Tk()
    try:
        # OSのDPIスケールに合わせてTkの描画スケールを調整（文字・UIのシャープさ向上）
        dpi = root.winfo_fpixels("1i")
        root.tk.call("tk", "scaling", max(1.0, dpi / 72.0))
    except Exception:
        pass
    try:
        app = App(root)
        root.mainloop()
    except Exception as e:
        write_log(f"致命的エラー: {e}")
        try:
            messagebox.showerror("Error", f"{e}\n\nSee error_log.txt")
        except Exception:
            pass


if __name__ == "__main__":
    main()
