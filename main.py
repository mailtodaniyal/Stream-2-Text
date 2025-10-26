import sys
import os
import json
import asyncio
import datetime
import tempfile
import subprocess
import threading
import queue
import math
import wave
import shutil
from pathlib import Path
from collections import deque
import mysql.connector
from PyQt5 import QtWidgets, QtCore, QtGui

try:
    from faster_whisper import WhisperModel
    WHISPER_KIND = "faster"
except Exception:
    import whisper
    WHISPER_KIND = "openai"

try:
    import webrtcvad
except Exception:
    webrtcvad = None

try:
    from pyannote.audio import Pipeline
    PYANNOTE_AVAILABLE = True
except Exception:
    PYANNOTE_AVAILABLE = False

import numpy as np
import soundfile as sf

CONFIG_PATH = "streams.json"
JSON_DIR = "transcripts_json"
AUDIO_TMP_DIR = "audio_tmp"
DB_RETRY = 3
CHUNK_SECONDS = 15
SAMPLE_RATE = 16000
CHANNELS = 1
FRAME_DURATION_MS = 30
VAD_MODE = 2
KEEP_AUDIO_SECONDS = 120

os.makedirs(JSON_DIR, exist_ok=True)
os.makedirs(AUDIO_TMP_DIR, exist_ok=True)

if PYANNOTE_AVAILABLE:
    try:
        pyannote_pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization", use_auth_token=None)
    except Exception:
        pyannote_pipeline = None
else:
    pyannote_pipeline = None

class DBClient:
    def __init__(self, host, user, password, database, port=3306):
        self.config = dict(host=host, user=user, password=password, database=database, port=port)
        self.lock = threading.Lock()
        self.conn = None
        self.connect()

    def connect(self):
        with self.lock:
            try:
                self.conn = mysql.connector.connect(**self.config, autocommit=True)
            except Exception:
                self.conn = None

    def write_row(self, stream, ts_start, ts_end, speaker, text):
        if not self.conn:
            self.connect()
        for _ in range(DB_RETRY):
            try:
                cur = self.conn.cursor()
                cur.execute("INSERT INTO transcriptions (stream,timestamp_start,timestamp_end,speaker,text) VALUES (%s,%s,%s,%s,%s)", (stream, ts_start, ts_end, speaker, text))
                cur.close()
                return True
            except Exception:
                self.connect()
        return False

class WhisperWrapper:
    def __init__(self, device="cpu", model_size_or_path="small"):
        self.device = device
        self.model = None
        self.kind = WHISPER_KIND
        if self.kind == "faster":
            self.model = WhisperModel(model_size_or_path, device=device, compute_type="int8_float16" if device!="cpu" else "int8")
        else:
            self.model = whisper.load_model(model_size_or_path, device=device)

    def transcribe(self, audio_path):
        if self.kind == "faster":
            segments, info = self.model.transcribe(audio_path, beam_size=5)
            out = []
            for seg in segments:
                out.append({"start": seg.start, "end": seg.end, "text": seg.text})
            return out
        else:
            res = self.model.transcribe(audio_path, fp16=False)
            out = []
            for seg in res["segments"]:
                out.append({"start": seg["start"], "end": seg["end"], "text": seg["text"]})
            return out

class StreamWorker(QtCore.QObject):
    status_changed = QtCore.pyqtSignal(str, str)
    log_emit = QtCore.pyqtSignal(str, str)
    transcript_emit = QtCore.pyqtSignal(str, dict)

    def __init__(self, name, url, db_client, whisper_wrapper, config):
        super().__init__()
        self.name = name
        self.url = url
        self.db = db_client
        self.whisper = whisper_wrapper
        self.config = config
        self._running = False
        self._thread = None
        self._task_queue = queue.Queue()
        self.audio_ring = deque()
        self.last_active = None

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self.run_loop, daemon=True)
        self._thread.start()
        self.status_changed.emit(self.name, "starting")

    def stop(self):
        self._running = False
        self.status_changed.emit(self.name, "stopping")

    def run_loop(self):
        self.status_changed.emit(self.name, "running")
        while self._running:
            try:
                tmpwav = self.fetch_stream_chunk()
                if tmpwav:
                    speech_regions = self.detect_voice_regions(tmpwav)
                    if speech_regions:
                        speech_only_path = self.extract_speech_segments(tmpwav, speech_regions)
                        if speech_only_path:
                            diarized = self.diarize_and_transcribe(speech_only_path)
                            for seg in diarized:
                                obj = dict(stream=self.name, timestamp_start=seg["start_iso"], timestamp_end=seg["end_iso"], speaker=seg["speaker"], text=seg["text"])
                                self.save_json_line(obj)
                                self.db.write_row(self.name, seg["start_iso"], seg["end_iso"], seg["speaker"], seg["text"])
                                self.transcript_emit.emit(self.name, obj)
                                self.log_emit.emit(self.name, f"transcribed {seg['start_iso']} - {seg['end_iso']} {seg['speaker']}")
                    else:
                        self.log_emit.emit(self.name, "no speech detected in chunk")
                else:
                    self.log_emit.emit(self.name, "no audio chunk fetched, retrying")
            except Exception as e:
                self.log_emit.emit(self.name, f"error {e}")
            if not self._running:
                break
        self.status_changed.emit(self.name, "stopped")

    def fetch_stream_chunk(self):
        outpath = os.path.join(AUDIO_TMP_DIR, f"{self.name}_{int(datetime.datetime.utcnow().timestamp())}.wav")
        cmd = ["ffmpeg","-y","-i",self.url,"-t",str(CHUNK_SECONDS),"-ar",str(SAMPLE_RATE),"-ac",str(CHANNELS),"-acodec","pcm_s16le",outpath]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=CHUNK_SECONDS+15)
            if proc.returncode == 0 and os.path.exists(outpath):
                return outpath
        except Exception:
            pass
        return None

    def detect_voice_regions(self, wav_path):
        try:
            data, sr = sf.read(wav_path)
            if len(data.shape) > 1:
                data = np.mean(data, axis=1)
            if sr != SAMPLE_RATE:
                data = np.resample(data, int(len(data) * SAMPLE_RATE / sr))
            if webrtcvad:
                vad = webrtcvad.Vad(VAD_MODE)
                frame_size = int(FRAME_DURATION_MS * SAMPLE_RATE / 1000) * 2
                raw = (data * 32767).astype(np.int16).tobytes()
                frames = []
                offset = 0
                bytes_per_frame = int(FRAME_DURATION_MS * SAMPLE_RATE / 1000) * 2
                timestamps = []
                t = 0.0
                while offset + bytes_per_frame <= len(raw):
                    frm = raw[offset:offset+bytes_per_frame]
                    is_speech = vad.is_speech(frm, SAMPLE_RATE)
                    frames.append(is_speech)
                    timestamps.append(t)
                    t += FRAME_DURATION_MS/1000.0
                    offset += bytes_per_frame
                regions = []
                start = None
                for i, val in enumerate(frames):
                    if val and start is None:
                        start = timestamps[i]
                    if not val and start is not None:
                        end = timestamps[i]
                        if end - start >= 0.5:
                            regions.append((start, end))
                        start = None
                if start is not None:
                    regions.append((start, timestamps[-1]+FRAME_DURATION_MS/1000.0))
                cleaned = self.filter_music_regions(data, regions)
                return cleaned
            else:
                energy = np.mean(np.abs(data))
                if energy < 0.001:
                    return []
                else:
                    return [(0.0, len(data)/SAMPLE_RATE)]
        except Exception:
            return []

    def filter_music_regions(self, data, regions):
        out = []
        for s,e in regions:
            a = int(s*SAMPLE_RATE)
            b = int(e*SAMPLE_RATE)
            seg = data[a:b]
            if len(seg) < 256:
                continue
            spec = np.abs(np.fft.rfft(seg))
            spec_mean = np.mean(spec)
            spec_var = np.var(spec)
            music_score = spec_var / (spec_mean+1e-9)
            if music_score < 50:
                out.append((s,e))
        return out

    def extract_speech_segments(self, wav_path, regions):
        files = []
        try:
            with wave.open(wav_path,'rb') as r:
                params = r.getparams()
                for idx,(s,e) in enumerate(regions):
                    start_frame = int(s * params.framerate)
                    end_frame = int(e * params.framerate)
                    r.setpos(start_frame)
                    frames = r.readframes(end_frame - start_frame)
                    outpath = wav_path.replace(".wav",f"_seg{idx}.wav")
                    with wave.open(outpath,'wb') as w:
                        w.setnchannels(params.nchannels)
                        w.setsampwidth(params.sampwidth)
                        w.setframerate(params.framerate)
                        w.writeframes(frames)
                    files.append(outpath)
            if files:
                combined = wav_path.replace(".wav","_speech_combined.wav")
                with wave.open(combined,'wb') as w:
                    w.setnchannels(CHANNELS)
                    w.setsampwidth(2)
                    w.setframerate(SAMPLE_RATE)
                    for f in files:
                        with wave.open(f,'rb') as r:
                            w.writeframes(r.readframes(r.getnframes()))
                for f in files:
                    os.remove(f)
                os.remove(wav_path)
                return combined
            else:
                os.remove(wav_path)
                return None
        except Exception:
            try:
                os.remove(wav_path)
            except:
                pass
            return None

    def diarize_and_transcribe(self, audio_path):
        segments = []
        try:
            trans_segs = self.whisper.transcribe(audio_path)
            if pyannote_pipeline:
                diarization = pyannote_pipeline(audio_path)
                spkr_turns = []
                for turn, _, speaker in diarization.itertracks(yield_label=True):
                    spkr_turns.append((turn.start, turn.end, speaker))
                for t in trans_segs:
                    start = t["start"]
                    end = t["end"]
                    text = t["text"].strip()
                    speaker = "S0"
                    for s0,s1,spk in spkr_turns:
                        if not (end < s0 or start > s1):
                            speaker = spk
                            break
                    start_iso = (datetime.datetime.utcnow() + datetime.timedelta(seconds=start*-0)).isoformat() + "Z"
                    end_iso = (datetime.datetime.utcnow() + datetime.timedelta(seconds=end*-0)).isoformat() + "Z"
                    segments.append({"start":start,"end":end,"text":text,"speaker":speaker,"start_iso":start_iso,"end_iso":end_iso})
            else:
                for t in trans_segs:
                    text = t["text"].strip()
                    start_iso = datetime.datetime.utcnow().isoformat()+"Z"
                    end_iso = datetime.datetime.utcnow().isoformat()+"Z"
                    segments.append({"start":t["start"],"end":t["end"],"text":text,"speaker":"S0","start_iso":start_iso,"end_iso":end_iso})
        except Exception:
            pass
        try:
            os.remove(audio_path)
        except:
            pass
        return segments

    def save_json_line(self, obj):
        dt = obj["timestamp_start"][:10].replace(":","")
        fn = f"{self.name}-{dt}.json"
        path = os.path.join(JSON_DIR, fn)
        if not os.path.exists(path):
            with open(path,"w",encoding="utf-8") as f:
                json.dump([], f)
        with open(path,"r+",encoding="utf-8") as f:
            try:
                f.seek(0)
                data = json.load(f)
            except Exception:
                data = []
            data.append(obj)
            f.seek(0)
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.truncate()

class StreamManager(QtCore.QObject):
    log_signal = QtCore.pyqtSignal(str, str)
    status_signal = QtCore.pyqtSignal(str, str)
    transcript_signal = QtCore.pyqtSignal(str, dict)

    def __init__(self, config_path):
        super().__init__()
        self.config_path = config_path
        self.streams = {}
        self.db = None
        self.whisper = None
        self.load_config()
        self.setup_models()
        self._reload_timer = QtCore.QTimer()
        self._reload_timer.timeout.connect(self.reload_config_if_changed)
        self._reload_timer.start(5000)
        self.last_mtime = os.path.getmtime(self.config_path) if os.path.exists(self.config_path) else 0

    def setup_models(self):
        dbconf = self.conf.get("mysql",{})
        self.db = DBClient(dbconf.get("host","127.0.0.1"), dbconf.get("user","root"), dbconf.get("password",""), dbconf.get("database","transcripts"), dbconf.get("port",3306))
        device = self.conf.get("device","cpu")
        model_name = self.conf.get("whisper_model","small")
        self.whisper = WhisperWrapper(device=device, model_size_or_path=model_name)

    def load_config(self):
        if not os.path.exists(self.config_path):
            with open(self.config_path,"w",encoding="utf-8") as f:
                json.dump({"streams":[],"mysql":{"host":"127.0.0.1","user":"root","password":"","database":"transcripts","port":3306},"device":"cpu","whisper_model":"small"}, f, indent=2)
        with open(self.config_path,"r",encoding="utf-8") as f:
            self.conf = json.load(f)

    def reload_config_if_changed(self):
        try:
            m = os.path.getmtime(self.config_path)
            if m != self.last_mtime:
                self.last_mtime = m
                self.log_signal.emit("manager","config changed, reloading")
                self.load_config()
                self.apply_config()
        except Exception:
            pass

    def apply_config(self):
        want = {s["name"]:s for s in self.conf.get("streams",[])}
        cur = set(self.streams.keys())
        want_set = set(want.keys())
        to_stop = cur - want_set
        to_start = want_set - cur
        for s in to_stop:
            worker = self.streams[s]
            worker.stop()
            del self.streams[s]
        for s in want_set & cur:
            worker = self.streams[s]
            newurl = want[s]["url"]
            if worker.url != newurl:
                worker.stop()
                del self.streams[s]
                to_start.add(s)
        for s in to_start:
            info = want[s]
            worker = StreamWorker(info["name"], info["url"], self.db, self.whisper, info)
            worker.log_emit.connect(self.handle_log)
            worker.status_changed.connect(self.handle_status)
            worker.transcript_emit.connect(self.handle_transcript)
            self.streams[s] = worker
            worker.start()

    def start_all(self):
        for s in self.conf.get("streams",[]):
            name = s["name"]
            if name not in self.streams:
                worker = StreamWorker(name, s["url"], self.db, self.whisper, s)
                worker.log_emit.connect(self.handle_log)
                worker.status_changed.connect(self.handle_status)
                worker.transcript_emit.connect(self.handle_transcript)
                self.streams[name] = worker
                worker.start()

    def stop_all(self):
        for w in list(self.streams.values()):
            w.stop()
        self.streams.clear()

    def handle_log(self, stream, msg):
        self.log_signal.emit(stream, msg)

    def handle_status(self, stream, status):
        self.status_signal.emit(stream, status)

    def handle_transcript(self, stream, obj):
        self.transcript_signal.emit(stream, obj)

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, manager):
        super().__init__()
        self.manager = manager
        self.setWindowTitle("Radio Stream Monitor")
        self.resize(900,600)
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)
        top = QtWidgets.QHBoxLayout()
        self.startbtn = QtWidgets.QPushButton("Start All")
        self.stopbtn = QtWidgets.QPushButton("Stop All")
        self.reloadbtn = QtWidgets.QPushButton("Reload Config")
        top.addWidget(self.startbtn)
        top.addWidget(self.stopbtn)
        top.addWidget(self.reloadbtn)
        layout.addLayout(top)
        self.table = QtWidgets.QTableWidget(0,3)
        self.table.setHorizontalHeaderLabels(["Stream","Status","Last Log"])
        layout.addWidget(self.table)
        self.logview = QtWidgets.QTextEdit()
        self.logview.setReadOnly(True)
        layout.addWidget(self.logview)
        self.startbtn.clicked.connect(self.manager.start_all)
        self.stopbtn.clicked.connect(self.manager.stop_all)
        self.reloadbtn.clicked.connect(self.manual_reload)
        self.manager.log_signal.connect(self.append_log)
        self.manager.status_signal.connect(self.update_status)
        self.manager.transcript_signal.connect(self.show_transcript)
        self.update_timer = QtCore.QTimer()
        self.update_timer.timeout.connect(self.refresh_table)
        self.update_timer.start(2000)

    def manual_reload(self):
        self.manager.load_config()
        self.manager.apply_config()
        self.append_log("manager","manual reload")

    def append_log(self, stream, msg):
        ts = datetime.datetime.utcnow().isoformat()+"Z"
        self.logview.append(f"[{ts}] {stream}: {msg}")
        self.update_status(stream, msg)

    def update_status(self, stream, status):
        found = None
        for r in range(self.table.rowCount()):
            if self.table.item(r,0).text() == stream:
                found = r
                break
        if found is None:
            r = self.table.rowCount()
            self.table.insertRow(r)
            self.table.setItem(r,0, QtWidgets.QTableWidgetItem(stream))
            self.table.setItem(r,1, QtWidgets.QTableWidgetItem(status))
            self.table.setItem(r,2, QtWidgets.QTableWidgetItem(""))
        else:
            self.table.setItem(found,1, QtWidgets.QTableWidgetItem(status))

    def refresh_table(self):
        for s, w in self.manager.streams.items():
            self.update_status(s, "running")

    def show_transcript(self, stream, obj):
        self.append_log(stream, f"TRANSCRIPT {obj['timestamp_start']} {obj['speaker']} {obj['text'][:80]}")

def ensure_db_table(dbconf):
    try:
        conn = mysql.connector.connect(host=dbconf.get("host","127.0.0.1"), user=dbconf.get("user","root"), password=dbconf.get("password",""), port=dbconf.get("port",3306))
        cur = conn.cursor()
        cur.execute(f"CREATE DATABASE IF NOT EXISTS {dbconf.get('database','transcripts')}")
        conn.database = dbconf.get('database','transcripts')
        cur.execute("CREATE TABLE IF NOT EXISTS transcriptions (id BIGINT PRIMARY KEY AUTO_INCREMENT, stream VARCHAR(255), timestamp_start DATETIME, timestamp_end DATETIME, speaker VARCHAR(64), text LONGTEXT)")
        cur.close()
        conn.close()
    except Exception:
        pass

def main():
    app = QtWidgets.QApplication(sys.argv)
    if not os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH,"w",encoding="utf-8") as f:
            json.dump({"streams":[{"name":"Example","url":"http://shoutcast2.radio24.it:8000"}],"mysql":{"host":"127.0.0.1","user":"root","password":"","database":"transcripts","port":3306},"device":"cpu","whisper_model":"small"}, f, indent=2)
    with open(CONFIG_PATH,"r",encoding="utf-8") as f:
        conf = json.load(f)
    ensure_db_table(conf.get("mysql",{}))
    manager = StreamManager(CONFIG_PATH)
    manager.apply_config()
    win = MainWindow(manager)
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
