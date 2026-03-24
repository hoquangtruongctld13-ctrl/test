"""
VITS Ngọc Huyền — Vbee Siêu Cấp Bờ Rồ Server
Standalone package: load model + serve HTTP API for TTS.

Features:
    - Auto fallback CPU khi không có GPU (CUDA)
    - Sequential request queue (xử lý tuần tự, không chồng chéo)
    - Patch torch.load cho tương thích PyTorch mới

API:
    GET  /api/tts?text=Xin+chào&speed=1.0  → WAV audio
    POST /api/tts  {"text":"...", "speed":1.0}  → WAV audio
    GET  /api/info      → model info
    GET  /api/health    → health check
    GET  /api/queue     → queue status
    GET  /               → Web UI

Start: python server.py
"""
import json, os, sys, time, io, wave, threading, queue
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse
import numpy as np

# ─── Patch torch.load (bắt buộc cho PyTorch >= 2.6) ──────
import torch
_orig_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _orig_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

# ─── Config ───────────────────────────────────────────────
PORT = int(os.environ.get("VITS_PORT", "8878"))
MODEL_DIR = Path(__file__).parent / "model"
MODEL_PATH = MODEL_DIR / "model.pth"
CONFIG_PATH = MODEL_DIR / "config.json"

# ─── Auto-detect GPU/CPU ─────────────────────────────────
def _detect_device():
    """Tự phát hiện GPU hay CPU, fallback an toàn."""
    try:
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_mem / (1024**3)
            print(f"[VITS] 🎮 GPU detected: {gpu_name} ({vram:.1f} GB VRAM)", flush=True)
            return True
        else:
            print("[VITS] ⚠️  No CUDA GPU found → Fallback to CPU", flush=True)
            return False
    except Exception as e:
        print(f"[VITS] ⚠️  GPU check failed ({e}) → Fallback to CPU", flush=True)
        return False

USE_GPU = _detect_device()

# ─── Sequential Queue (Hàng đợi tuần tự) ─────────────────
# Mọi request TTS đều được xếp hàng, xử lý lần lượt 1-1
_inference_queue = queue.Queue()
_queue_stats = {"total": 0, "completed": 0, "errors": 0, "pending": 0}
_stats_lock = threading.Lock()

# ─── Global TTS instance (lazy load) ─────────────────────
_tts = None
_load_lock = threading.Lock()
_device_info = "unknown"
_model_loaded_time = None

def get_tts():
    global _tts, _device_info, _model_loaded_time
    if _tts is None:
        with _load_lock:
            if _tts is None:
                if not MODEL_PATH.exists():
                    print(f"[ERROR] Model not found: {MODEL_PATH}", flush=True)
                    print(f"[ERROR] Place model.pth and config.json in: {MODEL_DIR}", flush=True)
                    sys.exit(1)

                print(f"[VITS] Loading model from {MODEL_DIR}...", flush=True)
                t0 = time.time()
                from TTS.api import TTS
                _tts = TTS(
                    model_path=str(MODEL_PATH),
                    config_path=str(CONFIG_PATH),
                    gpu=USE_GPU,
                )
                dt = time.time() - t0

                # Xác nhận chính xác device mà model đang chạy
                try:
                    dev = str(next(iter(_tts.synthesizer.tts_model.parameters())).device)
                    if "cuda" in dev:
                        _device_info = f"GPU (CUDA) — {torch.cuda.get_device_name(0)}"
                    else:
                        _device_info = f"CPU ({os.cpu_count()} cores)"
                except Exception:
                    _device_info = f"CPU ({os.cpu_count()} cores)" if not USE_GPU else "GPU"

                _model_loaded_time = time.time()
                print(f"[VITS] ✅ Model loaded in {dt:.1f}s → {_device_info}", flush=True)
    return _tts


def synthesize(text: str, speed: float = 1.0) -> bytes:
    """Synthesize text to WAV bytes."""
    tts = get_tts()
    wav_data = tts.tts(text=text)
    if not wav_data or len(wav_data) == 0:
        raise ValueError("TTS returned empty audio")

    wav_np = np.array(wav_data, dtype=np.float32)

    # Speed adjustment via resampling
    if speed != 1.0 and speed > 0:
        orig_len = len(wav_np)
        new_len = int(orig_len / speed)
        indices = np.linspace(0, orig_len - 1, new_len)
        wav_np = np.interp(indices, np.arange(orig_len), wav_np)

    # Normalize
    peak = np.max(np.abs(wav_np))
    if peak > 0:
        wav_np = wav_np / peak * 0.95

    # Encode to WAV
    sample_rate = 22050
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        audio_int16 = (wav_np * 32767).clip(-32768, 32767).astype(np.int16)
        wf.writeframes(audio_int16.tobytes())
    return buf.getvalue()


# ─── Queue Worker (Worker thread xử lý tuần tự) ──────────
def _queue_worker():
    """Worker thread: lấy request từ queue, xử lý 1-1 tuần tự."""
    while True:
        item = _inference_queue.get()
        if item is None:
            break

        text, speed, result_holder, event = item
        try:
            wav = synthesize(text, speed)
            result_holder["wav"] = wav
            result_holder["error"] = None
            with _stats_lock:
                _queue_stats["completed"] += 1
        except Exception as e:
            result_holder["wav"] = None
            result_holder["error"] = str(e)
            with _stats_lock:
                _queue_stats["errors"] += 1
        finally:
            with _stats_lock:
                _queue_stats["pending"] = max(0, _queue_stats["pending"] - 1)
            event.set()  # Báo hiệu xong cho request đang chờ


# Khởi động Worker thread (chỉ 1 thread duy nhất = tuần tự)
_worker_thread = threading.Thread(target=_queue_worker, daemon=True)
_worker_thread.start()


class VITSHandler(BaseHTTPRequestHandler):
    # Tắt log mặc định của HTTPServer (tránh spam terminal)
    def log_message(self, fmt, *args):
        pass

    def _cors(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')

    def do_OPTIONS(self):
        self.send_response(200)
        self._cors()
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)

        if parsed.path == '/api/health':
            self._json({'status': 'ok', 'model': 'vits_ngochuyen'})
        elif parsed.path == '/api/info':
            uptime = None
            if _model_loaded_time:
                uptime = int(time.time() - _model_loaded_time)
            self._json({
                'model': 'VITS Ngọc Huyền Vbee Siêu Cấp Bờ Rồ',
                'sample_rate': 22050,
                'loaded': _tts is not None,
                'device': _device_info,
                'voice': 'Ngọc Huyền',
                'language': 'vi',
                'uptime_seconds': uptime,
                'queue': _queue_stats.copy(),
            })
        elif parsed.path == '/api/queue':
            self._json(_queue_stats.copy())
        elif parsed.path == '/api/tts':
            text = params.get('text', [''])[0]
            speed = float(params.get('speed', ['1.0'])[0])
            if not text:
                self._json({'error': 'Missing text parameter'}, 400)
                return
            self._synthesize_queued(text, speed)
        elif parsed.path == '/':
            self._serve_ui()
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == '/api/tts':
            length = int(self.headers.get('Content-Length', 0))
            body = json.loads(self.rfile.read(length)) if length > 0 else {}
            text = body.get('text', '')
            speed = float(body.get('speed', 1.0))
            if not text:
                self._json({'error': 'Missing text'}, 400)
                return
            self._synthesize_queued(text, speed)
        else:
            self.send_error(404)

    def _synthesize_queued(self, text, speed):
        """Đẩy request vào hàng đợi, chờ worker xử lý xong rồi mới trả kết quả."""
        t0 = time.time()

        # Tạo "hộp thư" để worker gửi kết quả về
        result_holder = {"wav": None, "error": None}
        done_event = threading.Event()

        with _stats_lock:
            _queue_stats["total"] += 1
            _queue_stats["pending"] += 1
            pending = _queue_stats["pending"]

        label = text[:40] + ('...' if len(text) > 40 else '')
        print(f"[VITS] 📥 Queued: '{label}' (pending: {pending})", flush=True)

        # Đẩy vào hàng đợi
        _inference_queue.put((text, speed, result_holder, done_event))

        # Chờ worker xử lý xong (blocking, timeout 120s cho câu dài trên CPU)
        done_event.wait(timeout=120)

        dt = time.time() - t0

        if result_holder["error"]:
            print(f"[VITS] ❌ Error: '{label}' — {result_holder['error']}", flush=True)
            self._json({'error': result_holder["error"]}, 500)
            return

        wav = result_holder["wav"]
        if wav is None:
            self._json({'error': 'Inference timeout (>120s)'}, 504)
            return

        print(f"[VITS] ✅ '{label}' → {len(wav):,} bytes ({dt:.2f}s)", flush=True)

        self.send_response(200)
        self._cors()
        self.send_header('Content-Type', 'audio/wav')
        self.send_header('Content-Length', str(len(wav)))
        self.send_header('X-Inference-Time', f'{dt:.3f}')
        self.send_header('X-Queue-Pending', str(_queue_stats["pending"]))
        self.end_headers()
        self.wfile.write(wav)

    def _json(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self._cors()
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_ui(self):
        html = r"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="UTF-8"><title>Ngọc Huyền Vbee Siêu Cấp Bờ Rồ</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Segoe UI',Inter,sans-serif;background:#0f0f13;color:#e8e8f0;min-height:100vh;display:flex;justify-content:center;align-items:flex-start;padding:40px 20px}
.card{background:#1a1a24;border:1px solid #2d2d4a;border-radius:16px;padding:28px;max-width:600px;width:100%;box-shadow:0 8px 40px rgba(0,0,0,0.4)}
h1{font-size:26px;background:linear-gradient(135deg,#ff6b6b,#feca57,#ff6b6b);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:4px}
p.sub{color:#9898b8;font-size:13px;margin-bottom:20px}
textarea{width:100%;min-height:120px;background:#22223a;border:1px solid #2d2d4a;border-radius:10px;color:#e8e8f0;padding:12px;font-size:14px;resize:vertical;line-height:1.6}
textarea:focus{outline:none;border-color:#ff6b6b}
.row{display:flex;gap:12px;margin:12px 0;align-items:center}
label{font-size:12px;color:#9898b8;min-width:50px}
input[type=range]{flex:1;accent-color:#ff6b6b}
.val{font-size:13px;color:#ff6b6b;font-weight:600;min-width:40px}
button{width:100%;padding:14px;background:linear-gradient(135deg,#ff6b6b,#ee5a24);border:none;border-radius:10px;color:#fff;font-size:15px;font-weight:600;cursor:pointer;transition:all .2s}
button:hover{transform:translateY(-2px);box-shadow:0 4px 20px rgba(255,107,107,0.3)}
button:disabled{opacity:0.5;transform:none;cursor:wait}
audio{width:100%;margin-top:12px;border-radius:8px}
.info{font-size:12px;color:#9898b8;margin-top:8px;text-align:center}
.badge{display:inline-block;background:#22223a;border:1px solid #2d2d4a;border-radius:20px;padding:3px 10px;font-size:11px;color:#9898b8;margin-right:4px}
.badge.gpu{border-color:#22c55e;color:#22c55e}
.badge.cpu{border-color:#f59e0b;color:#f59e0b}
.queue-info{font-size:11px;color:#9898b8;margin-top:6px;text-align:center}
.history{margin-top:16px;border-top:1px solid #2d2d4a;padding-top:12px}
.history h3{font-size:13px;color:#9898b8;margin-bottom:8px}
.hist-item{display:flex;align-items:center;gap:8px;padding:6px 0;border-bottom:1px solid #1e1e30}
.hist-item .ht{flex:1;font-size:12px;color:#c8c8e0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.hist-item audio{width:180px;height:28px}
</style></head><body>
<div class="card">
<h1>🎤 Ngọc Huyền Vbee Siêu Cấp Bờ Rồ</h1>
<p class="sub">Sequential Queue Mode
<span class="badge cpu" id="dev-badge">⏳</span>
<span class="badge">22050 Hz</span>
<span class="badge">Single Speaker</span>
</p>
<textarea id="t" placeholder="Nhập văn bản tiếng Việt...">Xin chào các bạn, đây là giọng đọc Ngọc Huyền được tạo bằng trí tuệ nhân tạo</textarea>
<div class="row">
<label>⚡ Speed</label>
<input type="range" id="s" min="0.5" max="2.0" step="0.1" value="1.0" oninput="document.getElementById('sv').textContent=this.value+'x'">
<span class="val" id="sv">1.0x</span>
</div>
<button id="btn" onclick="gen()">▶ Generate</button>
<audio id="a" controls style="display:none"></audio>
<div class="info" id="info"></div>
<div class="queue-info" id="qinfo"></div>
<div class="history" id="hist-wrap" style="display:none">
<h3>📋 History</h3>
<div id="hist"></div>
</div>
</div>
<script>
const hist=[];
async function gen(){
    const btn=document.getElementById('btn'),t=document.getElementById('t').value.trim(),s=document.getElementById('s').value;
    if(!t)return;
    btn.disabled=true;btn.textContent='⏳ Đang xử lý (tuần tự)...';
    const t0=Date.now();
    try{
        const r=await fetch('/api/tts',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:t,speed:parseFloat(s)})});
        if(!r.ok){const e=await r.json();throw new Error(e.error)}
        const blob=await r.blob(),url=URL.createObjectURL(blob),dt=((Date.now()-t0)/1000).toFixed(2);
        const inferT=r.headers.get('X-Inference-Time')||dt;
        const pending=r.headers.get('X-Queue-Pending')||'0';
        const a=document.getElementById('a');a.src=url;a.style.display='block';a.play();
        document.getElementById('info').textContent=`✅ ${(blob.size/1024).toFixed(1)} KB — inference ${inferT}s`;
        document.getElementById('qinfo').textContent=`📊 Queue pending: ${pending}`;
        hist.unshift({text:t.substring(0,60),url,size:blob.size,time:dt});
        if(hist.length>10)hist.pop();
        renderHist();
    }catch(e){document.getElementById('info').textContent='❌ '+e.message}
    btn.disabled=false;btn.textContent='▶ Generate';
}
function renderHist(){
    const w=document.getElementById('hist-wrap'),h=document.getElementById('hist');
    if(hist.length===0){w.style.display='none';return}
    w.style.display='block';
    h.innerHTML=hist.map(i=>`<div class="hist-item"><span class="ht">${i.text}</span><audio src="${i.url}" controls></audio></div>`).join('');
}
// Check device on load
fetch('/api/info').then(r=>r.json()).then(d=>{
    const b=document.getElementById('dev-badge');
    b.textContent=d.device||'Ready';
    if(d.device&&d.device.includes('GPU')){
        b.className='badge gpu';
    }else{
        b.className='badge cpu';
    }
    if(d.queue){
        document.getElementById('qinfo').textContent=`📊 Total: ${d.queue.total} | Done: ${d.queue.completed} | Errors: ${d.queue.errors} | Pending: ${d.queue.pending}`;
    }
}).catch(()=>{});
</script></body></html>"""
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(html.encode())


# ─── Threaded HTTP Server (chấp nhận nhiều kết nối đồng thời, nhưng inference vẫn tuần tự) ───
from socketserver import ThreadingMixIn
class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


if __name__ == '__main__':
    print("=" * 55, flush=True)
    print("  🎤 Ngọc Huyền Vbee — Siêu Cấp Bờ Rồ Server", flush=True)
    print("  📦 Sequential Queue Mode (1 request at a time)", flush=True)
    print("=" * 55, flush=True)
    print(f"  Port    : {PORT}", flush=True)
    print(f"  Model   : {MODEL_DIR}", flush=True)
    print(f"  Device  : {'GPU (CUDA)' if USE_GPU else 'CPU (' + str(os.cpu_count()) + ' cores)'}", flush=True)
    print(f"  URL     : http://localhost:{PORT}", flush=True)
    print("=" * 55, flush=True)

    get_tts()  # Warm up — load model vào RAM

    server = ThreadedHTTPServer(('0.0.0.0', PORT), VITSHandler)
    print(f"\n[VITS] 🎤 Server ready! → http://localhost:{PORT}", flush=True)
    print(f"[VITS] 📋 Requests are processed sequentially (queue)\n", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[VITS] Server stopped.", flush=True)
        _inference_queue.put(None)  # Tắt worker thread
