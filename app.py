import os, json, tempfile, subprocess, shutil
import numpy as np
import soundfile as sf
import onnxruntime as ort
try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = "ffmpeg"
from flask import Flask, request, jsonify, render_template_string, send_file
try:
    from g2pk import G2p  # Linux
except ImportError:
    from g2pkk import G2p  # Windows-compatible fallback
from jamo import h2j, j2hcj

app = Flask(__name__)


g2p = G2p()

ONSET_MAP = {
    'ᄀ':'G', 'ᄁ':'GG', 'ᄂ':'N', 'ᄃ':'D', 'ᄄ':'DD',
    'ᄅ':'R', 'ᄆ':'M', 'ᄇ':'B', 'ᄈ':'BB', 'ᄉ':'S',
    'ᄊ':'SS', 'ᄋ':'', 'ᄌ':'J', 'ᄍ':'JJ', 'ᄎ':'CHh',
    'ᄏ':'Kh', 'ᄐ':'Th', 'ᄑ':'Ph', 'ᄒ':'H'
}

VOWEL_MAP = {
    'ᅡ':'A', 'ᅢ':'E', 'ᅣ':'iA', 'ᅤ':'iE', 'ᅥ':'EO',
    'ᅦ':'E', 'ᅧ':'iEO', 'ᅨ':'iE', 'ᅩ':'O', 'ᅪ':'oA',
    'ᅫ':'oE', 'ᅬ':'oE', 'ᅭ':'iO', 'ᅮ':'U', 'ᅯ':'uEO',
    'ᅰ':'uEO', 'ᅱ':'uI', 'ᅲ':'iU', 'ᅳ':'EU', 'ᅴ':'euI',
    'ᅵ':'I'
}

CODA_MAP = {
    'ᆨ':'k', 'ᆩ':'k', 'ᆪ':'k', 'ᆫ':'N', 'ᆬ':'N',
    'ᆭ':'N', 'ᆮ':'t', 'ᆯ':'L', 'ᆰ':'L', 'ᆱ':'M',
    'ᆲ':'L', 'ᆳ':'L', 'ᆴ':'L', 'ᆵ':'p', 'ᆶ':'L',
    'ᆷ':'M', 'ᆸ':'p', 'ᆹ':'p', 'ᆺ':'t', 'ᆻ':'t',
    'ᆼ':'NG', 'ᆽ':'t', 'ᆾ':'t', 'ᆿ':'k', 'ᇀ':'t',
    'ᇁ':'p', 'ᇂ':'t'
}

def reference_phones(sentence):
    pronunciation = g2p(sentence)
    result = []

    for char in pronunciation:
        parts = list(h2j(char))

        if len(parts) < 2:
            continue

        result.append(ONSET_MAP.get(parts[0], '?'))
        result.append(VOWEL_MAP.get(parts[1], '?'))

        if len(parts) == 3:
            result.append(CODA_MAP.get(parts[2], '?'))

    return [phone for phone in result if phone]

MODEL = "./model/onnx/model_quantized.onnx"
VOCAB = json.load(open("./model/vocab.json"))
CONFIG = json.load(open("./model/config.json"))
ID_TO_PHONE = {v: k for k, v in VOCAB.items()}
BLANK = CONFIG.get("pad_token_id", 42)

session = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
print("한국어 음소 모델 로딩 완료!")

HTML = """
<!DOCTYPE html>
<html lang="ko">
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>한국어 발음 분석 MVP</title>
<style>
body {font-family:Arial,sans-serif;max-width:700px;margin:40px auto;
padding:20px;background:#f5f6fa;color:#222}
.card {background:white;padding:24px;border-radius:18px;margin:15px 0}
button {padding:14px 22px;border:0;border-radius:12px;
background:#5b5bd6;color:white;font-size:16px;cursor:pointer;margin:5px 0}
button:disabled {background:#aaa}
input {width:90%;padding:14px;border:1px solid #ccc;border-radius:10px;
font-size:17px}

.align-item {
 display:inline-flex;
 flex-direction:column;
 align-items:center;
 margin:4px;
 padding:6px;
 border-radius:10px;
 background:#f3f3f3;
 min-width:45px;
}
.align-ref {
 font-size:13px;
 color:#777;
}
.align-actual {
 font-size:20px;
 font-weight:bold;
}
.match {background:#d8f3dc;color:#247a38;}
.mismatch {background:#ffe0e0;color:#c62828;}
.missing {background:#fff0c2;color:#9a6700;}
.extra {background:#dceeff;color:#1769aa;}

.phone {display:inline-block;background:#e8e8ff;color:#3838a8;
padding:10px;margin:5px;border-radius:10px;font-size:20px}
#status {margin:15px;font-weight:bold}
.small {color:#777;font-size:14px}
</style>
<body>
<h1>🎤 한국어 발음 분석</h1>
<div class="card">
<p>분석할 문장을 입력해 주세요.</p>
<input id="sentence" value="안녕하세요. 만나서 반갑습니다.">
<br><br>

<button id="record">🎙️ 녹음 시작</button>
<hr>
<p>또는 휴대폰에서 녹음한 음성 파일을 선택하세요.</p>
<input type="file" id="audioFile" accept="audio/*">
<br><br>
<button id="upload">📁 파일 분석하기</button>

<div id="status">녹음 또는 파일 업로드 준비 완료</div>
</div>

<div class="card" id="result" style="display:none">
<h2>음소 분석 결과</h2>

<h3>기준 발음 (입력 문장)</h3>
<div id="referencePhones"></div>

<h3>실제 발음 (인식 결과)</h3>
<div id="phones"></div>

<h3>발음 비교 결과</h3>
<div id="scoreSummary"></div>
<div id="feedback"></div>
<div id="alignment"></div>
<p id="confidence"></p>
<p id="transcript"></p>
<p class="small">
※ 현재 결과는 음소 인식 및 모델 신뢰도이며, 실제 발음 정확도 점수(GOP)는 아닙니다.
</p>
</div>

<script>
let recorder, chunks=[], stream;
const btn=document.getElementById('record');
const status=document.getElementById('status');


function alignPhones(ref, actual) {
 const n = ref.length;
 const m = actual.length;

 const dp = Array.from(
  {length:n+1},
  () => Array(m+1).fill(0)
 );

 for(let i=0;i<=n;i++) dp[i][0]=i;
 for(let j=0;j<=m;j++) dp[0][j]=j;

 for(let i=1;i<=n;i++){
  for(let j=1;j<=m;j++){
   const cost = ref[i-1]===actual[j-1] ? 0 : 1;

   dp[i][j]=Math.min(
    dp[i-1][j-1]+cost,
    dp[i-1][j]+1,
    dp[i][j-1]+1
   );
  }
 }

 let i=n, j=m;
 const result=[];

 while(i>0 || j>0){
  if(i>0 && j>0){
   const cost = ref[i-1]===actual[j-1] ? 0 : 1;

   if(dp[i][j]===dp[i-1][j-1]+cost){
    result.unshift({
     ref:ref[i-1],
     actual:actual[j-1],
     type:cost===0?'match':'mismatch'
    });
    i--;
    j--;
    continue;
   }
  }

  if(i>0 && dp[i][j]===dp[i-1][j]+1){
   result.unshift({
    ref:ref[i-1],
    actual:'—',
    type:'missing'
   });
   i--;
  }else{
   result.unshift({
    ref:'—',
    actual:actual[j-1],
    type:'extra'
   });
   j--;
  }
 }

 return result;
}

function phoneToHangul(phone) {
  const PHONE_KO = {
    'A':'ㅏ', 'B':'ㅂ', 'BB':'ㅃ',
    'CHh':'ㅊ', 'D':'ㄷ', 'DD':'ㄸ',
    'E':'ㅐ/ㅔ', 'EO':'ㅓ', 'EU':'ㅡ',
    'G':'ㄱ', 'GG':'ㄲ', 'H':'ㅎ',
    'I':'ㅣ', 'J':'ㅈ', 'JJ':'ㅉ',
    'Kh':'ㅋ', 'L':'ㄹ', 'M':'ㅁ',
    'N':'ㄴ', 'NG':'ㅇ', 'O':'ㅗ',
    'Ph':'ㅍ', 'R':'ㄹ', 'S':'ㅅ',
    'SS':'ㅆ', 'Th':'ㅌ', 'U':'ㅜ',
    'euI':'ㅢ', 'iA':'ㅑ', 'iE':'ㅒ/ㅖ',
    'iEO':'ㅕ', 'iO':'ㅛ', 'iU':'ㅠ',
    'k':'ㄱ', 'oA':'ㅘ', 'oE':'ㅙ/ㅚ',
    'p':'ㅂ', 't':'ㄷ', 'uEO':'ㅝ/ㅞ',
    'uI':'ㅟ', '|':'·'
  };

  return PHONE_KO[phone] || phone;
}
async function analyzeAudio(blob, filename){
 status.textContent='음성 분석 중...';
 const fd=new FormData();
 fd.append('audio',blob,filename);
 fd.append('sentence',document.getElementById('sentence').value);

 try{
  const res=await fetch('/analyze',{method:'POST',body:fd});
  const data=await res.json();
  if(!res.ok) throw new Error(data.error||'분석 실패');

  document.getElementById('result').style.display='block';
  document.getElementById('referencePhones').innerHTML=
data.reference_phones.map(p=>`<span class="phone">${phoneToHangul(p)}</span>`).join(' ');
  document.getElementById('phones').innerHTML=
data.phones.map(p=>`<span class="phone">${phoneToHangul(p.phone)}</span>`).join(' ');
  const actualPhones = data.phones.map(p=>p.phone);
  const aligned = alignPhones(data.reference_phones, actualPhones);

const total = aligned.length;
const correct = aligned.filter(item => item.type === 'match').length;
const mismatch = aligned.filter(item => item.type === 'mismatch').length;
const missing = aligned.filter(item => item.type === 'missing').length;
const extra = aligned.filter(item => item.type === 'extra').length;

const accuracy = total > 0 ? (correct / total * 100).toFixed(1) : 0;

document.getElementById('scoreSummary').innerHTML = `
  <div style="padding:15px; margin:10px 0; background:#f3f3f3; border-radius:12px;">
    <h3>음소 일치율: ${accuracy}%</h3>
    <p>전체 비교: ${total}개</p>
    <p>일치: ${correct}개</p>
    <p>불일치: ${mismatch}개</p>
    <p>누락: ${missing}개</p>
    <p>추가: ${extra}개</p>
  </div>
`;
  document.getElementById('alignment').innerHTML =
    aligned.map(item => `
      <div class="align-item">
<span class="align-ref">${phoneToHangul(item.ref)}</span>
<span class="align-actual ${item.type}">${phoneToHangul(item.actual)}</span>
      </div>
    `).join(' ');

  const differences = aligned.filter(item => item.type !== 'match');

let feedbackHtml = '<div style="padding:15px; margin:10px 0; background:#fff8e7; border-radius:12px;">';
feedbackHtml += '<h3>🔎 다시 확인할 음소</h3>';

if (differences.length === 0) {
  feedbackHtml += '<p>모든 음소가 일치했어요!</p>';
} else {
  differences.forEach(item => {
    if (item.type === 'mismatch') {
feedbackHtml += '<p>기준: ' + phoneToHangul(item.ref) + ' → 인식: ' + phoneToHangul(item.actual) + '</p>';
    } else if (item.type === 'missing') {
feedbackHtml += '<p>기준 음소 ' + phoneToHangul(item.ref) + ' (누락)</p>';
    } else {
feedbackHtml += '<p>추가 인식 음소: ' + phoneToHangul(item.actual) + '</p>';
    }
  });
}

feedbackHtml += '</div>';
document.getElementById('feedback').innerHTML = feedbackHtml;

document.getElementById('confidence').textContent=
    '음소 인식 신뢰도 평균: '+data.confidence+'%';
document.getElementById('transcript').textContent=
    '인식 음소: '+data.phones.map(p=>phoneToHangul(p.phone)).join(' ');
  status.textContent='분석 완료!';
 }catch(e){
  status.textContent='오류: '+e.message;
 }
}

document.getElementById('upload').onclick=()=>{
 const file=document.getElementById('audioFile').files[0];
 if(!file){
  status.textContent='먼저 음성 파일을 선택해 주세요.';
  return;
 }
 analyzeAudio(file,file.name);
};

btn.onclick=async()=>{
 if(!recorder || recorder.state==='inactive'){
  try {
   stream=await navigator.mediaDevices.getUserMedia({audio:true});
   recorder=new MediaRecorder(stream);
   chunks=[];
   recorder.ondataavailable=e=>chunks.push(e.data);
   recorder.onstop=async()=>{
    const blob=new Blob(chunks,{type:recorder.mimeType});
    await analyzeAudio(blob,'recording.webm');
    stream.getTracks().forEach(t=>t.stop());
   };
   recorder.start();
   btn.textContent='⏹️ 녹음 끝내기';
   status.textContent='녹음 중... 문장을 읽어주세요.';
  }catch(e){
   status.textContent='마이크 권한 오류: '+e.message;
  }
 }else{
  recorder.stop();
  btn.disabled=true;
  btn.textContent='분석 중...';
  setTimeout(()=>{btn.disabled=false;btn.textContent='🎙️ 녹음 시작'},1000);
 }
};
</script>
</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML)

@app.route("/debug-audio")
def debug_audio():
    path = os.path.join(os.path.dirname(__file__), "last_recording.wav")
    if not os.path.exists(path):
        return "녹음 파일이 아직 없습니다.", 404
    return send_file(path, mimetype="audio/wav")

@app.route("/analyze", methods=["POST"])
def analyze():
    sentence = request.form.get("sentence", "").strip()
    reference = reference_phones(sentence) if sentence else []
    if "audio" not in request.files:
        return jsonify(error="음성 파일이 없습니다."), 400

    uploaded = request.files["audio"]
    suffix = os.path.splitext(uploaded.filename)[1] or ".webm"

    with tempfile.TemporaryDirectory() as td:
        source = os.path.join(td, "input" + suffix)
        wav = os.path.join(td, "audio.wav")
        uploaded.save(source)

        cmd = [
            FFMPEG, "-y", "-i", source,
            "-ac", "1", "-ar", "16000",
            "-f", "wav", wav
        ]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            return jsonify(error="음성 변환 실패. 다른 음성 파일을 시도해 주세요."), 500

        saved_wav = os.path.join(os.path.dirname(__file__), "last_recording.wav")
        shutil.copyfile(wav, saved_wav)

        audio, sr = sf.read(wav)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if len(audio) > sr * 20:
            return jsonify(error="녹음은 20초 이내로 해주세요."), 400
        if len(audio) < sr * 0.3:
            return jsonify(error="녹음이 너무 짧습니다."), 400

        print(f"\\n[DEBUG] 샘플레이트: {sr}Hz")
        print(f"[DEBUG] 음성 길이: {len(audio)/sr:.2f}초")
        print(f"[DEBUG] 원본 음량 RMS: {np.sqrt(np.mean(audio**2)):.6f}")
        print(f"[DEBUG] 원본 최대 음량: {np.max(np.abs(audio)):.6f}")

        audio = audio.astype(np.float32)
        audio = (audio - audio.mean()) / (audio.std() + 1e-7)

        logits = session.run(
            ["logits"],
            {"input_values": audio.reshape(1, -1)}
        )[0][0]

        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        ids = probs.argmax(axis=1)

        unique, counts = np.unique(ids, return_counts=True)
        distribution = sorted(
            [(ID_TO_PHONE.get(int(i), str(i)), int(c))
             for i, c in zip(unique, counts)],
            key=lambda x: -x[1]
        )
        print(f"[DEBUG] 출력 프레임 수: {len(ids)}")
        print(f"[DEBUG] 프레임별 음소 분포: {distribution}")
        print(f"[DEBUG] 프레임 최고확률 평균: {probs.max(axis=1).mean():.4f}")

        phones = []
        prev = None
        for i, idx in enumerate(ids):
            idx = int(idx)
            if idx == prev:
                continue
            prev = idx
            if idx == BLANK:
                continue
            name = ID_TO_PHONE.get(idx, "[UNK]")
            confidence = float(probs[i, idx])
            phones.append({"phone": name, "confidence": confidence})

        if not phones:
            return jsonify(error="음성을 인식하지 못했습니다."), 400

        avg = np.mean([p["confidence"] for p in phones])
        transcription = " ".join(p["phone"] for p in phones)

        return jsonify(
            phones=phones,
            confidence=round(float(avg) * 100, 1),
            transcription=transcription,
            reference_text=sentence,
            reference_phones=reference
        )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
