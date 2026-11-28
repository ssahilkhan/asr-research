import sherpa_onnx
import soundfile as sf
import time
import os

model_dir = r'D:\Professional\DeepInfinity\Model Building\offline_Models\sherpa_onnx\sherpa-onnx-medasr-ctc-en-int8-2025-12-25'
recognizer = sherpa_onnx.OfflineRecognizer.from_medasr_ctc(
    model=str(model_dir + '/model.int8.onnx'),
    tokens=str(model_dir + '/tokens.txt'),
    num_threads=4,
    decoding_method='greedy_search',
    provider='cpu',
)

test_wavs = [f for f in os.listdir(model_dir + '/test_wavs') if f.endswith('.wav')]
print(f"Testing {len(test_wavs)} files...\n")

for wav in sorted(test_wavs):
    path = os.path.join(model_dir + '/test_wavs', wav)
    audio, sr = sf.read(path, dtype='float32', always_2d=True)
    audio = audio[:, 0]
    duration = len(audio) / sr
    
    start = time.time()
    stream = recognizer.create_stream()
    stream.accept_waveform(sr, audio)
    recognizer.decode_stream(stream)
    elapsed = time.time() - start
    
    rtf = elapsed / duration if duration > 0 else 0
    print(f"{wav}: {duration:.2f}s audio, {elapsed:.3f}s inference, RTF={rtf:.3f}")
    print(f"  Text: {stream.result.text[:100]}...")
    print()