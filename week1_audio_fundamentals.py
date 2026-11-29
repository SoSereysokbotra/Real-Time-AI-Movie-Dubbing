import torch
import torchaudio
import torchaudio.transforms as T
import math

def run_audio_lab():
    print("=" * 65)
    print("🎓 WEEK 1 AUDIO FUNDAMENTALS LAB (Signal Processing & Mel Bins)")
    print("=" * 65)

    # 1. SYNTHESIZE A 48 kHz MOVIE-STANDARD AUDIO TENSOR
    # Duration: 3.0 seconds, Sample Rate: 48,000 Hz
    fs_cinema = 48000
    duration_sec = 3.0
    num_samples_48k = int(fs_cinema * duration_sec)
    time_axis = torch.linspace(0, duration_sec, num_samples_48k)

    # Create a compound audio signal:
    # 220 Hz (A3 fundamental pitch) + 1200 Hz (vocal formant resonance)
    waveform_48k = (
        0.6 * torch.sin(2 * math.pi * 220 * time_axis) +
        0.3 * torch.sin(2 * math.pi * 1200 * time_axis)
    ).unsqueeze(0)  # Shape: [1, 144000] (1 channel, 144,000 samples)

    print(f"\n1. Ingested Cinema Audio Stream:")
    print(f"   • Sampling Rate   : {fs_cinema} Hz (Cinema Standard)")
    print(f"   • Tensor Shape    : {list(waveform_48k.shape)} [Channels, Samples]")
    print(f"   • Total Samples   : {num_samples_48k:,} samples")
    print(f"   • Data Type       : {waveform_48k.dtype} (Normalized [-1.0, 1.0])")
    print(f"   • Min / Max Value : {waveform_48k.min():.3f} / {waveform_48k.max():.3f}")

    # 2. RESAMPLE TO 16 kHz (SPEECH AI STANDARD)
    fs_speech = 16000
    resampler = T.Resample(orig_freq=fs_cinema, new_freq=fs_speech)
    waveform_16k = resampler(waveform_48k)

    print(f"\n2. Anti-Aliasing Resampling to Speech Standard:")
    print(f"   • Target Rate     : {fs_speech} Hz (Whisper / VAD Standard)")
    print(f"   • New Tensor Shape: {list(waveform_16k.shape)} [Channels, Samples]")
    print(f"   • New Sample Count: {waveform_16k.shape[1]:,} samples")
    print(f"   • Data Reduction  : {((1 - waveform_16k.shape[1]/num_samples_48k)*100):.1f}% fewer data points for GPU!")

    # 3. COMPUTE 80-CHANNEL MEL-SPECTROGRAM
    # Standard Whisper/VITS configuration: n_fft=400 (25ms), hop_length=160 (10ms), n_mels=80
    n_fft = 400
    hop_length = 160
    n_mels = 80

    mel_transform = T.MelSpectrogram(
        sample_rate=fs_speech,
        n_fft=n_fft,
        win_length=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0
    )

    mel_spectrogram = mel_transform(waveform_16k)
    # Convert power to decibels (log scale)
    amplitude_to_db = T.AmplitudeToDB()
    mel_spectrogram_db = amplitude_to_db(mel_spectrogram)

    print(f"\n3. 2D Mel-Spectrogram Transformation:")
    print(f"   • STFT Window (N_FFT) : {n_fft} samples ({n_fft/fs_speech*1000:.1f} ms frame)")
    print(f"   • Hop Length (Stride) : {hop_length} samples ({hop_length/fs_speech*1000:.1f} ms stride)")
    print(f"   • Mel Frequency Bins  : {n_mels} bins")
    print(f"   • Output 2D Tensor    : {list(mel_spectrogram_db.shape)} [Batch, Mel_Bins, Time_Frames]")
    print(f"   • Total Time Frames   : {mel_spectrogram_db.shape[2]} frames across 3 seconds")

    print("\n" + "=" * 65)
    print("✅ Key Conclusion:")
    print("   1 second of cinema audio has 48,000 raw numbers.")
    print("   Resampled + Mel-warped, it becomes a 2D matrix of shape [80, 100].")
    print("   This is why Speech AI models treat audio like vision/image models!")
    print("=" * 65 + "\n")

if __name__ == "__main__":
    run_audio_lab()
