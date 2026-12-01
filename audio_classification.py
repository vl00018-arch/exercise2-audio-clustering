"""
EXERCISE 2.1 - Replicability: audio classification using spectrograms
DSCI 101 Final Exam

Source replicated:
  https://www.geeksforgeeks.org/nlp/audio-classification-using-spectrograms/

Dataset: "Barbie vs Puppy" (.wav files in two class folders)
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

DATA_DIR = Path("barbie_vs_puppy")
SR = 22050          # resample every clip to this sample rate
DURATION = 3.0      # the tutorial keeps only the first 3 seconds of each clip
N_MELS = 128        # number of mel frequency bands
RANDOM_STATE = 42

# ---------------------------------------------------------------
# 1. Turn one audio file into a mel spectrogram in decibels
# ---------------------------------------------------------------
def spectrogram_of(path):
    signal, sr = librosa.load(path, sr=SR, duration=DURATION)

    mel = librosa.feature.melspectrogram(
        y=signal,          # the raw waveform
        sr=sr,             # sample rate, needed to map Hz onto mel bands
        n_fft=2048,        # FFT window: 2048 samples ~ 93 ms at 22050 Hz
        hop_length=512,    # step between windows ~ 23 ms
        n_mels=N_MELS,     # how many mel bands to produce
    )
    return librosa.power_to_db(mel, ref=np.max)   # power -> decibels


# ---------------------------------------------------------------
# 2. Walk the folders and collect every spectrogram
# ---------------------------------------------------------------
specs, labels, paths = [], [], []

for class_dir in sorted(p for p in DATA_DIR.iterdir() if p.is_dir()):
    wavs = sorted(class_dir.glob("*.wav"))
    print(f"{class_dir.name:>10}: {len(wavs)} files")
    for wav in wavs:
        specs.append(spectrogram_of(wav))
        labels.append(class_dir.name)
        paths.append(wav)

labels = np.array(labels)
print(f"\nLoaded {len(specs)} clips")

# ---------------------------------------------------------------
# 3. Pad every spectrogram to the same width
#    Clips have different lengths, so their spectrograms have different
#    numbers of time frames. A classifier needs every row to be the same
#    length, so we pad the short ones with zeros on the right.
# ---------------------------------------------------------------
max_frames = max(s.shape[1] for s in specs)
print(f"Longest spectrogram: {max_frames} time frames")

padded = []
for s in specs:
    pad_width = max_frames - s.shape[1]
    padded.append(np.pad(s, ((0, 0), (0, pad_width)), mode="constant"))

# flatten each 2-D spectrogram into one long 1-D feature vector
X = np.array([p.flatten() for p in padded])
print(f"Feature matrix: {X.shape[0]} clips x {X.shape[1]} features")

# ---------------------------------------------------------------
# 4. Turn the text labels into numbers
#    label_encoder.fit_transform does two jobs in one call:
#      fit       -> learn the sorted list of unique class names
#      transform -> replace each name by its index in that list
# ---------------------------------------------------------------
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(labels)
print("Label mapping:", dict(zip(label_encoder.classes_,
                                 label_encoder.transform(label_encoder.classes_))))
print("Class counts :", np.bincount(y))

# ---------------------------------------------------------------
# 5. Exploratory plots: class balance, waveform and spectrogram per class
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.bar(label_encoder.classes_, np.bincount(y), color=["#C0699B", "#6B8FBF"])
ax.set_title("How many clips per class")
ax.set_ylabel("number of clips")
fig.tight_layout()
fig.savefig("fig3_class_distribution.png", dpi=150)

n_cls = len(label_encoder.classes_)
fig, axes = plt.subplots(2, n_cls, figsize=(6 * n_cls, 7))
axes = np.atleast_2d(axes)
for col, cls in enumerate(label_encoder.classes_):
    first = next(p for p, l in zip(paths, labels) if l == cls)
    sig, sr = librosa.load(first, sr=SR, duration=DURATION)

    librosa.display.waveshow(sig, sr=sr, ax=axes[0, col])
    axes[0, col].set_title(f"waveform: {cls}")

    img = librosa.display.specshow(
        spectrogram_of(first), sr=sr, x_axis="time", y_axis="mel", ax=axes[1, col]
    )
    axes[1, col].set_title(f"mel spectrogram: {cls}")

fig.colorbar(img, ax=axes[1, :], format="%+2.0f dB")
fig.savefig("fig4_waveforms_spectrograms.png", dpi=150, bbox_inches="tight")
print("Saved fig3_class_distribution.png and fig4_waveforms_spectrograms.png")

# ---------------------------------------------------------------
# 6. Train the Gradient Boosting classifier (80 / 20 split)
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"\nTraining on {len(X_train)} clips, testing on {len(X_test)}")
print("Fitting GradientBoostingClassifier (this can take a few minutes)...")

gb = GradientBoostingClassifier(
    n_estimators=100,      # how many small trees are added, one after another
    learning_rate=0.1,     # how much each new tree is allowed to correct
    max_depth=3,           # depth of each tree: 3 keeps them deliberately weak
    subsample=1.0,         # fraction of the rows used to fit each tree
    random_state=RANDOM_STATE,
)
gb.fit(X_train, y_train)

y_pred = gb.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average="weighted")

print("\n" + "=" * 46)
print(f"Accuracy : {acc:.4f}")
print(f"F1-score : {f1:.4f}")
print("=" * 46)
print("\nClassification report:")
print(classification_report(y_test, y_pred,
                            target_names=label_encoder.classes_, digits=3))
print("Confusion matrix (rows = true, cols = predicted):")
print(confusion_matrix(y_test, y_pred))

# ---------------------------------------------------------------
# 7. TRUST BUT VERIFY
# ---------------------------------------------------------------
manual_acc = np.mean(y_pred == y_test)
print(f"\nVerification: sklearn accuracy = {acc:.6f}")
print(f"              counted by hand  = {manual_acc:.6f}")
print(f"              identical        = {np.isclose(acc, manual_acc)}")

# Save the features so the clustering script can reuse them
np.save("features.npy", X)
np.save("labels.npy", y)
print("\nSaved features.npy and labels.npy for audio_clustering.py")

plt.close("all")
