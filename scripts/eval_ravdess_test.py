
import torch, torch.nn as nn, pandas as pd, numpy as np, librosa
from pathlib import Path
from sklearn.metrics import accuracy_score

EMOTION_MAP = {'neutral':0,'happy':1,'sad':2,'angry':3,'fear':4,'fearful':4,'disgust':5,
               'calm':None,'surprised':None,'pleasant_surprise':None}

def feat(p):
    try:
        a,_ = librosa.load(p, sr=16000, duration=2.5, mono=True)
        t = 40000
        a = np.pad(a,(0,max(0,t-len(a))))[:t]
        m = librosa.feature.mfcc(y=a, sr=16000, n_mfcc=40, n_fft=512, hop_length=256)
        m = m[:, :125] if m.shape[1] > 125 else np.pad(m, ((0,0),(0,125-m.shape[1])))
        m = (m-m.mean())/(m.std()+1e-8)
        return torch.FloatTensor(m).unsqueeze(0).unsqueeze(0)
    except: return torch.zeros(1,1,40,125)

class CNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.conv1=nn.Conv2d(1,32,3,padding=1); s.bn1=nn.BatchNorm2d(32); s.pool=nn.MaxPool2d(2)
        s.conv2=nn.Conv2d(32,64,3,padding=1); s.bn2=nn.BatchNorm2d(64)
        s.conv3=nn.Conv2d(64,128,3,padding=1); s.bn3=nn.BatchNorm2d(128)
        s.gap=nn.AdaptiveAvgPool2d((1,1))
        s.classifier=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Dropout(0.3),nn.Linear(64,6))
    def forward(s,x):
        x=s.pool(torch.relu(s.bn1(s.conv1(x))))
        x=s.pool(torch.relu(s.bn2(s.conv2(x))))
        x=s.pool(torch.relu(s.bn3(s.conv3(x))))
        x=s.gap(x).view(x.size(0),-1)
        return s.classifier(x)

model = CNN(); model.load_state_dict(torch.load('best_model_6class.pth', map_location='cpu')['model_state_dict']); model.eval()

df = pd.read_csv('data/splits/test_split.csv')
preds, labels = [], []
for _, r in df.iterrows():
    lbl = EMOTION_MAP.get(r['emotion_label'])
    if lbl is None: continue
    with torch.no_grad(): _, p = model(feat(r['file_path_audio'])).max(1)
    preds.append(p.item()); labels.append(lbl)

acc = 100 * accuracy_score(labels, preds)
print(f'RAVDESS unseen-actor accuracy: {acc:.2f}%  (n={len(labels)})')
