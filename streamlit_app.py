import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import pandas as pd

# --- 1. DEFINISI MODEL ---
class ASL_CNN(nn.Module):
  def __init__(self):
    super().__init__()
    self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
    self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
    self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
    self.pool = nn.MaxPool2d(2, 2)
    self.fc1 = nn.Linear(64 * 8 * 8, 512)
    self.fc2 = nn.Linear(512, 29)
    self.dropout = nn.Dropout(0.5)

  def forward(self, x):
    x = self.pool(torch.relu(self.conv1(x)))
    x = self.pool(torch.relu(self.conv2(x)))
    x = self.pool(torch.relu(self.conv3(x)))
    x = x.view(x.size(0), -1)
    x = torch.relu(self.fc1(x))
    x = self.dropout(x)
    x = self.fc2(x)
    return x

# --- 2. LOAD MODEL (Pakai Cache biar nggak loading terus) ---
@st.cache_resource
def load_model():
    model = ASL_CNN()
    # Pastiin file .pth ada di folder yang sama
    model.load_state_dict(torch.load('otak_asl3fiks.pth', map_location=torch.device('cpu')))
    model.eval()
    return model

model = load_model()
classes = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
           'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 
           'del', 'nothing', 'space']
transform = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])

# --- 3. TAMPILAN WEB (UI) ---
st.set_page_config(page_title="ASL Translator", page_icon="🤟")

st.title("🤟 ASL Alphabet Translator")
st.write("peragakan salah satu bentuk bahasa isyarat ke kamera, lalu klik shutter")

# Widget Kamera Bawaan Streamlit
img_file = st.camera_input("Ambil Gambar dari Webcam")

if img_file is not None:
    # Buka gambar
    image = Image.open(img_file).convert("RGB")
    
    # --- AUTO CROP BAGIAN TENGAH (Sama kayak Gradio) ---
    width, height = image.size
    min_dim = min(width, height)
    crop_size = int(min_dim * 0.7) 
    left = (width - crop_size) // 2
    top = (height - crop_size) // 2
    right = left + crop_size
    bottom = top + crop_size
    
    image_cropped = image.crop((left, top, right, bottom))
    
    # Tampilkan apa yang dilihat AI
    st.image(image_cropped, caption="Gambar yang dilihat oleh AI (Cropped)", width=250)
    
    with st.spinner("AI sedang memprediksi..."):
        # Prediksi
        img_t = transform(image_cropped).unsqueeze(0)
        with torch.no_grad():
            pred = model(img_t)
            prob = torch.softmax(pred, dim=1)[0]
        
        # Ambil Top 3
        top3_prob, top3_indices = torch.topk(prob, 3)
        
        # Tampilkan hasil
        st.success(f"### Prediksi Utama: **{classes[top3_indices[0]]}** ({top3_prob[0].item()*100:.2f}%)")
        
        # Bikin bar chart probabilitas
        data = {classes[idx]: float(prob[idx]) for idx in top3_indices}
        st.bar_chart(data)