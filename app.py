import streamlit as st
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import os

# Kendi dosyalarından çekiyoruz
from model import build_model
import config

# Sayfa Ayarları
st.set_page_config(page_title="Bitki Besin Teşhisi", layout="centered")


@st.cache_resource  # Modeli bir kere yükleyip hafızada tutar, her seferinde beklemezsin
def load_my_model():
    checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=config.DEVICE)
    class_names = checkpoint['class_names']

    model = build_model(len(class_names))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(config.DEVICE)
    model.eval()
    return model, class_names


# Başlıklar
st.title("🌱 Akıllı Bitki Koruma Sistemi")
st.write("Yaprak fotoğrafını yükleyin, yapay zeka hastalığı teşhis etsin.")

try:
    model, class_names = load_my_model()

    # Dosya Yükleme Alanı
    uploaded_file = st.file_uploader("Bir yaprak fotoğrafı seçin...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Resmi Göster
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Yüklenen Fotoğraf', use_container_width=True)

        st.write("🔄 Analiz ediliyor...")

        # Preprocessing
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        input_tensor = transform(image).unsqueeze(0).to(config.DEVICE)

        # Tahmin
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, idx = torch.max(probs, 0)

        # Sonuç Ekranı
        result = class_names[idx.item()]
        conf_score = confidence.item() * 100

        st.divider()
        if conf_score > 70:
            st.success(f"**Tahmin:** {result}")
        else:
            st.warning(f"**Tahmin:** {result} (Düşük Güven Oranı)")

        st.metric(label="Güven Oranı", value=f"%{conf_score:.2f}")

        # İleride buraya çözüm önerileri de ekleyebilirsin
        st.info("💡 Not: Teşhis sonrası uygun ilaçlama veya gübreleme yöntemlerini uzmanına danışın.")

except Exception as e:
    st.error(f"Model yüklenirken bir hata oluştu: {e}")