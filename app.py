import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Configuration de la page
st.set_page_config(page_title="Classification d'Images", page_icon="🖼️", layout="centered")

# Titre
st.title("🖼️ Classification d'Images Naturelles")
st.markdown("Uploadez une image (bâtiment, forêt, glacier, montagne, mer, rue) et le modèle vous dira de quoi il s'agit.")

# Charger le modèle (mis en cache pour ne pas le recharger à chaque interaction)
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("models/cnn_v1.keras")
    return model

model = load_model()

# Les 6 classes de ton dataset (l'ordre alphabétique utilisé par le dataset Kaggle)
CLASS_NAMES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

# Upload de l'image
uploaded_file = st.file_uploader("Choisissez une image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Afficher l'image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Image uploadée", use_container_width=True)
    
    # Prétraitement (redimensionner à 150x150 comme dans l'entraînement)
    img_resized = image.resize((150, 150))
    img_array = np.array(img_resized) / 255.0  # Normalisation (si tu l'as faite à l'entraînement)
    img_array = np.expand_dims(img_array, axis=0)  # Ajouter la dimension du batch
    
    # Prédiction
    with st.spinner("Analyse en cours..."):
        predictions = model.predict(img_array)
        score = tf.nn.softmax(predictions[0])
    
    # Afficher le résultat principal
    predicted_class = CLASS_NAMES[np.argmax(score)]
    confidence = 100 * np.max(score)
    
    st.success(f"**Prédiction : {predicted_class.upper()}** (Confiance : {confidence:.2f}%)")
    
    # Afficher les probabilités pour toutes les classes
    st.subheader("Probabilités par classe :")
    for i, class_name in enumerate(CLASS_NAMES):
        prob = float(score[i]) * 100
        st.progress(int(prob), text=f"{class_name.capitalize()} : {prob:.2f}%")