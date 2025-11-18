import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# --- 1. Configurazione Pagina ---
st.set_page_config(page_title="Previsione Elementi", page_icon="🧪")
st.title("🧪 Predict: Metallo, Non Metallo o Gas Nobile?")

# --- 2. Caricamento e Addestramento ---
@st.cache_data
def get_model():
    try:
        # Carica il CSV (la riga 1 è l'header, sep è ;)
        df = pd.read_csv('nonn.csv', sep=';', header=1)
        
        # Pulisce i nomi delle colonne
        df.columns = [c.strip() for c in df.columns]
        
        X = df[['Gruppo', 'Periodo', 'Stato', 'Conduttivita']]
        y = df['Tipo']
        
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X, y)
        return clf, df
    except FileNotFoundError:
        st.error("ERRORE: File 'nonn.csv' non trovato! Assicurati che sia nella stessa cartella dell'app.py.")
        st.stop()
    except Exception as e:
        st.error(f"Errore durante l'elaborazione del file: {e}")
        st.stop()

model, df = get_model()

# Checkbox: "Mostra preview dataset"
if st.checkbox("Mostra preview dataset"):
    st.dataframe(df.head())

st.divider()

# --- 3. Interfaccia Utente (Input) ---
st.markdown("### Inserisci i parametri")

col1, col2 = st.columns(2)

with col1:
    gruppo_user = st.number_input("Gruppo (1-18)", min_value=1, max_value=18, value=1)
    periodo_user = st.number_input("Periodo (1-7)", min_value=1, max_value=7, value=1)

with col2:
    stato_user = st.selectbox("Stato", ["solido", "liquido", "gas"])
    conduttivita_user = st.selectbox("Conduttività", ["alta", "bassa"])

# --- 4. Logica e Previsione ---

# Bottone: "Predict"
if st.button("Predict"):
    
    # 1. Normalizzazione Gruppo: (Gruppo - 1) / 17
    gruppo_norm = (gruppo_user - 1) / 17
    
    # 2. Normalizzazione Periodo: (Periodo - 1) / 6
    periodo_norm = (periodo_user - 1) / 6
    
    # 3. Logica Stato (gas = 1.0, altro = 0.0)
    stato_norm = 1.0 if stato_user == "gas" else 0.0
        
    # 4. Logica Conduttività (bassa = 1.0, alta = 0.0)
    conduttivita_norm = 1.0 if conduttivita_user == "bassa" else 0.0

    dati_input = [[gruppo_norm, periodo_norm, stato_norm, conduttivita_norm]]
    
    risultato = model.predict(dati_input)[0]
    
    # Output
    if risultato == "metallo":
        st.success(f"Risultato: **{risultato.upper()}** ")
    elif risultato == "non metallo":
        st.warning(f"Risultato: **{risultato.upper()}** ")
    else:
        st.info(f"Risultato: **{risultato.upper()}** ")