import streamlit as st

from logic import explain, load, train

st.set_page_config(page_title="Spam Shield", page_icon="🛡️")
st.title("🛡️ Spam Shield")


@st.cache_resource(show_spinner="Downloading data and training...")
def get_model():
    return train(load())


try:
    vec, model, (precision, recall) = get_model()
except Exception:
    st.error("Could not download the dataset. Reload the page to try again.")
    st.stop()
a, b = st.columns(2)
a.metric("Spam precision", f"{precision:.1%}")
b.metric("Spam recall", f"{recall:.1%}")
text = st.text_area("Paste a message")
if text.strip():
    prob, words, signs = explain(vec, model, text)
    (st.error if prob >= 0.5 else st.success)(f"{'Likely spam' if prob >= 0.5 else 'Looks safe'}: spam score {prob:.0%}")
    st.progress(float(prob))
    st.write("**Spam-leaning words:**", ", ".join(words) or "none")
    st.write("**Warning signs:**", ", ".join(signs) or "none")
