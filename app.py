import streamlit as st
import pandas as pd
import numpy as np
import os  # 👈 이 부분이 누락되어 NameError가 발생했습니다!
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI 진료과 추천 서비스", page_icon="🏥", layout="centered")

@st.cache_resource
def load_model_and_data():
    # 현재 app.py 파일이 있는 디렉토리 경로를 가져옵니다.
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, 'symptoms_data.xlsx')
    
    try:
        df = pd.read_excel(file_path)
    except Exception as e:
        # 에러 발생 시 경로를 화면에 출력하여 디버깅을 돕습니다.
        st.error(f"'{file_path}' 파일을 찾을 수 없습니다. (원인: {e})")
        symptoms_data = [("목이 아프고 콧물이 나와요", "이비인후과"), ("배가 아프고 설사해요", "내과")]
        df = pd.DataFrame(symptoms_data, columns=['symptom', 'department'])

    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    symptom_embeddings = model.encode(df['symptom'].tolist(), show_progress_bar=False)
    return df, model, symptom_embeddings

df, model, symptom_embeddings = load_model_and_data()

def recommend_departments(user_text, top_k=3):
    user_emb = model.encode([user_text])
    sims = cosine_similarity(user_emb, symptom_embeddings)[0]
    actual_top_k = min(top_k, len(df))
    top_idx = np.argsort(sims)[-actual_top_k:][::-1]
    results = []
    for idx in top_idx:
        results.append({
            "department": df.iloc[idx]['department'],
            "symptom": df.iloc[idx]['symptom'],
            "score": float(sims[idx])
        })
    return results

st.title("🏥 AI 맞춤형 진료과 추천 서비스")
st.write(f"현재 데이터베이스에 등록된 증상 개수: **{len(df)}개**")
st.markdown("---")

user_input = st.text_input(
    "어디가 아프신가요? 증상을 자유롭게 적어주세요.",
    placeholder="예: 목이 따갑고 침 삼키기가 힘들어요"
)

top_k = st.sidebar.slider("추천받을 진료과 개수", min_value=1, max_value=5, value=3)

if st.button("진료과 추천받기 🔍"):
    if user_input.strip() == "":
        st.warning("증상을 먼저 입력해 주세요!")
    else:
        with st.spinner("AI가 증상을 분석하고 있습니다..."):
            recommendations = recommend_departments(user_input, top_k=top_k)
        st.success("분석 완료! 아래 진료과 방문을 추천합니다.")
        for i, res in enumerate(recommendations):
            badge_color = "🟢" if res['score'] >= 0.4 else "🟡"
            with st.container():
                st.markdown(f"### {i+1}. {res['department']}")
                st.write(f"{badge_color} **매칭 신뢰도:** {res['score']:.2f}")
                st.caption(f"💡 유사 예시: \"{res['symptom']}\"")
                st.markdown("---")
