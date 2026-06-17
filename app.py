%%writefile app.py
import streamlit as st
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --- [페이지 기본 설정] ---
st.set_page_config(page_title="AI 진료과 추천 서비스", page_icon="🏥", layout="centered")

# --- [데이터 및 모델 로드] ---
@st.cache_resource
def load_model_and_data():
    # 💡 [수정된 부분] 코랩에 업로드해 둔 엑셀(또는 CSV) 파일을 바로 읽어옵니다.
    # 파일 형식이 csv라면 pd.read_csv('symptoms.csv') 로 변경하세요.
    file_path = 'symptoms data.xlsx'

    try:
        df = pd.read_excel(file_path)
        # 만약 파일 컬럼명이 다르면 여러분의 파일에 맞게 'symptom', 'department'로 수정해야 합니다.
    except Exception as e:
        # 파일이 없을 경우를 대비한 기본 데이터 예외 처리
        st.error(f"코랩 세션에서 '{file_path}' 파일을 찾을 수 없습니다. 기본 데이터를 사용합니다.")
        symptoms_data = [("목이 아프고 콧물이 나와요", "이비인후과"), ("배가 아프고 설사해요", "내과")]
        df = pd.DataFrame(symptoms_data, columns=['symptom', 'department'])

    # 모델 로드 및 데이터 임베딩 미리 계산
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    symptom_embeddings = model.encode(df['symptom'].tolist(), show_progress_bar=False)

    return df, model, symptom_embeddings

df, model, symptom_embeddings = load_model_and_data()

# --- [추천 함수 로직] ---
def recommend_departments(user_text, top_k=3):
    user_emb = model.encode([user_text])
    sims = cosine_similarity(user_emb, symptom_embeddings)[0]

    # 데이터 개수가 top_k보다 적을 경우를 대비해 처리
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

# --- [웹 UI 화면 디자인] ---
st.title("🏥 AI 맞춤형 진료과 추천 서비스")
st.write(f"현재 데이터베이스에 등록된 증상 개수: **{len(df)}개**")
st.markdown("---")

# 사용자 입력창
user_input = st.text_input(
    "어디가 아프신가요? 증상을 자유롭게 적어주세요.",
    placeholder="예: 목이 따갑고 침 삼키기가 힘들어요"
)

# 추천 개수 선택 (사이드바)
top_k = st.sidebar.slider("추천받을 진료과 개수", min_value=1, max_value=5, value=3)

# 분석하기 버튼 및 결과 출력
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
                st.caption(f"💡 시스템 내 유사 예시: \"{res['symptom']}\"")
                st.markdown("---")