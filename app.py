import streamlit as st
import pandas as pd
import numpy as np
import re

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import plotly.express as px

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Resume Screening System",
    page_icon="📄",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.block-container {
    padding-top: 1rem;
}

.metric-card {
    background-color:#1e1e1e;
    padding:20px;
    border-radius:15px;
    text-align:center;
}

.rank-card{
    border-left:5px solid #00d4ff;
    padding:15px;
    border-radius:10px;
    margin-bottom:10px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("📄 AI Resume Screening & Candidate Ranking System")

st.markdown(
"""
Automatically analyze resumes, compare them with a job description,
identify skill gaps, and rank candidates based on role fit.
"""
)

# --------------------------------------------------
# SKILLS DATABASE
# --------------------------------------------------

SKILLS = [
    "python","java","c++","sql","mysql",
    "mongodb","html","css","javascript",
    "react","nodejs","django","flask",
    "machine learning","deep learning",
    "tensorflow","pytorch","nlp",
    "data analysis","pandas","numpy",
    "scikit","power bi","tableau",
    "excel","git","github",
    "aws","azure","docker"
]

# --------------------------------------------------
# CLEANING
# --------------------------------------------------

stop_words = set(stopwords.words("english"))

def clean_text(text):

    text = str(text)

    text = re.sub(r"http\\S+", " ", text)
    text = re.sub(r"www\\S+", " ", text)
    text = re.sub(r"@\\S+", " ", text)

    text = re.sub(r"[^a-zA-Z ]", " ", text)

    text = text.lower()

    words = text.split()

    words = [
        w for w in words
        if w not in stop_words
    ]

    return " ".join(words)

# --------------------------------------------------
# SKILL EXTRACTION
# --------------------------------------------------

def extract_skills(text):

    found = []

    text = text.lower()

    for skill in SKILLS:
        if skill in text:
            found.append(skill)

    return found

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("⚙️ Configuration")

uploaded_file = st.sidebar.file_uploader(
    "Upload Resume Dataset",
    type=["csv"]
)

job_description = st.sidebar.text_area(
    "Paste Job Description",
    height=250
)

analyze = st.sidebar.button(
    "🚀 Analyze Candidates"
)

# --------------------------------------------------
# PROCESSING
# --------------------------------------------------

if analyze:

    if uploaded_file is None:

        st.error("Please upload Resume.csv")
        st.stop()

    if len(job_description.strip()) == 0:

        st.error("Please enter Job Description")
        st.stop()

    # ----------------------------

    df = pd.read_csv(uploaded_file)

    df["clean_resume"] = df["Resume_str"].apply(
        clean_text
    )

    df["skills_found"] = df[
        "clean_resume"
    ].apply(extract_skills)

    required_skills = extract_skills(
        job_description
    )

    documents = (
        [job_description]
        + list(df["clean_resume"])
    )

    vectorizer = TfidfVectorizer(
        max_features=5000
    )

    matrix = vectorizer.fit_transform(
        documents
    )

    similarity = cosine_similarity(
        matrix[0:1],
        matrix[1:]
    )

    df["score"] = (
        similarity.flatten() * 100
    )

    def skill_match(candidate):

        matched = len(
            set(candidate)
            &
            set(required_skills)
        )

        total = max(
            len(required_skills),
            1
        )

        return round(
            matched / total * 100,
            2
        )

    df["skill_match_percent"] = df[
        "skills_found"
    ].apply(skill_match)

    def missing(candidate):

        return list(
            set(required_skills)
            -
            set(candidate)
        )

    df["missing_skills"] = df[
        "skills_found"
    ].apply(missing)

    df = df.sort_values(
        by="score",
        ascending=False
    )

    df = df.reset_index(
        drop=True
    )

    df["Rank"] = df.index + 1

    # --------------------------------------------------
    # KPI SECTION
    # --------------------------------------------------

    top_score = round(
        df.iloc[0]["score"],
        2
    )

    avg_score = round(
        df["score"].mean(),
        2
    )

    total_resumes = len(df)

    total_skills = len(
        required_skills
    )

    c1,c2,c3,c4 = st.columns(4)

    c1.metric(
        "🏆 Top Score",
        f"{top_score}%"
    )

    c2.metric(
        "📂 Resumes",
        total_resumes
    )

    c3.metric(
        "📊 Avg Score",
        avg_score
    )

    c4.metric(
        "🛠 Required Skills",
        total_skills
    )

    st.divider()

    # --------------------------------------------------
    # TOP CANDIDATES
    # --------------------------------------------------

    st.subheader(
        "🥇 Top Ranked Candidates"
    )

    st.dataframe(
        df[
            [
                "Rank",
                "Category",
                "score",
                "skill_match_percent"
            ]
        ].head(20),
        use_container_width=True
    )

    # --------------------------------------------------
    # CHARTS
    # --------------------------------------------------

    col1,col2 = st.columns(2)

    with col1:

        fig = px.bar(
            df.head(10),
            x="Rank",
            y="score",
            title="Top 10 Candidates"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig2 = px.histogram(
            df,
            x="score",
            nbins=20,
            title="Score Distribution"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    # --------------------------------------------------
    # BEST CANDIDATE
    # --------------------------------------------------

    st.subheader(
        "⭐ Best Candidate Analysis"
    )

    best = df.iloc[0]

    st.success(
        f"Rank #{best['Rank']} | Score: {best['score']:.2f}%"
    )

    c1,c2 = st.columns(2)

    with c1:

        st.write(
            "### Skills Found"
        )

        st.write(
            best["skills_found"]
        )

    with c2:

        st.write(
            "### Missing Skills"
        )

        st.write(
            best["missing_skills"]
        )

    # --------------------------------------------------
    # DOWNLOAD REPORT
    # --------------------------------------------------

    csv = df.to_csv(
        index=False
    )

    st.download_button(
        label="📥 Download Recruiter Report",
        data=csv,
        file_name="recruiter_report.csv",
        mime="text/csv"
    )

else:

    st.info(
        "Upload Resume Dataset and Job Description to begin analysis."
    )