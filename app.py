"""
AI Resume Screening Assistant - Main Streamlit Application
A professional ATS that uses semantic AI to screen resumes against job descriptions.
"""

import streamlit as st
import pandas as pd
from typing import List, Dict, Any
import sys
from pathlib import Path

# Add modules directory to path
sys.path.insert(0, str(Path(__file__).parent / "modules"))

from modules.parser import ResumeParser
from modules.embeddings import EmbeddingGenerator
from modules.extractor import SkillExtractor
from modules.scorer import CandidateScorer
from modules.ranking import CandidateRanker
from modules.llm import LLMClient
from modules.visualization import Visualizer
from modules.utils import (
    FileUtils, TextUtils, ValidationUtils, DataUtils, ConfigUtils
)
from modules.constants import (
    ERROR_EMPTY_JD, ERROR_API_KEY, SUCCESS_ANALYSIS, SUCCESS_EXPORT,
    DEFAULT_NOT_FOUND, CHART_COLORS
)


# Page Configuration
st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern dark theme
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #ffffff;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #1e2130;
        padding: 1.5rem;
        border-radius: 10px;
        border: 1px solid #3a3f55;
        margin: 0.5rem;
    }
    .candidate-card {
        background-color: #1e2130;
        padding: 1.5rem;
        border-radius: 10px;
        border: 1px solid #3a3f55;
        margin: 1rem 0;
    }
    .stButton>button {
        background-color: #667eea;
        color: white;
        border-radius: 5px;
        padding: 0.5rem 1rem;
    }
    .stButton>button:hover {
        background-color: #764ba2;
    }
    .success-message {
        color: #4ade80;
        font-weight: bold;
    }
    .error-message {
        color: #f87171;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = []
    if 'job_description' not in st.session_state:
        st.session_state.job_description = ""
    if 'candidates' not in st.session_state:
        st.session_state.candidates = []
    if 'analysis_complete' not in st.session_state:
        st.session_state.analysis_complete = False
    if 'selected_candidate' not in st.session_state:
        st.session_state.selected_candidate = None


def render_header():
    """Render application header."""
    st.markdown('<div class="main-header">🤖 AI Resume Screening Assistant</div>', 
                unsafe_allow_html=True)
    st.markdown('<p style="color: #9ca3af; text-align: center;">'
                'Semantic AI-Powered Applicant Tracking System</p>', 
                unsafe_allow_html=True)
    st.markdown("---")


def render_sidebar():
    """Render sidebar with upload and JD input."""
    with st.sidebar:
        st.header("📁 Upload Resumes")
        
        uploaded_files = st.file_uploader(
            "Upload PDF Resumes",
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload multiple PDF resumes for analysis"
        )
        
        if uploaded_files:
            st.session_state.uploaded_files = uploaded_files
            st.success(f"{len(uploaded_files)} file(s) uploaded")
            
            with st.expander("View Uploaded Files"):
                for file in uploaded_files:
                    st.text(f"📄 {file.name}")
        
        st.markdown("---")
        
        st.header("📝 Job Description")
        job_description = st.text_area(
            "Paste Job Description",
            height=300,
            placeholder="Paste the complete job description here...",
            help="Enter the job description for comparison"
        )
        
        st.session_state.job_description = job_description
        
        st.markdown("---")
        
        st.header("⚙️ Settings")
        
        min_score_filter = st.slider(
            "Minimum Score Filter",
            min_value=0,
            max_value=100,
            value=0,
            help="Filter candidates by minimum overall score"
        )
        
        min_experience = st.slider(
            "Minimum Experience (Years)",
            min_value=0,
            max_value=15,
            value=0,
            help="Filter candidates by minimum years of experience"
        )
        
        st.markdown("---")
        
        st.header("🔍 Search")
        search_term = st.text_input(
            "Search Candidates",
            placeholder="Search by name, skill, or email...",
            help="Search across all candidates"
        )
        
        st.markdown("---")
        
        if st.button("🧹 Clear All", use_container_width=True):
            st.session_state.uploaded_files = []
            st.session_state.job_description = ""
            st.session_state.candidates = []
            st.session_state.analysis_complete = False
            st.session_state.selected_candidate = None
            st.rerun()


def render_analyze_button():
    """Render analyze button in sidebar."""
    with st.sidebar:
        st.markdown("---")
        if st.button("🚀 Analyze Resumes", use_container_width=True, type="primary"):
            if not st.session_state.uploaded_files:
                st.error("Please upload at least one resume")
                return
            
            if not TextUtils.validate_job_description(st.session_state.job_description):
                st.error(ERROR_EMPTY_JD)
                return
            
            with st.spinner("Analyzing resumes... This may take a few minutes."):
                try:
                    analyze_resumes()
                    st.success(SUCCESS_ANALYSIS)
                except Exception as e:
                    st.error(f"Analysis failed: {str(e)}")


def analyze_resumes():
    """Main analysis pipeline."""
    FileUtils.ensure_directories()
    
    parser = ResumeParser()
    embedding_gen = EmbeddingGenerator()
    skill_extractor = SkillExtractor()
    scorer = CandidateScorer()
    ranker = CandidateRanker()
    
    jd_text = st.session_state.job_description
    jd_embedding = embedding_gen.generate_embedding(jd_text)
    jd_skills = skill_extractor.extract_jd_skills(jd_text)
    
    candidates = []
    
    for uploaded_file in st.session_state.uploaded_files:
        try:
            file_path = FileUtils.save_uploaded_file(uploaded_file)
            
            resume_data = parser.parse_resume(file_path)
            resume_embedding = embedding_gen.generate_embedding(resume_data['raw_text'])
            
            resume_skills = skill_extractor.extract_resume_skills(resume_data['raw_text'])
            skill_analysis = skill_extractor.get_skill_gap_analysis(resume_skills, jd_skills)
            
            semantic_similarity = embedding_gen.compute_cosine_similarity(
                resume_embedding, jd_embedding
            )
            semantic_score = embedding_gen.get_similarity_percentage(semantic_similarity)
            
            scores = scorer.calculate_candidate_scores(
                resume_data, semantic_score, skill_analysis['skill_match_score']
            )
            
            candidate = DataUtils.merge_candidate_data(resume_data, scores, skill_analysis)
            candidate['filename'] = uploaded_file.name
            candidate['file_path'] = file_path
            
            candidates.append(candidate)
            
        except Exception as e:
            st.warning(f"Failed to process {uploaded_file.name}: {str(e)}")
            continue
    
    ranked_candidates = ranker.rank_candidates(candidates)
    st.session_state.candidates = ranked_candidates
    st.session_state.analysis_complete = True


def render_dashboard_metrics(stats: Dict[str, Any]):
    """Render dashboard metrics cards."""
    st.subheader("📊 Dashboard Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Candidates",
            stats['total_candidates'],
            delta_color="normal"
        )
    
    with col2:
        st.metric(
            "Highest Score",
            f"{stats['highest_score']}%",
            delta_color="normal"
        )
    
    with col3:
        st.metric(
            "Average Score",
            f"{stats['average_score']}%",
            delta_color="normal"
        )
    
    with col4:
        st.metric(
            "Lowest Score",
            f"{stats['lowest_score']}%",
            delta_color="normal"
        )
    
    st.markdown("---")
    
    col5, col6, col7 = st.columns(3)
    
    with col5:
        st.metric(
            "Strong Fit",
            stats['strong_fit_count'],
            delta_color="normal"
        )
    
    with col6:
        st.metric(
            "Moderate Fit",
            stats['moderate_fit_count'],
            delta_color="normal"
        )
    
    with col7:
        st.metric(
            "Weak Fit",
            stats['weak_fit_count'],
            delta_color="normal"
        )


def render_ranking_table(candidates: List[Dict[str, Any]]):
    """Render candidate ranking table."""
    st.subheader("🏆 Candidate Rankings")
    
    if not candidates:
        st.info("No candidates to display")
        return
    
    ranker = CandidateRanker()
    df = ranker.generate_ranking_table(candidates)
    
    def highlight_recommendation(row):
        recommendation = row['Recommendation']
        if recommendation == 'Strong Fit':
            return ['background-color: #166534'] * len(row)
        elif recommendation == 'Moderate Fit':
            return ['background-color: #854d0e'] * len(row)
        else:
            return ['background-color: #7f1d1d'] * len(row)
    
    styled_df = df.style.apply(highlight_recommendation, axis=1)
    
    st.dataframe(
        styled_df,
        use_container_width=True,
        height=400,
        hide_index=True
    )


def render_charts(candidates: List[Dict[str, Any]]):
    """Render visualization charts."""
    st.subheader("📈 Analytics & Charts")
    
    if not candidates:
        st.info("No data to display charts")
        return
    
    visualizer = Visualizer()
    
    col1, col2 = st.columns(2)
    
    with col1:
        bar_chart = visualizer.create_bar_chart(candidates[:15], "Candidate Scores")
        st.plotly_chart(bar_chart, use_container_width=True)
    
    with col2:
        histogram = visualizer.create_histogram(candidates, "Score Distribution")
        st.plotly_chart(histogram, use_container_width=True)
    
    col3, col4 = st.columns(2)
    
    with col3:
        fit_pie = visualizer.create_fit_distribution_pie(candidates, "Fit Category Distribution")
        st.plotly_chart(fit_pie, use_container_width=True)
    
    with col4:
        comparison_chart = visualizer.create_score_comparison_chart(candidates[:10], "Score Components")
        st.plotly_chart(comparison_chart, use_container_width=True)


def render_candidate_cards(candidates: List[Dict[str, Any]]):
    """Render expandable candidate cards."""
    st.subheader("👤 Candidate Details")
    
    if not candidates:
        st.info("No candidates to display")
        return
    
    for candidate in candidates[:10]:
        with st.expander(f"#{candidate.get('rank', 0)} - {candidate.get('name', 'Unknown')} "
                        f"({candidate.get('overall_score', 0)}% - {candidate.get('fit_category', 'Unknown')})"):
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f"**📧 Email:** {candidate.get('email', DEFAULT_NOT_FOUND)}")
                st.markdown(f"**📱 Phone:** {candidate.get('phone', DEFAULT_NOT_FOUND)}")
                st.markdown(f"**🔗 LinkedIn:** {candidate.get('linkedin', DEFAULT_NOT_FOUND)}")
            
            with col2:
                st.markdown(f"**💼 Skills:** {candidate.get('skills', DEFAULT_NOT_FOUND)}")
                st.markdown(f"**🎓 Education:** {candidate.get('education', DEFAULT_NOT_FOUND)[:100]}...")
                st.markdown(f"**⏱️ Experience:** {candidate.get('experience_years', 0)} years")
            
            with col3:
                st.markdown(f"**📊 Semantic Score:** {candidate.get('semantic_score', 0)}%")
                st.markdown(f"**🎯 Skill Match:** {candidate.get('skill_match_score', 0)}%")
                st.markdown(f"**📈 Overall Score:** {candidate.get('overall_score', 0)}%")
            
            st.markdown("---")
            
            col4, col5 = st.columns(2)
            
            with col4:
                st.markdown("**✅ Matched Skills:**")
                matched = candidate.get('matched_skills', [DEFAULT_NOT_FOUND])
                st.markdown(', '.join(matched) if isinstance(matched, list) else str(matched))
            
            with col5:
                st.markdown("**❌ Missing Skills:**")
                missing = candidate.get('missing_skills', [DEFAULT_NOT_FOUND])
                st.markdown(', '.join(missing) if isinstance(missing, list) else str(missing))
            
            if st.button(f"View Full Resume - {candidate.get('name', 'Unknown')}", 
                        key=f"view_{candidate.get('filename')}"):
                st.session_state.selected_candidate = candidate
                st.rerun()


def render_resume_viewer():
    """Render resume text viewer."""
    if st.session_state.selected_candidate:
        candidate = st.session_state.selected_candidate
        
        st.subheader(f"📄 Resume: {candidate.get('name', 'Unknown')}")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.text_area(
                "Resume Content",
                candidate.get('raw_text', 'No content available'),
                height=500,
                disabled=True
            )
        
        with col2:
            st.markdown("### Quick Info")
            st.markdown(f"**Name:** {candidate.get('name', DEFAULT_NOT_FOUND)}")
            st.markdown(f"**Email:** {candidate.get('email', DEFAULT_NOT_FOUND)}")
            st.markdown(f"**Score:** {candidate.get('overall_score', 0)}%")
            st.markdown(f"**Fit:** {candidate.get('fit_category', 'Unknown')}")
        
        if st.button("← Back to Rankings"):
            st.session_state.selected_candidate = None
            st.rerun()


def render_export_section(candidates: List[Dict[str, Any]]):
    """Render export functionality."""
    st.subheader("📥 Export Data")
    
    if not candidates:
        st.info("No data to export")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📊 Export to CSV", use_container_width=True):
            try:
                ranker = CandidateRanker()
                df = ranker.generate_ranking_table(candidates)
                
                csv = df.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name="candidate_rankings.csv",
                    mime="text/csv"
                )
                st.success(SUCCESS_EXPORT)
            except Exception as e:
                st.error(f"Export failed: {str(e)}")


def render_llm_analysis():
    """Render LLM-powered analysis section."""
    if not st.session_state.analysis_complete or not st.session_state.candidates:
        return
    
    st.subheader("🤖 AI-Powered Analysis")
    
    if not ConfigUtils.check_api_key():
        st.warning("GEMINI_API_KEY not configured. Add it to .env file for AI analysis.")
        return
    
    candidate_names = [c.get('name', 'Unknown') for c in st.session_state.candidates]
    selected_name = st.selectbox("Select candidate for AI analysis", candidate_names)
    
    selected_candidate = next(
        (c for c in st.session_state.candidates if c.get('name') == selected_name),
        None
    )
    
    if selected_candidate and st.button("Generate AI Analysis", use_container_width=True):
        with st.spinner("Generating AI analysis..."):
            try:
                llm_client = LLMClient()
                analysis = llm_client.analyze_candidate(
                    selected_candidate.get('raw_text', ''),
                    st.session_state.job_description
                )
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### 💪 Strengths")
                    st.write(analysis.get('strengths', 'Not available'))
                    
                    st.markdown("### ⚠️ Weaknesses")
                    st.write(analysis.get('weaknesses', 'Not available'))
                
                with col2:
                    st.markdown("### ❌ Missing Skills")
                    st.write(analysis.get('missing_skills', 'Not available'))
                    
                    st.markdown("### 🎯 Recommendation")
                    st.write(analysis.get('recommendation', 'Not available'))
                
                st.markdown("### ❓ Interview Questions")
                st.write(analysis.get('interview_questions', 'Not available'))
                
                summary = llm_client.generate_summary(
                    selected_candidate,
                    st.session_state.job_description
                )
                
                st.markdown("### 📝 Professional Summary")
                st.write(summary)
                
            except Exception as e:
                st.error(f"AI analysis failed: {str(e)}")


def main():
    """Main application entry point."""
    initialize_session_state()
    render_header()
    render_sidebar()
    render_analyze_button()
    
    if st.session_state.selected_candidate:
        render_resume_viewer()
        return
    
    if st.session_state.analysis_complete and st.session_state.candidates:
        ranker = CandidateRanker()
        
        # Apply filters
        min_score = st.session_state.get('min_score_filter', 0)
        min_exp = st.session_state.get('min_experience', 0)
        search_term = st.session_state.get('search_term', '')
        
        filtered_candidates = ranker.filter_candidates(
            st.session_state.candidates,
            min_score=min_score,
            min_experience=min_exp
        )
        
        if search_term:
            filtered_candidates = ranker.search_candidates(filtered_candidates, search_term)
        
        stats = ranker.generate_summary_stats(filtered_candidates)
        
        render_dashboard_metrics(stats)
        render_charts(filtered_candidates)
        render_ranking_table(filtered_candidates)
        render_candidate_cards(filtered_candidates)
        render_export_section(filtered_candidates)
        render_llm_analysis()
    
    else:
        st.info("👈 Upload resumes and enter a job description to begin analysis")


if __name__ == "__main__":
    main()
