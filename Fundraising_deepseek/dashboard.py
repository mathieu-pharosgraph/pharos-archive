# src/visualization/dashboard.py
import streamlit as st
import pandas as pd
import json
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]   # -> /home/ubuntu/apps/fundraising/src
LOGO = SRC_ROOT / "pharos_logo.png"

st.set_page_config(
    page_title="Fundraising Command Center",
    page_icon=str(LOGO) if LOGO.exists() else "📈",
    layout="wide"
)
if LOGO.exists():
    col_logo, col_title = st.columns([1, 6])
    with col_logo: st.image(str(LOGO), width=140)
    with col_title:
        st.markdown("# Fundraising Command Center")
        
def find_data_files():
    """Find the data files wherever they are located"""
    files_to_find = [
        "current_topics.json",
        "topic_scores.json", 
        "donor_affinities.json",
        "geo_channel_targets.json",
        "fundraising_messaging.json",
        "messaging_by_channel.json"
    ]
    
    found_files = {}
    
    # Search in all possible locations - ADDED THE DOUBLE SRC PATH
    search_paths = [
        Path("src/src/Fundraising/data"),  # ← THIS IS THE KEY FIX
        Path("src/Fundraising/data"),
        Path("src/Fundraising_deepseek/data"),
        Path("data"),
        Path("."),
        Path("src/data"),
        Path("src/Fundraising"),
        Path("src/Fundraising_deepseek")
    ]
    
    for file in files_to_find:
        for search_path in search_paths:
            file_path = search_path / file
            if file_path.exists():
                found_files[file] = file_path
                break
        else:
            found_files[file] = None
    
    return found_files

def load_json_flexible(filename: str):
    """Load JSON file from wherever it's located"""
    file_paths = find_data_files()
    
    if filename not in file_paths or file_paths[filename] is None:
        raise FileNotFoundError(f"File {filename} not found")
    
    return json.loads(file_paths[filename].read_text())

def main():
    st.set_page_config(layout="wide", page_title="Political Fundraising Intelligence", page_icon="🎯")
    
    # Header
    st.title("🎯 Political Fundraising Intelligence Platform")
    st.markdown("### AI-Powered Donor Engagement Optimization")
    st.markdown("---")
    
    # File discovery section
    st.sidebar.header("📁 File Discovery")
    file_paths = find_data_files()
    
    # Show all files found
    for file, path in file_paths.items():
        if path:
            st.sidebar.success(f"✅ **{file}**")
            st.sidebar.caption(f"`{path}`")
        else:
            st.sidebar.error(f"❌ **{file}**")
            st.sidebar.caption("Not found")
    
    # Check if we have the main pipeline files
    required_files = ["current_topics.json", "topic_scores.json", "donor_affinities.json", "geo_channel_targets.json"]
    available_files = [f for f in required_files if file_paths.get(f) is not None]
    missing_files = [f for f in required_files if file_paths.get(f) is None]
    
    if missing_files:
        st.error("### 📋 Missing Pipeline Data")
        st.info(f"""
        **Missing files:** {', '.join(missing_files)}
        **Available files:** {', '.join(available_files) if available_files else 'None'}
        
        **Your files are located at:** `src/src/Fundraising/data/`
        
        **To generate missing data, run:**
        ```bash
        PYTHONPATH=. python src/Fundraising/01_fetch_current_topics.py
        PYTHONPATH=. python src/Fundraising/02_score_topic_activation.py
        PYTHONPATH=. python src/Fundraising/03_map_to_donor_affinities.py
        PYTHONPATH=. python src/Fundraising/04_geo_and_channel_targeting.py
        ```
        """)
    
    # Load available data
    topics = []
    scores = []
    affinities = []
    geo_targets = []
    
    try:
        if file_paths.get("current_topics.json"):
            topics_data = load_json_flexible("current_topics.json")
            topics = topics_data.get("topics", [])
        if file_paths.get("topic_scores.json"):
            scores = load_json_flexible("topic_scores.json")
        if file_paths.get("donor_affinities.json"):
            affinities = load_json_flexible("donor_affinities.json")
        if file_paths.get("geo_channel_targets.json"):
            geo_targets = load_json_flexible("geo_channel_targets.json")
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return
    
    # Create tabs based on available data
    tab_names = ["📊 Overview"]
    
    if topics and scores:
        tab_names.extend(["🔥 Topic Analysis", "🎯 Donor Insights", "🗺️ Geo-Targeting", "💡 Campaign Strategy"])
    
    if file_paths.get("fundraising_messaging.json"):
        tab_names.append("💬 Messaging")
    
    tabs = st.tabs(tab_names)
    
    # Tab 1: Overview
    with tabs[0]:
        st.header("Executive Summary")
        
        with st.expander("📖 What is this dashboard?", expanded=False):
            st.markdown("""
            **Welcome to your AI-powered fundraising intelligence platform!**
            
            This dashboard analyzes current political topics and identifies the most promising fundraising opportunities for your campaign.
            
            **How it works:**
            1. **Scans** recent news and social media for relevant topics
            2. **Scores** each topic based on fundraising potential
            3. **Identifies** the best donor segments for each topic
            4. **Recommends** geographic targeting strategies
            5. **Generates** ready-to-use messaging
            
            All insights are updated automatically as new data becomes available.
            """)
        
        if topics and scores:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                with st.expander("ℹ️ About High-Impact Topics", expanded=False):
                    st.markdown("""
                    **Topics scoring >75/100** on our activation scale.
                    
                    These are urgent, emotionally resonant issues that align perfectly with your campaign's values and have strong donor appeal.
                    
                    *Priority for immediate fundraising efforts.*
                    """)
                high_impact = len([t for t in scores if t.get('activation_score', 0) > 75])
                st.metric("High-Impact Topics", high_impact, "Topics")
            
            with col2:
                with st.expander("ℹ️ About Activation Score", expanded=False):
                    st.markdown("""
                    **Composite score (0-100)** measuring fundraising potential.
                    
                    Based on:
                    - **Urgency** (30%): Time-sensitive nature
                    - **Emotion** (25%): Emotional resonance  
                    - **Identity** (25%): Alignment with values
                    - **Local/National Fit** (20%): Geographic relevance
                    
                    *Higher scores = Better fundraising opportunities*
                    """)
                avg_score = sum(t.get('activation_score', 0) for t in scores) / len(scores) if scores else 0
                st.metric("Avg Activation Score", f"{avg_score:.1f}/100")
            
            with col3:
                with st.expander("ℹ️ About Recommended Channels", expanded=False):
                    st.markdown("""
                    **Optimal communication channels** for each topic.
                    
                    AI-recommended based on:
                    - Donor demographics and preferences
                    - Topic characteristics  
                    - Channel performance data
                    - Campaign resources
                    
                    *Diversified outreach strategy for maximum impact*
                    """)
                total_channels = len(set([ch for a in affinities for ch in a.get('recommended_channels', [])]))
                st.metric("Recommended Channels", total_channels)
            
            with col4:
                with st.expander("ℹ️ About Geo Markets", expanded=False):
                    st.markdown("""
                    **Geographic markets** with highest potential.
                    
                    Includes:
                    - **In-state**: Colorado regions with strong alignment
                    - **Out-of-state**: National donor hubs (NYC, SF, etc.)
                    
                    *Targeted geographic strategy for efficient resource allocation*
                    """)
                st.metric("Geo Markets", len(geo_targets))
            
            # Overview table
            st.subheader("Top Fundraising Opportunities")
            
            with st.expander("ℹ️ About This Table", expanded=False):
                st.markdown("""
                **Prioritized list** of current fundraising topics.
                
                **Columns:**
                - **Topic**: Current issue or theme
                - **Activation Score**: Overall fundraising potential (0-100)
                - **Urgency**: Time sensitivity (0-100)
                - **Emotion**: Emotional resonance (0-100) 
                - **Scope**: Local, national, or both focus
                
                *Start with topics scoring above 75 for immediate action*
                """)
            
            overview_data = []
            for topic, score in zip(topics, scores):
                overview_data.append({
                    "Topic": topic.get('title', 'N/A'),
                    "Activation Score": score.get('activation_score', 0),
                    "Urgency": score.get('scores', {}).get('urgency', 0),
                    "Emotion": score.get('scores', {}).get('emotion', 0),
                    "Scope": topic.get('scope', 'N/A')
                })
            
            df_overview = pd.DataFrame(overview_data)
            st.dataframe(df_overview.sort_values("Activation Score", ascending=False).head(10), use_container_width=True)
        else:
            st.info("No data available. Run the analysis pipeline first.")
    
    # Only show other tabs if data is available
    if len(tabs) > 1:
        # Tab 2: Topic Analysis
        with tabs[1]:
            st.header("Topic Performance Analysis")
            
            with st.expander("📖 Understanding Topic Analysis", expanded=False):
                st.markdown("""
                **Deep dive into why** certain topics perform better for fundraising.
                
                **Key insights:**
                - **Activation Potential**: Overall fundraising score
                - **Urgency vs Emotion Matrix**: How time-sensitive vs emotionally resonant each topic is
                - **Local vs National Fit**: Where each topic resonates most
                
                *Use this to tailor your messaging and targeting strategy*
                """)
            
            analysis_data = []
            for topic, score in zip(topics, scores):
                analysis_data.append({
                    'title': topic.get('title', 'N/A'),
                    'activation_score': score.get('activation_score', 0),
                    'urgency': score.get('scores', {}).get('urgency', 0),
                    'emotion': score.get('scores', {}).get('emotion', 0)
                })
            
            df_analysis = pd.DataFrame(analysis_data)
            
            # Bar chart
            with st.expander("📊 About Activation Scores", expanded=False):
                st.markdown("""
                **Overall fundraising potential** for each topic.
                
                **Interpretation:**
                - **80-100**: Excellent - Immediate priority
                - **60-79**: Good - Strong potential  
                - **40-59**: Moderate - Consider if aligns with strategy
                - **<40**: Low - Probably not worth major effort
                """)
            fig1 = px.bar(df_analysis.sort_values('activation_score', ascending=False).head(8),
                         x='title', y='activation_score', title='Top Topic Activation Potential')
            st.plotly_chart(fig1, use_container_width=True)
            
            # Scatter plot
            with st.expander("📊 About Urgency vs Emotion", expanded=False):
                st.markdown("""
                **Strategic positioning** of each topic.
                
                **Quadrant analysis:**
                - **Top-right**: High urgency + high emotion → Immediate action
                - **Top-left**: High emotion, lower urgency → Inspiring stories
                - **Bottom-right**: High urgency, lower emotion → Fact-based appeals  
                - **Bottom-left**: Lower scores → Consider deprioritizing
                
                *Bubble size = Overall activation score*
                """)
            fig2 = px.scatter(df_analysis, x='urgency', y='emotion', size='activation_score',
                            hover_name='title', title='Urgency vs Emotion Matrix')
            st.plotly_chart(fig2, use_container_width=True)
        
        # Tab 3: Donor Insights
        with tabs[2]:
            st.header("Donor Affinity Insights")
            
            with st.expander("📖 Understanding Donor Segmentation", expanded=False):
                st.markdown("""
                **Who cares about each topic** and how to reach them.
                
                **Key segments:**
                - **Clusters**: Groups of donors with similar interests
                - **Interests**: Specific issues they care about
                - **Demographics**: Age, income, education, location
                - **Channels**: Best ways to reach each segment
                
                *Tailor your messaging to resonate with each group*
                """)
            
            for i, affinity in enumerate(affinities):
                with st.expander(f"🎯 {affinity.get('topic_title', 'Unknown')}"):
                    col1, col2 = st.columns(2)
                    with col1:
                        if affinity.get('clusters'):
                            st.write("**Clusters:**", ", ".join(affinity['clusters'][:3]))
                        if affinity.get('interests'):
                            st.write("**Interests:**", ", ".join(affinity['interests'][:5]))
                    with col2:
                        if affinity.get('recommended_channels'):
                            st.write("**Channels:**", ", ".join(affinity['recommended_channels']))
        
        # Tab 4: Geo-Targeting
        with tabs[3]:
            st.header("Geographic Targeting Strategy")
            
            with st.expander("📖 Understanding Geographic Targeting", expanded=False):
                st.markdown("""
                **Where to focus** your fundraising efforts.
                
                **Strategy:**
                - **In-state**: Colorado regions with highest alignment
                - **Out-of-state**: National donor hubs with affinity
                - **Channel plans**: Optimal mix for each geography
                
                *Maximize ROI by focusing on areas with highest potential*
                """)
            
            for geo in geo_targets:
                with st.expander(f"📍 {geo.get('topic_title', 'Unknown')}"):
                    col1, col2 = st.columns(2)
                    with col1:
                        if geo.get('in_state'):
                            st.write("**In-State:**", ", ".join(geo['in_state'][:3]))
                    with col2:
                        if geo.get('out_of_state_hubs'):
                            st.write("**Out-of-State:**", ", ".join(geo['out_of_state_hubs'][:3]))
        
        # Tab 5: Campaign Strategy
        with tabs[4]:
            st.header("Campaign Strategy Recommendations")
            
            with st.expander("📖 Understanding Strategic Recommendations", expanded=False):
                st.markdown("""
                **Actionable insights** for your fundraising campaign.
                
                **What you'll find:**
                - **Top 3 priorities**: Immediate focus areas
                - **Performance metrics**: Overall campaign enhancement
                - **Resource allocation**: Where to invest time/money
                
                *Data-driven decisions for maximum fundraising impact*
                """)
            
            st.subheader("🎯 Top 3 Immediate Actions")
            top_topics = sorted(scores, key=lambda x: x.get('activation_score', 0), reverse=True)[:3]
            
            for i, topic in enumerate(top_topics, 1):
                with st.expander(f"{i}. {topic.get('topic_title', 'Unknown')} (Score: {topic.get('activation_score', 0)}/100)", expanded=True):
                    st.markdown(f"""
                    **Why this matters:**
                    - **Urgency**: {topic.get('scores', {}).get('urgency', 0)}/100
                    - **Emotion**: {topic.get('scores', {}).get('emotion', 0)}/100
                    
                    **Recommended action:** Launch dedicated fundraising campaign within 48 hours
                    """)
            
            st.subheader("📈 Performance Metrics")
            with st.expander("📊 About These Metrics", expanded=False):
                st.markdown("""
                **Campaign enhancement indicators:**
                - **Total Topics**: Volume of opportunities identified
                - **High-Potential Topics**: Quality opportunities (>75 score)
                - **Avg Score**: Overall opportunity quality
                - **Unique Channels**: Diversification of outreach
                - **Geo Markets**: Geographic reach potential
                """)
            
            metrics_data = {
                "Metric": ["Total Topics", "High-Potential Topics", "Avg Score", "Unique Channels", "Geo Markets"],
                "Value": [
                    len(topics),
                    len([t for t in scores if t.get('activation_score', 0) > 75]),
                    f"{sum(t.get('activation_score', 0) for t in scores) / len(scores):.1f}" if scores else "0",
                    len(set([ch for a in affinities for ch in a.get('recommended_channels', [])])),
                    len(geo_targets)
                ]
            }
            st.dataframe(pd.DataFrame(metrics_data), use_container_width=True)
    
    # Messaging Tab (if available)
    if len(tabs) > 5 and file_paths.get("fundraising_messaging.json"):
        with tabs[5]:
            st.header("💬 Fundraising Messaging")
            
            with st.expander("📖 About AI-Generated Messaging", expanded=False):
                st.markdown("""
                **Ready-to-use fundraising content** tailored for different audiences.
                
                **Features:**
                - **Channel-specific**: Optimized for email, social, SMS, etc.
                - **Donor-segmented**: Different messaging for in-state vs out-of-state
                - **Tone-appropriate**: Urgent, inspiring, or factual as needed
                - **Action-oriented**: Clear calls-to-action
                
                *Copy-paste ready for immediate use*
                """)
            
            try:
                messaging = load_json_flexible("fundraising_messaging.json")
                organized = load_json_flexible("messaging_by_channel.json")
                
                channel = st.selectbox("Select Channel", ["email", "facebook", "instagram", "sms", "twitter"])
                donor_type = st.radio("Donor Type", ["in_state", "out_of_state"])
                
                if organized.get(channel, {}).get(donor_type):
                    for i, msg in enumerate(organized[channel][donor_type], 1):
                        with st.expander(f"✉️ Message {i}: {msg.get('headline', 'No headline')}"):
                            st.write("**Body:**", msg.get('body', 'No content'))
                            st.write("**CTA:**", msg.get('call_to_action', 'No CTA'))
                
                # Download buttons
                for chan in organized:
                    st.download_button(f"Download {chan} messages", 
                                     json.dumps(organized[chan], indent=2), 
                                     f"{chan}_messages.json")
                    
            except Exception as e:
                st.error(f"Error loading messaging: {str(e)}")

if __name__ == "__main__":
    main()