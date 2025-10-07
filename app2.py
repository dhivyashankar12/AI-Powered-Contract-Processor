import os
import io
import json
import re
from datetime import datetime
import time
import streamlit as st  
from PyPDF2 import PdfReader
from docx import Document
from openai import OpenAI, RateLimitError, APIError
from dotenv import load_dotenv
import logging
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# New imports for OCR
from pdf2image import convert_from_bytes
import pytesseract
from PIL import Image

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@st.cache_resource
def get_openai_client():
    return OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

client = get_openai_client()

def call_openai_with_retry(messages, max_tokens=300, temperature=0.1, max_retries=3, initial_delay=2):
    """
    Call OpenAI API with exponential backoff retry logic.
    """
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            return response.choices[0].message.content.strip()
        
        except RateLimitError as e:
            if attempt < max_retries - 1:
                delay = initial_delay * (2 ** attempt)
                logger.warning(f"Rate limit hit. Retrying in {delay}s... (Attempt {attempt + 1}/{max_retries})")
                st.warning(f"⏳ Rate limit reached. Retrying in {delay} seconds... (Attempt {attempt + 1}/{max_retries})")
                time.sleep(delay)
            else:
                logger.error(f"Rate limit exceeded after {max_retries} attempts")
                raise Exception("Rate limit exceeded. Please wait a few minutes and try again, or upgrade your OpenAI plan.")
        
        except APIError as e:
            logger.error(f"OpenAI API error: {e}")
            if attempt < max_retries - 1:
                delay = initial_delay * (2 ** attempt)
                time.sleep(delay)
            else:
                raise Exception(f"API error: {str(e)}")
        
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            raise Exception(f"Unexpected error: {str(e)}")
    
    raise Exception("Max retries exceeded")

RISK_MATRIX = {
    "non-compete": {"level": "medium", "score": 5, "note": "Restricts future work", "color": "#FFA500", "category": "Employment"},
    "force-majeure": {"level": "low", "score": 2, "note": "Standard excuse for delays", "color": "#90EE90", "category": "Liability"},
    "indemnity": {"level": "high", "score": 8, "note": "Unlimited liability risk", "color": "#FF6B6B", "category": "Liability"},
    "termination": {"level": "medium", "score": 4, "note": "Short notice period", "color": "#FFA500", "category": "Duration"},
    "confidentiality": {"level": "low", "score": 3, "note": "Standard NDA", "color": "#90EE90", "category": "IP"},
    "liability-limitation": {"level": "high", "score": 7, "note": "Caps your damages", "color": "#FF6B6B", "category": "Liability"},
    "arbitration": {"level": "medium", "score": 4, "note": "No court access", "color": "#FFA500", "category": "Dispute"},
    "intellectual-property": {"level": "high", "score": 7, "note": "IP ownership transfer", "color": "#FF6B6B", "category": "IP"},
    "payment-terms": {"level": "medium", "score": 5, "note": "Delayed payment schedule", "color": "#FFA500", "category": "Financial"},
    "warranty": {"level": "medium", "score": 4, "note": "Limited warranty coverage", "color": "#FFA500", "category": "Liability"},
    "governing-law": {"level": "low", "score": 2, "note": "Standard jurisdiction clause", "color": "#90EE90", "category": "Legal"},
    "auto-renewal": {"level": "medium", "score": 6, "note": "Automatic renewal terms", "color": "#FFA500", "category": "Duration"}
}

def load_document(file, file_type='pdf'):
    """Extract text from uploaded files including PDFs, DOCX, TXT, CSV, XLSX, and images."""
    try:
        file_content = io.BytesIO(file.read())

        if file_content.getbuffer().nbytes == 0:
            st.error("Uploaded file is empty. Please upload a valid document.")
            return None

        text = ""

        # --- PDF / OCR ---
        if file_type == 'pdf':
            try:
                reader = PdfReader(file_content)
                for i, page in enumerate(reader.pages):
                    page_text = page.extract_text() or ""
                    if not page_text.strip():
                        file_content.seek(0)
                        images = convert_from_bytes(file_content.read(), first_page=i+1, last_page=i+1)
                        for img in images:
                            page_text += "\n" + pytesseract.image_to_string(img)
                    text += page_text + "\n"
            except Exception as e_pdf:
                st.warning(f"PDF read error: {str(e_pdf)[:100]}")
                return None

        # --- DOCX ---
        elif file_type == 'docx':
            doc = Document(file_content)
            text = '\n'.join([para.text for para in doc.paragraphs])

        # --- TXT ---
        elif file_type == 'txt':
            text = file_content.getvalue().decode(errors='ignore')

        # --- CSV / XLSX ---
        elif file_type in ['csv', 'xlsx']:
            try:
                if file_type == 'csv':
                    df = pd.read_csv(file_content)
                else:
                    df = pd.read_excel(file_content)
                # Convert all columns to string and concatenate for AI analysis
                text = '\n'.join(df.astype(str).agg(' | '.join, axis=1).tolist())
            except Exception as e_sheet:
                st.warning(f"{file_type.upper()} parsing failed: {str(e_sheet)[:100]}")
                return None

        # --- Image OCR ---
        elif file_type in ['jpg', 'jpeg', 'png']:
            try:
                img = Image.open(file_content).convert("RGB")
                text = pytesseract.image_to_string(img)
            except Exception as e_img:
                st.warning(f"OCR failed for image: {str(e_img)[:100]}")
                return None

        else:
            st.error(f"Unsupported file type '{file_type}'.")
            return None

        if not text.strip():
            st.warning("No readable text found in document/image.")
            return None

        return text[:8000]  # limit text to manage token size

    except Exception as e:
        logger.error(f"Document load failed: {e}")
        st.error(f"Failed to load document: {str(e)[:100]}")
        return None
    
def robust_json_parse(text):
    """Extracts and parses JSON string from LLM output."""
    try:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            json_str = match.group()
            return json.loads(json_str)
        else:
            return None
    except Exception as e:
        logger.warning(f"JSON parse failed: {e}")
        return None

def extract_entities(text, confidence_threshold=0.5):
    if not text.strip():
        return []

    prompt = f"""
    You are a legal AI assistant.
    Extract key entities from the following contract:
    - Parties
    - Dates
    - Obligations
    - Financial terms

    For each entity, return a JSON object with "entity" and "confidence" (0 to 1).

    Respond ONLY with JSON like:
    {{
        "entities": [
            {{"entity": "Party A: Acme Corp", "confidence": 0.95}},
            {{"entity": "Date: 2025-01-01", "confidence": 0.9}}
        ]
    }}

    Contract Text:
    {text}
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0.1
        )
        content = response.choices[0].message.content.strip()
        data = robust_json_parse(content)

        if data and 'entities' in data:
            # Deduplicate and filter by confidence
            seen = set()
            filtered_entities = []
            for ent in data['entities']:
                entity_name = ent.get('entity', '').strip()
                conf = ent.get('confidence', 0)
                if entity_name and entity_name not in seen and conf >= confidence_threshold:
                    filtered_entities.append({"entity": entity_name, "confidence": conf})
                    seen.add(entity_name)
            return filtered_entities

        return []

    except Exception as e:
        logger.error(f"Entity extraction failed: {e}")
        return []

def analyze_contract(text):
    """
    Analyze a contract for summary, risk clauses, and recommendations.
    Handles empty documents, scanned PDFs, and missing LLM output gracefully.
    """
    try:
        # Handle empty text early
        if not text or not text.strip():
            return {
                "summary": "No text found in document",
                "risks": {},
                "risk_score": 0,
                "recommendations": [],
                "clause_count": 0
            }

        # --- 1️⃣ Contract Summary ---
        summary_prompt = f"""
        You are a legal AI assistant.
        Summarize this contract concisely (150-250 words). 
        Include parties, obligations, duration, financial terms, and notable risks.

        If the document contains no information, respond exactly: "No readable contract text found."

        Contract text:
        {text}
        """
        summary_response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": summary_prompt}],
            max_tokens=400,
            temperature=0.3
        )
        summary = summary_response.choices[0].message.content.strip()

        # --- 2️⃣ Clause Extraction ---
        clause_prompt = f"""
        Scan this contract text for these risk clauses:
        non-compete, force-majeure, indemnity, termination, confidentiality, liability-limitation, 
        arbitration, intellectual-property, payment-terms, warranty, governing-law, auto-renewal.

        If none are present, return an empty list.

        Respond ONLY as JSON like: {{"clauses": ["indemnity", "non-compete"]}}

        Contract text:
        {text}
        """
        clause_response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": clause_prompt}],
            max_tokens=200,
            temperature=0.1
        )
        clause_content = clause_response.choices[0].message.content.strip()
        clause_data = robust_json_parse(clause_content)
        clauses_list = clause_data.get('clauses', []) if clause_data else []

        # --- 3️⃣ Recommendations ---
        rec_prompt = f"""
        Based on this contract summary and identified risks, provide 3-5 specific actionable recommendations 
        for the legal team. Focus on negotiation points, risk mitigation, and areas needing clarification.

        Summary: {summary}
        Risky clauses: {', '.join(clauses_list) if clauses_list else 'None'}

        Respond as JSON like: {{"recommendations": ["Negotiate indemnity cap", "Clarify IP ownership"]}}
        """
        rec_response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": rec_prompt}],
            max_tokens=250,
            temperature=0.4
        )
        rec_content = rec_response.choices[0].message.content.strip()
        rec_data = robust_json_parse(rec_content)
        recommendations = rec_data.get('recommendations', []) if rec_data else []

        # --- 4️⃣ Risk Calculation ---
        risks = {}
        total_score = 0
        for clause in clauses_list:
            key = clause.lower()
            if key in RISK_MATRIX:
                risks[clause] = RISK_MATRIX[key]
                total_score += RISK_MATRIX[key]["score"]

        risk_score = min(total_score / max(len(clauses_list), 1), 10) if clauses_list else 0

        return {
            "summary": summary,
            "risks": risks,
            "risk_score": round(risk_score, 1),
            "recommendations": recommendations,
            "clause_count": len(clauses_list)
        }

    except Exception as e:
        logger.error(f"Contract analysis failed: {e}")
        st.error("⚠️ Contract analysis error - please try again later.")
        return {
            "summary": "Unavailable",
            "risks": {},
            "risk_score": 0,
            "recommendations": [],
            "clause_count": 0
        }

def create_risk_gauge(score):
    """Create a gauge chart for risk score visualization."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Risk Score", 'font': {'size': 24}},
        gauge={
            'axis': {'range': [None, 10], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 3], 'color': '#90EE90'},
                {'range': [3, 6], 'color': '#FFA500'},
                {'range': [6, 10], 'color': '#FF6B6B'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 7
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={'size': 14}
    )
    return fig

def create_risk_breakdown_chart(risks):
    """Create a horizontal bar chart for risk breakdown."""
    if not risks:
        return None
    
    df = pd.DataFrame([
        {"Clause": clause, "Score": data["score"], "Level": data["level"]}
        for clause, data in risks.items()
    ])
    
    color_map = {"high": "#FF6B6B", "medium": "#FFA500", "low": "#90EE90"}
    df['Color'] = df['Level'].map(color_map)
    
    fig = px.bar(
        df, 
        x='Score', 
        y='Clause', 
        orientation='h',
        color='Level',
        color_discrete_map=color_map,
        title="Risk Score by Clause",
        labels={'Score': 'Risk Score', 'Clause': ''},
        text='Score'
    )
    
    fig.update_traces(textposition='outside')
    fig.update_layout(
        height=max(300, len(risks) * 60),
        showlegend=True,
        xaxis_range=[0, 10],
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig

def create_category_pie_chart(risks):
    """Create a pie chart showing risk distribution by category."""
    if not risks:
        return None
    
    categories = {}
    for clause, data in risks.items():
        cat = data.get("category", "Other")
        categories[cat] = categories.get(cat, 0) + data["score"]
    
    df = pd.DataFrame([
        {"Category": cat, "Total Score": score}
        for cat, score in categories.items()
    ])
    
    fig = px.pie(
        df,
        values='Total Score',
        names='Category',
        title='Risk Distribution by Category',
        hole=0.4
    )
    
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20))
    return fig

def generate_pdf_report(analysis, entities, filename):
    """Generate a detailed PDF report (placeholder - returns formatted text)."""
    report = f"""
    ═══════════════════════════════════════════════════════════
                    CONTRACT ANALYSIS REPORT
    ═══════════════════════════════════════════════════════════
    
    Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    Contract File: {filename}
    
    ───────────────────────────────────────────────────────────
    EXECUTIVE SUMMARY
    ───────────────────────────────────────────────────────────
    {analysis['summary']}
    
    ───────────────────────────────────────────────────────────
    RISK ASSESSMENT
    ───────────────────────────────────────────────────────────
    Overall Risk Score: {analysis['risk_score']}/10
    Total Clauses Identified: {analysis['clause_count']}
    
    Risk Level: {"HIGH - Immediate Review Required" if analysis['risk_score'] > 6 
                 else "MEDIUM - Careful Review Recommended" if analysis['risk_score'] > 3 
                 else "LOW - Standard Contract"}
    
    ───────────────────────────────────────────────────────────
    IDENTIFIED RISK CLAUSES
    ───────────────────────────────────────────────────────────
    """
    
    if analysis['risks']:
        for clause, data in analysis['risks'].items():
            report += f"""
    • {clause.upper()}
      Risk Level: {data['level'].upper()}
      Score: {data['score']}/10
      Category: {data.get('category', 'N/A')}
      Note: {data['note']}
    """
    else:
        report += "\n    No high-risk clauses detected.\n"
    
    report += f"""
    ───────────────────────────────────────────────────────────
    KEY ENTITIES
    ───────────────────────────────────────────────────────────
    """
    for entity in entities:
        report += f"    • {entity}\n"
    
    report += f"""
    ───────────────────────────────────────────────────────────
    RECOMMENDATIONS
    ───────────────────────────────────────────────────────────
    """
    if analysis['recommendations']:
        for i, rec in enumerate(analysis['recommendations'], 1):
            report += f"    {i}. {rec}\n"
    else:
        report += "    No specific recommendations at this time.\n"
    
    report += """
    ───────────────────────────────────────────────────────────
    DISCLAIMER
    ───────────────────────────────────────────────────────────
    This report is generated by AI and should not replace 
    professional legal advice. Always consult with a qualified 
    attorney before signing any contract.
    
    ═══════════════════════════════════════════════════════════
    """
    
    return report

# Streamlit UI
st.set_page_config(
    page_title="AI Contract Reviewer",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #667eea;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header"><h1>⚖️ AI-Powered Contract Reviewer Pro</h1><p>Advanced Contract Analysis with GPT-4o Mini</p></div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("📋 About")
    st.info("""
    This tool uses AI to:
    - Extract key entities
    - Analyze risk clauses
    - Generate summaries
    - Provide recommendations
    - Create visual reports
    """)
    
    
    st.header("📊 Risk Matrix")
    risk_levels = pd.DataFrame([
        {"Level": "High", "Score Range": ">6", "Color": "🔴"},
        {"Level": "Medium", "Score Range": ">=4 and <=6", "Color": "🟡"},
        {"Level": "Low", "Score Range": "<4", "Color": "🟢"}
    ])
    st.dataframe(risk_levels, hide_index=True)
    
    st.header("💡 Tips")
    st.markdown("""
    - Upload clear, text-based documents
    - PDFs and TXT work best
    - Review AI suggestions with legal counsel
    - Download reports for your records
    """)

# Main content
uploaded_file = st.file_uploader(
    "📤 Upload Contract Document",
    type=['pdf', 'docx', 'txt', 'csv', 'xlsx'],
    help="Supported formats: PDF, DOCX, TXT, CSV, XLSX"
)

if uploaded_file is not None:
    ext = uploaded_file.name.split('.')[-1].lower()
    
    with st.spinner("🔍 Processing document..."):
        contract_text = load_document(uploaded_file, ext)

    if contract_text:
        # Create tabs for organized display
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "📈 Visualizations", "📝 Detailed Report", "💡 Recommendations", "❓ Q&A Assistant"])
        
        # Extract entities and analyze
        with st.spinner("🤖 Analyzing contract with AI..."):
            entities = extract_entities(contract_text)
            analysis = analyze_contract(contract_text)
        
        # Tab 1: Overview
        with tab1:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    label="Risk Score",
                    value=f"{analysis['risk_score']}/10",
                    delta_color="inverse"
                )
            
            with col2:
                st.metric(
                    label="Clauses Detected",
                    value=analysis['clause_count']
                )
            
            with col3:
                risk_status = "🔴 High" if analysis['risk_score'] > 6 else "🟡 Medium" if analysis['risk_score'] > 3 else "🟢 Low"
                st.metric(
                    label="Risk Level",
                    value=risk_status
                )
            
            st.markdown("---")
            
            col_left, col_right = st.columns([1, 1])
            
            with col_left:
                st.subheader("🔑 Key Entities")
                if entities:
                    for ent in entities:
                        st.markdown(f"• {ent['entity']} (Confidence: {ent['confidence']*100:.1f}%)")
                else:
                    st.info("No entities detected.")
            with col_right:
                st.subheader("📝 Executive Summary")
                st.write(analysis["summary"])
        
        # Tab 2: Visualizations
        with tab2:
            col1, col2 = st.columns(2)
            
            with col1:
                gauge_fig = create_risk_gauge(analysis['risk_score'])
                st.plotly_chart(gauge_fig, use_container_width=True)
            
            with col2:
                if analysis['risks']:
                    pie_fig = create_category_pie_chart(analysis['risks'])
                    if pie_fig:
                        st.plotly_chart(pie_fig, use_container_width=True)
            
            if analysis['risks']:
                st.subheader("Risk Breakdown by Clause")
                bar_fig = create_risk_breakdown_chart(analysis['risks'])
                if bar_fig:
                    st.plotly_chart(bar_fig, use_container_width=True)
            else:
                st.info("No risk clauses detected for visualization")
        
        # Tab 3: Detailed Report
        with tab3:
            st.subheader("⚠️ Identified Risk Clauses")
            
            if analysis['risks']:
                risk_df = pd.DataFrame([
                    {
                        "Clause": clause.title(),
                        "Risk Level": data["level"].upper(),
                        "Score": f"{data['score']}/10",
                        "Category": data.get("category", "N/A"),
                        "Note": data["note"]
                    } 
                    for clause, data in analysis['risks'].items()
                ])
                
                st.dataframe(
                    risk_df,
                    hide_index=True,
                    use_container_width=True
                )
                
                # Detailed clause information
                st.subheader("📋 Clause Details")
                for clause, data in analysis['risks'].items():
                    with st.expander(f"📄 {clause.title()} - {data['level'].upper()} Risk"):
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Risk Score", f"{data['score']}/10")
                        col2.metric("Category", data.get("category", "N/A"))
                        col3.metric("Level", data["level"].upper())
                        st.info(f"**Analysis:** {data['note']}")
            else:
                st.success("✅ No major risky clauses detected. Contract appears standard.")
            
            # Download report
            st.markdown("---")
            report_text = generate_pdf_report(analysis, entities, uploaded_file.name)
            st.download_button(
                label="📥 Download Full Report",
                data=report_text,
                file_name=f"contract_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                help="Download a comprehensive analysis report"
            )
        
        # Tab 4: Recommendations
        with tab4:
            st.subheader("💡 AI-Generated Recommendations")
            
            if analysis['recommendations']:
                for i, rec in enumerate(analysis['recommendations'], 1):
                    st.markdown(f'<strong>{i}.</strong> {rec}</p>', unsafe_allow_html=True)
            else:
                st.markdown('<p style="color: black;">No specific recommendations generated. Contract appears standard.</p>', unsafe_allow_html=True)
            
            st.markdown("---")
            st.subheader("📚 General Best Practices")
            st.markdown("""
            - <strong>Always</strong> have a qualified attorney review contracts before signing<br>
            - Pay special attention to clauses with high risk scores (7+)<br>
            - Negotiate unfavorable terms, especially around liability and termination<br>
            - Ensure all parties, dates, and financial terms are clearly defined<br>
            - Keep records of all contract versions and amendments<br>
            - Set calendar reminders for key dates (renewal, termination notice periods)
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown('⚠️ <strong>Disclaimer:</strong> This AI analysis is for informational purposes only and does not constitute legal advice. Always consult with a licensed attorney for legal matters.</p>', unsafe_allow_html=True)

        with tab5:
            st.subheader("Ask AI a question about this contract")
            user_question = st.text_input("Enter your question here:")

            if user_question:
                with st.spinner("🤖 AI is generating answer..."):
                    qa_prompt = f"""
                    You are a helpful legal AI assistant. Answer the user's question based ONLY on the following contract text.
                    If the answer is not present in the contract, say "Information not found in the document."

                    Contract Text:
                    {contract_text}

                    User Question: {user_question}

                    Provide a concise answer.
                    """
                    try:
                        qa_response = client.chat.completions.create(
                            model="gpt-4o-mini",
                            messages=[{"role": "user", "content": qa_prompt}],
                            max_tokens=300,
                            temperature=0.1
                        )
                        answer = qa_response.choices[0].message.content.strip()
                        st.markdown(f"**Answer:** {answer}")
                    except Exception as e:
                        logger.error(f"Q&A failed: {e}")
                        st.error("Failed to generate answer. Check API key or quota.")

else:
    # Welcome screen
    st.markdown("""
    ### 👋 Welcome to the AI Contract Reviewer Pro!
    
    This advanced tool helps you:
    
    1. **📄 Upload** any contract (PDF, DOCX, TXT, CSV)
    2. **🔍 Extract** key entities, dates, parties, and terms
    3. **⚖️ Analyze** risk clauses with AI-powered scoring
    4. **📊 Visualize** risks with interactive charts
    5. **💡 Receive** actionable recommendations
    6. **📥 Download** comprehensive reports
    
    ---
    
    #### 🎯 Key Features:
    
    - **Smart Entity Extraction**: Automatically identifies parties, dates, obligations, and financial terms
    - **Risk Matrix Scoring**: Each clause is scored 0-10 based on potential risk
    - **Visual Analytics**: Interactive charts and gauges for quick insights
    - **AI Recommendations**: Specific, actionable advice for negotiation
    - **Comprehensive Reports**: Downloadable analysis for your records
    
    ---
    
    **Get Started:** Upload a contract file using the uploader above! 👆
    """)
    
    # Sample risk matrix display
    st.subheader("📊 Sample Risk Matrix")
    sample_df = pd.DataFrame([
        {"Clause Type": "Indemnity", "Risk Level": "High", "Score": "8/10", "Impact": "Unlimited liability exposure"},
        {"Clause Type": "Non-Compete", "Risk Level": "Medium", "Score": "5/10", "Impact": "Restricts future employment"},
        {"Clause Type": "Force Majeure", "Risk Level": "Low", "Score": "2/10", "Impact": "Standard delay protection"},
    ])
    st.table(sample_df)

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <small>Powered by GPT-4o Mini | Built with Streamlit | © 2025 AI Contract Reviewer Pro</small>
</div>
""", unsafe_allow_html=True)