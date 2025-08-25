
import streamlit as st
import requests
import json
import plotly.graph_objects as go
from datetime import datetime
import os
from typing import Dict, List, Any
import uuid
import base64
from io import BytesIO
import matplotlib.pyplot as plt

# Configure Streamlit page
st.set_page_config(
    page_title="Financial RAG Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
API_BASE_URL = "http://localhost:8000/api/v1"

class FinancialRAGApp:
    def __init__(self):
        self.initialize_session_state()

    def initialize_session_state(self):
        """Initialize Streamlit session state variables"""
        if "user_id" not in st.session_state:
            st.session_state.user_id = str(uuid.uuid4())

        if "session_id" not in st.session_state:
            st.session_state.session_id = None

        if "messages" not in st.session_state:
            st.session_state.messages = []

        if "uploaded_files" not in st.session_state:
            st.session_state.uploaded_files = []

        if "sessions_list" not in st.session_state:
            st.session_state.sessions_list = []

        if "rag_ready" not in st.session_state:
            st.session_state.rag_ready = False

    def render_sidebar(self):
        """Render the sidebar with file upload and session management"""
        st.sidebar.title("📊 Financial RAG Assistant")

        # Session Management
        st.sidebar.subheader("Session Management")

        # New Session Button
        if st.sidebar.button("🆕 New Session"):
            self.create_new_session()

        # Session Selector
        sessions = self.get_user_sessions()
        if sessions:
            session_options = {}
            for session in sessions:
                created_at = datetime.fromisoformat(session["created_at"]).strftime("%Y-%m-%d %H:%M")
                doc_count = session.get("document_count", 0)
                session_label = f"Session {created_at} ({doc_count} docs)"
                session_options[session_label] = session["session_id"]

            if session_options:
                selected_session_label = st.sidebar.selectbox(
                    "Select Session",
                    options=list(session_options.keys()),
                    key="session_selector"
                )

                if selected_session_label and session_options[selected_session_label] != st.session_state.session_id:
                    st.session_state.session_id = session_options[selected_session_label]
                    self.load_session_data()

        st.sidebar.divider()

        # File Upload Section
        st.sidebar.subheader("📁 Document Upload")

        uploaded_files = st.sidebar.file_uploader(
            "Upload financial documents",
            type=["pdf", "xlsx", "xls", "csv", "docx", "txt"],
            accept_multiple_files=True,
            help="Supported formats: PDF, Excel, CSV, Word, Text"
        )

        if uploaded_files and st.sidebar.button("📤 Process Documents"):
            self.upload_documents(uploaded_files)

        # Display uploaded documents
        if "uploaded_files" in st.session_state and st.session_state.uploaded_files:
            st.sidebar.subheader("📋 Uploaded Documents")
            for doc in st.session_state.uploaded_files:
                st.sidebar.text(f"📄 {doc['filename']}")

        st.sidebar.divider()

        # Session Statistics
        if "session_id" in st.session_state and st.session_state.session_id:
            stats = self.get_session_statistics()
            if stats:
                st.sidebar.subheader("📊 Session Stats")
                st.sidebar.metric("Documents", stats.get("total_documents", 0))
                st.sidebar.metric("Messages", len(st.session_state.messages) // 2)

    def create_new_session(self):
        """Create a new chat session"""
        new_session_id = str(uuid.uuid4())
        st.session_state.session_id = new_session_id
        st.session_state.messages = []
        st.session_state.uploaded_files = []
        st.info("New session ID:0 " + new_session_id)
        try:
            payload = {
                "user_id": st.session_state.user_id,
                "session_id": new_session_id
            }
            response = requests.post(f"{API_BASE_URL}/sessions", json=payload)
            if response.status_code == 200:
                st.success("New session created!")
            else:
                st.error(f"Failed to create session: {response.text}")
        except requests.RequestException as e:
            st.error(f"Error creating session: {e}")

        st.rerun()

    def get_user_sessions(self) -> List[Dict]:
        """Get all sessions for the current user"""
        if "user_id" not in st.session_state:
            return []
        try:
            response = requests.get(f"{API_BASE_URL}/sessions/{st.session_state.user_id}")
            if response.status_code == 200:
                return response.json().get("sessions", [])
        except requests.RequestException as e:
            st.error(f"Error fetching sessions: {e}")
        return []

    def load_session_data(self):
        """Load chat history and documents for the current session"""
        if not st.session_state.session_id:
            return

        try:
            # Load chat history
            response = requests.get(
                f"{API_BASE_URL}/chat-history/{st.session_state.user_id}/{st.session_state.session_id}"
            )

            if response.status_code == 200:
                history = response.json().get("chat_history", [])

                # Convert to Streamlit message format
                st.session_state.messages = []
                for entry in history:
                    st.session_state.messages.append({
                        "role": "user",
                        "content": entry["user_message"],
                        "timestamp": entry.get("timestamp")
                    })
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": entry["ai_response"],
                        "metadata": entry.get("metadata", {}),
                        "timestamp": entry.get("timestamp")
                    })

            # Load session info to get uploaded files
            sessions = self.get_user_sessions()
            current_session = next(
                (s for s in sessions if s["session_id"] == st.session_state.session_id),
                None
            )
            if current_session:
                st.session_state.uploaded_files = current_session.get("documents", [])

        except requests.RequestException as e:
            st.error(f"Error loading session data: {e}")

    def upload_documents(self, uploaded_files):
        """Upload documents to the backend"""
        if not st.session_state.session_id:
            st.session_state.session_id = str(uuid.uuid4())

        try:
            files = []
            for uploaded_file in uploaded_files:
                files.append(
                    ("files", (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type))
                )

            data = {
                "user_id": st.session_state.user_id,
                "session_id": st.session_state.session_id
            }

            with st.spinner("Processing documents..."):
                response = requests.post(
                    f"{API_BASE_URL}/upload",
                    files=files,
                    data=data
                )

            if response.status_code == 200:
                result = response.json()
                st.session_state.uploaded_files.extend(result["processed_files"])
                st.success(f"Successfully processed {len(uploaded_files)} documents!")
            else:
                st.error(f"Upload failed: {response.text}")

        except requests.RequestException as e:
            st.error(f"Error uploading documents: {e}")

    def send_message(self, message: str):
        """Send message to the backend and get response"""
        if not st.session_state.session_id:
            st.error("Please upload documents first to start a conversation.")
            return

        try:
            # Prepare chat history
            chat_history = []
            for msg in st.session_state.messages[-10:]:  # Last 10 messages
                chat_history.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })

            payload = {
                "message": message,
                "user_id": st.session_state.user_id,
                "session_id": st.session_state.session_id,
                "chat_history": chat_history
            }

            with st.spinner("Analyzing your query..."):
                response = requests.post(f"{API_BASE_URL}/chat", json=payload)

            if response.status_code == 200:
                result = response.json()

                # Add user message
                st.session_state.messages.append({
                    "role": "user",
                    "content": message,
                    "timestamp": datetime.now().isoformat()
                })

                # Add assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["message"],
                    "sources": result.get("sources", []),
                    "chart_data": result.get("chart_data"),
                    "timestamp": datetime.now().isoformat()
                })

            else:
                st.error(f"Error: {response.text}")

        except requests.RequestException as e:
            st.error(f"Error sending message: {e}")

    def render_message(self, message: Dict[str, Any]):
        """Render a single message"""
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Display sources if available
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("📚 Sources"):
                    for source in message["sources"]:
                        st.text(f"📄 {source.get('filename', 'Unknown')} ({source.get('type', 'text')})")

            # Display chart if available
            if message["role"] == "assistant" and message.get("chart_data"):
                # self.render_chart(message["chart_data"])
                self.render_enhanced_chart(message["chart_data"])

    def render_enhanced_chart(self, chart_data: Dict[str, Any]):
        """Render enhanced chart with dual library support"""
        try:
            st.subheader(f"📊 {chart_data.get('title', 'Financial Analysis Chart')}")

            # Display chart metadata
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Chart Type", chart_data.get('chart_type', 'Unknown').title())
            with col2:
                st.metric("Data Points", chart_data.get('data_points', 0))
            with col3:
                st.metric("Units", chart_data.get('units', 'N/A'))

            # Display axis information
            if chart_data.get('x_axis_title') and chart_data.get('y_axis_title'):
                st.info(f"📈 **X-Axis:** {chart_data['x_axis_title']} | **Y-Axis:** {chart_data['y_axis_title']}")

            # Render charts with tabs for different libraries
            tab1, tab2 = st.tabs(["📊 Plotly (Interactive)", "📋 Matplotlib (High-Quality)"])

            with tab1:
                # Render Plotly chart
                plotly_chart = chart_data.get('plotly_chart')
                if plotly_chart and plotly_chart.get('data'):
                    try:
                        chart_json = json.loads(plotly_chart['data'])
                        fig = go.Figure(chart_json)
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.error(f"Error rendering Plotly chart: {e}")
                else:
                    st.warning("Plotly chart data not available")

            with tab2:
                # Render Matplotlib chart
                matplotlib_chart = chart_data.get('matplotlib_chart')
                if matplotlib_chart and matplotlib_chart.get('data'):
                    try:
                        # Decode base64 image
                        image_data = base64.b64decode(matplotlib_chart['data'])
                        st.image(image_data, caption=f"High-Quality {chart_data.get('chart_type', 'Chart').title()}")
                    except Exception as e:
                        st.error(f"Error rendering Matplotlib chart: {e}")
                else:
                    st.warning("Matplotlib chart data not available")

            # Display raw data table
            if chart_data.get('labels') and chart_data.get('values'):
                with st.expander("📋 Raw Data", expanded=False):
                    import pandas as pd
                    df = pd.DataFrame({
                        chart_data.get('x_axis_title', 'Labels'): chart_data['labels'],
                        chart_data.get('y_axis_title', 'Values'): chart_data.get('formatted_values', chart_data['values'])
                    })
                    st.dataframe(df, use_container_width=True)

            # Show chart description
            if chart_data.get('description'):
                st.caption(f"ℹ️ {chart_data['description']}")

        except Exception as e:
            st.error(f"❌ Error rendering enhanced chart: {e}")

    def render_chart(self, chart_data: Dict[str, Any]):
        """Render chart from chart data"""
        try:
            chart_json = json.loads(chart_data["chart_json"])
            fig = go.Figure(chart_json)
            st.plotly_chart(fig, use_container_width=True)

            # Show chart description
            if chart_data.get("description"):
                st.caption(chart_data["description"])

        except Exception as e:
            st.error(f"Error rendering chart: {e}")

    def get_session_statistics(self) -> Dict[str, Any]:
        """Get statistics for the current session"""
        try:
            response = requests.get(f"{API_BASE_URL}/sessions/{st.session_state.user_id}")
            if response.status_code == 200:
                sessions = response.json().get("sessions", [])
                current_session = next(
                    (s for s in sessions if s["session_id"] == st.session_state.session_id),
                    None
                )
                return current_session
        except requests.RequestException:
            pass
        return {}

    def render_main_chat(self):
        """Render the main chat interface"""
        st.title("💬 Financial Analysis Chat")

        if "session_id" in st.session_state and not st.session_state.session_id:
            st.info("👋 Welcome! Please upload some financial documents to get started.")
            return

        # Display chat messages
        if "messages" in st.session_state:
            for message in st.session_state.messages:
                self.render_message(message)

        # Chat input
        if prompt := st.chat_input("Ask me about your financial documents..."):
            self.send_message(prompt)
            st.rerun()

    def run(self):
        """Main application runner"""
        # Render sidebar
        self.render_sidebar()

        # Render main content
        self.render_main_chat()

        # Add footer
        st.sidebar.markdown("---")
        st.sidebar.markdown(
            "**Financial RAG Assistant** v1.0\n"
            "Powered by OpenAI GPT-4o"
        )

# Run the application
if __name__ == "__main__":
    app = FinancialRAGApp()
    app.run()
