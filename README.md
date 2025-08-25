# Financial RAG Assistant - CPU-Optimized for Python 3.11

A high-performance, CPU-optimized Retrieval-Augmented Generation (RAG) system designed specifically for financial document analysis. This application enables credit analysts and financial professionals to upload multiple documents and ask insightful questions using conversational AI powered by OpenAI GPT-4o models.

## 🎯 **CPU-Optimized Features**

### **Performance Optimizations**
- **Python 3.11**: Leverages latest performance improvements (10-15% faster than 3.10)
- **CPU-Only Processing**: No GPU dependencies, optimized for standard hardware
- **Memory Efficient**: Smart chunking and batch processing to minimize RAM usage
- **Fast Package Management**: Uses `uv` (10-100x faster than pip)
- **Optimized Models**: Uses cost-effective OpenAI models (gpt-4o-mini, text-embedding-3-small)

### **Financial Analysis Capabilities**
- **Multi-file Upload**: PDF, Excel, CSV, Word documents
- **Intelligent Document Processing**: Optimized text extraction and table parsing
- **Conversational AI**: Natural language querying with financial context
- **Chart Generation**: Automatic visualization of numerical data
- **Credit Analysis**: Specialized prompts for financial ratios and risk assessment
- **Multi-user Support**: Concurrent user sessions with data isolation

## 📋 **System Requirements**

### **Minimum Requirements**
- **Python**: 3.11 (specifically optimized)
- **RAM**: 2GB minimum, 4GB recommended
- **CPU**: 2+ cores recommended (single core supported)
- **Storage**: 5GB free space
- **OS**: Windows 10+, macOS 10.14+, Linux (Ubuntu 20.04+)

### **Recommended Specifications**
- **Python**: 3.11.5+
- **RAM**: 8GB for optimal performance
- **CPU**: 4+ cores Intel/AMD
- **Storage**: 20GB SSD
- **Network**: Stable internet for OpenAI API calls

## 🚀 **Quick Start (5 Minutes)**

### **1. Install uv Package Manager**
```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Restart terminal or source profile
source ~/.bashrc  # Linux
source ~/.zshrc   # macOS
```

### **2. Setup Project**
```bash
# Clone/download project files
git clone <repository-url>
cd financial-rag-assistant

# Run automated setup (handles everything)
python setup.py

# Or manual setup
uv sync --extra production
```

### **3. Configure API Key**
```bash
# Edit .env file
nano .env  # Linux/macOS
notepad .env  # Windows

# Add your OpenAI API key:
OPENAI_API_KEY=sk-your-key-here
```

### **4. Start Application**
```bash
# Terminal 1: Backend
uv run python app.py

# Terminal 2: Frontend  
uv run streamlit run streamlit_app.py

# Access at: http://localhost:8501
```

## 🔧 **CPU Optimization Details**

### **Model Selection**
- **Embeddings**: `text-embedding-3-small` (faster, cost-effective)
- **LLM**: `gpt-4o-mini` (optimized for speed and cost)
- **Chunk Size**: 800 tokens (balanced speed/accuracy)
- **Max Tokens**: 1200 (faster responses)

### **Processing Limits**
- **PDF**: Max 50 pages per document
- **Excel**: Max 5,000 rows per sheet
- **Tables**: Max 500 rows processed
- **Context**: 3,000 tokens max per query
- **Charts**: Max 50 data points for smooth rendering

### **Memory Management**
- **Batch Processing**: 20 documents per embedding batch  
- **Thread Pool**: Max 4 workers for CPU-bound tasks
- **Smart Caching**: Efficient document storage and retrieval
- **Session Cleanup**: Automatic cleanup of expired sessions

## 📊 **Performance Expectations**

### **Processing Times (CPU-Optimized)**
| Task | Time Range | Notes |
|------|------------|-------|
| PDF Upload (10 pages) | 2-5 seconds | Text + table extraction |
| Excel Processing (1000 rows) | 1-3 seconds | Multi-sheet support |
| Query Response | 3-8 seconds | Including embeddings + LLM |
| Chart Generation | 1-3 seconds | Up to 50 data points |
| Session Startup | 2-4 seconds | Model initialization |

### **Resource Usage**
| Component | CPU | RAM | Notes |
|-----------|-----|-----|-------|
| Backend | 15-30% | 500MB-1GB | During processing |
| Frontend | 5-10% | 200-400MB | Streamlit interface |
| Peak Usage | 50-70% | 1.5-2GB | Large document processing |

## 💡 **Usage Examples for Credit Analysts**

### **Document Analysis**
```
"What is the current ratio for Q3 2024?"
"Calculate the debt-to-equity ratio for each quarter"
"Identify the main revenue streams and their growth rates"
"What are the key risk factors mentioned in the annual report?"
```

### **Trend Analysis**
```
"Show me revenue trends over the past 3 years"
"Create a chart of quarterly profit margins"
"Compare working capital across reporting periods" 
"Analyze the cash flow patterns by quarter"
```

### **Comparative Analysis**
```
"Compare this company's ratios to industry benchmarks"
"How do Q3 results compare to Q2?"
"Show expense breakdown as a pie chart"
"What's the trend in covenant compliance metrics?"
```

## 🏗️ **Architecture Overview**

```
┌─────────────────────────────────────────────────────────┐
│                   STREAMLIT FRONTEND                    │
│              (Python 3.11 + CPU Optimized)            │
├─────────────────────────────────────────────────────────┤
│                    FASTAPI BACKEND                      │
│ ┌─────────────┐ ┌─────────────┐ ┌─────────────────────┐ │
│ │ Document    │ │ RAG Engine  │ │   Chart Generator   │ │
│ │ Processor   │ │ (OpenAI)    │ │   (Plotly)         │ │
│ │ (CPU)       │ │ (CPU)       │ │   (CPU)            │ │
│ └─────────────┘ └─────────────┘ └─────────────────────┘ │
├─────────────────────────────────────────────────────────┤  
│                   STORAGE LAYER                         │
│ ┌─────────────┐ ┌─────────────┐ ┌─────────────────────┐ │
│ │ FAISS       │ │ User Data   │ │   Document Store    │ │
│ │ Vector DB   │ │ Sessions    │ │   (JSON/SQLite)     │ │
│ │ (CPU)       │ │ (File)      │ │   (File System)     │ │
│ └─────────────┘ └─────────────┘ └─────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

## 🛠️ **Development Workflow**

### **Package Management with uv**
```bash
# Add dependencies
uv add pandas numpy                    # Runtime dependencies
uv add --dev pytest black            # Development dependencies

# Remove packages  
uv remove requests

# Update all packages
uv sync --upgrade

# Show installed packages
uv pip list

# Export requirements (if needed)
uv pip freeze > requirements.txt
```

### **Running in Development**
```bash
# Backend with auto-reload
uv run uvicorn app:app --reload --host 0.0.0.0 --port 8000

# Frontend with custom config
uv run streamlit run streamlit_app.py --server.runOnSave true

# Run with specific Python version
uv run --python 3.11 python app.py
```

### **Testing & Quality**
```bash
# Run tests
uv run pytest

# Code formatting  
uv run black .
uv run isort .

# Type checking
uv run mypy .

# Security check
uv run bandit -r .
```

## 🐳 **Docker Deployment**

### **Development**
```bash
# Build and run
docker-compose up -d

# View logs
docker-compose logs -f

# Scale services  
docker-compose up -d --scale api=2
```

### **Production**
```bash
# Production build
docker-compose -f docker-compose.prod.yml up -d

# Health check
curl http://localhost:8000/api/v1/health
curl http://localhost:8501/_stcore/health
```

## 🔒 **Security & Compliance**

### **Data Protection**
- **User Isolation**: Complete separation between user sessions
- **Document Security**: Files processed in isolated temporary directories
- **API Key Protection**: Environment variable storage only
- **Session Management**: Automatic cleanup and timeout handling

### **Financial Industry Ready**
- **Audit Trail**: Complete logging of document processing and queries
- **Data Residency**: All processing happens locally (except OpenAI API calls)
- **Compliance Support**: Structured for regulatory compliance workflows
- **Access Control**: Session-based access to documents and conversations

## 📈 **Scaling & Production**

### **Horizontal Scaling**
- **Load Balancing**: Multiple backend instances supported
- **Session Storage**: Redis integration for distributed sessions
- **Database**: PostgreSQL support for production storage
- **Monitoring**: Built-in health checks and metrics

### **Performance Tuning**
```bash
# CPU optimization environment variables
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Application tuning
export MAX_PDF_PAGES=25           # Reduce for faster processing
export CHUNK_SIZE=600             # Smaller chunks for speed
export MAX_RETRIEVAL_DOCS=3       # Fewer docs for faster retrieval
```

## 🚨 **Troubleshooting**

### **Common Issues & Solutions**

#### **Installation Problems**
```bash
# uv not found
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.cargo/bin:$PATH"

# Python 3.11 not available
uv python install 3.11
uv python pin 3.11
```

#### **Performance Issues**
```bash
# Check system resources
uv run python -c "import psutil; print(f'CPU: {psutil.cpu_count()}, RAM: {psutil.virtual_memory().total/1e9:.1f}GB')"

# Reduce processing limits in .env
MAX_PDF_PAGES=25
MAX_EXCEL_ROWS=2000
CHUNK_SIZE=600
```

#### **Memory Issues**
```bash
# Monitor memory usage
uv run python -c "
import psutil
process = psutil.Process()
print(f'Memory: {process.memory_info().rss/1e6:.1f}MB')
"

# Restart services if memory usage > 2GB
docker-compose restart
```

#### **OpenAI API Issues**
```bash
# Test API connection
uv run python -c "
import openai
openai.api_key = 'your-key'
print(openai.Model.list())
"

# Check API quota
curl https://api.openai.com/v1/usage \
  -H "Authorization: Bearer $OPENAI_API_KEY"
```

## 💰 **Cost Optimization**

### **OpenAI API Costs (Estimated)**
- **Embeddings**: $0.02 per 1000 pages
- **GPT-4o-mini**: $0.15 per 1000 queries  
- **Monthly (100 docs, 500 queries)**: ~$5-10

### **Cost Reduction Tips**
- Use smaller document chunks
- Enable response caching
- Limit query complexity
- Use batch processing when possible

## 🤝 **Contributing**

### **Development Setup**
```bash
# Fork repository
git clone https://github.com/your-username/financial-rag-assistant.git

# Setup development environment
uv sync --group dev

# Run tests before committing
uv run pytest
uv run black --check .
uv run mypy .
```

### **Contribution Guidelines**
1. **Code Style**: Use Black formatter and isort
2. **Testing**: Add tests for new features
3. **Documentation**: Update README and docstrings  
4. **Performance**: Maintain CPU optimization focus
5. **Security**: Follow secure coding practices

## 📄 **License & Support**

- **License**: MIT License
- **Support**: GitHub Issues
- **Documentation**: Built-in help and examples
- **Community**: Financial analysis professionals

## 🌟 **Why This Implementation?**

### **CPU-First Design**
- **Accessibility**: Runs on standard business hardware
- **Cost-Effective**: No GPU infrastructure required
- **Reliable**: Fewer hardware dependencies
- **Scalable**: Easier horizontal scaling

### **Python 3.11 Benefits** 
- **10-15% Performance Boost**: Over Python 3.10
- **Better Error Messages**: Improved debugging
- **Enhanced Type Hints**: Better code quality
- **Memory Optimizations**: Lower memory usage

### **uv Package Manager**
- **Speed**: 10-100x faster than pip
- **Reliability**: Better dependency resolution  
- **Modern**: Replaces multiple tools (pip, virtualenv, etc.)
- **Developer Experience**: Simpler commands and workflows

---

**🎯 Ready to transform your financial analysis workflow with AI?**

**⚡ Get started in 5 minutes with CPU-optimized processing!**

**🚀 Built for Python 3.11 • Optimized for CPU • Powered by uv**
# financial-rag-assistant
