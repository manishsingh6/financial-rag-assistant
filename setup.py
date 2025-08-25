#!/usr/bin/env python3
"""
Setup script for Financial RAG Assistant - Python 3.11 CPU-optimized version
"""

import os
import subprocess
import sys
from pathlib import Path
import platform

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n🔄 {description}...")
    result = subprocess.run(command, shell=True, capture_output=True, text=True)

    if result.returncode == 0:
        print(f"✅ {description} completed successfully")
        if result.stdout:
            print(result.stdout)
    else:
        print(f"❌ {description} failed")
        print(f"Error: {result.stderr}")
        return False
    return True

def check_python_version():
    """Check if Python 3.11 is available"""
    version = sys.version_info
    print(f"🐍 Current Python version: {version.major}.{version.minor}.{version.micro}")

    if version.major != 3 or version.minor != 11:
        print("⚠️  This application is optimized for Python 3.11")
        print("   You can continue, but some optimizations may not be available.")

        # Try to find Python 3.11
        for python_cmd in ['python3.11', 'python3']:
            try:
                result = subprocess.run([python_cmd, '--version'], capture_output=True, text=True)
                if '3.11' in result.stdout:
                    print(f"✅ Found Python 3.11: {python_cmd}")
                    return python_cmd
            except FileNotFoundError:
                continue

        response = input("Continue with current Python version? (y/N): ")
        if response.lower() != 'y':
            print("Please install Python 3.11 and retry.")
            return None

    return sys.executable

def check_uv_installed():
    """Check if uv is installed and install if needed"""
    result = subprocess.run("uv --version", shell=True, capture_output=True, text=True)

    if result.returncode != 0:
        print("🔄 uv not found. Installing uv...")

        # Determine OS and install uv accordingly
        system = platform.system().lower()
        if system == 'windows':
            install_cmd = 'powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
        else:  # Unix/Linux/MacOS
            install_cmd = 'curl -LsSf https://astral.sh/uv/install.sh | sh'

        if not run_command(install_cmd, "Installing uv package manager"):
            print("❌ Failed to install uv. Please install manually:")
            print("   Visit: https://docs.astral.sh/uv/getting-started/installation/")
            return False

        # Add uv to PATH for current session
        if system != 'windows':
            os.environ['PATH'] = f"{os.path.expanduser('~/.cargo/bin')}:{os.environ.get('PATH', '')}"

        # Verify installation
        result = subprocess.run("uv --version", shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            print("❌ uv installation verification failed")
            return False

    print(f"✅ uv is ready: {result.stdout.strip()}")
    return True

def setup_cpu_optimized_environment():
    """Setup CPU-optimized environment for Python 3.11"""
    print("🚀 Setting up Financial RAG Assistant (Python 3.11 CPU-optimized)...")

    # Check Python version
    python_exe = check_python_version()
    if not python_exe:
        return False

    # Check and install uv
    if not check_uv_installed():
        return False

    # Check system resources
    check_system_resources()

    # Set CPU-optimized environment variables
    set_cpu_environment()

    # Install Python 3.11 if not current
    if not run_command("uv python install 3.11", "Installing/verifying Python 3.11"):
        print("⚠️  Python 3.11 installation failed, continuing with system Python")

    # Pin to Python 3.11
    if not run_command("uv python pin 3.11", "Pinning Python version to 3.11"):
        print("⚠️  Could not pin Python 3.11, using available version")

    # Create virtual environment and install dependencies
    print("📦 Installing dependencies with CPU optimizations...")
    if not run_command("uv sync --extra production", "Installing dependencies"):
        print("❌ Dependency installation failed")
        return False

    # Create necessary directories
    directories = [
        "document_storage", 
        "user_data", 
        "user_data/chat_history",
        "logs",
        "temp"
    ]
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"📁 Created directory: {directory}")

    # Create .env file
    create_env_file()

    # Create CPU optimization config
    create_cpu_config()

    print("\n✅ Setup completed successfully!")
    print("\n🔧 Next steps:")
    print("1. Edit .env file and add your OpenAI API key")
    print("2. Start backend: uv run python app.py")
    print("3. Start frontend: uv run streamlit run streamlit_app.py")
    print("\nOr use Docker: docker-compose up")

    print_cpu_optimization_info()

    return True

def check_system_resources():
    """Check and display system resource information"""
    try:
        import psutil

        # CPU info
        cpu_count = os.cpu_count()
        print(f"🖥️  CPU cores: {cpu_count}")

        # Memory info
        memory = psutil.virtual_memory()
        memory_gb = memory.total / (1024**3)
        print(f"💾 Total RAM: {memory_gb:.2f} GB")

        # Disk space
        disk = psutil.disk_usage('.')
        disk_gb = disk.free / (1024**3)
        print(f"💿 Free disk space: {disk_gb:.2f} GB")

        # Recommendations
        if memory_gb < 4:
            print("⚠️  Warning: Less than 4GB RAM. Consider reducing document processing limits.")

        if cpu_count < 2:
            print("⚠️  Warning: Single CPU core. Processing may be slower.")

    except ImportError:
        print("ℹ️  Install psutil for system resource monitoring: uv add psutil")

def set_cpu_environment():
    """Set CPU-optimized environment variables"""
    cpu_env_vars = {
        'OMP_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1', 
        'NUMEXPR_NUM_THREADS': '1',
        'OPENBLAS_NUM_THREADS': '1',
        'TOKENIZERS_PARALLELISM': 'false',  # Disable tokenizer parallelism warnings
        'PYTHONPATH': os.getcwd(),
        'PYTHON_VERSION': '3.11'
    }

    print("🔧 Setting CPU optimization environment variables...")
    for var, value in cpu_env_vars.items():
        os.environ[var] = value
        print(f"   {var}={value}")

def create_env_file():
    """Create environment configuration file"""
    if not os.path.exists('.env'):
        print("📝 Creating .env file...")

        env_content = '''# OpenAI Configuration (REQUIRED)
OPENAI_API_KEY=your_openai_api_key_here

# Application Settings
APP_ENV=development
DEBUG=True
PYTHON_VERSION=3.11
PROCESSING_MODE=cpu_optimized

# Performance Settings (CPU-optimized)
MAX_FILE_SIZE_MB=50
MAX_FILES_PER_SESSION=10
MAX_PDF_PAGES=50
MAX_EXCEL_ROWS=5000
MAX_RETRIEVAL_DOCS=4
CHUNK_SIZE=800
CHUNK_OVERLAP=100

# Model Settings (CPU-friendly)
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-4o-mini
MAX_TOKENS=1200
TEMPERATURE=0.1

# Chart Generation
ENABLE_CHART_GENERATION=True
MAX_CHART_DATA_POINTS=50

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/app.log

# Security
SECRET_KEY=your_secret_key_here
SESSION_TIMEOUT_HOURS=24

# Optional: Database (for production)
# DATABASE_URL=sqlite:///financial_rag.db
# REDIS_URL=redis://localhost:6379/0
'''

        with open('.env', 'w') as f:
            f.write(env_content)

        print("⚠️  IMPORTANT: Edit .env file and add your OpenAI API key!")
    else:
        print("✅ .env file already exists")

def create_cpu_config():
    """Create CPU-specific configuration file"""
    cpu_config = {
        "cpu_optimization": {
            "enabled": True,
            "max_workers": min(4, os.cpu_count() or 1),
            "chunk_size": 800,
            "max_pdf_pages": 50,
            "max_table_rows": 500,
            "embedding_batch_size": 20
        },
        "model_settings": {
            "embedding_model": "text-embedding-3-small",
            "llm_model": "gpt-4o-mini",
            "max_tokens": 1200,
            "temperature": 0.1
        },
        "memory_limits": {
            "max_context_length": 3000,
            "max_memory_length": 10,
            "max_retrieval_docs": 4
        }
    }

    import json
    with open('cpu_config.json', 'w') as f:
        json.dump(cpu_config, f, indent=2)

    print("📋 Created CPU optimization configuration")

def print_cpu_optimization_info():
    """Print CPU optimization information"""
    print("\n🚀 CPU OPTIMIZATION FEATURES ENABLED:")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("• Smaller embedding model (text-embedding-3-small)")
    print("• Cost-effective LLM (gpt-4o-mini)")
    print("• Reduced document chunk sizes")
    print("• Limited PDF page processing")
    print("• Batch processing for embeddings")
    print("• Memory-efficient table handling")
    print("• CPU-optimized chart generation")
    print("• Thread pool for blocking operations")

    print("\n📊 PERFORMANCE EXPECTATIONS:")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("• Document processing: 2-10 seconds per file")
    print("• Query response: 3-8 seconds")
    print("• Memory usage: 500MB - 2GB")
    print("• Chart generation: 1-3 seconds")

    print("\n🔧 uv Commands for CPU-optimized setup:")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("• uv sync                    - Install all dependencies")
    print("• uv run python app.py       - Start optimized backend")
    print("• uv run streamlit run streamlit_app.py  - Start frontend")
    print("• uv add psutil             - Add system monitoring")
    print("• uv pip list               - Show installed packages")

def check_requirements():
    """Check system requirements"""
    requirements = []

    # Check for curl/wget
    if platform.system().lower() != 'windows':
        if subprocess.run("which curl", shell=True, capture_output=True).returncode != 0:
            requirements.append("curl")

    if requirements:
        print(f"❌ Missing requirements: {', '.join(requirements)}")
        return False

    return True

def main():
    """Main setup function"""
    print("🎯 FINANCIAL RAG ASSISTANT - CPU-OPTIMIZED SETUP")
    print("=" * 55)
    print("🐍 Target: Python 3.11")
    print("🖥️  Mode: CPU-only processing")
    print("⚡ Package Manager: uv")
    print("=" * 55)

    if not check_requirements():
        sys.exit(1)

    if not setup_cpu_optimized_environment():
        sys.exit(1)

    print("\n🎉 Setup completed successfully!")
    print("Ready for CPU-optimized financial document analysis!")

if __name__ == "__main__":
    main()
