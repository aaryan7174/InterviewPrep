"""
Verification script to check if all dependencies are installed correctly
"""

import sys

def check_import(module_name, package_name=None):
    """Check if a module can be imported"""
    try:
        __import__(module_name)
        print(f"[OK] {package_name or module_name}")
        return True
    except ImportError as e:
        print(f"[FAIL] {package_name or module_name} - {e}")
        return False

def main():
    print("Checking dependencies...")
    print("=" * 50)
    
    checks = [
        ("streamlit", "Streamlit"),
        ("langchain", "LangChain"),
        ("langchain_groq", "LangChain Groq"),
        ("chromadb", "ChromaDB"),
        ("whisper", "OpenAI Whisper"),
        ("dotenv", "python-dotenv"),
        ("yaml", "PyYAML"),
        ("reportlab", "ReportLab"),
    ]
    
    results = []
    for module, name in checks:
        results.append(check_import(module, name))
    
    print("=" * 50)
    
    # Optional dependencies
    print("\nChecking optional dependencies...")
    print("=" * 50)
    
    optional_checks = [
        ("elevenlabs", "ElevenLabs (optional)"),
        ("TTS", "Coqui TTS (optional)"),
    ]
    
    for module, name in optional_checks:
        check_import(module, name)
    
    print("=" * 50)
    
    # Check environment variables
    print("\nChecking environment variables...")
    print("=" * 50)
    
    import os
    from dotenv import load_dotenv
    load_dotenv()
    
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        print("[OK] GROQ_API_KEY found")
    else:
        print("[FAIL] GROQ_API_KEY not found - REQUIRED")
    
    elevenlabs_key = os.getenv("ELEVENLABS_API_KEY")
    if elevenlabs_key:
        print("[OK] ELEVENLABS_API_KEY found (optional)")
    else:
        print("[WARN] ELEVENLABS_API_KEY not found (optional)")
    
    print("=" * 50)
    
    # Summary
    if all(results):
        print("\n[SUCCESS] All required dependencies are installed!")
        print("You can run the application with: streamlit run app.py")
    else:
        print("\n[ERROR] Some dependencies are missing.")
        print("Please run: pip install -r requirements.txt")
        sys.exit(1)

if __name__ == "__main__":
    main()

