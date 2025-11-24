#!/bin/bash

echo "Starting AI Interview Partner..."
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Check if .env exists
if [ ! -f ".env" ]; then
    echo ""
    echo "WARNING: .env file not found!"
    echo "Please create .env file with your GROQ_API_KEY"
    echo "You can copy .env.example to .env and add your keys"
    echo ""
    read -p "Press enter to continue anyway..."
fi

# Install/update dependencies
echo "Installing dependencies..."
pip install -r requirements.txt --quiet

# Create necessary directories
mkdir -p memory/chroma_store

# Run Streamlit
echo ""
echo "Starting Streamlit application..."
echo ""
streamlit run app.py


