#!/bin/bash

# Modern Setup Script for DQN-FlappyBird
# Supports Python 3.8+ and PyTorch 2.x

set -e  # Exit on any error

# Colors for output
RED='\e[1;31m'
GREEN='\e[1;32m'
YELLOW='\e[1;33m'
BLUE='\e[1;34m'
PURPLE='\e[1;35m'
CYAN='\e[1;36m'
NC='\e[0m' # No Color

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check Python version
check_python() {
    log_info "Checking Python version..."
    if ! command -v python3 &> /dev/null; then
        log_error "Python 3 is not installed. Please install Python 3.8 or higher."
        exit 1
    fi

    PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
    if python3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)"; then
        log_success "Python $PYTHON_VERSION detected ✓"
    else
        log_error "Python 3.8+ is required. Current version: $PYTHON_VERSION"
        exit 1
    fi
}

# Check CUDA availability
check_cuda() {
    log_info "Checking CUDA availability..."
    if python3 -c "import torch; print(torch.cuda.is_available())" 2>/dev/null | grep -q "True"; then
        CUDA_VERSION=$(python3 -c "import torch; print(torch.version.cuda)" 2>/dev/null)
        log_success "CUDA $CUDA_VERSION available ✓"
        return 0
    else
        log_warning "CUDA not available. Installing CPU-only version."
        return 1
    fi
}

# Create virtual environment
create_venv() {
    log_info "Setting up virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    log_success "Virtual environment created and activated ✓"
}

# Install dependencies
install_deps() {
    log_info "Installing dependencies..."

    # Upgrade pip
    pip install --upgrade pip

    # Install PyTorch (CPU by default, CUDA if available)
    if check_cuda; then
        log_info "Installing PyTorch with CUDA support..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    else
        log_info "Installing PyTorch CPU version..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    fi

    # Install other dependencies
    pip install -r requirements.txt
    log_success "All dependencies installed ✓"
}

# Setup complete message
setup_complete() {
    echo
    echo -e "${PURPLE}🎉 Setup Complete!${NC}"
    echo
    echo -e "${CYAN}Quick Start:${NC}"
    echo "1. Activate environment: source venv/bin/activate"
    echo "2. Train agent: python -m src.train"
    echo "3. Monitor training: tensorboard --logdir logs/"
    echo
    echo -e "${CYAN}For more options, see README.md${NC}"
}

# Main setup process
main() {
    echo -e "${PURPLE}"
    echo "🤖 DQN-FlappyBird Environment Setup"
    echo "=================================="
    echo -e "${NC}"

    check_python
    create_venv
    install_deps
    setup_complete
}

# Run main function
main "$@"
