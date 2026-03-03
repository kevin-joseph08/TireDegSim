"""Test script to verify installation and imports."""

import sys


def test_imports():
    """Test that all required packages can be imported."""
    print("Testing package imports...")
    
    packages = {
        'pandas': 'pandas',
        'numpy': 'numpy',
        'fastf1': 'fastf1',
        'sklearn': 'scikit-learn',
        'xgboost': 'xgboost',
        'matplotlib': 'matplotlib'
    }
    
    failed = []
    
    for module, package in packages.items():
        try:
            __import__(module)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} - NOT INSTALLED")
            failed.append(package)
    
    if failed:
        print(f"\n❌ Missing packages: {', '.join(failed)}")
        print("Run: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All packages installed successfully!")
        return True


def test_modules():
    """Test that all project modules can be imported."""
    print("\nTesting project modules...")
    
    modules = [
        'config',
        'data_loader',
        'feature_engineering',
        'train_model',
        'evaluation',
        'strategy_simulator'
    ]
    
    failed = []
    
    for module in modules:
        try:
            __import__(module)
            print(f"✓ {module}.py")
        except ImportError as e:
            print(f"✗ {module}.py - ERROR: {e}")
            failed.append(module)
    
    if failed:
        print(f"\n❌ Module import errors: {', '.join(failed)}")
        return False
    else:
        print("\n✅ All project modules loaded successfully!")
        return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("Tire Strategy Engine - Installation Test")
    print("=" * 60)
    print()
    
    packages_ok = test_imports()
    modules_ok = test_modules()
    
    print("\n" + "=" * 60)
    if packages_ok and modules_ok:
        print("✅ Installation verified! Ready to run main.py")
    else:
        print("❌ Installation incomplete. Fix errors above.")
    print("=" * 60)
    
    return packages_ok and modules_ok


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
