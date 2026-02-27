"""
run.py — One-click startup script for Meen Vazhikatti.
Usage: python run.py
"""
import subprocess, sys, os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

print("🐟 ═══════════════════════════════════════════")
print("   MEEN VAZHIKATTI — மீன் வழிகாட்டி")
print("   AI Fish Zone Prediction System")
print("═══════════════════════════════════════════════\n")

def run(cmd, label):
    print(f"▶ {label}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"  ⚠ Warning: {label} had issues, continuing...")
    print()

# Step 1: Install dependencies
run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "-q"], "Installing dependencies...")

# Step 2: Prepare training data
run([sys.executable, "ml/prepare_data.py"], "Preparing training data...")

# Step 3: Train ML model
if not os.path.exists("ml/fish_model.pkl"):
    run([sys.executable, "ml/train_model.py"], "Training XGBoost model...")
else:
    print("▶ ML model already exists, skipping training.\n")

# Step 4: Collect satellite data
run([sys.executable, "ml/collect_data.py"], "Collecting satellite data...")

# Step 5: Create .env from example if missing
if not os.path.exists(".env"):
    try:
        import shutil
        shutil.copy(".env.example", ".env")
        print("▶ Created .env from .env.example\n")
    except:
        pass

# Step 6: Start server
print("═══════════════════════════════════════════════")
print("✅ Setup complete!")
print("🌐 Opening http://localhost:8000")
print("📚 API docs at http://localhost:8000/docs")
print("═══════════════════════════════════════════════\n")

subprocess.run([sys.executable, "-m", "uvicorn", "backend.main:app", "--reload", "--host", "0.0.0.0", "--port", "8000"])
