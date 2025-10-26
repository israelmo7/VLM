import os
import platform
from mlx_vlm import load

model_path = "mlx-community/llava-1.5-7b-4bit"  # Same as run_model.py

def verify_model(model_path):
    """Verify that the model files exist and are accessible (optional)."""
    try:
        if not os.path.exists(model_path):
            return False, f"Model directory '{model_path}' does not exist."
        
        # Check for key model files
        expected_files = ["config.json", "model-00001-of-00002.safetensors"]
        missing_files = [f for f in expected_files if not os.path.exists(os.path.join(model_path, f))]
        
        if missing_files:
            return False, f"Missing model files: {', '.join(missing_files)}"
        
        # Basic size check
        for f in expected_files:
            file_path = os.path.join(model_path, f)
            size_kb = os.path.getsize(file_path) / 1024
            if size_kb < 1:
                return False, f"File '{f}' is too small ({size_kb:.1f} KB). Likely corrupted."
        
        return True, f"Model verified successfully in '{model_path}'."
    except Exception as e:
        return False, f"Error verifying model: {str(e)}"

def main():
    # Print diagnostics
    print(f"Python version: {platform.python_version()}")
    print(f"macOS version: {platform.mac_ver()[0]}")
    print(f"Target model: {model_path}")

    # Check for required dependency
    try:
        import mlx_vlm
        print("'mlx_vlm' library found.")
    except ImportError:
        print("Error: 'mlx_vlm' library not found. Install it via 'pip install mlx-vlm'.")
        return

    # Download and load the model (mlx_vlm handles caching automatically)
    print(f"Attempting to download/load model: {model_path}")
    try:
        model, processor = load(model_path)
        if model is None or processor is None:
            print("Error: Failed to load model or processor.")
            return
        print("Model downloaded and loaded successfully.")
        # Optional: Verify files explicitly (uncomment to enable)
        # success, message = verify_model(model_path)
        # print(message)
        # if not success:
        #     return
        print("Model is ready for use with 'run_model.py'.")
        print("(mlx_vlm automatically caches the model files)")
    except Exception as e:
        print(f"Error during download or loading: {str(e)}")
        print("Check your internet connection and try again.")

if __name__ == "__main__":
    main()