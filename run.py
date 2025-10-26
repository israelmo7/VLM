import os
import platform
from mlx_vlm import load, generate, apply_chat_template
from mlx_vlm.utils import load_config

model_path = "mlx-community/llava-1.5-7b-4bit"

def main():
    # Print diagnostics
    print(f"Python version: {platform.python_version()}")
    print(f"macOS version: {platform.mac_ver()[0]}")
    print(f"Loading model from '{model_path}'...")

    # Check for required dependencies
    try:
        import mlx_vlm
        print("'mlx_vlm' library found.")
    except ImportError:
        print("Error: 'mlx_vlm' library not found. Install it via 'pip install mlx-vlm'.")
        return

    # Load model and processor once
    try:
        model, processor = load(model_path)
        if model is None or processor is None:
            print("Model Error: Failed to load model or processor.")
            return
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Model Error: Error loading model from '{model_path}': {str(e)}")
        return

    # Load configuration
    try:
        config = load_config(model_path)
        if config is None:
            print("Config Error: Configuration is None.")
            return
        print("Configuration loaded successfully.")
    except Exception as e:
        print(f"Config Error: Error loading configuration: {str(e)}")
        return

    # Chat loop
    print("Enter a prompt (or 'q' to exit):")
    while True:
        try:
            prompt = input("Prompt: ").strip()
            if prompt.lower() == "q":
                print("Session ended. Model unloaded.")
                break

            if not prompt:
                print("Error: Empty prompt. Please enter a valid prompt or 'q' to exit.")
                continue

            # Format prompt
            try:
                formatted_prompt = apply_chat_template(processor, config, prompt, num_images=0)
                if formatted_prompt is None:
                    print("Error: Formatted prompt is None.")
                    continue
            except Exception as e:
                print(f"Error: Failed to format prompt: {str(e)}")
                continue

            # Generate response
            try:
                print("Generating response...")
                output = generate(model, processor, formatted_prompt, images=None, max_tokens=200, temp=0.0, verbose=False)
                if output is None:
                    print("Error: No output generated.")
                    continue
                print("Output:", output)
            except Exception as e:
                print(f"Error: Failed to generate response: {str(e)}")
                continue

        except KeyboardInterrupt:
            print("\nSession interrupted. Model unloaded.")
            break
        except Exception as e:
            print(f"Unexpected error: {str(e)}. Continuing loop...")

    print("Session ended. Model unloaded.")

if __name__ == "__main__":
    main()