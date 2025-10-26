import os
import subprocess
import platform
from mlx_vlm import load, generate, apply_chat_template
from mlx_vlm.utils import load_config

model_path = "mlx-community/llava-1.5-7b-4bit"

def show_output_popup(output, auto_close_seconds=5):
    """Show only the model output in a native macOS popup."""
    output = output.replace('"', '\\"').replace('\n', ' ').replace('\r', ' ')
    applescript = f'''
    display notification "{output}" with title "Answer:"
    '''
    try:
        subprocess.call(['osascript', '-e', applescript], timeout=10)
    except Exception as e:
        print(f"Error displaying output popup: {e}")
        print("Output:", output)

def main():
    # Print diagnostics
    print(f"Python version: {platform.python_version()}")
    print(f"macOS version: {platform.mac_ver()[0]}")
    print(f"Loading model from '{model_path}'...")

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

    chat_history = ""
    # Minimal prompt loop
    print("Enter a prompt (or 'q' to exit):")
    while True:
        try:
            prompt = input("Prompt: ").strip()
            if prompt.lower() == "q":
                print("Session ended. Model unloaded.")
                break

            if not prompt:
                print("Prompt Error: Empty prompt. Please enter a valid prompt or 'q' to exit.")
                continue

            # Format prompt
            try:
                formatted_prompt = apply_chat_template(processor, config, prompt, num_images=0)
                if formatted_prompt is None:
                    print("Prompt Error: Formatted prompt is None.")
                    continue
            except Exception as e:
                print(f"Prompt Error: Error formatting prompt: {str(e)}")
                continue

            # Generate response
            try:
                full_prompt = f"{chat_history}<s>[INST]{formatted_prompt}[/INST]"
                output = generate(model, processor, full_prompt, images=None, max_tokens=200, temp=0.0, verbose=False)
                if output is None:
                    print("Generation Error: No output generated.")
                    continue
                show_output_popup(output, 5)
                chat_history += f"<s>[INST]{formatted_prompt}[/INST]{output}</s>"
                print("Output:", output)
            except Exception as e:
                print(f"Generation Error: Error during generation: {str(e)}")
                continue

        except KeyboardInterrupt:
            print("\nSession interrupted. Model unloaded.")
            break
        except Exception as e:
            print(f"Unexpected Error: {str(e)}. Continuing loop...")

    print("Session ended. Model unloaded.")

if __name__ == "__main__":
    main()