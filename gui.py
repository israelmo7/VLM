import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Disable parallelism to avoid warning
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)  # Suppress deprecation warning temporarily
import subprocess
import platform
from mlx_vlm import load, generate, apply_chat_template
from mlx_vlm.utils import load_config
import traceback
import re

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

def clean_output(output):
    """Remove [INST] ... [/INST] tags from model output."""
    if output:
        output = re.sub(r'\[INST\](.*?)\[/INST\]', r'\1', output).strip()
    return output

def main():
    print(f"Python version: {platform.python_version()}")
    print(f"macOS version: {platform.mac_ver()[0]}")
    print(f"Loading model from '{model_path}'...")

    try:
        model, processor = load(model_path)
        if model is None or processor is None:
            print("Model Error: Failed to load model or processor.")
            return
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Model Error: Error loading model from '{model_path}': {str(e)}")
        traceback.print_exc()
        return

    try:
        config = load_config(model_path)
        if config is None:
            print("Config Error: Configuration is None.")
            return
        print("Configuration loaded successfully.")
    except Exception as e:
        print(f"Config Error: Error loading configuration: {str(e)}")
        traceback.print_exc()
        return

    # Store chat history as a list of messages
    chat_history = []
    max_history = 6  # Sliding window: keep last 6 messages (3 user-assistant pairs)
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

            # Add user prompt to chat history
            chat_history.append({"role": "user", "content": prompt})
            # Apply sliding window
            if len(chat_history) > max_history:
                chat_history = chat_history[-max_history:]
            print(f"Chat history: {chat_history}")  # Debug

            try:
                # Format chat history as a string in LLaVA format
                formatted_history = ""
                for msg in chat_history[:-1]:  # Exclude the current prompt
                    if msg["role"] == "user":
                        formatted_history += f"<s>[INST] {msg['content']} [/INST]"
                    else:
                        formatted_history += f" {msg['content']} </s>"
                print(f"Formatted history: {formatted_history}")  # Debug

                # Format the current prompt with apply_chat_template
                # Add instruction for meta-questions
                if any(keyword in prompt.lower() for keyword in ["what i sent", "how many msgs", "first thing", "earlier"]):
                    prompt_with_instruction = (
                        f"You are an assistant with access to our full conversation history. "
                        f"If asked about previous messages or their count, refer to the history provided. "
                        f"The history is: {formatted_history}\nCurrent prompt: {prompt}"
                    )
                else:
                    prompt_with_instruction = prompt
                formatted_prompt = apply_chat_template(processor, config, prompt_with_instruction, num_images=0)
                if formatted_prompt is None:
                    print("Prompt Error: Formatted prompt is None.")
                    chat_history.pop()  # Remove invalid prompt
                    continue
                print(f"Formatted prompt (current): {formatted_prompt}")  # Debug

                # Combine history and current prompt
                full_prompt = formatted_history + formatted_prompt
                print(f"Full prompt: {full_prompt}")  # Debug
            except Exception as e:
                print(f"Prompt Error: Error formatting prompt: {str(e)}")
                traceback.print_exc()
                chat_history.pop()  # Remove invalid prompt
                continue

            try:
                print(f"Generating with prompt: {full_prompt}")  # Debug
                output = generate(model, processor, full_prompt, images=None, max_tokens=200, temp=0.0, verbose=True)
                if output is None or not output.strip():
                    print("Generation Error: No output generated or output is empty.")
                    chat_history.pop()  # Remove invalid prompt
                    continue
                # Clean output to remove unwanted tags
                cleaned_output = clean_output(output)
                print(f"Raw output: {output}")  # Debug
                print(f"Cleaned output: {cleaned_output}")  # Debug
                show_output_popup(cleaned_output, 5)
                # Add assistant response to chat history
                chat_history.append({"role": "assistant", "content": cleaned_output})
                print("Output:", cleaned_output)
            except Exception as e:
                print(f"Generation Error: Error during generation: {str(e)}")
                traceback.print_exc()
                chat_history.pop()  # Remove invalid prompt
                continue

        except KeyboardInterrupt:
            print("\nSession interrupted. Model unloaded.")
            break
        except Exception as e:
            print(f"Unexpected Error: {str(e)}")
            traceback.print_exc()
            continue

    print("Session ended. Model unloaded.")

if __name__ == "__main__":
    main()