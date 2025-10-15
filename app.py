import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Load Anki-2.5 model
model_name = "anktechsol/anki-2.5"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,
    device_map="auto"
)

def respond(message, history, system_message, max_tokens, temperature, top_p):
    """
    Indian Language Q&A powered by Anki-2.5
    Supports Hindi, Tamil, Bengali, Telugu, and other Indian languages
    """
    # Construct conversation with system message
    conversation = [{"role": "system", "content": system_message}]
    
    # Add history
    for msg in history:
        if isinstance(msg, dict):
            conversation.append(msg)
        elif len(msg) == 2:
            conversation.append({"role": "user", "content": msg[0]})
            conversation.append({"role": "assistant", "content": msg[1]})
    
    # Add current message
    conversation.append({"role": "user", "content": message})
    
    # Generate response
    inputs = tokenizer.apply_chat_template(
        conversation,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
    return response

# Create ChatInterface with Indian language focus
chatbot = gr.ChatInterface(
    respond,
    title="🇮🇳 Indian Language Q&A Assistant - Powered by Anki-2.5",
    description="Ask questions in Hindi, Tamil, Bengali, Telugu, Urdu, Gujarati, and other Indian languages. This assistant understands Indian cultural context and regional nuances.",
    examples=[
        ["भारत की राजधानी क्या है?"],
        ["இந்தியாவில் எத்தனை மாநிலங்கள் உள்ளன?"],
        ["ভারতের সবচেয়ে বড় শহর কোনটি?"],
        ["What are the major festivals celebrated in India?"],
    ],
    additional_inputs=[
        gr.Textbox(
            value="You are a helpful assistant specializing in Indian languages and culture. You understand Hindi, Tamil, Bengali, Telugu, and other Indian languages. Respond accurately and culturally appropriately.",
            label="System Message"
        ),
        gr.Slider(minimum=50, maximum=1024, value=256, step=1, label="Max Tokens"),
        gr.Slider(minimum=0.1, maximum=1.5, value=0.7, step=0.1, label="Temperature"),
        gr.Slider(minimum=0.1, maximum=1.0, value=0.95, step=0.05, label="Top-p"),
    ],
    theme=gr.themes.Soft(),
)

if __name__ == "__main__":
    chatbot.launch()