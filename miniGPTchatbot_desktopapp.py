import sys
import os
import threading
import tkinter as tk
from tkinter import scrolledtext
import torch
import torch.nn as nn
import torch.nn.functional as F

# CRITICAL FIX FOR PYINSTALLER + PYTORCH
if getattr(sys, 'frozen', False):
    os.environ["TORCH_LIBRARY_PATH"] = os.path.join(sys._MEIPASS, "torch", "lib")

# -----------------------------
# 1. Q&A Dataset & Tokenizer Setup
# -----------------------------
training_text = """
Question: What is your name?
Answer: I am MiniGPT, a tiny language model.<|end|>
Question: Who created you?
Answer: I was built using PyTorch.<|end|>
Question: What is the capital of France?
Answer: The capital of France is Paris.<|end|>
Question: What is 2 plus 2?
Answer: 2 plus 2 equals 4.<|end|>
Question: What do dogs love to do?
Answer: Dogs love to sleep and chase foxes.<|end|>
"""

chars = sorted(list(set(training_text)))
vocab_size = len(chars)

char_to_int = {ch: i for i, ch in enumerate(chars)}
int_to_char = {i: ch for i, ch in enumerate(chars)}

def encode(text):
    return [char_to_int[c] for c in text if c in char_to_int]

def decode(tokens):
    return ''.join(int_to_char[t] for t in tokens)

# -----------------------------
# 2. Hyperparameters & Data Fetching
# -----------------------------
embed_dim = 128
num_heads = 4
num_layers = 3
block_size = 64
batch_size = 16
learning_rate = 1e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'

encoded_data = torch.tensor(encode(training_text), dtype=torch.long)

def get_batch():
    ix = torch.randint(0, len(encoded_data) - block_size, (batch_size,))
    x = torch.stack([encoded_data[i:i+block_size] for i in ix])
    y = torch.stack([encoded_data[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

# -----------------------------
# 3. Transformer Components
# -----------------------------
class SelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

    def forward(self, x):
        _, seq_len, _ = x.shape
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)
        attn_output, _ = self.attn(x, x, x, attn_mask=mask, is_causal=True, need_weights=False)
        return attn_output

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attn = SelfAttention(embed_dim, num_heads)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim)
        )
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

# -----------------------------
# 4. Mini-GPT Model
# -----------------------------
class MiniGPT(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, block_size):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(block_size, embed_dim)
        self.blocks = nn.Sequential(*[TransformerBlock(embed_dim, num_heads) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        tok_emb = self.token_emb(idx)
        pos_emb = self.pos_emb(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits

    def generate_answer(self, idx, max_new_tokens, stop_str="<|end|>"):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits / 0.8, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
            
            current_text = decode(idx[0].tolist())
            if current_text.endswith(stop_str):
                break
        return idx

# Initialize Model
model = MiniGPT(vocab_size, embed_dim, num_heads, num_layers, block_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# -----------------------------
# 5. Desktop Application UI Window (Tkinter)
# -----------------------------
class ChatbotApp:
    def __init__(self, root):
        self.root = root
        self.root.title("MiniGPT Desktop Client")
        self.root.geometry("480x580")
        self.root.configure(bg="#f3f4f6")

        # Top Info Bar - FIXED configuration flags
        self.status_label = tk.Label(root, text="System: Preparing dataset...", font=("Arial", 10, "italic"), bg="#e5e7eb", fg="#374151", anchor="w", padx=8, pady=8)
        self.status_label.pack(fill=tk.X)

        # Scrolled Text Box for Chat History
        self.chat_display = scrolledtext.ScrolledText(root, state='disabled', wrap=tk.WORD, font=("Arial", 10), bg="white", relief=tk.FLAT)
        self.chat_display.pack(padx=15, pady=15, fill=tk.BOTH, expand=True)

        # Bottom Input Framework
        input_frame = tk.Frame(root, bg="#f3f4f6")
        input_frame.pack(padx=15, pady=15, fill=tk.X, side=tk.BOTTOM)

        self.input_field = tk.Entry(input_frame, font=("Arial", 11), relief=tk.SOLID, bd=1)
        self.input_field.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8, padx=(0, 10))
        self.input_field.bind("<Return>", lambda event: self.start_message_thread())
        self.input_field.config(state='disabled') 

        # Send Button - FIXED configuration flags
        self.send_button = tk.Button(input_frame, text="Send", font=("Arial", 10, "bold"), bg="#4f46e5", fg="white", relief=tk.FLAT, command=self.start_message_thread, padx=15)
        self.send_button.pack(side=tk.RIGHT, ipady=6)
        self.send_button.config(state='disabled')

        # Trigger non-blocking AI model training
        threading.Thread(target=self.train_model_backend, daemon=True).start()

    def update_chat(self, sender, message, color):
        self.chat_display.config(state='normal')
        self.chat_display.insert(tk.END, f"{sender}: ", "bold_tag")
        self.chat_display.insert(tk.END, f"{message}\n\n")
        
        self.chat_display.tag_config("bold_tag", font=("Arial", 10, "bold"), foreground=color)
        self.chat_display.config(state='disabled')
        self.chat_display.yview(tk.END) 

    def train_model_backend(self):
        global model, optimizer
        self.status_label.config(text="System: Optimization training started... Please wait.")
        
        for step in range(200):
            xb, yb = get_batch()
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if step % 50 == 0:
                self.root.after(0, lambda s=step, l=loss.item(): self.status_label.config(text=f"Training Loss: {l:.4f} (Step {s}/300)"))
        
        model.eval()
        self.status_label.config(text="System: Operational! Connection secure.", fg="#16a34a")
        self.input_field.config(state='normal')
        self.send_button.config(state='normal')
        self.root.after(0, lambda: self.update_chat("System", "Neural engine training completed successfully. Ask away!", "#4b5563"))

    def start_message_thread(self):
        query = self.input_field.get().strip()
        if not query or self.send_button['state'] == 'disabled':
            return
            
        self.input_field.delete(0, tk.END)
        self.update_chat("You", query, "#4f46e5")
        
        self.input_field.config(state='disabled')
        self.send_button.config(state='disabled')
        
        threading.Thread(target=self.process_ai_response, args=(query,), daemon=True).start()

    def process_ai_response(self, user_query):
        prompt = f"Question: {user_query}\nAnswer:"
        
        with torch.no_grad():
            tokens = torch.tensor([encode(prompt)], dtype=torch.long).to(device)
            generated = model.generate_answer(tokens, max_new_tokens=50, stop_str="<|end|>")
            full_output = decode(generated[0].tolist())
            answer = full_output[len(prompt):].replace("<|end|>", "").strip()
            
        if not answer:
            answer = "I'm not quite sure how to answer that based on my local matrix training data."

        self.root.after(0, lambda: self.finalize_ui_response(answer))

    def finalize_ui_response(self, answer):
        self.update_chat("MiniGPT", answer, "#059669")
        self.input_field.config(state='normal')
        self.send_button.config(state='normal')
        self.input_field.focus()

# -----------------------------
# 6. Runtime Orchestrator
# -----------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = ChatbotApp(root)
    root.mainloop()