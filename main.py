import asyncio
import os
import time
import httpx
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

app = FastAPI()

# Comma-separated list of your Smart AI Helper data center URLs
# Add more Render region URLs here as you deploy them (e.g. Frankfurt, Oregon, Singapore)
DEFAULT_HELPERS = "https://ai-usuwork-severs-ickwpqlc8cn3.onrender.com"
HELPER_NODES = [
    url.strip().rstrip("/")
    for url in os.getenv("HELPER_URLS", DEFAULT_HELPERS).split(",")
    if url.strip()
]

# ~258 MB quantized 360M model — fits safely inside Render's 512 MB RAM limit
model_path = hf_hub_download(
    repo_id="bartowski/SmolLM2-360M-Instruct-GGUF",
    filename="SmolLM2-360M-Instruct-Q4_K_M.gguf"
)

llm = Llama(
    model_path=model_path,
    n_ctx=1536,
    n_threads=2,
    verbose=False
)

class Turn(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    history: list[Turn] = []
    use_helper: bool = True

async def query_node(client: httpx.AsyncClient, base_url: str, query: str):
    start = time.perf_counter()
    r = await client.post(f"{base_url}/assist", json={"query": query})
    r.raise_for_status()
    latency_ms = int((time.perf_counter() - start) * 1000)
    return {
        "node": base_url,
        "context": r.json().get("context", ""),
        "latency_ms": latency_ms
    }

async def query_fastest_datacenter(query: str):
    """Races all configured helper data centers and returns the fastest valid response."""
    if not HELPER_NODES:
        return None

    async with httpx.AsyncClient(timeout=55.0) as client:
        tasks = [asyncio.create_task(query_node(client, url, query)) for url in HELPER_NODES]
        for completed in asyncio.as_completed(tasks):
            try:
                result = await completed
                # Cancel slower remaining tasks once the fastest node responds
                for t in tasks:
                    if not t.done():
                        t.cancel()
                return result
            except Exception:
                continue
    return None

@app.post("/chat")
async def chat(req: ChatRequest):
    helper_context = ""
    active_dc = None
    latency_ms = None

    if req.use_helper and HELPER_NODES:
        res = await query_fastest_datacenter(req.message)
        if res:
            helper_context = res["context"]
            active_dc = res["node"].replace("https://", "").split(".")[0]
            latency_ms = res["latency_ms"]

    system_prompt = (
        "You are a sharp, helpful, concise AI assistant. "
        "Use the Smart Helper Notes below when relevant to give accurate, grounded answers."
    )
    if helper_context and helper_context != "No external facts found.":
        system_prompt += f"\n\nSmart Helper Notes:\n{helper_context}"

    messages = [{"role": "system", "content": system_prompt}]
    for turn in req.history[-4:]:
        if turn.role in ("user", "assistant"):
            messages.append({"role": turn.role, "content": turn.content})
    messages.append({"role": "user", "content": req.message})

    response = llm.create_chat_completion(
        messages=messages,
        max_tokens=280,
        temperature=0.6
    )
    reply = response["choices"][0]["message"]["content"]
    return {
        "reply": reply,
        "used_helper": bool(helper_context and helper_context != "No external facts found."),
        "datacenter": active_dc,
        "latency_ms": latency_ms
    }

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <title>The AI (Multi-Region)</title>
      <style>
        body { font-family: system-ui, sans-serif; background: #09090b; color: #fafafa; max-width: 640px; margin: 0 auto; padding: 14px; display: flex; flex-direction: column; height: 93vh; }
        .top { display: flex; justify-content: space-between; align-items: center; padding-bottom: 10px; border-bottom: 1px solid #27272a; }
        h2 { margin: 0; font-size: 17px; }
        .controls { display: flex; align-items: center; gap: 12px; font-size: 13px; color: #a1a1aa; }
        .clear-btn { background: #27272a; color: #e4e4e7; padding: 5px 10px; border-radius: 6px; font-size: 12px; border: none; cursor: pointer; }
        #chat { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; padding: 12px 0; }
        .msg { padding: 10px 14px; border-radius: 14px; max-width: 84%; line-height: 1.45; white-space: pre-wrap; font-size: 15px; }
        .user { background: #2563eb; align-self: flex-end; }
        .bot { background: #18181b; border: 1px solid #27272a; align-self: flex-start; }
        .tag { font-size: 11px; color: #34d399; margin-bottom: 4px; display: block; }
        .bar { display: flex; gap: 8px; }
        input[type=text] { flex: 1; padding: 12px; border-radius: 10px; border: 1px solid #3f3f46; background: #18181b; color: #fff; font-size: 16px; }
        button.send { padding: 12px 18px; border-radius: 10px; border: none; background: #2563eb; color: #fff; font-weight: 600; font-size: 16px; }
      </style>
    </head>
    <body>
      <div class="top">
        <h2>The AI</h2>
        <div class="controls">
          <label><input type="checkbox" id="helper" checked> Smart Helper</label>
          <button class="clear-btn" onclick="clearChat()">Clear</button>
        </div>
      </div>
      <div id="chat"><div class="msg bot">Multi-region router active. Ask me anything!</div></div>
      <div class="bar">
        <input type="text" id="inp" placeholder="Ask anything..." onkeydown="if(event.key==='Enter') send()" />
        <button class="send" onclick="send()">Send</button>
      </div>
      <script>
        let history = [];

        function clearChat() {
          history = [];
          document.getElementById('chat').innerHTML = '<div class="msg bot">Chat cleared. Ready!</div>';
        }

        async function send() {
          const inp = document.getElementById('inp');
          const chat = document.getElementById('chat');
          const useHelper = document.getElementById('helper').checked;
          const text = inp.value.trim();
          if (!text) return;
          inp.value = '';
          chat.innerHTML += `<div class="msg user">${text}</div>`;

          const wait = document.createElement('div');
          wait.className = 'msg bot';
          wait.innerText = useHelper ? 'Routing to fastest data center...' : 'Thinking...';
          chat.appendChild(wait);
          chat.scrollTop = chat.scrollHeight;

          try {
            const res = await fetch('/chat', {
              method: 'POST',
              headers: {'Content-Type': 'application/json'},
              body: JSON.stringify({message: text, history: history, use_helper: useHelper})
            });
            const data = await res.json();
            const badge = data.datacenter
              ? `<span class="tag">DC: ${data.datacenter} (${data.latency_ms}ms)</span>`
              : '';
            wait.innerHTML = badge + data.reply;
            history.push({role: 'user', content: text});
            history.push({role: 'assistant', content: data.reply});
          } catch (e) {
            wait.innerText = 'Data center waking up—tap Send again in a few seconds.';
          }
          chat.scrollTop = chat.scrollHeight;
        }
      </script>
    </body>
    </html>
    """
