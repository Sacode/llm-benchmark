# Ollama Python SDK Integration Guide

## Overview

This guide provides a **comprehensive** reference for integrating the [Ollama Python SDK](https://github.com/ollama/ollama-python) into your project. The SDK wraps the Ollama REST API, enabling easy model management, chat, completions, embeddings, and more, both synchronously and asynchronously.

---

## Prerequisites

- **Ollama server** installed and running locally or remotely. [Download here](https://ollama.com/download)
- At least one model pulled locally:  

  ```bash
  ollama pull llama3.2
  ```

  See [Ollama Models](https://ollama.com/search) for options.

---

## Installation

```bash
pip install ollama
```

Or add to `requirements.txt`:

```
ollama>=0.1.0
```

---

## Initialization & Configuration

### Default usage

The SDK connects to `http://localhost:11434` by default.

### Custom client (sync)

```python
from ollama import Client

client = Client(
    host='http://your-ollama-server:11434',
    headers={'Authorization': 'Bearer YOUR_TOKEN'}  # if needed
)
response = client.chat(model='llama3.2', messages=[{'role': 'user', 'content': 'Hello'}])
```

### Async client

```python
from ollama import AsyncClient
import asyncio

async def main():
    client = AsyncClient(host='http://your-ollama-server:11434')
    resp = await client.chat(model='llama3.2', messages=[{'role': 'user', 'content': 'Hi'}])
    print(resp.message.content)

asyncio.run(main())
```

---

## Core Functionality

### 1. Chat API (preferred for conversational LLMs)

Supports multi-turn chat, roles, tools, images, structured outputs, streaming.

#### Basic chat

```python
from ollama import chat

resp = chat(
    model='llama3.2',
    messages=[{'role': 'user', 'content': 'Why is the sky blue?'}]
)
print(resp['message']['content'])
# or
print(resp.message.content)
```

#### Streaming chat

```python
stream = chat(
    model='llama3.2',
    messages=[{'role': 'user', 'content': 'Tell me a joke'}],
    stream=True
)
for chunk in stream:
    print(chunk['message']['content'], end='', flush=True)
```

#### Chat with tools

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather info",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"}
                },
                "required": ["location"]
            }
        }
    }
]

resp = chat(
    model='llama3.2',
    messages=[{'role': 'user', 'content': 'What is the weather in Paris?'}],
    tools=tools,
    stream=False
)
print(resp.message.content)
```

#### Chat with images (multimodal)

```python
import base64

with open('image.png', 'rb') as f:
    img_b64 = base64.b64encode(f.read()).decode()

resp = chat(
    model='llava',
    messages=[{'role': 'user', 'content': 'Describe this image', 'images': [img_b64]}],
    stream=False
)
print(resp.message.content)
```

#### Structured outputs & JSON mode

```python
schema = {
    "type": "object",
    "properties": {
        "age": {"type": "integer"},
        "available": {"type": "boolean"}
    },
    "required": ["age", "available"]
}

resp = chat(
    model='llama3.2',
    messages=[{'role': 'user', 'content': 'Ollama is 22 years old. Return JSON with age and availability.'}],
    format=schema,
    stream=False
)
print(resp.message.content)
```

Or enforce JSON output:

```python
resp = chat(
    model='llama3.2',
    messages=[{'role': 'user', 'content': 'Respond in JSON'}],
    format='json',
    stream=False
)
print(resp.message.content)
```

---

### 2. Generate API (prompt completion)

Simpler, single prompt completions.

```python
from ollama import generate

resp = generate(
    model='llama3.2',
    prompt='Tell me a joke.'
)
print(resp['response'])
```

Streaming:

```python
for chunk in generate('llama3.2', 'Tell me a joke.', stream=True):
    print(chunk['response'], end='', flush=True)
```

---

### 3. Embeddings

Single or batch embeddings.

```python
from ollama import embed

# Single string
emb = embed(model='llama3.2', input='Hello world')
print(emb['embedding'])

# Batch
emb = embed(model='llama3.2', input=['Hello', 'world'])
print(emb['embeddings'])
```

---

### 4. Model Management

```python
import ollama

# List local models
models = ollama.list()
for m in models['models']:
    print(m['name'])

# Show model info
info = ollama.show('llama3.2')
print(info)

# Pull model
for progress in ollama.pull('llama3.2'):
    print(progress)

# Push model
for progress in ollama.push('namespace/model:tag'):
    print(progress)

# Create custom model
ollama.create(
    model='custom-model',
    from_='llama3.2',
    system='You are helpful.'
)

# Copy model
ollama.copy('llama3.2', 'backup-llama3.2')

# Delete model
ollama.delete('llama3.2')

# List running models
print(ollama.ps())
```

---

## Asynchronous Usage

All above operations can be performed asynchronously with `AsyncClient`.

```python
from ollama import AsyncClient
import asyncio

async def main():
    client = AsyncClient()
    resp = await client.chat(model='llama3.2', messages=[{'role': 'user', 'content': 'Hi'}])
    print(resp.message.content)

    # Streaming async
    async for chunk in await client.chat(model='llama3.2', messages=[{'role': 'user', 'content': 'Hi'}], stream=True):
        print(chunk['message']['content'], end='', flush=True)

asyncio.run(main())
```

---

## Important Parameters (for `chat` and `generate`)

- `model`: model name (e.g., `'llama3.2'`)
- `prompt`: prompt string (for `generate`)
- `messages`: list of dicts with `role` and `content` (for `chat`)
- `stream`: `True` for streaming tokens
- `format`: `'json'` or JSON schema dict for structured outputs
- `images`: list of base64 images (multimodal)
- `tools`: list of tool/function definitions (for tool use)
- `options`: dict of generation options:
  - `temperature`: float, sampling temperature
  - `top_p`: nucleus sampling probability
  - `top_k`: top-k sampling
  - `min_p`, `typical_p`
  - `repeat_penalty`, `presence_penalty`, `frequency_penalty`
  - `mirostat`, `mirostat_tau`, `mirostat_eta`
  - `num_predict`: max tokens to generate
  - `seed`: random seed for reproducibility
  - `stop`: list of stop sequences
  - `num_keep`, `repeat_last_n`
  - `num_ctx`, `num_batch`, `num_gpu`, `main_gpu`, `low_vram`, `vocab_only`, `use_mmap`, `use_mlock`, `num_thread`
  - `penalize_newline`
- `keep_alive`: how long to keep model loaded (`'5m'`, `'30m'`, `'1h'`, `'inf'`, `0` to unload)
- `raw`: disable prompt templating (advanced)

---

## Error Handling

Wrap calls in try-except:

```python
import ollama

try:
    resp = ollama.generate(model='llama3.2', prompt='Hi')
except ollama.ResponseError as e:
    print('Error:', e.error)
    if e.status_code == 404:
        ollama.pull('llama3.2')
except Exception as e:
    print('Unexpected error:', e)
```

---

## Best Practices

- **Always pull models** before use.
- Use **streaming** for large outputs to reduce latency.
- Prefer **chat API** for multi-turn conversations, tool use, images, or structured outputs.
- Use **async** clients for concurrent or non-blocking calls.
- Handle exceptions gracefully.
- Secure your Ollama server if exposed beyond localhost.
- For reproducibility, set `seed`.
- For custom models, use `create`, `copy`, `push`.
- For multimodal, encode images as base64.
- For structured outputs, use JSON schema or `'json'` format.
- Manage concurrency/threading yourself if needed.

---

## Troubleshooting

- **Connection errors**: Ensure Ollama server is running and accessible.
- **Model not found**: Pull the model first.
- **Slow responses**: Use streaming, increase hardware resources.
- **Memory issues**: Reduce context size (`num_ctx`), unload unused models (`keep_alive=0`).
- **Unexpected outputs**: Adjust temperature, top_p, penalties, or use raw mode.
- **Multimodal issues**: Ensure images are base64 encoded and model supports images (e.g., `llava`).

---

## Minimal End-to-End Example

```python
import ollama

# List models
print(ollama.list())

# Pull a model
for progress in ollama.pull('llama3.2'):
    print(progress)

# Chat
resp = ollama.chat(model='llama3.2', messages=[{'role': 'user', 'content': 'What is AI?'}])
print(resp.message.content)

# Generate
resp = ollama.generate(model='llama3.2', prompt='Tell me a joke.')
print(resp['response'])

# Embeddings
emb = ollama.embed(model='llama3.2', input='Hello world')
print(emb['embedding'])

# Delete model
ollama.delete('llama3.2')
```

---

## References

- [Ollama Python SDK](https://github.com/ollama/ollama-python)
- [Ollama REST API](https://github.com/ollama/ollama/blob/main/docs/api.md)
- [Ollama Models](https://ollama.com/search)
