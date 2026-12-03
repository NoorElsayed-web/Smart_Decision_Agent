
import ollama

response = ollama.chat(
    model="qwen2.5:3b",
    messages=[
        {
            "role": "user",
            "content": "What is an AI Agent? Explain briefly."
        }
    ]
)

print(response["message"]["content"])
