import sys

sys.path.append("../agent-skills")

from agent.llm_client import LLMClient  # noqa: E402


def test_llm_client_config():
    client = LLMClient()
    print(f"Model: {client.model}")
    print(f"Params: {client.completion_params}")

    assert client.model == "openai/llm_models/gpt-oss-20b"
    assert client.completion_params["api_base"] == "http://10.101.100.20:15003/v1"
    assert client.completion_params["api_key"] == "aaa"
    assert client.completion_params["max_tokens"] == 8192

    messages = [{"role": "user", "content": "Hello, world!"}]
    try:
        response = client.chat(messages)
        print(f"Response: {response}")
    except Exception as e:
        print(f"Chat request failed (expected if server is not reachable): {e}")

    print("Verification successful!")


if __name__ == "__main__":
    test_llm_client_config()
