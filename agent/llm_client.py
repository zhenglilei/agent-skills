"""Simple OpenAI client for agent skills"""

import os
from typing import List, Dict, Optional
import litellm


class LLMClient:
    """Simple OpenAI client wrapper"""

    def __init__(self, model: str = "openai/llm_models/gpt-oss-20b"):
        self.model = model
        self.completion_params = {
            "api_base": "http://10.101.100.20:15003/v1",
            "api_key": "aaa",
            "max_tokens": 8192,
        }

    def chat(
        self, messages: List[Dict[str, str]], tools: Optional[List[Dict]] = None
    ) -> Dict:
        """Send chat request to OpenAI"""

        kwargs = {"model": self.model, "messages": messages, **self.completion_params}

        if tools:
            kwargs["tools"] = tools

        response = litellm.completion(**kwargs)
        message = response.choices[0].message

        # Convert to simple format
        result = {"content": message.content or "", "tool_calls": []}

        if message.tool_calls:
            for tc in message.tool_calls:
                result["tool_calls"].append(
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                )

        return result
