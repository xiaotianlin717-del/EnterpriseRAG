
import asyncio

from backend.app.llm.client import LLMClient


async def main():

    async with LLMClient.from_env() as llm:

        response = await llm.chat(
            messages=[
                {
                    "role": "system",
                    "content": "你是一名专业的AI技术助手。"
                },
                {
                    "role": "user",
                    "content": "请解释RAG的工作原理。"
                }
            ]
        )

        print("\n========== 模型回答 ==========")
        print(response.content)

        print("\n========== Token统计 ==========")
        print(f"模型: {response.model}")
        print(f"输入Token: {response.prompt_tokens}")
        print(f"输出Token: {response.completion_tokens}")
        print(f"总Token: {response.total_tokens}")


if __name__ == "__main__":
    asyncio.run(main())
