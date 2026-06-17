import asyncio
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from .config import llm
from .tools import document_search
from .guardrails import input_guardrail


class State(TypedDict):
    question: str
    answer: str
    review: str


async def main():
    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python",
                "args": ["mcp_servers/math_server.py"],
                "transport": "stdio",
            },
            "weather": {
                "command": "python",
                "args": ["mcp_servers/weather_server.py"],
                "transport": "stdio",
            },
        }
    )

    mcp_tools = await client.get_tools()

    research_agent = create_agent(
        model=llm,
        tools=mcp_tools + [document_search],
        system_prompt="""
        You are a research agent.
        Use tools when needed.
        Use document_search for Agentic AI, LangGraph, RAG, or MCP.
        Use MCP tools for math and weather.
        """
    )

    reviewer_agent = create_agent(
        model=llm,
        tools=[],
        system_prompt="""
        You are a reviewer agent.
        Review the answer for correctness, relevance, and completeness.
        Give a score out of 10 and a short explanation.
        """
    )

    def guardrail_node(state: State):
        if not input_guardrail(state["question"]):
            return {
                "answer": "Request blocked by guardrails.",
                "review": "Skipped because request was blocked."
            }
        return {}

    async def research_node(state: State):
        if state.get("answer") == "Request blocked by guardrails.":
            return {}

        response = await research_agent.ainvoke({
            "messages": [
                {"role": "user", "content": state["question"]}
            ]
        })

        return {
            "answer": response["messages"][-1].content
        }

    async def reviewer_node(state: State):
        if state["answer"] == "Request blocked by guardrails.":
            return {}

        review_prompt = f"""
        Question:
        {state["question"]}

        Answer:
        {state["answer"]}

        Review this answer.
        """

        response = await reviewer_agent.ainvoke({
            "messages": [
                {"role": "user", "content": review_prompt}
            ]
        })

        return {
            "review": response["messages"][-1].content
        }

    builder = StateGraph(State)

    builder.add_node("guardrail", guardrail_node)
    builder.add_node("research_agent", research_node)
    builder.add_node("reviewer_agent", reviewer_node)

    builder.add_edge(START, "guardrail")
    builder.add_edge("guardrail", "research_agent")
    builder.add_edge("research_agent", "reviewer_agent")
    builder.add_edge("reviewer_agent", END)

    graph = builder.compile()

    result = await graph.ainvoke({
        "question": "What is the weather in Peshawar, what is 25 + 4, and using the document explain what MCP is.",
        "answer": "",
        "review": ""
    })

    print("\nAnswer:\n")
    print(result["answer"])

    print("\nReview:\n")
    print(result["review"])


if __name__ == "__main__":
    asyncio.run(main())