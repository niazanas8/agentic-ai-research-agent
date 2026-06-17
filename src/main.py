import asyncio
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from .config import llm
from .tools import document_search
from .guardrails import input_guardrail
from .evaluation import evaluate_answer


class State(TypedDict):
    question: str
    answer: str
    evaluation: str


async def build_graph():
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

    memory = InMemorySaver()

    agent = create_agent(
        model=llm,
        tools=mcp_tools + [document_search],
        checkpointer=memory,
        system_prompt="""
        You are a helpful research assistant.

        Use:
        - MCP math tools for math questions
        - MCP weather tool for weather questions
        - document_search for questions about Agentic AI, LangGraph, RAG, or MCP

        Important:
        After using tools, always summarize the tool results into a direct final answer.
        """
    )

    config = {
        "configurable": {
            "thread_id": "user_1"
        }
    }

    def guardrail_node(state: State):
        question = state["question"]

        if not input_guardrail(question):
            return {
                "answer": "Request blocked by guardrails.",
                "evaluation": "Skipped because request was blocked."
            }

        return {}

    async def agent_node(state: State):
        if state.get("answer") == "Request blocked by guardrails.":
            return {}

        response = await agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": state["question"]
                    }
                ]
            },
            config=config
        )

        return {
            "answer": response["messages"][-1].content
        }

    def evaluation_node(state: State):
        if state["answer"] == "Request blocked by guardrails.":
            return {}

        evaluation = evaluate_answer(
            state["question"],
            state["answer"]
        )

        return {
            "evaluation": evaluation
        }

    builder = StateGraph(State)

    builder.add_node("guardrail", guardrail_node)
    builder.add_node("agent", agent_node)
    builder.add_node("evaluation", evaluation_node)

    builder.add_edge(START, "guardrail")
    builder.add_edge("guardrail", "agent")
    builder.add_edge("agent", "evaluation")
    builder.add_edge("evaluation", END)

    graph = builder.compile()

    return graph


async def main():
    graph = await build_graph()

    result = await graph.ainvoke({
        "question": "What is the weather in Peshawar, what is 25 + 4, and using the document explain what MCP is.",
        "answer": "",
        "evaluation": ""
    })

    print("\nAnswer:\n")
    print(result["answer"])

    print("\nEvaluation:\n")
    print(result["evaluation"])


if __name__ == "__main__":
    asyncio.run(main())