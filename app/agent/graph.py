"""The agent workflow as a LangGraph state machine.

    START
      |
  load_schema
      |
   generate  <---------------------+
      |                            |  (error and attempts < MAX_ATTEMPTS:
   validate --error--> [retry?] ---+   self-correction with the error message)
      | ok                ^
   execute  --error-------+
      | ok                |
   answer            give_up (attempts exhausted)
      |                   |
     END                 END
"""
from langgraph.graph import END, START, StateGraph

from app.agent.nodes.answer_node import answer, give_up
from app.agent.nodes.execute_node import execute
from app.agent.nodes.generate_node import generate
from app.agent.nodes.schema_node import load_schema
from app.agent.nodes.validate_node import validate
from app.agent.state import AgentState

MAX_ATTEMPTS = 3


def route_after_check(next_on_success: str):
    """Build a router: success -> next step; error -> retry or give up."""
    def route(state: AgentState) -> str:
        if not state.get("error"):
            return next_on_success
        return "generate" if state.get("attempts", 0) < MAX_ATTEMPTS else "give_up"
    return route


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("load_schema", load_schema)
    graph.add_node("generate", generate)
    graph.add_node("validate", validate)
    graph.add_node("execute", execute)
    graph.add_node("answer", answer)
    graph.add_node("give_up", give_up)

    graph.add_edge(START, "load_schema")
    graph.add_edge("load_schema", "generate")
    graph.add_edge("generate", "validate")
    graph.add_conditional_edges("validate", route_after_check("execute"),
                                ["execute", "generate", "give_up"])
    graph.add_conditional_edges("execute", route_after_check("answer"),
                                ["answer", "generate", "give_up"])
    graph.add_edge("answer", END)
    graph.add_edge("give_up", END)

    return graph.compile()


agent = build_graph()


def ask(question: str, use_retrieval: bool = True, explain: bool = True) -> AgentState:
    """Run the full agent for one question and return the final state."""
    return agent.invoke({"question": question, "use_retrieval": use_retrieval,
                         "explain": explain})
