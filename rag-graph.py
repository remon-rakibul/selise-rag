from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.tools.retriever import create_retriever_tool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver  
from langchain_community.document_loaders import WebBaseLoader
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import convert_to_messages
from langchain_postgres import PGEngine, PGVectorStore
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langgraph.graph import StateGraph, START, END
from langchain.chat_models import init_chat_model
from langchain_openai import OpenAIEmbeddings
from langgraph.graph import MessagesState
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from typing import Literal
import pprint
import os


load_dotenv()
DB_URI = os.getenv("DATABASE_URL")

############################## URL Loader #################################

urls = [
    "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
    "https://lilianweng.github.io/posts/2024-07-07-hallucination/",
    "https://lilianweng.github.io/posts/2024-04-12-diffusion-video/",
]
docs = [WebBaseLoader(url).load() for url in urls]
# print(docs[0][0].page_content.strip()[:1000])
docs_list = [item for sublist in docs for item in sublist]

############################## PDF Loader #################################


# file_path = "./example_data/layout-parser-paper.pdf"
# loader = PyMuPDF4LLMLoader(file_path)

# docs = loader.load()
# print(docs[0])


# pprint.pp(docs[0].metadata)

############################## Unstructured Loader #################################

# from langchain_unstructured import UnstructuredLoader

# file_paths = [
#     "./example_data/layout-parser-paper.pdf",
#     "./example_data/state_of_the_union.txt",
# ]

# loader = UnstructuredLoader(file_paths)

# docs = loader.load()

# print(docs[0])

# print(docs[0].metadata)

############################## Text Splitter Setup #################################

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=100, chunk_overlap=50
)
doc_splits = text_splitter.split_documents(docs_list)
# print(doc_splits[0].page_content.strip())

############################## Postgres Setup #################################

# Validate DATABASE_URL is set
if not DB_URI:
    raise ValueError(
        "DATABASE_URL environment variable not set. "
        "Please set it in your .env file with format: "
        "postgresql://user:password@host:port/database"
    )


def normalize_db_uri_for_asyncpg(db_uri: str) -> str:
    """Normalize database URI to postgresql+asyncpg:// format required by PGEngine.
    
    Handles conversion from postgresql:// or postgres:// to postgresql+asyncpg://
    and removes query parameters that asyncpg doesn't support (like sslmode).
    """
    from urllib.parse import urlparse, urlunparse, parse_qs, urlencode
    
    # Parse the URI
    parsed = urlparse(db_uri)
    
    # Determine the scheme
    if parsed.scheme in ("postgresql+asyncpg", "postgresql+psycopg", "postgresql+psycopg2", "postgresql+psycopg3"):
        # Already has a driver specified, but might need to change to asyncpg
        if parsed.scheme != "postgresql+asyncpg":
            scheme = "postgresql+asyncpg"
        else:
            scheme = parsed.scheme
    elif parsed.scheme in ("postgresql", "postgres"):
        scheme = "postgresql+asyncpg"
    else:
        raise ValueError(
            f"Unsupported database URI scheme. Expected postgresql:// or postgres://, "
            f"got: {parsed.scheme}"
        )
    
    # Parse and filter query parameters
    # asyncpg doesn't support sslmode parameter - it handles SSL differently
    query_params = parse_qs(parsed.query)
    
    # Remove sslmode and other asyncpg-incompatible parameters
    filtered_params = {
        k: v for k, v in query_params.items() 
        if k not in ("sslmode",)  # Add other incompatible params here if needed
    }
    
    # Reconstruct the URI
    new_query = urlencode(filtered_params, doseq=True) if filtered_params else ""
    
    normalized = urlunparse((
        scheme,
        parsed.netloc,
        parsed.path,
        parsed.params,
        new_query,
        parsed.fragment
    ))
    
    return normalized


# Normalize connection string for PGEngine (requires postgresql+asyncpg://)
normalized_db_uri = normalize_db_uri_for_asyncpg(DB_URI)

# Create PGEngine with normalized connection string
pg_engine = PGEngine.from_connection_string(url=normalized_db_uri)

############################## Vector Store Setup #################################

print("Initializing vector store table...")
try:
    pg_engine.init_vectorstore_table(
        table_name='data',
        vector_size=1536  # OpenAI embeddings dimension
    )
except Exception as e:
    print(f"table already exists")

vector_store = PGVectorStore.create_sync(
    engine=pg_engine,
    table_name='data',
    embedding_service=OpenAIEmbeddings()
)

document_ids = vector_store.add_documents(documents=doc_splits)

# vector_store.delete(ids=document_ids)

############################## Retriever Setup #################################

retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})
retriever_tool = create_retriever_tool(
    retriever,
    "retrieve_blog_posts",
    "Search and return information about Lilian Weng blog posts.",
)

# result = retriever_tool.invoke({"query": "types of reward hacking"})
# print(result)

response_model = init_chat_model("gpt-4o-mini", temperature=0)

############################## Workflow Setup #################################

def generate_query_or_respond(state: MessagesState):
    """Call the model to generate a response based on the current state. Given
    the question, it will decide to retrieve using the retriever tool, or simply respond to the user.
    """
    response = (
        response_model
        .bind_tools([retriever_tool]).invoke(state["messages"])  
    )
    return {"messages": [response]}

# input = {"messages": [{"role": "user", "content": "hello!"}]}
# generate_query_or_respond(input)["messages"][-1].pretty_print()

# input = {
#     "messages": [
#         {
#             "role": "user",
#             "content": "What does Lilian Weng say about types of reward hacking?",
#         }
#     ]
# }
# generate_query_or_respond(input)["messages"][-1].pretty_print()


############################## Grade Documents #################################

GRADE_PROMPT = (
    "You are a grader assessing relevance of a retrieved document to a user question. \n "
    "Here is the retrieved document: \n\n {context} \n\n"
    "Here is the user question: {question} \n"
    "If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n"
    "Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."
)


class GradeDocuments(BaseModel):  
    """Grade documents using a binary score for relevance check."""

    binary_score: str = Field(
        description="Relevance score: 'yes' if relevant, or 'no' if not relevant"
    )


grader_model = init_chat_model("gpt-4o-mini", temperature=0)


def grade_documents(
    state: MessagesState,
) -> Literal["generate_answer", "rewrite_question"]:
    """Determine whether the retrieved documents are relevant to the question."""
    question = state["messages"][0].content
    context = state["messages"][-1].content

    prompt = GRADE_PROMPT.format(question=question, context=context)
    response = (
        grader_model
        .with_structured_output(GradeDocuments).invoke(  
            [{"role": "user", "content": prompt}]
        )
    )
    score = response.binary_score

    if score == "yes":
        return "generate_answer"
    else:
        return "rewrite_question"



# input = {
#     "messages": convert_to_messages(
#         [
#             {
#                 "role": "user",
#                 "content": "What does Lilian Weng say about types of reward hacking?",
#             },
#             {
#                 "role": "assistant",
#                 "content": "",
#                 "tool_calls": [
#                     {
#                         "id": "1",
#                         "name": "retrieve_blog_posts",
#                         "args": {"query": "types of reward hacking"},
#                     }
#                 ],
#             },
#             {"role": "tool", "content": "meow", "tool_call_id": "1"},
#         ]
#     )
# }
# result = grade_documents(input)
# print(result)

############################## Rewrite Question #################################

REWRITE_PROMPT = (
    "Look at the input and try to reason about the underlying semantic intent / meaning.\n"
    "Here is the initial question:"
    "\n ------- \n"
    "{question}"
    "\n ------- \n"
    "Formulate an improved question:"
)


def rewrite_question(state: MessagesState):
    """Rewrite the original user question."""
    messages = state["messages"]
    question = messages[0].content
    prompt = REWRITE_PROMPT.format(question=question)
    response = response_model.invoke([{"role": "user", "content": prompt}])
    return {"messages": [{"role": "user", "content": response.content}]}

# input = {
#     "messages": convert_to_messages(
#         [
#             {
#                 "role": "user",
#                 "content": "What does Lilian Weng say about types of reward hacking?",
#             },
#             {
#                 "role": "assistant",
#                 "content": "",
#                 "tool_calls": [
#                     {
#                         "id": "1",
#                         "name": "retrieve_blog_posts",
#                         "args": {"query": "types of reward hacking"},
#                     }
#                 ],
#             },
#             {"role": "tool", "content": "meow", "tool_call_id": "1"},
#         ]
#     )
# }

# response = rewrite_question(input)
# print(response["messages"][-1]["content"])


############################## Generate Answer #################################

GENERATE_PROMPT = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, just say that you don't know. "
    "Use three sentences maximum and keep the answer concise.\n"
    "Question: {question} \n"
    "Context: {context}"
)


def generate_answer(state: MessagesState):
    """Generate an answer."""
    question = state["messages"][0].content
    context = state["messages"][-1].content
    prompt = GENERATE_PROMPT.format(question=question, context=context)
    response = response_model.invoke([{"role": "user", "content": prompt}])
    return {"messages": [response]}

# input = {
#     "messages": convert_to_messages(
#         [
#             {
#                 "role": "user",
#                 "content": "What does Lilian Weng say about types of reward hacking?",
#             },
#             {
#                 "role": "assistant",
#                 "content": "",
#                 "tool_calls": [
#                     {
#                         "id": "1",
#                         "name": "retrieve_blog_posts",
#                         "args": {"query": "types of reward hacking"},
#                     }
#                 ],
#             },
#             {
#                 "role": "tool",
#                 "content": "reward hacking can be categorized into two types: environment or goal misspecification, and reward tampering",
#                 "tool_call_id": "1",
#             },
#         ]
#     )
# }

# response = generate_answer(input)
# response["messages"][-1].pretty_print()

    





############################## Workflow Compile #################################

workflow = StateGraph(MessagesState)

# Define the nodes we will cycle between
workflow.add_node(generate_query_or_respond)
workflow.add_node("retrieve", ToolNode([retriever_tool]))
workflow.add_node(rewrite_question)
workflow.add_node(generate_answer)

workflow.add_edge(START, "generate_query_or_respond")

# Decide whether to retrieve
workflow.add_conditional_edges(
    "generate_query_or_respond",
    # Assess LLM decision (call `retriever_tool` tool or respond to the user)
    tools_condition,
    {
        # Translate the condition outputs to nodes in our graph
        "tools": "retrieve",
        END: END,
    },
)

# Edges taken after the `action` node is called.
workflow.add_conditional_edges(
    "retrieve",
    # Assess agent decision
    grade_documents,
)
workflow.add_edge("generate_answer", END)
workflow.add_edge("rewrite_question", "generate_query_or_respond")

# Compile   
# graph = workflow.compile()

with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    graph = workflow.compile(checkpointer=checkpointer)

############################## Graph Draw #################################

# from langchain_core.runnables.graph import MermaidDrawMethod
# graph.get_graph().draw_mermaid_png(draw_method=MermaidDrawMethod.API, output_file_path='rag_graph.png')

############################## Graph Stream #################################

# for chunk in graph.stream(
#     {
#         "messages": [
#             {
#                 "role": "user",
#                 "content": "What does Lilian Weng say about types of reward hacking?",
#             }
#         ]
#     }
# ):
#     for node, update in chunk.items():
#         print("Update from node", node)
#         message = update["messages"][-1]
#         content = getattr(message, "content", "nothing")
#         print(content)
#         print("\n\n")

############################## Graph Stream #################################

    config = {"configurable": {"thread_id": "11"}}
    for chunk in graph.stream(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "what is reward hacking?",
                }
            ]
        },
        config
    ):
        for node, update in chunk.items():
            print("Update from node", node)
            message = update["messages"][-1]
            content = getattr(message, "content", "nothing")
            print(content)
            print("\n\n")
