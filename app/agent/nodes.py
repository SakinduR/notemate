"""Nodes for the corrective-RAG graph.

A LangGraph node is just a function: `(GraphState) -> dict`. It reads
whatever keys it needs from state and returns a dict of only the keys it
wants to update (see state.py's docstring for how those get merged back in).
Nodes don't call each other directly or know what comes next -- the edges
defined in graph.py decide execution order. That decoupling is what makes
the corrective loop (retry retrieval if grading says it's weak) possible:
the node itself doesn't need to know it might run twice.
"""

from typing import Literal, Optional

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.schema import NodeWithScore
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder

from app.agent.state import GraphState
from app.config import settings
from app.embeddings import get_embed_model
from app.llm import get_llm, get_small_llm
from app.vector_store import get_storage_context, get_vector_store, list_chunk_metadata

# LlamaIndex's retriever needs Settings.embed_model to embed the query text
# -- it defaults to OpenAI and errors without an OPENAI_API_KEY otherwise.
# Set once at import time rather than inside retrieve_node, since
# HuggingFaceEmbedding(...) reloads model weights on every construction and
# a graph node can run many times in one process.
Settings.embed_model = get_embed_model()

# Shared clients/models, constructed once at import time rather than per
# node call:
#  - ChatOllama is a thin HTTP client (cheap to construct either way), but
#    sharing one instance across rewrite/grade/groundedness keeps things
#    consistent and avoids repeating the same construction three times.
#  - CrossEncoder actually loads model weights locally, same reason
#    Settings.embed_model is set once above -- reconstructing it per call
#    would reload the cross-encoder from disk on every rerank_node run.
#    (FlagEmbedding's FlagReranker was tried first since it's the model card's
#    suggested library, but its installed version calls a tokenizer method
#    that's been removed in the transformers version this project already
#    depends on for embeddings -- sentence-transformers' CrossEncoder runs
#    the same bge-reranker-base model without that conflict.)
# (Named _ollama_llm for history; it's Groq when SMALL_LLM_PROVIDER=groq.)
_ollama_llm = get_small_llm()
_reranker = CrossEncoder(settings.reranker_model_name)

# Tuning constants for the two correction loops (see state.py's
# generation_attempts docstring for why there are two separate counters).
MAX_RETRIES = 2
MIN_RELEVANT_CHUNKS = 1
MAX_GENERATION_ATTEMPTS = 2

NO_ANSWER_MESSAGE = "I cannot find the answer in the provided materials."


# --- Retrieval planning (tool calling) -------------------------------------
#
# Every other LLM call in this file is plain text in/out; the graph's control
# flow (loop back and retry, regenerate, stop) is decided by the routing
# functions at the bottom, not by a model choosing actions. This is the one
# place an LLM actually decides *what to call and with what arguments*:
# retrieve_node asks the small model to plan one or more scoped searches
# instead of always doing a single flat top-k over the whole session.
#
# Why this earns its place instead of being tool-calling for its own sake:
# a session can hold multiple documents, but a flat similarity search has no
# way to guarantee it pulls from more than one of them -- one document can
# simply crowd out another in the top-k purely by embedding similarity. That
# undercuts cross-document reasoning (one of this project's stated goals),
# not just retrieval quality. Giving the model a real choice -- one broad
# search, or several targeted ones (by document, by category) when the
# question is explicitly comparative -- is the actual mechanism, not the
# metadata filter itself (the old pre-agent query_pipeline.py already had a
# metadata filter; the difference here is a model *deciding* whether/how to
# use it, per query, instead of a single forced classification).
#
# Literal values below must match app.chunking.SOURCE_TYPES -- duplicated
# here (rather than built from that list dynamically) because Pydantic/
# LangChain render a static Literal as an enum in the tool schema shown to
# the model, which is what makes the small model reliably pick a valid
# value; that structure is lost if this were a plain `str` field.
class DocumentSearch(BaseModel):
    """One retrieval call, optionally scoped to a category or a specific file."""

    source_type: Optional[Literal["lecture_slides", "reference_book", "past_paper", "general_notes"]] = Field(
        default=None,
        description="Restrict this search to chunks of this type. Leave unset to search all types.",
    )
    file_name: Optional[str] = Field(
        default=None,
        description="Restrict this search to this exact uploaded file name. Leave unset to search all files.",
    )


class PlanSearches(BaseModel):
    """Plan one or more retrieval calls for a user's question.

    Use a single unfiltered search for most questions. Use multiple entries,
    one per document or category, only when the question explicitly asks to
    compare or combine information across specific documents or types --
    that way each source gets its own dedicated search instead of competing
    for the same top-k slots in one merged search.
    """

    searches: list[DocumentSearch] = Field(min_length=1, max_length=4)


_retrieval_planner = _ollama_llm.bind_tools([PlanSearches])

_PLAN_SEARCHES_PROMPT = PromptTemplate.from_template(
    "You are planning how to search a student's uploaded documents to answer their question.\n"
    "Available documents in this session:\n{document_list}\n\n"
    "Question: {question}\n\n"
    "Call plan_searches with your plan."
)


def _list_available_documents(collection_name: str) -> list[dict]:
    """Distinct (file_name, source_type) pairs currently in this session's
    collection -- what the planner is allowed to reference. Without this,
    the model would be guessing at file names that may not exist.
    """
    seen: dict[str, str | None] = {}
    for metadata in list_chunk_metadata(collection_name):
        file_name = metadata.get("file_name")
        if file_name and file_name not in seen:
            seen[file_name] = metadata.get("source_type")
    return [{"file_name": name, "source_type": source_type} for name, source_type in seen.items()]


def _resolve_file_name(candidate: str | None, available_file_names: list[str]) -> str | None:
    """Chroma's file_name filter is an exact match, but a small local model
    doesn't always reproduce a file name precisely (observed: it dropped a
    "L01 - " prefix in testing). Falls back to a substring match against the
    real list before giving up on the filter -- silently returning zero
    results because of a near-miss string would be worse than a loose match.
    """
    if candidate is None:
        return None
    if candidate in available_file_names:
        return candidate
    for real_name in available_file_names:
        if candidate in real_name or real_name in candidate:
            return real_name
    return None


def _plan_searches(query: str, collection_name: str) -> list[DocumentSearch]:
    documents = _list_available_documents(collection_name)

    # Nothing to compare across with 0-1 documents -- skip the planning call
    # entirely rather than pay an LLM round-trip for a decision with only
    # one possible answer.
    if len(documents) <= 1:
        return [DocumentSearch()]

    file_names = [d["file_name"] for d in documents]
    document_list = "\n".join(f"- {d['file_name']} ({d['source_type']})" for d in documents)
    prompt = _PLAN_SEARCHES_PROMPT.format(document_list=document_list, question=query)

    try:
        response = _retrieval_planner.invoke(prompt)
    except Exception:  # noqa: BLE001 -- e.g. Groq rejecting a malformed tool call (400 tool_use_failed); fall back to an unfiltered search
        return [DocumentSearch()]
    if not response.tool_calls:
        return [DocumentSearch()]

    try:
        plan = PlanSearches.model_validate(response.tool_calls[0]["args"])
    except Exception:  # noqa: BLE001 -- a malformed plan falls back to an unfiltered search, not a crash
        return [DocumentSearch()]

    for search in plan.searches:
        search.file_name = _resolve_file_name(search.file_name, file_names)

    return plan.searches


def _build_metadata_filters(search: DocumentSearch) -> MetadataFilters | None:
    filters = []
    if search.source_type:
        filters.append(ExactMatchFilter(key="source_type", value=search.source_type))
    if search.file_name:
        filters.append(ExactMatchFilter(key="file_name", value=search.file_name))
    return MetadataFilters(filters=filters) if filters else None


def retrieve_node(state: GraphState) -> dict:
    """Fetch candidate chunks from Chroma for the current search query.

    Reuses the same LlamaIndex + Chroma wiring as the CLI query pipeline
    (app/vector_store.py) -- the retrieval mechanics don't change just
    because an agent is calling it instead of a script. What's different
    from a plain single search is _plan_searches deciding whether this
    should be one broad search or several scoped ones (see the module
    docstring above this section for why).
    """
    vector_store = get_vector_store(state["collection_name"])
    storage_context = get_storage_context(vector_store)
    index = VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)

    searches = _plan_searches(state["query"], state["collection_name"])
    top_k = 6 if len(searches) == 1 else max(2, 6 // len(searches))

    retrieved_nodes: list[NodeWithScore] = []
    seen_node_ids: set[str] = set()
    trace = []

    for search in searches:
        retriever = index.as_retriever(similarity_top_k=top_k, filters=_build_metadata_filters(search))
        nodes = retriever.retrieve(state["query"])

        for node in nodes:
            if node.node_id not in seen_node_ids:
                seen_node_ids.add(node.node_id)
                retrieved_nodes.append(node)

        scope = search.file_name or search.source_type or "all documents"
        trace.append(f"Searched {scope!r}: found {len(nodes)} chunks")

    return {"retrieved_nodes": retrieved_nodes, "trace": trace}


_REWRITE_PROMPT = PromptTemplate.from_template(
    "You are an expert at optimizing search queries. "
    "Rewrite the following user question to be a highly effective keyword search query. "
    "Expand acronyms, drop conversational filler, and focus on key terms. "
    "Return ONLY the rewritten query as a single string. Do not include quotes or conversational text.\n\n"
    "Question: {question}"
)


def rewrite_query_node(state: GraphState) -> dict:
    """Produce a search query for this pass.

    On the first pass this is just the original query unchanged. On a retry
    (grading rejected too much of the last retrieval), ask the small local
    Ollama model to rewrite it into something more likely to retrieve well.
    """
    original_query = state.get("original_query", "")
    retry_count = state.get("retry_count", 0)

    new_trace = []

    if retry_count > 0:
        new_trace.append(f"Retry {retry_count}: rewriting query for better retrieval.")

        chain = _REWRITE_PROMPT | _ollama_llm
        query = chain.invoke({"question": original_query}).content.strip()

        new_trace.append(f"Rewritten query: {query!r}")
    else:
        query = original_query
        new_trace.append(f"Using original query: {query!r}")

    return {"query": query, "trace": new_trace}


def rerank_node(state: GraphState) -> dict:
    """Re-score state["retrieved_nodes"] against state["query"] with a local
    cross-encoder and sort by that score.

    This is the concrete "differentiate on retrieval quality" mechanism from
    the plan -- vector similarity alone is a coarse filter; a cross-encoder
    scores query+chunk pairs directly and is noticeably better at ranking.
    """
    query = state["query"]
    retrieved_nodes = state["retrieved_nodes"]

    pairs = [[query, node.text] for node in retrieved_nodes]
    scores = _reranker.predict(pairs)

    reranked_nodes = [node for _, node in sorted(zip(scores, retrieved_nodes), key=lambda pair: pair[0], reverse=True)]

    return {
        "retrieved_nodes": reranked_nodes,
        "trace": [f"Reranked {len(reranked_nodes)} nodes"],
    }


_GRADE_PROMPT = PromptTemplate.from_template(
    "You are grading whether a retrieved passage could help answer a user's question.\n"
    "The passage may use different wording than the question -- e.g. an acronym where the "
    "question spells the term out (COCOMO / Constructive Cost Model), or vice versa. Judge "
    "relevance by meaning, not literal word overlap.\n"
    "Question: {question}\n"
    "Passage:\n{passage}\n\n"
    "Would this passage help answer the question, even partially? Reply with exactly one word: yes or no."
)


def grade_documents_node(state: GraphState) -> dict:
    """Grade each retrieved chunk for relevance with the small Ollama model,
    keeping only the ones judged relevant.

    This -- not the old hard category filter -- decides what context
    generate_answer_node is allowed to use. If nothing survives, bump
    retry_count so route_after_grading (graph.py) knows to loop back to
    rewrite_query_node instead of generating off no evidence.
    """
    question = state["original_query"]
    chain = _GRADE_PROMPT | _ollama_llm

    relevant_nodes: list[NodeWithScore] = []
    for node in state["retrieved_nodes"]:
        verdict = chain.invoke({"question": question, "passage": node.text}).content.strip().lower()
        if verdict.startswith("yes"):
            relevant_nodes.append(node)

    updates = {
        "relevant_nodes": relevant_nodes,
        "trace": [f"Graded {len(state['retrieved_nodes'])} chunks: {len(relevant_nodes)} relevant"],
    }

    if len(relevant_nodes) < MIN_RELEVANT_CHUNKS:
        updates["retry_count"] = state.get("retry_count", 0) + 1

    return updates


def _format_context(nodes: list[NodeWithScore]) -> str:
    if not nodes:
        return "(no relevant context was retrieved)"

    sections = []
    for i, node in enumerate(nodes, start=1):
        source = node.metadata.get("file_name", "unknown source")
        page = node.metadata.get("source", "?")
        sections.append(f"[{i}] Source: {source}, page {page}\n{node.text}")

    return "\n\n".join(sections)


_GENERATE_PROMPT_TMPL = (
    "You are CourseLens, an expert academic advisor.\n"
    "Use ONLY the context below to answer the question. The context may use different wording "
    "than the question -- e.g. an acronym where the question spells the term out (COCOMO / "
    "Constructive Cost Model), or vice versa -- so match by meaning, not literal word overlap. "
    'If the answer truly isn\'t supported by the context, respond with exactly: "{no_answer}"\n'
    "Cite every claim with the bracketed source tag it came from, e.g. [1].\n"
    "{previous_attempt_note}\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)

# Only filled in on a regenerate pass (see generate_answer_node) -- gives the
# model the rejected answer instead of asking the same question blind a
# second time. Without this, a regenerate attempt gets an identical prompt
# to attempt 1 (same context, same question, temperature=0), so it has no
# real mechanism to produce a different -- hopefully better grounded --
# answer, unlike the rewrite/retry loop where a rewritten query genuinely
# changes what gets retrieved.
_PREVIOUS_ATTEMPT_NOTE_TMPL = (
    "\nYour previous answer was:\n{previous_answer}\n"
    "That answer was judged not fully supported by the context above -- some claim in it "
    "wasn't backed by the provided sources. Answer again, using only what the context "
    "directly supports, and drop or soften any claim you can't point to a specific source "
    "for.\n"
)


def generate_answer_node(state: GraphState) -> dict:
    """Generate the final answer from state["relevant_nodes"], via Groq
    (primary) or Gemini (fallback) per the plan.

    Always answers state["original_query"], not the possibly-rewritten
    state["query"]. Per-chunk citation metadata (source file, page number)
    is preserved in the context so the answer can cite specifics.
    """
    generation_attempts = state.get("generation_attempts", 0) + 1

    if not state["relevant_nodes"]:
        return {
            "answer": NO_ANSWER_MESSAGE,
            "generation_attempts": generation_attempts,
            "trace": ["No relevant chunks survived grading; skipping generation."],
        }

    context = _format_context(state["relevant_nodes"])

    previous_attempt_note = ""
    is_regeneration = state.get("generation_attempts", 0) > 0 and state.get("answer")
    if is_regeneration:
        previous_attempt_note = _PREVIOUS_ATTEMPT_NOTE_TMPL.format(previous_answer=state["answer"])

    prompt = _GENERATE_PROMPT_TMPL.format(
        no_answer=NO_ANSWER_MESSAGE,
        context=context,
        question=state["original_query"],
        previous_attempt_note=previous_attempt_note,
    )

    answer = None
    trace = []

    if is_regeneration:
        trace.append("Regenerating -- previous answer failed groundedness, feeding it back to the model.")

    if settings.groq_api_key:
        try:
            groq_llm = ChatGroq(model=settings.groq_model, api_key=settings.groq_api_key, temperature=0)
            answer = groq_llm.invoke(prompt).content.strip()
            trace.append("Generated answer with Groq.")
        except Exception as exc:  # noqa: BLE001 -- any Groq failure should fall back, not crash the graph
            trace.append(f"Groq generation failed ({exc}); falling back to Gemini.")

    if answer is None:
        gemini_llm = get_llm()
        answer = str(gemini_llm.complete(prompt)).strip()
        trace.append("Generated answer with Gemini.")

    return {"answer": answer, "generation_attempts": generation_attempts, "trace": trace}


_GROUNDEDNESS_PROMPT = PromptTemplate.from_template(
    "You are checking whether an answer is fully supported by the given context.\n"
    "Context:\n{context}\n\n"
    "Answer: {answer}\n\n"
    "Is every claim in the answer supported by the context? Reply with exactly one word: yes or no."
)

_UNVERIFIED_CAVEAT = (
    "\n\n(Note: this answer could not be fully verified against the retrieved sources -- "
    "treat it with extra caution.)"
)


def check_groundedness_node(state: GraphState) -> dict:
    """Ask the small Ollama model whether state["answer"] is actually
    supported by state["relevant_nodes"], to catch generation that drifted
    or hallucinated despite decent context.

    If ungrounded and out of regeneration attempts (see
    route_after_groundedness in graph.py), append a caveat to the answer
    rather than silently returning it as if it were verified.
    """
    answer = state["answer"]

    if answer.strip() == NO_ANSWER_MESSAGE:
        return {"is_grounded": True, "trace": ["Answer is the 'no answer' fallback; skipping groundedness check."]}

    context = _format_context(state["relevant_nodes"])
    chain = _GROUNDEDNESS_PROMPT | _ollama_llm
    verdict = chain.invoke({"context": context, "answer": answer}).content.strip().lower()
    is_grounded = verdict.startswith("yes")

    updates = {
        "is_grounded": is_grounded,
        "trace": [f"Groundedness check: {'grounded' if is_grounded else 'not grounded'}"],
    }

    if not is_grounded and state.get("generation_attempts", 0) >= MAX_GENERATION_ATTEMPTS:
        updates["answer"] = answer + _UNVERIFIED_CAVEAT

    return updates


def route_after_grading(state: GraphState) -> str:
    """Decide whether to generate now or loop back for another retrieval pass.

    Routing functions used with add_conditional_edges only return the name
    of the next step -- they can't update state themselves, which is why
    grade_documents_node (above) is the one that bumps retry_count.
    """
    if state["relevant_nodes"]:
        return "generate"
    if state["retry_count"] <= MAX_RETRIES:
        return "retry"
    return "generate"  # out of retries; generate_answer_node will produce the "no answer" fallback


def route_after_groundedness(state: GraphState) -> str:
    """Decide whether to regenerate once or finish, per the plan: "if not
    grounded: regenerate once, else return with a caveat" (the caveat itself
    is applied in check_groundedness_node, not here).
    """
    if state["is_grounded"]:
        return "end"
    if state["generation_attempts"] < MAX_GENERATION_ATTEMPTS:
        return "regenerate"
    return "end"
