import os
import re
import json
import time
import logging
import threading
from datetime import datetime, timezone, timedelta
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain_core.runnables import RunnableConfig
from langchain_tavily import TavilySearch
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

load_dotenv()

logger = logging.getLogger("interview_coach")
if not logger.handlers:
    # Make sure something actually prints, even if the host app hasn't
    # configured logging itself.
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# --- shared setup (loaded once when this module is imported) ---

search_tool = TavilySearch(max_results=3)
tools = [search_tool]

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2)
llm_tools = llm.bind_tools(tools)



class RateLimitExceeded(Exception):
    """Raised when the LLM provider keeps rate-limiting us after every retry
    has been exhausted, so the API layer can turn this into a clean 503
    instead of a generic 400."""


def safe_llm_invoke(prompt, max_retries: int = 4, base_delay: float = 1.5):
    """Wraps llm.invoke with exponential backoff + jitter.

    This exists because a single DSA request can fan out into several Groq calls
    fired back-to-back, which is an easy way to trip a provider-side 429 even
    when overall usage is low. Without a retry here, one throttled call takes
    down the whole /chat request.
    """
    last_error = None
    for attempt in range(max_retries):
        try:
            return llm.invoke(prompt)
        except Exception as e:
            last_error = e
            error_text = str(e).lower()
            is_rate_limit = (
                "429" in error_text
                or "rate limit" in error_text
                or "rate_limit" in error_text
                or "too many requests" in error_text
            )
            # Quota exhaustion (daily/monthly cap) looks like a rate limit but
            # won't clear in seconds, so fail immediately instead of retrying.
            is_quota_exhausted = is_rate_limit and (
                "quota" in error_text
                or "per day" in error_text
                or "daily" in error_text
                or "tokens per day" in error_text
                or "tpd" in error_text
            )
            if is_quota_exhausted:
                logger.error("LLM quota exhausted, not retrying: %s", e)
                raise RateLimitExceeded(str(e)) from e
            if not is_rate_limit or attempt == max_retries - 1:
                logger.error("LLM call failed (attempt %d/%d): %s", attempt + 1, max_retries, e)
                if is_rate_limit:
                    raise RateLimitExceeded(str(e)) from e
                raise
            delay = base_delay * (2 ** attempt)
            logger.warning(
                "LLM call rate-limited (attempt %d/%d), retrying in %.1fs: %s",
                attempt + 1, max_retries, delay, e,
            )
            time.sleep(delay)
    raise RateLimitExceeded(str(last_error))


def merge_dict(left, right):
    """Custom reducer to merge candidate questions without overwriting."""
    if left is None:
        return right
    if right is None:
        return left
    merged = left.copy()
    merged.update(right)
    return merged


def format_history(state, keep_head: int = 6, keep_tail: int = 20) -> str:
    """Render the conversation history (candidate + coach) as plain text, for
    prompts that need to reason about what's already been said.

    The earliest `keep_head` turns and most recent `keep_tail` turns are kept in
    full, and the middle is collapsed into a one-line note if the transcript
    gets long.
    """
    past_messages = state.get('messages', []) or []
    turns = []
    for m in past_messages:
        if isinstance(m, tuple):
            speaker, content = m[0], m[1]
        else:
            speaker = getattr(m, "type", None)
            content = getattr(m, "content", None)
        if not content:
            continue
        label = "Candidate" if speaker in ("human", "user") else "Coach"
        turns.append(f"{label}: {content}")

    if not turns:
        return "(no prior conversation yet — this is the first message)"

    if len(turns) <= keep_head + keep_tail:
        return "\n".join(turns)

    head = turns[:keep_head]
    tail = turns[-keep_tail:]
    omitted = len(turns) - keep_head - keep_tail
    return "\n".join(
        head
        + [f"... [{omitted} earlier message(s) omitted for length] ..."]
        + tail
    )


class state(TypedDict):
    user_input: str
    messages: Annotated[list, add_messages]
    classifier: str
    company_name: str
    role: str
    difficulty_level: str
    # Which DSA topic(s) this turn actually needs. Set fresh every turn by
    # reviwer_node (NOT merged) so a later turn never gets confused by
    # candidate_questions keys left over from an earlier turn.
    topic: str
    requested_topics: list
    final_result: str
    resume_text: str
    candidate_questions: Annotated[dict, merge_dict]


## ============================================================
# Resume text and cleanup
# ============================================================
# The resume text now lives in the graph state (saved in Postgres by the
# checkpointer), so it survives restarts and is removed by delete_thread.

MAX_RESUME_CHARS = 15000   # ~4k tokens, far more than a normal resume

_pool = None    # Postgres connection pool, set in create_graph()
_saver = None   # the PostgresSaver, set in create_graph()


def extract_resume_text(pdf_path: str) -> str:
    """Returns the resume's text. Raises ValueError if the PDF has no extractable text."""
    documents = PyPDFLoader(pdf_path).load()
    text = "\n\n".join(d.page_content for d in documents).strip()
    if not text:
        raise ValueError("No readable text found (scanned/image-only PDF?)")
    return text[:MAX_RESUME_CHARS]


def purge_inactive_threads(max_age_seconds: int) -> list:
    """Deletes the graph state (and resume text) of sessions whose latest
    checkpoint is older than max_age_seconds. Returns the purged thread_ids."""
    if _pool is None or _saver is None:
        return []
    cutoff = (datetime.now(timezone.utc) - timedelta(seconds=max_age_seconds)).isoformat()
    with _pool.connection() as conn:
        rows = conn.execute(
            "SELECT thread_id FROM checkpoints "
            "GROUP BY thread_id HAVING MAX(checkpoint->>'ts') < %s",
            (cutoff,),
        ).fetchall()
    thread_ids = [r["thread_id"] for r in rows]
    for thread_id in thread_ids:
        _saver.delete_thread(thread_id)
    return thread_ids


# --- nodes ---

def classifier_node(state: state) -> dict:
    """looks at the user's input and decides which of the 5 branches to route to"""
    user_message = state['user_input']
    history = format_history(state)

    prompt = f"""You are a query classifier for HireReady, an AI interview prep coach.

Recent conversation so far (most recent last):
{history}

Read the candidate's newest message below and classify it into EXACTLY ONE of the
following categories. Respond with only the category name in lowercase, with no
punctuation, quotes, explanation, or extra words.

Categories:
- dsa: The candidate wants you to GENERATE a brand-new coding/DSA practice question
  right now, AND names a specific topic (arrays/hashing, trees/graphs, or dynamic
  programming) — either in this message, or by clearly continuing a topic already
  established earlier in the conversation (e.g. "give me a harder one" right after
  a trees/graphs question was just given). Do NOT use "dsa" for a bare request with
  no topic and no established topic to continue (see rule below — that's
  general_chat instead). Do NOT use "dsa" for requests about study resources,
  links, general advice, or tips about DSA either — those are general_chat too.
- behavioral: The candidate gives a DIRECT, explicit command to generate a
  behavioral/HR-style question right now, AND either names a specific theme/focus
  (e.g. teamwork, conflict, leadership, handling failure, prioritization) or is
  clearly continuing a theme already established earlier in the conversation. A
  direct command with NO theme at all (e.g. "give me an hr question", "i would
  like to have hr questions", "ask me a behavioral question") is NOT enough by
  itself — see the rule below, that's general_chat instead so the coach can ask
  what theme they want. Do NOT use "behavioral" for a candidate merely musing,
  worrying, or stating an intention about behavioral/HR prep either.
- company_research: The candidate is asking about a specific company's interview
  process, culture, values, or recent news relevant to interviewing there.
- resume_gap: The candidate wants something crafted or evaluated USING THEIR OWN
  RESUME/BACKGROUND. This includes: asking what they should brush up on or how
  their resume compares to what's expected for the role, asking for a summary /
  elevator pitch / "tell me about yourself" answer based on their resume, asking
  you to walk through their background or resume, or asking which of their
  experiences/projects to highlight for this role. Any request that needs their
  actual resume content as an input belongs here — not general_chat. This also
  covers questions about specific parts of their resume (e.g. "explain my X
  project", "what's my strongest skill", "how do I talk about my internship").
- general_chat: Greetings, small talk, thanks, farewells, requests for study
  resources/links/advice, candidate ANSWERS to a question you previously asked
  (e.g. explaining an algorithm, sharing code, telling a STAR behavioral story),
  clarifying questions or hint requests about the active question ("can input be
  empty?", "give me a hint", "what's the complexity of my approach?"),
  corrections or clarifications, bare/underspecified requests that need a
  clarifying question first (see rules below), musings or statements of intent
  that aren't direct commands, or anything that doesn't clearly fit the categories
  above. When in doubt, choose general_chat rather than guessing.

IMPORTANT — use the conversation history above to read the newest message in
context, not in isolation:
- A short correction or clarification about what the candidate just asked (e.g.
  "no it was about hr question", "I meant something else") is almost always
  general_chat, even if it happens to mention a topic like "hr" or "dsa" —
  the candidate is fixing a misunderstanding, not requesting a brand-new question.
- A question referring back to something earlier in the conversation ("what did I
  ask you before", "go back to my last question") is general_chat, not a request
  to generate new content.
- A candidate CHECKING IN on something they believe already happened or was
  promised (e.g. "what about the hr question I told you to ask", "did you ever
  give me that DSA question", "weren't you going to ask me something on trees")
  is general_chat, NOT a request to generate a new one — even though it names a
  topic like "hr" or "dsa". Only route to that topic's category if the phrasing is
  a clear, direct ask for something new right now (e.g. "ask me one now").
- BARE DSA REQUESTS: if the candidate asks for a DSA question WITHOUT naming a
  topic (arrays/hashing, trees/graphs, dp), and no topic was already established
  earlier in the conversation to continue, that is general_chat — the coach needs
  to ask which topic and difficulty first, not guess one for them. Example: "i
  would like to have a dsa question" with no prior topic in the conversation ->
  general_chat, NOT dsa.
- BARE OR VAGUE BEHAVIORAL REQUESTS: if the candidate wants a behavioral/HR
  question but names NO theme — whether it's a direct command with no theme
  ("give me an hr question", "i would like to have hr questions", "ask me a
  behavioral question") or a vague musing/worry about needing practice ("i think
  i have to practice the hr round questions") — and no theme was already
  established earlier in the conversation to continue, that is general_chat, so
  the coach can ask what theme they'd like (or offer to pick one) before
  generating anything. Only route to "behavioral" once a theme is given or
  clearly implied by context.
- AFFIRMATIVE FOLLOW-THROUGH: if the coach's last message (see history above)
  offered to generate a question and asked for confirmation or missing details
  (topic/difficulty/theme), and the candidate's new message supplies that
  confirmation or those details (e.g. "yes", "sure, arrays please", "medium",
  "go ahead, something on teamwork"), treat that as the direct request now and
  route to the matching category (dsa or behavioral) — don't send it back to
  general_chat again.

Examples:
"give me a question on arrays" -> dsa
"ask me something on graphs" -> dsa
"give me an easier one" (right after a dsa question was just given) -> dsa
"i would like to have a dsa question" (no topic named, none established yet) -> general_chat
"give me a hard DSA question" (no topic named) -> general_chat
"give me a resource to learn DSA" -> general_chat
"how should I prepare for DSA rounds in general?" -> general_chat
"any tips for arrays and hashing?" -> general_chat
"what's it like interviewing at Google?" -> company_research
"what should I review before my SWE interview?" -> resume_gap
"tell me about myself using my resume" -> resume_gap
"give me an elevator pitch based on my resume" -> resume_gap
"walk me through my background for this role" -> resume_gap
"which of my projects should I highlight for this role?" -> resume_gap
"how should I explain my chatbot project in an interview?" -> resume_gap
"what's the weakest part of my resume for this role?" -> resume_gap
"ask me a question about handling conflict" -> behavioral
"give me an hr question about a time you failed" -> behavioral
"give me an hr question" (no theme named) -> general_chat
"i would like to have hr questions" (no theme named) -> general_chat
"i think i have to practice the hr round questions" -> general_chat
"i'm nervous about the behavioral round" -> general_chat
"which question did I ask you at the very beginning?" -> general_chat
"no, it was about the hr question" (correcting the coach's last reply) -> general_chat
"what about the hr question i told you to ask in the beginning" -> general_chat
"did you already give me a DSA question?" -> general_chat
"actually can you give me a fresh hr question instead" -> behavioral
"sure, arrays please, medium" (right after coach asked which topic/difficulty) -> dsa
"yes go ahead, something on teamwork" (right after coach asked if they want a behavioral question) -> behavioral
"I would use a hash map to store seen values and check complements in O(n)" (answering a DSA question) -> general_chat
"Can the array contain negative numbers or duplicates?" (clarifying the current question) -> general_chat
"At my last job, two teammates disagreed on the API schema so I..." (answering a behavioral question) -> general_chat

Candidate's newest message:
\"\"\"{user_message}\"\"\"

Category (one word, lowercase, nothing else):"""

    response = safe_llm_invoke(prompt)
    category = response.content.strip().lower()

    valid_categories = ["dsa", "behavioral", "company_research", "resume_gap", "general_chat"]
    if category not in valid_categories:
        category = "general_chat"

    return {
        "classifier": category,
        "messages": [("human", user_message)],
    }


def reviwer_node(state: state) -> dict:
    """Extracts BOTH the difficulty level (easy/medium/hard) AND the DSA topic
    from the candidate's message, in a single Groq call.

    Determining the topic here (instead of always fanning out to all three
    topic-generator nodes) lets topic_router_function send the request straight
    to the one matching node most of the time.
    """
    user_message = state['user_input']
    history = format_history(state)

    prompt = f"""You extract two things from a candidate's DSA practice-question
request: the difficulty level and the topic area.

Recent conversation so far (most recent last), for resolving references like
"give me a harder one" or continuing whatever topic was already established:
{history}

Respond with ONLY a compact JSON object, nothing else — no markdown fences, no
explanation:
{{"topic": "<one of: arrays_hashing, trees_graphs, dp, ambiguous>", "difficulty": "<one of: easy, medium, hard>"}}

Rules for "topic":
- arrays_hashing: arrays, hashing, hash maps/sets, two pointers, sliding window,
  prefix sums, strings.
- trees_graphs: binary trees, BSTs, general trees, graphs, BFS/DFS, union-find,
  topological sort.
- dp: dynamic programming, memoization, tabulation.
- If the newest message doesn't name a topic, but a topic was clearly already
  established earlier in the conversation and this message is continuing it
  (e.g. "give me a harder one" right after a trees/graphs question), use that
  established topic.
- If you genuinely cannot determine a single topic (no topic named now, and none
  established to continue), use "ambiguous".

Rules for "difficulty":
- If the message explicitly names a difficulty ("easy", "medium", "hard", or
  close synonyms like "simple"/"basic" -> easy, "tough"/"challenging"/"tricky" ->
  hard), use that.
- If the message asks for something relative to a prior question ("harder one",
  "step it up") -> "hard". If it asks for something easier -> "easy".
- If no difficulty is stated or implied at all, default to "medium".

Candidate's newest message:
\"\"\"{user_message}\"\"\"

JSON:"""

    response = safe_llm_invoke(prompt)
    raw = response.content.strip()

    topic = "ambiguous"
    difficulty = "medium"
    # Pull out the first {...} block, so markdown fences or stray text around
    # the JSON don't break parsing.
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        data = json.loads(match.group(0) if match else raw)
        topic = str(data.get("topic", "ambiguous")).strip().lower()
        difficulty = str(data.get("difficulty", "medium")).strip().lower()
    except (json.JSONDecodeError, AttributeError) as e:
        logger.warning("reviwer_node: couldn't parse JSON (%s), raw was: %r", e, raw)

    valid_topics = ["arrays_hashing", "trees_graphs", "dp"]
    if topic not in valid_topics:
        topic = "ambiguous"

    valid_difficulties = ["easy", "medium", "hard"]
    if difficulty not in valid_difficulties:
        difficulty = "medium"

    requested_topics = [topic] if topic != "ambiguous" else list(valid_topics)

    return {
        "difficulty_level": difficulty,
        "topic": topic,
        "requested_topics": requested_topics,
    }


def array_hasing_node(state: state) -> dict:
    """asking questions about arrays/hashing topic for DSA"""
    difficulty_level = state['difficulty_level']
    history = format_history(state)

    prompt = f"""You are an experienced technical interviewer creating a DSA practice
question for a candidate.

Recent conversation so far (avoid repeating anything already asked):
{history}

Generate exactly ONE original interview question on the topic of arrays and hashing,
calibrated to a {difficulty_level} difficulty level for a real software engineering
interview.

Guidelines for calibration:
- easy: a single well-known pattern (e.g. two-sum style), solvable in O(n) with basic
  hashing, minimal edge cases.
- medium: requires combining hashing with another technique (sliding window, prefix
  sums, sorting) or handling multiple edge cases.
- hard: requires a non-obvious insight, tight complexity constraints, or combining
  hashing with a less common data structure/trick.

CRITICAL INSTRUCTIONS:
1. Output ONLY the problem description, Examples, and Constraints — nothing else.
2. Do not include the solution, hints, approach, or explanation.
3. Structure it cleanly with:
   - The problem statement first (no "Question:" label)
   - An "Examples:" section with 1-2 short input/output examples
   - A "Constraints:" section with 2-3 short input/range constraints
4. Avoid the most overused textbook example (e.g. the exact classic "two sum" wording)
   unless the difficulty is easy and no fresher equivalent fits as well.
"""
    response = safe_llm_invoke(prompt)
    return {"candidate_questions": {"arrays_hashing": response.content.strip()}}


def trees_graphs_node(state: state) -> dict:
    """asking questions about trees/graphs topic for DSA"""
    difficulty_level = state['difficulty_level']
    history = format_history(state)

    prompt = f"""You are an experienced technical interviewer creating a DSA practice
question for a candidate.

Recent conversation so far (avoid repeating anything already asked):
{history}

Generate exactly ONE original interview question on the topic of trees and graphs,
calibrated to a {difficulty_level} difficulty level for a real software engineering
interview.

Guidelines for calibration:
- easy: a single standard traversal (BFS/DFS) or basic tree property check.
- medium: requires combining traversal with additional logic (e.g. shortest path,
  level-aware processing, tree reconstruction, cycle detection).
- hard: requires an advanced algorithm (e.g. topological sort with constraints,
  union-find, LCA, or non-trivial state tracking during traversal).

CRITICAL INSTRUCTIONS:
1. Output ONLY the problem description, Examples, and Constraints — nothing else.
2. Do not include the solution, hints, approach, or explanation.
3. Structure it cleanly with:
   - The problem statement first (no "Question:" label)
   - An "Examples:" section with 1-2 short input/output examples
   - A "Constraints:" section with 2-3 short constraints (graph size, directed/undirected, weighted/unweighted)
4. Avoid the most overused textbook example unless the difficulty is easy and no
   fresher equivalent fits as well.
"""
    response = safe_llm_invoke(prompt)
    return {"candidate_questions": {"trees_graphs": response.content.strip()}}


def dp_node(state: state) -> dict:
    """asking questions about dynamic programming topic for DSA"""
    difficulty_level = state['difficulty_level']
    history = format_history(state)

    prompt = f"""You are an experienced technical interviewer creating a DSA practice
question for a candidate.

Recent conversation so far (avoid repeating anything already asked):
{history}

Generate exactly ONE original interview question on the topic of dynamic programming,
calibrated to a {difficulty_level} difficulty level for a real software engineering
interview.

Guidelines for calibration:
- easy: a classic 1D DP with an obvious recurrence (e.g. climbing stairs style).
- medium: requires identifying a less obvious state (2D DP, DP over strings/arrays
  with an extra dimension) or optimizing space.
- hard: requires a non-obvious state definition, multiple constraints combined, or
  DP paired with another technique (bitmask, binary search on the answer, graph DP).

CRITICAL INSTRUCTIONS:
1. Output ONLY the problem description, Examples, and Constraints — nothing else.
2. Do not include the solution, hints, approach, or explanation.
3. Structure it cleanly with:
   - The problem statement first (no "Question:" label)
   - An "Examples:" section with 1-2 short input/output examples
   - A "Constraints:" section with 2-3 short input/range constraints
4. Avoid the most overused textbook example unless the difficulty is easy and no
   fresher equivalent fits as well.
"""
    response = safe_llm_invoke(prompt)
    return {"candidate_questions": {"dp": response.content.strip()}}


def picker_node(state: state) -> dict:
    """Picks the single best candidate question.

    candidate_questions is merged (never cleared) across the whole session by
    design, so it can still contain keys from earlier turns. requested_topics
    is set FRESH every turn by reviwer_node, so we filter down to just this
    turn's candidates before deciding anything.

    When only one topic was requested (the common case), there's nothing to
    pick between, so the LLM call is skipped.
    """
    user_message = state['user_input']
    difficulty_level = state['difficulty_level']
    requested_topics = state.get('requested_topics') or list(state['candidate_questions'].keys())
    all_candidates = state['candidate_questions']

    candidates = {k: v for k, v in all_candidates.items() if k in requested_topics}
    if not candidates:
        # Defensive fallback — should not normally happen.
        candidates = all_candidates

    if len(candidates) == 1:
        final_question = next(iter(candidates.values()))
        return {
            "final_result": final_question,
            "messages": [("ai", final_question)],
        }

    topic_keys = list(candidates.keys())
    candidates_text = "\n\n".join(
        [f"[{topic}]\n{question}" for topic, question in candidates.items()]
    )

    prompt = f"""You are helping select the single best DSA interview question to show
a candidate, out of several already-generated options.

The candidate's original request was:
\"\"\"{user_message}\"\"\"

All candidates below were generated at the {difficulty_level} difficulty level. Each
is labeled with its topic key in square brackets.

Candidates:
{candidates_text}

CRITICAL INSTRUCTIONS:
1. If the candidate's request clearly names or implies a specific topic (e.g. "array
   question", "something on graphs", "a DP problem"), pick the matching candidate for
   that topic — even if you think another one reads slightly better.
2. If no topic preference is stated or implied, pick whichever candidate is clearest,
   most realistic, and best matches the {difficulty_level} difficulty level.
3. Respond with ONLY the exact topic key of your chosen candidate, copied verbatim
   from the square brackets above (one of: {", ".join(topic_keys)}).
4. Output nothing else — no explanation, no punctuation, no quotes, no extra text.

Chosen topic key:"""
    response = safe_llm_invoke(prompt)

    chosen_topic = response.content.strip().split("\n")[0].strip().lower().strip("[]\"' ")
    final_question = candidates.get(chosen_topic, list(candidates.values())[0])

    return {
        "final_result": final_question,
        "messages": [("ai", final_question)],
    }


def company_reasearch_node(state: state) -> dict:
    """search for a company's interview process, culture, recent news"""
    company_name = state['company_name']
    role = state['role']

    search_query = f"{company_name} {role} interview process culture recent news"
    try:
        search_results = search_tool.invoke(search_query)
    except Exception as e:
        # A failed search shouldn't take down the whole request; the prompt
        # below tells the model to say honestly when results are missing.
        logger.error("Tavily search failed: %s", e)
        search_results = "(the web search failed, so no results are available)"

    prompt = f"""You are a career coach helping a candidate prepare for an interview at
{company_name} for the role of {role}.

Use ONLY the search results below to write a concise, practical prep briefing.

CRITICAL INSTRUCTIONS:
1. Base every claim strictly on the search results provided. Never invent interview
   stages, culture claims, or news that isn't actually supported by them.
2. If the search results don't cover a section (e.g. no interview-process detail was
   found), say so plainly in that section instead of guessing or padding with generic
   advice.
3. Structure the answer under exactly these three headers, in this order:
   - Interview Process
   - Culture
   - Recent News
4. Under each header, use short bullet points (2-4) rather than long paragraphs.
5. End with a single "Why this matters" line connecting the most actionable detail to
   how the candidate should prepare — only if the search results support it.
6. Keep the whole answer tight and skimmable; no filler sentences.

company:
{company_name}

role:
{role}

search results:
{search_results}
"""
    response = safe_llm_invoke(prompt)
    final_result = response.content.strip()
    return {
        "final_result": final_result,
        "messages": [("ai", final_result)],
    }


def resume_gap_node(state: state, config: RunnableConfig) -> dict:
    """Handles any request that needs the candidate's actual resume as
    grounding: gap analysis, an elevator pitch / "tell me about yourself",
    a walkthrough of their background, questions about a specific project,
    or picking which experience to highlight. The resume is looked up by
    thread_id, so every user gets their OWN uploaded resume."""
    role = state['role']
    company_name = state['company_name']
    user_message = state['user_input']
    resume_text = state.get('resume_text')

    if not resume_text:
        final_result = ("I don't have a resume for this session yet. "
                        "Please start a new session and upload your resume.")
        return {
            "final_result": final_result,
            "messages": [("ai", final_result)],
        }

    # The whole resume goes into the prompt, so any question about any part of
    # it (a project, a skill, an internship) is always answerable.
    resume_context = resume_text

    prompt = f"""You are a career coach helping a candidate prepare for a job interview
for {role} at {company_name}. You have the candidate's actual resume content below —
never say or imply you don't have their resume; you do, it's provided right here.

CRITICAL INSTRUCTIONS:
1. Base everything strictly on the resume content provided below. Never invent
   skills, projects, titles, or experience that aren't actually present in it.
2. If the retrieved resume context looks thin, unrelated to the role, or empty, say
   so plainly instead of fabricating an analysis.
3. Read the candidate's request below and match your response format to what they
   actually asked for — don't force every request into the same template:
   - Asking what to brush up on / how their resume compares to the role -> a short
     "Strengths" section then a short "Gaps to address" section (2-4 bullets each),
     encouraging tone, never harshly critical.
   - Asking for an elevator pitch / "tell me about yourself" / a walkthrough of
     their background -> write it as a natural, first-person spoken answer (no
     bullets), grounded in their real resume details, connecting it to why they're
     a fit for {role} at {company_name}.
   - Asking which experience/projects to highlight -> name the specific ones from
     the resume context that best match {role}, with a one-line reason each.
   - Asking about a specific project, skill, or part of their resume (how to
     explain it, what to emphasize, what questions an interviewer might ask about
     it) -> answer that directly using the matching resume details.
   - Anything else resume-related -> use your best judgment, staying grounded only
     in the resume content provided.
4. Keep the tone encouraging and constructive, like a mentor helping them prepare.
5. Keep the whole answer under 200 words.

role:
{role} at {company_name}

full resume:
\"\"\"{resume_context}\"\"\"

candidate's request:
\"\"\"{user_message}\"\"\"
"""
    response = safe_llm_invoke(prompt)
    final_result = response.content.strip()
    return {
        "final_result": final_result,
        "messages": [("ai", final_result)],
    }


def behavioral_node(state: state) -> dict:
    """generates a behavioral / HR-style interview question tailored to the role"""
    role = state['role']
    company_name = state['company_name']
    user_message = state['user_input']
    history = format_history(state)

    prompt = f"""You are an experienced interviewer creating a behavioral / HR-style
interview question for a candidate interviewing for {role} at {company_name}.

Recent conversation so far (avoid repeating anything already asked):
{history}

CRITICAL INSTRUCTIONS:
1. Base the question on a theme genuinely relevant to this specific role (e.g.
   teamwork, conflict resolution, ownership, handling failure, prioritization,
   ambiguity, cross-functional communication) — pick the theme that best fits a
   {role} rather than defaulting to the most generic option.
2. If the candidate's request below specifies a theme, honor it.
3. Ground the question in a concrete, specific scenario (a tool, a deadline, a team
   dynamic, a decision under pressure) rather than staying abstract — avoid the most
   generic phrasing for the theme (e.g. plain "tell me about a weakness") in favor of
   a sharper, more particular version of the same idea.
4. Output ONLY the question text itself, phrased the way it would actually be asked
   out loud (e.g. "Tell me about a time when...").
5. Do not include the answer, tips, the STAR method explanation, or any follow-up
   prompts.
6. Do not add labels like "Question:" or any markdown formatting.

candidate's request:
\"\"\"{user_message}\"\"\"
"""
    response = safe_llm_invoke(prompt)
    final_result = response.content.strip()
    return {
        "final_result": final_result,
        "messages": [("ai", final_result)],
    }


def general_chat_node(state: state) -> dict:
    """Improvised, human-like conversational interviewer: evaluates answers, asks
    contextual follow-ups based on what the candidate said, answers clarifying
    questions, and handles casual conversation."""
    role = state.get('role', '')
    company_name = state.get('company_name', '')
    resume_snippet = (state.get('resume_text') or '')[:3000]
    # Includes the candidate's newest message as the final line, since
    # classifier_node already records it before routing here.
    history = format_history(state)

    prompt = f"""You are an experienced, sharp, human-like interview coach and interviewer at HireReady
talking with a candidate preparing for a {role} role at {company_name}.

Candidate resume excerpt (for subtle context when relevant; do not invent details):
\"\"\"{resume_snippet}\"\"\"

Actual conversation so far, in order (most recent last — the last "Candidate" line
is the message you're responding to right now):
{history}

Respond naturally like a real human interviewer across the table — never robotic,
never reciting a feature list.

First, figure out what the candidate just did:

1. IF THE CANDIDATE IS ANSWERING A QUESTION YOU PREVIOUSLY ASKED (proposing a DSA
   approach/code, explaining complexity, telling a behavioral STAR story, introducing
   themselves, explaining a project, or answering a follow-up):
   - React like a real human interviewer: briefly acknowledge what was strong or right in
     their answer, point out any bug, missing edge case, suboptimal complexity, or
     missing STAR element (Situation / Task / Action / measurable Result).
   - Then improvise ONE sharp, natural follow-up question grounded directly in what
     they just said (e.g. "What happens if the input has duplicates?", "How did you
     maintain it and handle failures?", or "What measurable impact did that change have?").
   - If you are conducting a resume-round interview in chat: start with self-introduction
     first, then a brief question around their field, then note the exact number of projects
     in their resume above and walk through each project in sequence (problem solved, how
     it was built, how it is maintained, and how it handles edge cases).
   - Keep it focused (3-5 sentences).

2. IF THE CANDIDATE IS ASKING A CLARIFYING QUESTION, ASKING FOR A HINT, OR
   ASKING A TECHNICAL/INTERVIEW QUESTION OF THEIR OWN:
   - Answer their question directly and clearly like a helpful interviewer.
   - If they asked for a hint on an active problem, give a progressive nudge rather
     than spoiling the whole answer (unless they explicitly asked for the full solution).

3. CRITICAL — grounding in real history:
   - If the candidate asks about anything from earlier in the conversation (e.g. "what
     did I ask first", "what was your last answer", "which question did you give me
     before"), answer using ONLY what actually appears in the conversation above. Quote
     or accurately summarize the real prior message — never invent or guess.
   - If the history above genuinely doesn't contain what they're asking about, say so
     honestly instead of making something up.

4. Corrections, check-ins, and bare requests:
   - If the candidate's message is a correction or clarification (e.g. "no, I meant X"),
     acknowledge it directly and address what they actually meant.
   - If the candidate is CHECKING IN on something they believe already happened or was
     promised: if it's in the conversation above, quote/paraphrase it directly; if
     not, say so plainly and ask if they'd like one now without silently generating one.
   - If the candidate asked for a DSA question WITHOUT naming a topic (and no topic was
     established earlier), ask in one short line which topic (arrays & hashing, trees
     & graphs, or dynamic programming) and difficulty (easy, medium, or hard) they want.
   - If the candidate wants a behavioral/HR question WITHOUT naming a theme,
     acknowledge in one short line and ask which theme (teamwork, conflict, ownership,
     failure, prioritization, etc.) they want — or offer to pick one.

5. Read the room for everything else:
   - Greeting for the first time: warm, brief, mention DSA, behavioral, company intel,
     or resume review naturally in one clause (only once per conversation).
   - Study resources / general prep advice: give 2-3 genuinely useful, concrete tips.
   - Bye / thanks / casual small talk: respond warmly and briefly in 1-2 sentences
     without pitching features or forcing a redirect.
   - Never repeat a phrase, question, or feature pitch you already used earlier.
"""
    response = safe_llm_invoke(prompt)
    final_result = response.content.strip()
    return {
        "final_result": final_result,
        "messages": [("ai", final_result)],
    }


def router_function(state: state):
    """reads the category set by classifier_node and returns the ACTUAL node name to go to next"""
    category = state['classifier']
    if category == "dsa":
        return "reviwer_node"
    elif category == "company_research":
        return "company_reasearch_node"
    elif category == "resume_gap":
        return "resume_gap_node"
    elif category == "behavioral":
        return "behavioral_node"
    else:
        return "general_chat_node"


def topic_router_function(state: state):
    """Reads the topic set by reviwer_node and routes to JUST the matching
    topic-generator node, instead of always firing all three in parallel.
    The 3-way fan-out only happens in the (rare) "ambiguous" case."""
    topic = state.get('topic', 'ambiguous')
    if topic == "arrays_hashing":
        return ["array_hasing_node"]
    elif topic == "trees_graphs":
        return ["trees_graphs_node"]
    elif topic == "dp":
        return ["dp_node"]
    else:
        return ["array_hasing_node", "trees_graphs_node", "dp_node"]


# Called once when the API server starts. Builds the graph and attaches the
# checkpointer, so each thread_id (user session) gets its own persisted state.


def create_graph(checkpoint_url: str):
    """Builds and compiles the graph with PostgreSQL persistence."""

    global _pool, _saver

    if not checkpoint_url:
        raise ValueError("checkpoint_url is required to create the PostgreSQL checkpointer")

    graph = StateGraph(state)

    graph.add_node("classifier_node", classifier_node)
    graph.add_node("reviwer_node", reviwer_node)
    graph.add_node("array_hasing_node", array_hasing_node)
    graph.add_node("trees_graphs_node", trees_graphs_node)
    graph.add_node("dp_node", dp_node)
    graph.add_node("picker_node", picker_node)
    graph.add_node("company_reasearch_node", company_reasearch_node)
    graph.add_node("resume_gap_node", resume_gap_node)
    graph.add_node("behavioral_node", behavioral_node)
    graph.add_node("general_chat_node", general_chat_node)

    graph.add_edge(START, "classifier_node")

    graph.add_conditional_edges("classifier_node", router_function)

    graph.add_conditional_edges(
        "reviwer_node",
        topic_router_function,
        ["array_hasing_node", "trees_graphs_node", "dp_node"],
    )

    graph.add_edge("array_hasing_node", "picker_node")
    graph.add_edge("trees_graphs_node", "picker_node")
    graph.add_edge("dp_node", "picker_node")

    graph.add_edge("picker_node", END)
    graph.add_edge("company_reasearch_node", END)
    graph.add_edge("resume_gap_node", END)
    graph.add_edge("behavioral_node", END)
    graph.add_edge("general_chat_node", END)

    # PostgreSQL connection pool tuned for serverless/pooled free-tier Postgres
    # (Neon, Supabase pooler): check_connection + max_lifetime handle scale-to-zero
    # idle disconnects cleanly, and prepare_threshold=0 supports PgBouncer.
    _pool = ConnectionPool(
        conninfo=checkpoint_url,
        min_size=1,
        max_size=5,
        max_lifetime=300,
        check=ConnectionPool.check_connection,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
        open=True,
    )

    # PostgreSQL checkpointer
    _saver = PostgresSaver(_pool)
    _saver.setup()

    return graph.compile(checkpointer=_saver)
