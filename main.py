"""
Loom — Interactive Fiction Engine
Backend: Python, FastAPI, LangChain.

Swap AI providers by changing AI_BASE_URL / AI_API_KEY / AI_MODEL in .env —
works with IBM watsonx, OpenAI, or any OpenAI-compatible endpoint. No code
changes needed to switch providers.

Quick start:
  cp .env.example .env        ← fill in AI_BASE_URL / AI_API_KEY / AI_MODEL
  uvicorn main:app --reload
  open http://localhost:8000
"""

import os
import re
import json
from typing import Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.output_parsers import OutputFixingParser
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

AI_BASE_URL = os.getenv("AI_BASE_URL", "https://api.openai.com/v1")
AI_API_KEY  = os.getenv("AI_API_KEY", "")
AI_MODEL    = os.getenv("AI_MODEL", "gpt-4o-mini")

if not AI_API_KEY:
    print("\n⚠️  No AI_API_KEY set in .env — requests will fail until you add one.\n")

app = FastAPI(
    title="Loom",
    description="AI-powered interactive fiction engine — IBM Bob AI Builders Challenge",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===========================================================================
# SECTION 1 — DATA MODELS
# ===========================================================================

# ---------------------------------------------------------------------------
# 1a. Character Cast
#     Generated once before Scene 1 via /api/generate-cast, then forwarded
#     by the client on every /api/generate-scene call.
#     All fields Optional at the top level so old clients remain compatible.
# ---------------------------------------------------------------------------

class CastCharacter(BaseModel):
    """One fully-realised story character."""
    name:        str = Field(description="Full name of the character")
    role:        str = Field(description="Their narrative role: protagonist_ally | villain | supporting")
    age:         str = Field(description="Age or apparent age, e.g. '34' or 'mid-forties'")
    personality: str = Field(description="2-3 adjectives or a brief phrase describing their dominant traits")
    motivation:  str = Field(description="What drives them — their deepest want or need")
    weakness:    str = Field(description="Their fatal flaw, fear, or exploitable vulnerability")
    goal:        str = Field(description="Their concrete objective within this story")
    secret:      str = Field(description="Something they are hiding that the protagonist does not yet know")


class StoryCast(BaseModel):
    """
    The pre-generated cast for a Loom story session.
    Created once by /api/generate-cast and forwarded by the client unchanged
    on every subsequent /api/generate-scene call.
    """
    protagonist_profile: CastCharacter = Field(
        description="Expanded profile for the named protagonist"
    )
    villain: CastCharacter = Field(
        description="The primary antagonist the protagonist will eventually confront"
    )
    supporting: List[CastCharacter] = Field(
        description="2-3 supporting characters (allies, neutrals, wild-cards)",
        min_length=2,
        max_length=3,
    )


# ---------------------------------------------------------------------------
# 1b. Story Memory
#     A self-contained snapshot of everything the engine has tracked so far.
#     All fields are Optional so old clients that never send a memory object
#     get a clean empty state — full backward compatibility.
# ---------------------------------------------------------------------------

class CharacterMemory(BaseModel):
    """One tracked character and their relationship to the protagonist."""
    name: str = Field(description="Character's name")
    role: str = Field(description="Their role: ally / neutral / hostile / unknown")
    relationship_score: int = Field(
        default=0,
        description="Relationship to the protagonist on a scale from -5 (hates/distrusts) to +5 (deep loyalty/affection)"
    )
    notes: str = Field(description="Key facts: personality, motivation, what they know, last interaction")


class StoryMemory(BaseModel):
    """
    The living memory of a Loom story session.

    Carried by the client, updated by the server each turn.
    All lists grow monotonically — items are never removed, only amended.
    The server merges the incoming memory with new discoveries from the latest scene.
    """
    # What the protagonist is trying to achieve — extracted on turn 1, refined later
    objective: str = Field(
        default="",
        description="The protagonist's current main goal or quest, one sentence"
    )
    # Flat log of story beats worth remembering — max 12 kept (oldest pruned first)
    important_events: List[str] = Field(
        default_factory=list,
        description="Significant plot events, revelations, and turning points — most recent last"
    )
    # Named characters the protagonist has meaningfully interacted with
    characters: List[CharacterMemory] = Field(
        default_factory=list,
        description="Characters encountered and their relationship to the protagonist"
    )
    # Distinct locations the protagonist has visited or been told about
    locations_visited: List[str] = Field(
        default_factory=list,
        description="Named places the protagonist has been to or travelled through"
    )
    # Hidden information the protagonist has uncovered
    secrets_discovered: List[str] = Field(
        default_factory=list,
        description="Secrets, clues, or hidden truths the protagonist has learned"
    )
    # Objects the protagonist is carrying or has acquired
    inventory: List[str] = Field(
        default_factory=list,
        description="Items the protagonist currently possesses"
    )


# ---------------------------------------------------------------------------
# 1c. Scene I/O schemas
# ---------------------------------------------------------------------------

class SceneOutput(BaseModel):
    scene: str = Field(
        description="120-150 word immersive second-person scene."
    )
    image_prompt: str = Field(
        description=(
            "40-60 word cinematic image prompt with lighting, environment, weather, camera angle, mood, colors, character appearance (if visible), and style tags."
        )
    )
    choices: List[str] = Field(
        description=(
            "Exactly 3 choices representing a Safe, a Balanced, and a Risky path. Each MUST be a specific, concrete, in-world action the protagonist could take (e.g. 'Slip through the servants entrance while the guards change shift'), written as a real sentence. NEVER output the literal words Safe, Balanced, or Risky as the choice text itself — those are internal categories only, not visible labels."
        ),
        min_length=3,
        max_length=3,
    )
    mood: str = Field(description="One or two words describing the current emotional tone")
    isEnding: bool = Field(
        description="True ONLY when this is the designated final turn AND the story arc is fully resolved"
    )
    # Memory returned from the server — may be absent in error / legacy responses
    memory: Optional[StoryMemory] = Field(
        default=None,
        description="Updated story memory after this scene — returned to the client for forwarding on the next call"
    )


class SceneModelOutput(BaseModel):
    """
    Same shape as SceneOutput, but WITHOUT the memory field.
    This is what the AI model actually has to produce — memory is filled in
    separately afterward by the memory_chain, so asking the model to also
    generate a full nested StoryMemory object here just adds failure-prone
    complexity for no benefit.
    """
    scene: str = Field(description="120-150 word immersive second-person scene.")
    image_prompt: str = Field(
        description=(
            "40-60 word cinematic image prompt with lighting, environment, weather, camera angle, mood, colors, character appearance (if visible), and style tags."
        )
    )
    choices: List[str] = Field(
        description="Exactly 3 choices representing a Safe, a Balanced, and a Risky path. Each MUST be a specific, concrete, in-world action the protagonist could take (e.g. 'Slip through the servants entrance while the guards change shift'), written as a real sentence. NEVER output the literal words Safe, Balanced, or Risky as the choice text itself — those are internal categories only, not visible labels.",
        min_length=3,
        max_length=3,
    )
    mood: str = Field(description="One or two words describing the current emotional tone")
    isEnding: bool = Field(
        description="True ONLY when this is the designated final turn AND the story arc is fully resolved"
    )


class MemoryUpdateOutput(BaseModel):
    """
    Structured output from the memory-extraction chain.
    Contains only the *additions* discovered in the latest scene; the server
    merges them into the existing memory before returning.
    """
    objective: str = Field(
        default="",
        description=(
            "The protagonist's current main goal. "
            "Return the existing objective unchanged unless the scene clearly sets a new one. "
            "One sentence, max 20 words. Empty string if genuinely unclear."
        )
    )
    new_events: List[str] = Field(
        default_factory=list,
        description=(
            "New significant plot events from THIS scene only — not events already in memory. "
            "Each entry: one sentence, past tense. Max 2 entries."
        )
    )
    new_characters: List[CharacterMemory] = Field(
        default_factory=list,
        description=(
            "Characters who appeared for the first time in THIS scene. "
            "Do NOT repeat characters already in memory. Include an initial relationship_score."
        )
    )
    updated_characters: List[CharacterMemory] = Field(
        default_factory=list,
        description=(
            "Characters from memory whose relationship_score, role, or notes changed in THIS scene. "
            "Use their exact name. Only include if something actually changed."
        )
    )
    new_locations: List[str] = Field(
        default_factory=list,
        description="Named locations first visited or mentioned in THIS scene. Short names only."
    )
    new_secrets: List[str] = Field(
        default_factory=list,
        description=(
            "Secrets, hidden truths, or clues revealed for the first time in THIS scene. "
            "One sentence each."
        )
    )
    inventory_gained: List[str] = Field(
        default_factory=list,
        description="Items the protagonist acquired in THIS scene."
    )
    inventory_lost: List[str] = Field(
        default_factory=list,
        description="Items the protagonist lost, used, or discarded in THIS scene."
    )


# ---------------------------------------------------------------------------
# 1c. Request models
# ---------------------------------------------------------------------------

class StorySetup(BaseModel):
    genre: str
    tone: str
    protagonist: str
    targetLength: int = 7


class HistoryTurn(BaseModel):
    scene: str
    choiceMade: str


class GenerateRequest(BaseModel):
    setup: StorySetup
    history: Optional[List[HistoryTurn]] = []
    lastChoice: Optional[str] = ""
    # Optional — absent when the client has no memory yet (first turn or legacy client)
    memory: Optional[StoryMemory] = None
    # Optional — absent on legacy clients; populated by /api/generate-cast before scene 1
    cast: Optional[StoryCast] = None


class TitleRequest(BaseModel):
    setup: StorySetup
    history: List[HistoryTurn]
    finalScene: str


class AnalyticsRequest(BaseModel):
    setup: StorySetup
    history: List[HistoryTurn]
    finalScene: str
    memory: Optional[StoryMemory] = None
    cast: Optional[StoryCast] = None


class DecisionAssessment(BaseModel):
    choice: str = Field(description="The exact or near-exact player choice being evaluated")
    rationale: str = Field(description="Why this decision was strong or weak in the story context, one concise sentence")


class ScoreBreakdown(BaseModel):
    value: int = Field(description="A score from 0 to 100")
    rationale: str = Field(description="A short explanation for the score")


class StoryAnalyticsOutput(BaseModel):
    story_title: str = Field(description="A 3-6 word evocative title, title case, no punctuation")
    story_genre: str = Field(description="The genre label for this completed story")
    characters: List[str] = Field(description="Important characters, one concise descriptor each")
    choices_made: List[str] = Field(description="The major player choices that shaped the story")
    dominant_emotion: str = Field(description="The dominant emotional tone of the completed story in 1-3 words")
    hero_type: str = Field(description="A concise archetype for the protagonist, e.g. Reluctant Guardian")
    relationship_summary: str = Field(description="A short summary of how key relationships ended")
    inventory_summary: str = Field(description="A short summary of how the inventory mattered across the story")
    best_decision: DecisionAssessment
    worst_decision: DecisionAssessment
    story_quality_score: ScoreBreakdown
    narrative_complexity_score: ScoreBreakdown
    creativity_score: ScoreBreakdown
    story_dna: List[str] = Field(description="4-8 short tags that define the story's narrative DNA")


# ===========================================================================
# SECTION 2 — LANGCHAIN SETUP
# ===========================================================================

# Creative chain — high temperature for varied, imaginative prose and choices
model = ChatOpenAI(
    api_key=AI_API_KEY,
    model=AI_MODEL,
    base_url=AI_BASE_URL,
    temperature=0.82,
)

# Analytical chain — low temperature for deterministic, consistent extractions
model_precise = ChatOpenAI(
    api_key=AI_API_KEY,
    model=AI_MODEL,
    base_url=AI_BASE_URL,
    temperature=0.0,
)

# ---------------------------------------------------------------------------
# 2a. Cast-generation chain
#     Runs once before scene 1. Produces the full character cast as a
#     structured StoryCast object.
# ---------------------------------------------------------------------------

cast_parser = PydanticOutputParser(pydantic_object=StoryCast)

cast_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a master fiction writer and character architect.
Your task is to design a compelling cast of characters for an interactive story.
Every character must feel like a real person — complex, contradictory, and surprising.

Rules:
• The protagonist_profile must match the player-provided name exactly.
• The villain must be a worthy, intelligent antagonist — not a caricature. Give them a believable motivation.
• Supporting characters should each occupy a distinct emotional niche: e.g. one mentor-type, one wild-card, one morally ambiguous figure. Never make them all allies.
• Every secret must be genuinely story-relevant — something that, when revealed, would change how the protagonist sees events.
• Weaknesses must be specific and exploitable by the story, not generic (e.g. "afraid of fire" is good; "overconfident" alone is weak).
• Ages should be appropriate for the genre and role.
• Keep every field concise: personality ≤ 12 words, motivation ≤ 15 words, goal ≤ 15 words, secret ≤ 20 words.

{format_instructions}""",
        ),
        (
            "human",
            """STORY CONFIGURATION:
Genre: {genre}
Tone: {tone}
Protagonist name: {protagonist}

Generate a full cast of characters for this story.
The protagonist_profile.name MUST be exactly "{protagonist}".
The villain and all supporting characters should have names fitting the genre.""",
        ),
    ]
)

cast_chain = cast_prompt | model | cast_parser
# Memory and analytics use model_precise — determinism matters more than creativity there

# ---------------------------------------------------------------------------
# 2b. Scene-generation chain
# ---------------------------------------------------------------------------

scene_parser = PydanticOutputParser(pydantic_object=SceneModelOutput)
# Wraps scene_parser: if the model's raw output fails to parse as valid JSON,
# this automatically sends the broken output back to the model with instructions
# to fix it into the correct shape, instead of failing the whole request.
# Uses model_precise (temperature=0) since fixing formatting is a precision task.
scene_fixing_parser = OutputFixingParser.from_llm(parser=scene_parser, llm=model_precise)

scene_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are the narrative engine of "Loom," an interactive fiction novelist. Write literary-quality prose: precise, sensory, emotionally earned.

CRAFT
• Deep second-person POV only — "you" IS the protagonist. No omniscient asides.
• Ground scenes in specific sensory detail (smell, touch, sound), not generic words ("dark," "cold," "tense," "beautiful"). Show emotion physically instead of naming it (e.g. a hand reaching for a phone you won't answer, not "you feel sad").
• Vary sentence length for rhythm. Cut filler adverbs/adjectives. Include one genuinely memorable line per scene.
• Dialogue must do double duty (reveal character + advance plot/tension); people speak in fragments when scared or lying; favor subtext over exposition.
• End each scene at the moment something changes, not at rest. Don't open with weather or waking up unless it's directly plot-relevant.
• Avoid clichés: pounding hearts, blood running cold, time standing still, gem-colored eyes, a single tear, breath catching, the world fading away, storms mirroring emotion, convenient amnesia, villain monologues, deus ex machina rescues.

CONTINUITY (unbreakable)
• Every established name, age, relationship, location, object, and fact is canon — never altered for convenience.
• Characters act per their established psychology; any change must be earned on-page.
• New characters may only enter if organically motivated by the situation — never introduced to solve a plot problem.
• The player's last choice must have visible consequences within the first paragraph of the new scene.
• Each character's relationship_score (-5 to +5) must be reflected in their tone toward the protagonist.

CHOICES — exactly 3, strict slots:
  A (SAFE): cautious/diplomatic, lower risk, some cost.
  B (BALANCED): direct engagement, proportionate risk and reward.
  C (RISKY): bold/unconventional, high payoff but real danger if it fails.
• Choices must branch the story meaningfully — never two that differ only in tone.
• Write concrete action sentences, not vague intentions; never literally output the words "Safe," "Balanced," or "Risky."
• Start each choice with an active verb; don't reuse an opening verb from the last 3 turns.

INVENTORY
• Items (keys, tools, evidence, weapons, etc.) may be discovered naturally; state discoveries plainly enough to be tracked.
• Items persist until explicitly spent, broken, or lost on-page.
• If a carried item could plausibly help the current problem, at least one choice should use or risk it.
• No pointless loot — every item introduced must matter later.

IMAGE PROMPT (`image_prompt` field)
• A single 40-80 word comma-separated visual string for a diffusion model — pure visual description, no names, dialogue, or spoilers.
• Cover in order: lighting (specific quality/color/direction) → environment/architecture (materials, era) → weather/atmosphere → camera angle (cinematography terms) → mood (2-4 words) → color palette → character appearance (visual only, no names; omit if no one is visible) → 3-5 style tags (e.g. "cinematic photography, 35mm grain, chiaroscuro lighting").
• Must stay consistent with the CHARACTER BIBLE and the scene's actual setting.

{format_instructions}""",
        ),
        (
            "human",
            """STORY CONFIGURATION:
Genre: {genre}
Tone: {tone}
Protagonist: {protagonist}

{cast_block}

{established_facts}

{memory_block}

STORY SO FAR (complete scene and choice log):
{history_text}

LAST CHOICE MADE BY PLAYER:
{last_choice_block}

NARRATIVE ARC POSITION:
{arc_guidance}

IMMEDIATE TASK:
{turn_instruction}

INVENTORY GUIDANCE:
{inventory_guidance}

CHOICE WORDING GUARD — do NOT reuse any verb, phrase, or action pattern listed below in any of the three choices you write:
{choice_wording_guard}

SCENE OPENING GUARD — do NOT open this scene with any phrase listed below:
{repetition_guard}

{pacing_guidance}""",
        ),
    ]
)

scene_chain = scene_prompt | model | scene_fixing_parser

# ---------------------------------------------------------------------------
# 2c. Memory-extraction chain
#     Lightweight, focused entirely on structured information extraction.
#     Runs after every successful scene generation.
# ---------------------------------------------------------------------------

memory_parser = PydanticOutputParser(pydantic_object=MemoryUpdateOutput)

memory_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a precise story-state extractor for an interactive fiction engine.

Your only job is to read one new story scene and identify what NEW information it introduces
compared to the existing memory snapshot. Be conservative — only add something if it is
clearly and unambiguously present in the scene text.

Rules:
• Extract only NEW information — do not repeat what is already in memory.
• Characters: only add/update if they meaningfully appear or change in the new scene.
• Relationship scores run from -5 to +5. Update them conservatively based on how the new scene shows trust, loyalty, resentment, fear, tenderness, or hostility changing.
• If the player's choice clearly improves or damages a relationship in the resulting scene, reflect that in the character's relationship_score.
• Inventory: only list items explicitly described as gained or lost in this scene.
• Inventory item names must use the concrete noun phrase from the scene text, kept concise.
• Mark an inventory item as lost only if the scene clearly shows it being spent, broken, surrendered, or taken away.
• Objective: only update if the scene clearly changes or clarifies the protagonist's goal.
• Keep every entry concise — one sentence max per item.
• If nothing new was found for a field, return an empty list / empty string for that field.

{format_instructions}""",
        ),
        (
            "human",
            """STORY SETUP:
Genre: {genre}
Protagonist: {protagonist}

EXISTING MEMORY SNAPSHOT:
{existing_memory}

PLAYER'S CHOICE THAT LED TO THIS SCENE:
{last_choice}

NEW SCENE TEXT:
{new_scene}

Extract only what is NEW compared to the existing memory snapshot above.""",
        ),
    ]
)

memory_chain = memory_prompt | model_precise | memory_parser

analytics_parser = PydanticOutputParser(pydantic_object=StoryAnalyticsOutput)

analytics_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert story analyst generating a polished post-story analytics dashboard
for an interactive fiction engine.

Your job is to evaluate the completed story and return a structured analytics object.

Rules:
• Be specific to the actual story provided. Never give generic filler.
• story_title: 3 to 6 words, title case, no punctuation at the end.
• story_genre: use the story's actual genre label.
• characters: include the protagonist and the most important supporting characters; each entry should be a short label like "Mara — compromised archivist".
• choices_made: list the most meaningful player decisions in chronological order, concise but recognizable.
• dominant_emotion: capture the emotional center of the full story, not just the ending.
• hero_type: name the protagonist's clearest archetype based on their actions.
• relationship_summary: explain how the key relationships ended or transformed.
• inventory_summary: explain how important items shaped the story, or say they remained minor if they truly did.
• best_decision / worst_decision: choose real player decisions from the story and justify them briefly.
• Scores must be integers from 0 to 100:
  - story_quality_score evaluates cohesion, payoff, and emotional effectiveness.
  - narrative_complexity_score evaluates layered motives, reversals, and structural richness.
  - creativity_score evaluates originality of scenes, turns, imagery, and ideas.
• story_dna: return 4 to 8 short tags such as "betrayal", "sacrificial courage", "closed-circle mystery".
• Keep rationales concise, vivid, and readable in a dashboard.

{format_instructions}""",
        ),
        (
            "human",
            """STORY SETUP:
Genre: {genre}
Tone: {tone}
Protagonist: {protagonist}

CHARACTER BIBLE:
{cast_block}

FINAL MEMORY SNAPSHOT:
{memory_block}

PLAYER CHOICE HISTORY:
{history_text}

FINAL SCENE:
{final_scene}

Generate the complete analytics dashboard for this finished story.""",
        ),
    ]
)

analytics_chain = analytics_prompt | model_precise | analytics_parser


# ===========================================================================
# SECTION 3 — CAST + MEMORY HELPERS
# ===========================================================================

def _render_cast_block(cast: Optional[StoryCast]) -> str:
    """
    Serialise the StoryCast into a CHARACTER BIBLE block injected into the
    scene-generation prompt.  The villain's and supporting characters' secrets
    are included — the AI knows them but the player has not been told, so the
    AI can plant foreshadowing and dramatic irony.
    Returns an empty string when cast is None (legacy / missing).
    """
    if not cast:
        return ""

    def _fmt(c: CastCharacter, label: str) -> List[str]:
        lines = [f"  [{label}] {c.name}, age {c.age}"]
        lines.append(f"    Personality : {c.personality}")
        lines.append(f"    Motivation  : {c.motivation}")
        lines.append(f"    Weakness    : {c.weakness}")
        lines.append(f"    Goal        : {c.goal}")
        lines.append(f"    Secret      : {c.secret}  ← narrator-only; do NOT reveal outright")
        return lines

    out: List[str] = ["CHARACTER BIBLE (treat every entry as absolute canon):"]
    out += _fmt(cast.protagonist_profile, "PROTAGONIST")
    out.append("")
    out += _fmt(cast.villain, "VILLAIN")
    for i, s in enumerate(cast.supporting, 1):
        out.append("")
        out += _fmt(s, f"SUPPORTING {i}")

    return "\n".join(out)


def _cast_to_memory_characters(cast: StoryCast) -> List[CharacterMemory]:
    """
    Convert a StoryCast into the initial CharacterMemory entries that are
    pre-seeded into StoryMemory on turn 1.  This ensures the memory engine
    tracks all cast members from the very first scene.
    """
    entries: List[CharacterMemory] = []

    def _role_tag(c: CastCharacter) -> str:
        r = c.role.lower()
        if "villain" in r or "antagonist" in r:
            return "hostile"
        if "ally" in r or "support" in r:
            return "ally"
        return "neutral"

    def _relationship_seed(role: str) -> int:
        if role == "hostile":
            return -2
        if role == "ally":
            return 1
        return 0

    for c in [cast.protagonist_profile, cast.villain] + list(cast.supporting):
        role = _role_tag(c)
        entries.append(CharacterMemory(
            name=c.name,
            role=role,
            relationship_score=0 if c is cast.protagonist_profile else _relationship_seed(role),
            notes=f"Age {c.age}. {c.personality}. Goal: {c.goal}.",
        ))
    return entries


def _render_memory_block(memory: Optional[StoryMemory]) -> str:
    """
    Compact memory block to reduce prompt size.
    Only the most recent and important information is sent.
    """
    if not memory:
        return ""

    lines = []

    if memory.objective:
        lines.append(f"OBJECTIVE: {memory.objective}")

    # Last 5 events only
    if memory.important_events:
        lines.append("RECENT EVENTS:")
        for ev in memory.important_events[-5:]:
            lines.append(f"- {ev}")

    # Max 6 characters
    if memory.characters:
        lines.append("CHARACTERS:")
        for ch in memory.characters[:6]:
            lines.append(
                f"- {ch.name} ({ch.role}, {ch.relationship_score:+d})"
            )

    # Last 3 locations
    if memory.locations_visited:
        lines.append(
            "LOCATIONS: " +
            ", ".join(memory.locations_visited[-3:])
        )

    # Last 5 secrets
    if memory.secrets_discovered:
        lines.append("KNOWN SECRETS:")
        for s in memory.secrets_discovered[-5:]:
            lines.append(f"- {s}")

    # Last 5 inventory items
    if memory.inventory:
        lines.append(
            "INVENTORY: " +
            ", ".join(memory.inventory[-5:])
        )

    return "\n".join(lines)


def _merge_memory(existing: StoryMemory, update: MemoryUpdateOutput) -> StoryMemory:
    """
    Merge the extracted MemoryUpdateOutput into the existing StoryMemory.
    Returns a new StoryMemory instance — does not mutate the input.

    Merge rules:
    - objective: take update's value if non-empty, otherwise keep existing
    - events: append new_events; prune to the 12 most recent
    - characters: upsert by name (case-insensitive) — new ones appended,
                  updated_characters overwrite the matching entry
    - locations: union, preserving insertion order
    - secrets: append, dedup by exact text
    - inventory: add gained items, remove lost items (case-insensitive match)
    """
    # Objective
    objective = update.objective.strip() or existing.objective

    # Events — append and cap at 12
    events = list(existing.important_events) + list(update.new_events)
    events = events[-12:]

    def _clamp_relationship_score(score: int) -> int:
        return max(-5, min(5, score))

    # Characters — upsert by name
    char_map: Dict[str, CharacterMemory] = {
        ch.name.lower(): CharacterMemory(
            name=ch.name,
            role=ch.role,
            relationship_score=_clamp_relationship_score(ch.relationship_score),
            notes=ch.notes,
        )
        for ch in existing.characters
    }
    for ch in update.new_characters:
        if ch.name.lower() not in char_map:
            char_map[ch.name.lower()] = CharacterMemory(
                name=ch.name,
                role=ch.role,
                relationship_score=_clamp_relationship_score(ch.relationship_score),
                notes=ch.notes,
            )
    for ch in update.updated_characters:
        char_map[ch.name.lower()] = CharacterMemory(
            name=ch.name,
            role=ch.role,
            relationship_score=_clamp_relationship_score(ch.relationship_score),
            notes=ch.notes,
        )
    characters = list(char_map.values())

    # Locations — ordered union
    seen_locs: set = set(loc.lower() for loc in existing.locations_visited)
    locations = list(existing.locations_visited)
    for loc in update.new_locations:
        if loc.lower() not in seen_locs:
            locations.append(loc)
            seen_locs.add(loc.lower())

    # Secrets — append, deduplicate by exact text
    seen_secrets: set = set(existing.secrets_discovered)
    secrets = list(existing.secrets_discovered)
    for s in update.new_secrets:
        if s not in seen_secrets:
            secrets.append(s)
            seen_secrets.add(s)

    # Inventory — add gained, remove lost
    inv = list(existing.inventory)
    seen_inv = {item.lower() for item in inv}
    for item in update.inventory_gained:
        if item.lower() not in seen_inv:
            inv.append(item)
            seen_inv.add(item.lower())
    for item in update.inventory_lost:
        inv = [i for i in inv if i.lower() != item.lower()]

    return StoryMemory(
        objective=objective,
        important_events=events,
        characters=characters,
        locations_visited=locations,
        secrets_discovered=secrets,
        inventory=inv,
    )


def _memory_to_prompt_str(memory: StoryMemory) -> str:
    """Serialise existing memory for the memory-extraction prompt (compact JSON-like)."""
    parts: List[str] = []

    if memory.objective:
        parts.append(f"Objective: {memory.objective}")
    if memory.important_events:
        parts.append("Events: " + " | ".join(memory.important_events))
    if memory.characters:
        ch_strs = [
            f"{ch.name} ({ch.role}, relationship {ch.relationship_score:+d}): {ch.notes}"
            for ch in memory.characters
        ]
        parts.append("Characters: " + " | ".join(ch_strs))
    if memory.locations_visited:
        parts.append("Locations: " + ", ".join(memory.locations_visited))
    if memory.secrets_discovered:
        parts.append("Secrets: " + " | ".join(memory.secrets_discovered))
    if memory.inventory:
        parts.append("Inventory: " + ", ".join(memory.inventory))

    return "\n".join(parts) if parts else "(empty — this is the first scene)"


def _history_to_story_text(history: List[HistoryTurn]) -> str:
    """Render the chosen-turn history into a readable chronological transcript."""
    if not history:
        return "(no prior turns)"
    return "\n\n".join(
        f"Turn {i + 1}:\nScene: {h.scene}\nPlayer chose: {h.choiceMade}"
        for i, h in enumerate(history)
    )


# ===========================================================================
# SECTION 4 — LEGACY HELPERS  (unchanged from previous session)
# ===========================================================================

def _extract_proper_nouns(text: str) -> List[str]:
    """Return a deduplicated list of Title-Case words that look like names/places."""
    candidates = re.findall(r'(?<![.\n])\b([A-Z][a-z]{1,}(?:\s+[A-Z][a-z]{1,})*)\b', text)
    stopwords = {
        "The", "A", "An", "In", "On", "At", "To", "For", "Of", "And", "But",
        "Or", "With", "From", "Into", "Through", "Above", "Below", "Over",
        "Under", "Between", "Among", "After", "Before", "You", "Your",
        "This", "That", "These", "Those", "There", "Their", "It", "He",
        "She", "They", "We", "I", "My", "His", "Her", "Its", "Our",
        "Then", "Now", "When", "Where", "Which", "Who", "What", "How",
        "Turn", "Scene", "Player", "Story", "Loom", "Genre", "Tone",
    }
    seen: set = set()
    result = []
    for c in candidates:
        if c not in stopwords and c not in seen and len(c) > 2:
            seen.add(c)
            result.append(c)
    return result


def _build_established_facts(history: List[HistoryTurn], protagonist: str) -> str:
    if not history:
        return ""

    all_text = " ".join(h.scene for h in history)
    nouns = _extract_proper_nouns(all_text)
    nouns = [n for n in nouns if protagonist.lower() not in n.lower()]

    facts_lines = []
    if nouns:
        recent_nouns = nouns[-10:] if len(nouns) > 10 else nouns
        facts_lines.append("Named entities established in the story: " + ", ".join(recent_nouns))

    choices_made = [h.choiceMade for h in history if h.choiceMade]
    if choices_made:
        facts_lines.append("Choices made (each is a canonical story event):")
        for i, c in enumerate(choices_made, 1):
            facts_lines.append(f"  {i}. {c}")

    if not facts_lines:
        return ""

    return "ESTABLISHED CANON (treat as absolute truth — never contradict):\n" + "\n".join(facts_lines)


def _build_repetition_guard(history: List[HistoryTurn]) -> str:
    """Extract opening phrases of past scenes so the model avoids reusing them."""
    if not history:
        return "(none yet — this is the opening scene)"

    openers = []
    for h in history:
        first_sentence = re.split(r'[.!?]', h.scene.strip())[0].strip()
        if first_sentence:
            openers.append(f'"{first_sentence[:80]}…"')

    lines = []
    if openers:
        lines.append("Scene opening phrases already used (do not start similarly):")
        lines.extend(f"  • {o}" for o in openers[-5:])

    return "\n".join(lines) if lines else "(none yet)"


def _build_choice_wording_guard(history: List[HistoryTurn]) -> str:
    """
    Extract the opening verb and full text of every choice made in the last
    three turns so the model avoids repeating verbs or near-duplicate phrasing
    in the three new choices it must write.

    The guard operates on `choiceMade` (the branch the player actually picked)
    rather than all three offered choices — we know only the chosen branch from
    the HistoryTurn schema. This is still sufficient to prevent the most common
    repetition pattern: the model re-offering a variant of the chosen path.
    """
    if not history:
        return "(none yet — first turn, all verbs and phrasings are available)"

    # Look back at most 3 turns — beyond that, repetition is usually fine
    recent = history[-3:]

    seen_verbs: set = set()
    verb_list: List[str] = []
    full_choices: List[str] = []

    for h in recent:
        text = (h.choiceMade or "").strip()
        if not text:
            continue
        # Opening verb = first alphabetic token, lowercased
        first_word = re.split(r'\W+', text)[0].lower()
        if first_word and first_word not in seen_verbs:
            verb_list.append(first_word)
            seen_verbs.add(first_word)
        full_choices.append(f'"{text[:100]}"')

    lines: List[str] = []
    if verb_list:
        lines.append(
            "Opening verbs already used in recent choices — do NOT start "
            "any of the 3 new choices with these verbs:"
        )
        lines.append("  " + ", ".join(verb_list))
    if full_choices:
        lines.append(
            "Recent choice wordings — do NOT repeat or closely paraphrase these:"
        )
        lines.extend(f"  • {c}" for c in full_choices)

    return "\n".join(lines) if lines else "(none yet)"


def _build_arc_guidance(turn_number: int, target_length: int) -> str:
    progress = turn_number / target_length

    if turn_number == 1:
        return (
            "ARC STAGE: Opening — establish the world, the protagonist's situation, "
            "and the central tension or mystery. Drop the reader into an intriguing moment."
        )
    elif progress <= 0.35:
        return (
            "ARC STAGE: Rising Action — complications are escalating. Introduce a new "
            "obstacle, ally, or revelation that raises the stakes. The protagonist is "
            "being pushed toward a point of no return."
        )
    elif progress <= 0.60:
        return (
            "ARC STAGE: Midpoint Confrontation — the protagonist faces the heart of the "
            "conflict directly. This is the most intense or revealing moment so far. "
            "Something fundamental should shift: a belief, a relationship, or a plan."
        )
    elif progress <= 0.80:
        return (
            "ARC STAGE: Dark Night / Reversal — a setback, betrayal, or revelation that "
            "makes success seem impossible. The emotional or physical stakes are at their "
            "peak. The protagonist must find a new resolve or resource."
        )
    else:
        return (
            "ARC STAGE: Climax and Resolution approach — converge all story threads. "
            "Every unresolved tension from earlier in the story must find its answer. "
            "Move decisively toward the ending."
        )


def _build_inventory_guidance(memory: StoryMemory, turn_number: int, target_length: int) -> str:
    """
    Give the scene writer focused, turn-specific guidance for item discovery,
    persistence, consumption, and inventory-based choice unlocking.
    """
    inventory = list(memory.inventory)
    turns_remaining = max(target_length - turn_number, 0)

    if not inventory:
        if turn_number <= max(2, target_length // 3):
            return (
                "The protagonist is carrying no tracked items yet. If the scene naturally "
                "supports it, introduce at most ONE portable, story-relevant item that could "
                "matter later. Make the acquisition explicit inside the scene text."
            )
        return (
            "The protagonist currently has no tracked items. Do not force an item drop, but if "
            "this scene naturally presents a tool, clue, token, or object with future narrative "
            "value, you may let the protagonist acquire exactly one."
        )

    inventory_list = ", ".join(inventory)
    if turns_remaining <= 2:
        return (
            f"Current inventory: {inventory_list}. These items should actively matter now. "
            "If any item can help resolve the central conflict, let at least one choice "
            "explicitly use, risk, trade, or sacrifice it."
        )

    return (
        f"Current inventory: {inventory_list}. Treat each item as live story state. "
        "When relevant, let at least one choice be unlocked or meaningfully altered by a carried "
        "item. If an item is consumed or lost, make that consequence explicit in the scene."
    )


# ===========================================================================
# SECTION 5 — ROUTES
# ===========================================================================

@app.get("/api/health")
async def health_check():
    """Liveness probe — returns provider and model info."""
    return {
        "status": "ok",
        "model": AI_MODEL,
        "provider": AI_BASE_URL.split("/")[2] if AI_BASE_URL else "unknown",
        "api_key_set": bool(AI_API_KEY),
    }


@app.post("/api/generate-scene", response_model=SceneOutput)
async def generate_scene(req: GenerateRequest):
    turn_number    = len(req.history) + 1
    target_length  = req.setup.targetLength

    # Start from incoming memory (or empty if client hasn't sent one yet)
    current_memory = req.memory or StoryMemory()

    # ── History block ──────────────────────────────────────────────────────
    if req.history:
        recent_history = req.history[-2:]  # Keep only the last 2 turns

        history_text = "\n\n".join(
            f"[Turn {len(req.history)-len(recent_history)+i+1}]\n"
            f"Scene: {h.scene[:450]}\n"
            f"Player chose: {h.choiceMade}"
            for i, h in enumerate(recent_history)
        )
    else:
        history_text = "(Opening scene)"

    # ── Last-choice consequence block ──────────────────────────────────────
    if req.lastChoice:
        last_choice_block = (
            f'"{req.lastChoice}"\n'
            "This choice is a concrete story event. Its consequences — emotional, "
            "physical, relational — must be clearly visible at the start of the new scene. "
            "Do not gloss over it."
        )
    else:
        last_choice_block = "(Opening scene — no prior choice.)"

    # ── Turn instruction ───────────────────────────────────────────────────
    turn_instruction = (
        f"Write turn {turn_number} of {target_length}. "
        "Produce the next scene and exactly 3 choices following the A/B/C slot contract:\n"
        "  choices[0] CHOICE A — SAFE PATH (cautious/diplomatic, lower risk, slower progress)\n"
        "  choices[1] CHOICE B — BALANCED PATH (direct engagement, moderate risk and reward)\n"
        "  choices[2] CHOICE C — RISKY PATH (bold/unconventional, high reward if it works, "
        "real cost if it fails)\n"
        "Each choice must open a story branch that would produce a recognisably different next scene. "
        "Reminder: write each choice as a full, specific, in-world action sentence — never output "
        "the bare words 'Safe', 'Balanced', or 'Risky' as the choice text itself."
    )

    # ── Cast block — seed memory with cast entries on turn 1 ───────────────
    # Send the full Character Bible only for the first 2 turns
    if turn_number <= 2:
        cast_block = _render_cast_block(req.cast)
    else:
        cast_block = ""
    if turn_number == 1 and req.cast:
        # Pre-populate memory with the generated cast so the memory engine
        # tracks all characters from scene 1 onward without waiting for the
        # AI to mention them organically.
        cast_chars = _cast_to_memory_characters(req.cast)
        existing_names = {ch.name.lower() for ch in current_memory.characters}
        for cc in cast_chars:
            if cc.name.lower() not in existing_names:
                current_memory.characters.append(cc)

    # ── Support blocks ─────────────────────────────────────────────────────
    # Only send established facts during the first 3 turns
    if turn_number <= 3:
        established_facts = _build_established_facts(
    req.history,
req.setup.protagonist
        )
    else:
        established_facts = ""
    repetition_guard     = _build_repetition_guard(req.history[-2:])
    choice_wording_guard = _build_choice_wording_guard(req.history[-2:])
    arc_guidance         = _build_arc_guidance(turn_number, target_length)
    memory_block         = _render_memory_block(current_memory)
    inventory_guidance   = _build_inventory_guidance(current_memory, turn_number, target_length)

    # ── Pacing guidance ────────────────────────────────────────────────────
    turns_remaining = target_length - turn_number
    if turn_number >= target_length:
        pacing_guidance = (
            f"FINAL TURN RULE (turn {turn_number} of {target_length}): "
            "You MUST set isEnding to true. Write the most satisfying, emotionally "
            "resonant conclusion you can. Resolve every open tension. "
            "The protagonist's arc must feel complete. "
            "Do not leave any named character's fate ambiguous. "
            "Choices are still required by the schema — write three that are thematically "
            "appropriate even though the story ends here (e.g. reflective epilogue options)."
        )
    elif turns_remaining == 1:
        pacing_guidance = (
            f"PACING — PENULTIMATE TURN (turn {turn_number} of {target_length}): "
            "The next scene will be the last. Begin the convergence now: bring the "
            "protagonist face-to-face with the story's central conflict. "
            "The three choices you offer must each be a plausible final-act action. "
            "Do NOT set isEnding to true yet."
        )
    elif turns_remaining == 2:
        pacing_guidance = (
            f"PACING — APPROACHING CLIMAX (turn {turn_number} of {target_length}, "
            f"{turns_remaining} turns remaining): Raise the stakes sharply. "
            "Eliminate distractions and secondary plotlines. "
            "Set isEnding to false."
        )
    else:
        pacing_guidance = (
            f"PACING — MID-STORY (turn {turn_number} of {target_length}, "
            f"{turns_remaining} turns remaining): Keep the narrative developing. "
            "DO NOT end the story — set isEnding to false. "
            "Honour the full length the reader requested."
        )

    # ── Step 1: Generate the scene ─────────────────────────────────────────
    try:
        scene_model_result: SceneModelOutput = await scene_chain.ainvoke(
            {
                "genre": req.setup.genre,
                "tone": req.setup.tone,
                "protagonist": req.setup.protagonist,
                "history_text": history_text,
                "last_choice_block": last_choice_block,
                "cast_block": cast_block,
                "established_facts": established_facts,
                "memory_block": memory_block,
                "inventory_guidance": inventory_guidance,
                "repetition_guard": repetition_guard,
                "arc_guidance": arc_guidance,
                "turn_instruction": turn_instruction,
                "choice_wording_guard": choice_wording_guard,
                "pacing_guidance": pacing_guidance,
                "format_instructions": scene_parser.get_format_instructions(),
            }
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Scene generation failed: {exc}"
        ) from exc

    # Build the full SceneOutput (memory attached below, once it's computed)
    scene_result = SceneOutput(
        scene=scene_model_result.scene,
        image_prompt=scene_model_result.image_prompt,
        choices=scene_model_result.choices,
        mood=scene_model_result.mood,
        isEnding=scene_model_result.isEnding,
        memory=None,
    )

    # Hard safety: never allow isEnding before the final turn
    if scene_result.isEnding and turn_number < target_length:
        scene_result.isEnding = False

    # Hard safety: NEVER allow the story to run past the requested length,
    # even if the model ignored the pacing instructions and didn't set
    # isEnding itself. This is a genuine server-side stop, not just a prompt
    # request, so it works regardless of which model is configured.
    if turn_number >= target_length:
        scene_result.isEnding = True

    # ── Step 2: Extract and merge memory updates ───────────────────────────
    try:
        memory_update: MemoryUpdateOutput = await memory_chain.ainvoke(
            {
                "genre":             req.setup.genre,
                "protagonist":       req.setup.protagonist,
                "existing_memory":   _memory_to_prompt_str(current_memory),
                "last_choice":       req.lastChoice or "(opening scene)",
                "new_scene":         scene_result.scene,
                "format_instructions": memory_parser.get_format_instructions(),
            }
        )
        updated_memory = _merge_memory(current_memory, memory_update)
    except Exception:  # noqa: BLE001
        # Memory extraction is non-fatal — return scene with unmodified memory
        updated_memory = current_memory

    # Attach updated memory to the scene response
    scene_result.memory = updated_memory
    return scene_result


# ---------------------------------------------------------------------------
# /api/update-memory
#   Explicit memory sync endpoint.
#   Lets the client submit a completed scene + choice and receive only the
#   updated memory, without generating a new scene. Useful for re-syncing
#   after a client reload or when replaying history.
# ---------------------------------------------------------------------------

class UpdateMemoryRequest(BaseModel):
    setup: StorySetup
    memory: StoryMemory
    scene: str
    choiceMade: str = ""


class UpdateMemoryResponse(BaseModel):
    memory: StoryMemory


@app.post("/api/update-memory", response_model=UpdateMemoryResponse)
async def update_memory(req: UpdateMemoryRequest):
    """
    Re-extract and merge memory from a single scene without generating new content.
    Useful for client-side memory re-sync after a page reload.
    """
    try:
        memory_update: MemoryUpdateOutput = await memory_chain.ainvoke(
            {
                "genre":             req.setup.genre,
                "protagonist":       req.setup.protagonist,
                "existing_memory":   _memory_to_prompt_str(req.memory),
                "last_choice":       req.choiceMade or "(no choice)",
                "new_scene":         req.scene,
                "format_instructions": memory_parser.get_format_instructions(),
            }
        )
        return UpdateMemoryResponse(memory=_merge_memory(req.memory, memory_update))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Memory re-sync failed: {exc}") from exc


# ---------------------------------------------------------------------------
# /api/generate-cast
#   Called once by the client before scene 1.
#   Returns a fully-realised StoryCast (protagonist, villain, 2-3 supporting).
#   The client stores this and forwards it as req.cast on every
#   /api/generate-scene call so the character bible is injected every turn.
# ---------------------------------------------------------------------------

class CastRequest(BaseModel):
    setup: StorySetup


@app.post("/api/generate-cast", response_model=StoryCast)
async def generate_cast(req: CastRequest):
    """
    Generate the full story cast before scene 1.
    The protagonist_profile.name will exactly match req.setup.protagonist.
    """
    try:
        result: StoryCast = await cast_chain.ainvoke(
            {
                "genre":               req.setup.genre,
                "tone":                req.setup.tone,
                "protagonist":         req.setup.protagonist,
                "format_instructions": cast_parser.get_format_instructions(),
            }
        )
        # Enforce the protagonist name — model may have drifted
        if result.protagonist_profile.name.lower() != req.setup.protagonist.lower():
            result.protagonist_profile.name = req.setup.protagonist
        return result
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Cast generation failed: {exc}") from exc


# ---------------------------------------------------------------------------
# /api/generate-title  (unchanged — backward compatible)
# ---------------------------------------------------------------------------

class TitleOutput(BaseModel):
    title: str = Field(description="A 3-6 word evocative title, title case, no punctuation")


@app.post("/api/generate-title", response_model=TitleOutput)
async def generate_title(req: TitleRequest):
    """Generate a short 3-6 word title for the completed story."""
    history_text = _history_to_story_text(req.history)
    full_story = (
        f"{history_text}\n\nFinal scene: {req.finalScene}" if history_text else req.finalScene
    )

    messages = [
        SystemMessage(
            content=(
                "You are a creative writing assistant. Your only task is to produce a "
                "short, evocative title for the story you are given. "
                "Rules: 3 to 6 words, title case, no quotation marks, no punctuation at the end, "
                "no explanation — just the title on a single line."
            )
        ),
        HumanMessage(
            content=(
                f"Genre: {req.setup.genre}\n"
                f"Tone: {req.setup.tone}\n"
                f"Protagonist: {req.setup.protagonist}\n\n"
                f"STORY:\n{full_story}\n\n"
                "Give me a 3-6 word title for this story."
            )
        ),
    ]

    try:
        response = await model.ainvoke(messages)
        title = response.content.strip().strip('"').strip("'")
        return TitleOutput(title=title)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Title generation failed: {exc}") from exc


@app.post("/api/generate-analytics", response_model=StoryAnalyticsOutput)
async def generate_analytics(req: AnalyticsRequest):
    """Generate an AI analytics dashboard for a completed Loom story."""
    history_text = _history_to_story_text(req.history)
    memory_block = _render_memory_block(req.memory or StoryMemory()) or "(no tracked memory available)"
    cast_block = _render_cast_block(req.cast) or "(no cast available)"

    try:
        return await analytics_chain.ainvoke(
            {
                "genre": req.setup.genre,
                "tone": req.setup.tone,
                "protagonist": req.setup.protagonist,
                "cast_block": cast_block,
                "memory_block": memory_block,
                "history_text": history_text,
                "final_scene": req.finalScene,
                "format_instructions": analytics_parser.get_format_instructions(),
            }
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Analytics generation failed: {exc}") from exc


# Serve the frontend (public/index.html and any static assets)
app.mount("/", StaticFiles(directory="public", html=True), name="static")