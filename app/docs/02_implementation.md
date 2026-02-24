# Implementation with Gemini 3 Pro

## Core

The core modules include:

1. **Memory Manager**: Handles the storage, retrieval, and compression (summarization) of the transcript.
2. **Orchestrator** (The Decision Maker): A lightweight LLM call or logic block that decides who speaks next based on the context and personality traits (e.g., “Aggressiveness” score).
3. **Simulation Engine** ( The Director): The main loop. It tracks the current Stage (Intro, Round 1, Free Flow, Conclusion) and calls the Orchestrator.

### `core/memory.py`

This is a robust Python implementation of the `MemoryStore`. It uses `tiktoken` for accurate token counting and implements a "Sliding Window + Summary" approach to handle long conversations while preserving immediate context.

```python
import json
import time
import tiktoken
from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field

# --- Data Models ---

class Message(BaseModel):
    """Represents a single atomic dialogue turn."""
    id: int
    timestamp: float
    role: str          # "system", "user", or specific agent name like "Moderator"
    sender_name: str   # The display name of the agent
    content: str
    is_summary: bool = False

class HistorySnapshot(BaseModel):
    """Used for version control of the conversation."""
    timestamp: float
    summary_state: str
    buffer_state: List[Dict[str, Any]]

# --- Memory Store Class ---

class MemoryStore:
    def __init__(self, 
                 tokenizer_model: str = "gpt-4", 
                 max_context_tokens: int = 4000, 
                 summary_threshold: int = 3000):
        """
        Args:
            tokenizer_model: The model name for tiktoken (e.g., 'gpt-4', 'gpt-3.5-turbo').
            max_context_tokens: The safety limit for the context window sent to LLM.
            summary_threshold: Token count that triggers a summarization event.
        """
        # 1. Full Audit Log (Never deleted, used for final transcript)
        self.full_history: List[Message] = []  
        
        # 2. Active Context (Mutable)
        self.buffer: List[Message] = []        # Recent messages (Short-term memory)
        self.running_summary: str = ""         # Compressed past (Long-term memory)
        
        # 3. Settings
        self.max_context_tokens = max_context_tokens
        self.summary_threshold = summary_threshold
        
        # 4. Tokenizer Setup
        try:
            self.encoder = tiktoken.encoding_for_model(tokenizer_model)
        except KeyError:
            # Fallback for generic usage
            self.encoder = tiktoken.get_encoding("cl100k_base")

        self._message_counter = 0
        self.snapshots: List[HistorySnapshot] = []

    def _count_tokens(self, text: str) -> int:
        """Accurate token counting using tiktoken."""
        return len(self.encoder.encode(text))

    def add_message(self, sender: str, content: str, role: str = "user") -> Message:
        """
        Adds a message to both the permanent history and the active buffer.
        Returns the created Message object.
        """
        msg = Message(
            id=self._message_counter,
            timestamp=time.time(),
            role=role,
            sender_name=sender,
            content=content
        )
        self._message_counter += 1

        self.full_history.append(msg)
        self.buffer.append(msg)
        return msg

    def get_current_context_token_count(self) -> int:
        """
        Calculates tokens for the current 'view' (Summary + Buffer).
        Adds a small overhead buffer for message formatting.
        """
        summary_tokens = self._count_tokens(self.running_summary)
        # Estimate: content tokens + 4 tokens overhead per message for formatting
        buffer_tokens = sum(self._count_tokens(m.content) + 4 for m in self.buffer) 
        return summary_tokens + buffer_tokens

    def needs_summarization(self) -> bool:
        """Checks if the active context size exceeds the configured threshold."""
        return self.get_current_context_token_count() > self.summary_threshold

    def get_messages_to_summarize(self, keep_recent: int = 5) -> str:
        """
        Selects older messages from the buffer to be compacted.
        Crucially, it LEAVES the most recent 'keep_recent' messages alone
        so agents don't lose immediate context.
        
        Returns: A single string of text to send to the Summarizer LLM.
        """
        if len(self.buffer) <= keep_recent:
            return ""
        
        # Slice the messages that are dropping off the buffer
        to_summarize = self.buffer[:-keep_recent]
        
        # Format them for the LLM to read
        text_block = "\n".join([f"{m.sender_name}: {m.content}" for m in to_summarize])
        return text_block

    def apply_summary(self, new_summary_segment: str, keep_recent: int = 5):
        """
        Updates the running summary and physically removes old messages from the buffer.
        
        Args:
            new_summary_segment: The output from the Summarizer LLM.
            keep_recent: Must match the value used in get_messages_to_summarize.
        """
        timestamp = time.strftime("%H:%M:%S", time.localtime())
        
        # Append new summary data to the running narrative
        if self.running_summary:
            self.running_summary += f"\n[Update {timestamp}]: {new_summary_segment}"
        else:
            self.running_summary = f"[Conversation Start]: {new_summary_segment}"

        # Prune the buffer
        if len(self.buffer) > keep_recent:
            self.buffer = self.buffer[-keep_recent:]
            
        print(f"DEBUG: Memory compacted. Buffer reduced to last {len(self.buffer)} messages.")

    def get_context_for_llm(self) -> str:
        """
        Constructs the final prompt string to send to the Agent LLMs.
        Structure: [Long-term Summary] + [Separator] + [Short-term Buffer]
        """
        context_parts = []
        
        # 1. Long Term Memory
        if self.running_summary:
            context_parts.append(f"--- PREVIOUS CONVERSATION SUMMARY ---\n{self.running_summary}\n")
        
        # 2. Short Term Memory
        context_parts.append("--- CURRENT TRANSCRIPT ---")
        for msg in self.buffer:
            context_parts.append(f"{msg.sender_name}: {msg.content}")
            
        return "\n".join(context_parts)

    def create_snapshot(self):
        """
        Saves the current state (Requirement #4).
        Useful if you want to branch the conversation or retry a turn.
        """
        snapshot = HistorySnapshot(
            timestamp=time.time(),
            summary_state=self.running_summary,
            buffer_state=[m.dict() for m in self.buffer]
        )
        self.snapshots.append(snapshot)
        return len(self.snapshots) - 1

    def restore_snapshot(self, snapshot_index: int):
        """Restores memory to a previous state."""
        if 0 <= snapshot_index < len(self.snapshots):
            snap = self.snapshots[snapshot_index]
            self.running_summary = snap.summary_state
            # Reconstruct Message objects from dicts
            self.buffer = [Message(**m) for m in snap.buffer_state]
            # Note: We do NOT revert full_history, as that is the audit log.

    def save_to_disk(self, filepath: str, topic: str):
        """Exports the full history to JSON."""
        data = {
            "meta": {"topic": topic, "timestamp": time.time()},
            "final_summary": self.running_summary,
            "full_transcript": [m.dict() for m in self.full_history],
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, default=str)

```

### How to use this component

This class is designed to be the "Database" for your simulation loop. Here is how it integrates into the logic flow:

1. **Initialize:** Create one instance of `MemoryStore` at the start of the app.
2. **Every Turn:** Call `memory.add_message(agent_name, text)`.
3. **Check Limits:** Immediately after adding, check `if memory.needs_summarization()`.
4. **Summarize (If needed):**
* Call `text_chunk = memory.get_messages_to_summarize()`.
* Send `text_chunk` to a helper LLM (e.g., GPT-3.5-turbo) with the prompt: *"Summarize these dialogue turns into 2 sentences."*
* Call `memory.apply_summary(llm_response)`.


5. **Next Prompt:** When asking the next agent to speak, use `memory.get_context_for_llm()` as their input.

---
### `core/orchestrator.py`

This component acts as the "Director" of the simulation. It decides **who** speaks next and **how** (e.g., a polite reply vs. a rude interruption).

To achieve the "interruption" requirement without chaos, we use a **Weighted Bidding System** powered by a lightweight LLM call.

```python
from enum import Enum
from typing import List, Dict, Optional
from pydantic import BaseModel
import random
import json

# --- Data Models ---

class ConversationState(Enum):
    """Tracks the macro-state of the simulation."""
    INITIALIZING = "init"
    MODERATOR_INTRO = "intro"
    ROUND_ROBIN = "round_robin"  # Structured turns
    FREE_FLOW = "free_flow"      # Chaotic/Interruption phase
    CONCLUDING = "concluding"    # Moderator wrap-up
    FINISHED = "finished"

class TurnType(Enum):
    """The 'flavor' of the next turn."""
    NORMAL = "normal"
    INTERRUPTION = "interruption"
    MODERATOR_INTERVENTION = "intervention"

class NextSpeakerDecision(BaseModel):
    """Structured output from the Director LLM."""
    speaker_name: str
    rationale: str
    turn_type: TurnType
    confidence_score: float  # 0.0 to 1.0

# --- Interfaces ---

class AgentProfile(BaseModel):
    """Minimal data needed for the Orchestrator to decide."""
    name: str
    role: str
    aggressiveness: float  # 0.0 (Passive) to 1.0 (Hostile/Dominant)
    verbosity: float       # 0.0 (Terse) to 1.0 (Verbose)
    id: str

# --- The Orchestrator ---

class Orchestrator:
    def __init__(self, llm_client, model_name: str = "gpt-3.5-turbo"):
        """
        Args:
            llm_client: Wrapper for your LLM provider (e.g., OpenAI/LangChain).
            model_name: Using a faster/cheaper model is recommended here 
                        since this runs every turn.
        """
        self.client = llm_client
        self.model = model_name
        
        # State Tracking
        self.current_state = ConversationState.INITIALIZING
        self.round_robin_index = 0
        self.turns_count = 0
        self.last_speaker_name = None

    def determine_next_speaker(self, 
                             agents: List[AgentProfile], 
                             context_summary: str, 
                             recent_history: List[str]) -> NextSpeakerDecision:
        """
        The main brain function. logic changes based on self.current_state.
        """
        
        # 1. Structured Phase: Round Robin
        if self.current_state == ConversationState.ROUND_ROBIN:
            return self._handle_round_robin(agents)

        # 2. Structured Phase: Moderator Control
        if self.current_state in [ConversationState.MODERATOR_INTRO, ConversationState.CONCLUDING]:
            # Always pick the moderator (assuming first agent is mod, or find by role)
            moderator = next(a for a in agents if a.role == "Moderator")
            return NextSpeakerDecision(
                speaker_name=moderator.name,
                rationale="Protocol dictates moderator speaks now.",
                turn_type=TurnType.NORMAL,
                confidence_score=1.0
            )

        # 3. Chaotic Phase: Free Flow (The Interruption Logic)
        if self.current_state == ConversationState.FREE_FLOW:
            return self._handle_free_flow(agents, context_summary, recent_history)

        return None

    def _handle_round_robin(self, agents: List[AgentProfile]) -> NextSpeakerDecision:
        """Cycles through agents 0..N strictly."""
        # specific logic to skip moderator if needed
        participants = [a for a in agents if a.role != "Moderator"]
        
        if self.round_robin_index >= len(participants):
            # End of round robin, switch state externally or reset
            self.round_robin_index = 0 
            
        selected = participants[self.round_robin_index]
        self.round_robin_index += 1
        
        return NextSpeakerDecision(
            speaker_name=selected.name,
            rationale="Structured round-robin turn.",
            turn_type=TurnType.NORMAL,
            confidence_score=1.0
        )

    def _handle_free_flow(self, 
                        agents: List[AgentProfile], 
                        context: str, 
                        history: List[str]) -> NextSpeakerDecision:
        """
        Uses an LLM call to decide who 'wins' the floor based on personality.
        """
        # A. Filter Candidates: Don't let the same person speak twice in a row 
        # unless they are extremely aggressive (interrupting themselves/ranting).
        candidates = [a for a in agents if a.name != self.last_speaker_name]
        
        # B. Construct the 'Director Prompt'
        system_prompt = (
            "You are the Director of a conversation simulation. "
            "Analyze the transcript and participant profiles. "
            "Decide who speaks next. "
            "High 'aggressiveness' increases chance of interruption. "
            "Return JSON only."
        )
        
        user_prompt = f"""
        Topic Context: {context[-200:]} ...
        Recent History: {history[-3:]}
        
        Candidates:
        {json.dumps([a.dict() for a in candidates], indent=2)}
        
        Task: Select the most natural next speaker. 
        If 'aggressiveness' is high and the last message was controversial, trigger an INTERRUPTION.
        """

        # C. Call LLM (Pseudo-code for the API call)
        # response = self.client.chat.completions.create(...)
        # For demonstration, we simulate the logic:
        
        decision = self._simulate_llm_decision(candidates, history)
        return decision

    def _simulate_llm_decision(self, candidates, history) -> NextSpeakerDecision:
        """
        (Placeholder for actual LLM call)
        Calculates a probabilistic score to pick a winner.
        """
        highest_score = -1
        winner = candidates[0]
        turn_type = TurnType.NORMAL
        
        for agent in candidates:
            # Base score
            score = random.random() * 0.5
            
            # Personality Modifiers
            if agent.aggressiveness > 0.7:
                score += 0.3 # Bonus for aggressive agents
            if agent.role == "Moderator":
                score -= 0.2 # Moderator stays back in free flow usually
            
            if score > highest_score:
                highest_score = score
                winner = agent
        
        # Determine if it's an interruption
        if winner.aggressiveness > 0.8 and highest_score > 0.7:
            turn_type = TurnType.INTERRUPTION
            
        return NextSpeakerDecision(
            speaker_name=winner.name,
            rationale=f"Selected based on heuristic score {highest_score:.2f}",
            turn_type=turn_type,
            confidence_score=highest_score
        )

```

### Key Logic Explanation

1. **State Machine:** The `ConversationState` enum allows you to enforce the flow (Intro -> Round Robin -> Free Flow -> End).
2. **Round Robin:** This is deterministic. It iterates through the list index to ensure everyone gets an opening statement.
3. **Free Flow (The "Director"):**
* Ideally, you call an LLM (like `gpt-3.5-turbo` or `gpt-4o-mini`) here.
* **The Prompt is Key:** You feed the LLM the `aggressiveness` scores.
* **The Output:** The LLM returns *who* speaks and *why*.
* *Fallback:* If the LLM fails or for lower latency, I included the `_simulate_llm_decision` method which uses weighted random choice based on the stats.



### Integration Step

In your main loop (`engine.py`), you will do this:

```python
# In engine.py
decision = orchestrator.determine_next_speaker(...)

if decision.turn_type == TurnType.INTERRUPTION:
    # Append a system instruction to the prompt
    system_instruction = f"SYSTEM: You are interrupting {last_speaker} abruptly!"
else:
    system_instruction = "SYSTEM: Reply naturally."
    
current_agent = get_agent_by_name(decision.speaker_name)
response = current_agent.generate(context, system_instruction)

```

---
### `core/engine.py`

This is the core execution logic that ties the **Memory**, **Orchestrator**, and **Agents** together.

```python
import time
import logging
from typing import List, Dict, Any, Optional
from enum import Enum
import sys

# Import our components (Assuming they are in the same package for this snippet)
from .memory import MemoryStore
from .orchestrator import Orchestrator, ConversationState, TurnType, AgentProfile

# --- Logger Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Mock Agent Interface (since we haven't built the Agent class yet) ---
class BaseAgent:
    def __init__(self, name: str, role: str, system_prompt: str, model: str):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.model = model
        # Personality metrics
        self.aggressiveness = 0.5 
        self.verbosity = 0.5

    def generate(self, context: str, instruction: str) -> str:
        """
        Mock generation. Replace with actual LLM call.
        """
        # In real impl, this calls OpenAI/Anthropic API
        return f"[{self.name} generated response based on instruction: {instruction}]"

# --- Main Engine ---

class SimulationEngine:
    def __init__(self, config: Dict[str, Any]):
        """
        Args:
            config: The loaded dictionary from config.yaml
        """
        self.config = config
        self.topic = config['conversation']['topic']
        self.max_turns = config['conversation']['max_turns']
        self.current_turn = 0
        
        # 1. Initialize Components
        self.memory = MemoryStore(
            max_context_tokens=4000, 
            summary_threshold=3000
        )
        
        # 2. Initialize Agents
        self.agents: Dict[str, BaseAgent] = {}
        self.agent_profiles: List[AgentProfile] = []
        self._setup_agents()

        # 3. Initialize Orchestrator
        # (Pass a dummy client or real one)
        self.orchestrator = Orchestrator(llm_client=None) 
        
        # 4. State Management
        self.state = ConversationState.INITIALIZING
        self.round_robin_queue = [] # To track who hasn't spoken in round robin

    def _setup_agents(self):
        """Creates agent instances from config."""
        # Moderator
        mod_conf = self.config['moderator']
        mod = BaseAgent(
            name=mod_conf['name'],
            role="Moderator",
            system_prompt=mod_conf['system_prompt'],
            model=mod_conf['model']
        )
        self.agents[mod.name] = mod
        self.agent_profiles.append(AgentProfile(
            name=mod.name, role="Moderator", aggressiveness=0.1, verbosity=0.5, id=mod.name
        ))

        # Participants
        for p_conf in self.config['participants']:
            p = BaseAgent(
                name=p_conf['name'],
                role=p_conf['role'],
                system_prompt=f"You are {p_conf['name']}, a {p_conf['role']}. Personality: {p_conf['personality']['traits']}",
                model=p_conf['model']
            )
            # Set specific personality stats
            p.aggressiveness = p_conf['personality'].get('aggressiveness', 0.5)
            p.verbosity = p_conf['personality'].get('verbosity', 0.5)
            
            self.agents[p.name] = p
            self.agent_profiles.append(AgentProfile(
                name=p.name, 
                role=p.role, 
                aggressiveness=p.aggressiveness, 
                verbosity=p.verbosity, 
                id=p.name
            ))

    def _determine_state(self):
        """Updates the state machine based on turn count."""
        if self.current_turn == 0:
            self.state = ConversationState.MODERATOR_INTRO
        elif self.current_turn == 1:
            # Prepare Round Robin queue (excluding moderator)
            self.state = ConversationState.ROUND_ROBIN
            self.round_robin_queue = [p.name for p in self.agent_profiles if p.role != "Moderator"]
        elif self.state == ConversationState.ROUND_ROBIN:
            if not self.round_robin_queue:
                self.state = ConversationState.FREE_FLOW
        elif self.current_turn >= self.max_turns - 2:
            self.state = ConversationState.CONCLUDING
        elif self.current_turn >= self.max_turns:
            self.state = ConversationState.FINISHED
            
        # Push state to Orchestrator
        self.orchestrator.current_state = self.state

    def step(self) -> Optional[Dict[str, Any]]:
        """
        Executes a single turn of the conversation.
        Returns: Dict with message details or None if finished.
        """
        self._determine_state()
        
        if self.state == ConversationState.FINISHED:
            logger.info("Simulation reached max turns. Stopping.")
            return None

        # --- 1. Decide Speaker ---
        
        # Special logic for Round Robin queue handling within the Engine
        if self.state == ConversationState.ROUND_ROBIN:
            next_speaker_name = self.round_robin_queue.pop(0)
            decision_type = TurnType.NORMAL
            rationale = "Round Robin turn."
        else:
            # Let Orchestrator decide (Intro, Free Flow, Conclusion)
            decision = self.orchestrator.determine_next_speaker(
                agents=self.agent_profiles,
                context_summary=self.memory.running_summary,
                recent_history=[m.content for m in self.memory.buffer[-3:]]
            )
            next_speaker_name = decision.speaker_name
            decision_type = decision.turn_type
            rationale = decision.rationale

        current_agent = self.agents[next_speaker_name]
        logger.info(f"Turn {self.current_turn}: {next_speaker_name} ({self.state.name}) - {rationale}")

        # --- 2. Construct Prompt ---
        
        # Base context from memory
        llm_context = self.memory.get_context_for_llm()
        
        # Specific instructions based on State/TurnType
        instruction = ""
        if self.state == ConversationState.MODERATOR_INTRO:
            instruction = f"Introduce the topic '{self.topic}'. Keep it under 50 words."
        elif self.state == ConversationState.CONCLUDING:
            if current_agent.role == "Moderator":
                instruction = "Summarize the discussion and thank everyone. End the conversation."
            else:
                instruction = "Give your final closing sentence."
        elif decision_type == TurnType.INTERRUPTION:
            instruction = f"You are fiercely interrupting the previous speaker! Disagree with them directly based on your personality."
        else:
            instruction = f"Reply naturally to the conversation. Keep your personality in mind."

        # --- 3. Generate Content ---
        response_text = current_agent.generate(llm_context, instruction)
        
        # --- 4. Update Memory ---
        self.memory.add_message(current_agent.name, response_text, role=current_agent.role)
        self.orchestrator.last_speaker_name = current_agent.name
        self.current_turn += 1

        # --- 5. Maintenance (Summarization) ---
        if self.memory.needs_summarization():
            logger.info("Memory buffer full. Triggering summarization...")
            # Ideally, fetch a 'Summarizer' agent here. For now, pseudo-code:
            text_chunk = self.memory.get_messages_to_summarize()
            # summary = summarizer_agent.generate(text_chunk, "Summarize this")
            summary = "[Summary of older messages]" # Mock
            self.memory.apply_summary(summary)

        return {
            "turn": self.current_turn,
            "speaker": current_agent.name,
            "text": response_text,
            "state": self.state.name,
            "is_interruption": (decision_type == TurnType.INTERRUPTION)
        }

    def run(self):
        """Runs the loop until completion."""
        print(f"--- Starting Simulation: {self.topic} ---")
        while self.state != ConversationState.FINISHED:
            step_data = self.step()
            if step_data:
                # Pretty print output
                prefix = ">>>" if step_data['is_interruption'] else ""
                print(f"\n{prefix} [{step_data['state']}] {step_data['speaker']}: {step_data['text']}")
                time.sleep(1) # Artificial delay for readability
            else:
                break
        
        # Final Save
        self.memory.save_to_disk("conversation_log.json", self.topic)
        print("\n--- Simulation Complete. Log saved. ---")


```

### Key Implementation Details

1. **State Machine Logic (`_determine_state`):** This is the brain of the loop. It ensures the conversation follows the narrative arc defined in your requirements:
* *Intro*  *Round Robin*  *Free Flow (Interruption Zone)*  *Conclusion*.

2. **Round Robin Queue:** I implemented a specific queue `self.round_robin_queue` inside the engine to strictly enforce that every participant speaks once before the chaos begins.
3. **Instruction Injection:** The `step` method dynamically alters the `instruction` string sent to the LLM. If the Orchestrator flags an `INTERRUPTION`, the prompt explicitly tells the LLM to "interrupt fiercely."
4. **Logging:** Included standard Python logging to trace the decision-making process (useful for debugging why a certain agent was picked).


---
## Agents

Here is the implementation of the `Agent` class using `langchain`. This wrapper connects your simulation logic to the actual LLM API (e.g., OpenAI, Anthropic).

I have designed it to be model-agnostic, meaning you can easily switch between `gpt-4`, `gpt-3.5-turbo`, or even local models (via Ollama) if you change the underlying LangChain provider.

### `agents/langchain_agent.py`

```python
import os
from typing import Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

class LangChainAgent:
    def __init__(self, 
                 name: str, 
                 role: str, 
                 system_instructions: str, 
                 model_name: str = "gpt-3.5-turbo",
                 temperature: float = 0.7,
                 verbosity: float = 0.5):
        """
        Args:
            name: The name of the agent (e.g., "Sarah").
            role: The role (e.g., "Digital Artist").
            system_instructions: The core personality/behavior prompt.
            model_name: The specific model to use.
            temperature: Creativity level (0.0 to 1.0).
            verbosity: 0.0 (Concise) to 1.0 (Verbose) - affects token limit instructions.
        """
        self.name = name
        self.role = role
        self.verbosity = verbosity
        
        # 1. Initialize the LangChain Model
        # Ensure OPENAI_API_KEY is set in your environment variables
        self.chat_model = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            max_retries=2
        )

        # 2. Build the System Persona
        # We inject specific style guidelines based on 'verbosity'
        style_guide = ""
        if verbosity < 0.3:
            style_guide = "Keep your responses sharp, concise, and under 2 sentences."
        elif verbosity > 0.8:
            style_guide = "You are elaborate and descriptive. Feel free to give long, detailed responses."
        
        self.system_prompt = (
            f"IDENTITY: You are {name}, a {role}.\n"
            f"PERSONALITY: {system_instructions}\n"
            f"STYLE: {style_guide}\n"
            "BEHAVIOR: Stay in character. Do not act like an AI assistant. "
            "React to the conversation history naturally."
        )

    def generate(self, context_history: str, specific_instruction: str) -> str:
        """
        Generates the next dialogue turn.
        
        Args:
            context_history: The string representation of past conversation (from MemoryStore).
            specific_instruction: The direction from the Orchestrator (e.g., "Interrupt him!").
        """
        
        # 3. Construct the Message Chain
        # We structure this as: System -> Context (History) -> Instruction (Trigger)
        messages = [
            SystemMessage(content=self.system_prompt),
            
            # We present the history as a clear block of text
            HumanMessage(content=f"--- CONVERSATION LOG ---\n{context_history}"),
            
            # The 'Trigger' acts as the immediate prompt for this generation
            HumanMessage(content=f"--- INSTRUCTION ---\n{specific_instruction}\n\nWhat do you say?")
        ]

        try:
            # 4. Invoke the LLM
            response = self.chat_model.invoke(messages)
            
            # 5. Clean Output
            # Sometimes models prepend "Sarah:" or "Me:", we want just the text.
            content = response.content.strip()
            if content.startswith(f"{self.name}:"):
                content = content[len(self.name)+1:].strip()
                
            return content

        except Exception as e:
            # Basic Error Handling
            print(f"ERROR [Agent {self.name}]: {str(e)}")
            return "... (silence due to connection error) ..."


```

### Integration Guide

To make this work with your previously written `engine.py`, you need to replace the `BaseAgent` mock class with this import.

**1. Update `engine.py` Imports:**

```python
# Remove the Mock BaseAgent class
# from .agents.base_agent import BaseAgent (if it existed)

# Import the real deal
from agents.langchain_agent import LangChainAgent

```

**2. Update `engine.py` Setup Method:**
The initialization in `_setup_agents` needs to match the new `__init__` signature.

```python
# Inside SimulationEngine._setup_agents():

    # ... (inside loop for participants) ...
    p = LangChainAgent(
        name=p_conf['name'],
        role=p_conf['role'],
        system_instructions=p_conf['personality']['traits'], # Note the arg name change
        model_name=p_conf.get('model', 'gpt-3.5-turbo'),
        temperature=0.7 + (p_conf['personality'].get('aggressiveness', 0) * 0.2), # Higher aggression = Higher temp
        verbosity=p_conf['personality'].get('verbosity', 0.5)
    )
    # ...

```

### Dependency Requirements

You will need to install the following packages to run this specific implementation:

```bash
pip install langchain langchain-openai

```

You must also set your API key before running the script:

```bash
export OPENAI_API_KEY="sk-..."

```

### Completing the Application

You now have all the core building blocks:

1. **Memory:** Handles storage and context summarization.
2. **Orchestrator:** Handles the decision logic (who speaks next).
3. **Engine:** The main loop that drives the simulation.
4. **Agent:** The LangChain wrapper that generates the actual text.


---
## CLI Interface

Here is the entry point for your application. This script ties everything together by reading the configuration file, initializing the engine, and running the simulation loop.

### `main.py`

```python
import argparse
import yaml
import sys
import os
import logging
from typing import Dict, Any

# Adjust path to find local modules if running from root
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.engine import SimulationEngine

# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def load_config(config_path: str) -> Dict[str, Any]:
    """Parses the YAML configuration file."""
    if not os.path.exists(config_path):
        logger.error(f"Configuration file not found: {config_path}")
        sys.exit(1)
        
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except yaml.YAMLError as e:
        logger.error(f"Error parsing YAML file: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="LLM Conversation Simulation Engine")
    
    parser.add_argument(
        "--config", 
        type=str, 
        required=True, 
        help="Path to the simulation configuration YAML file."
    )
    
    parser.add_argument(
        "--output", 
        type=str, 
        default="./logs", 
        help="Directory to save the conversation logs."
    )

    args = parser.parse_args()

    # 1. Load Configuration
    logger.info(f"Loading configuration from {args.config}...")
    config = load_config(args.config)

    # 2. Validate Output Directory
    if not os.path.exists(args.output):
        os.makedirs(args.output)
        logger.info(f"Created output directory: {args.output}")

    # 3. Initialize Engine
    logger.info("Initializing Simulation Engine...")
    try:
        engine = SimulationEngine(config)
    except Exception as e:
        logger.critical(f"Failed to initialize engine: {e}")
        sys.exit(1)

    # 4. Run Simulation Loop
    logger.info(f"Starting simulation on topic: '{config['conversation']['topic']}'")
    
    try:
        engine.run()
    except KeyboardInterrupt:
        logger.warning("\nSimulation interrupted by user.")
        # Attempt to save partial progress
        engine.memory.save_to_disk(
            os.path.join(args.output, f"interrupted_{int(time.time())}.json"), 
            config['conversation']['topic']
        )
        sys.exit(0)
    except Exception as e:
        logger.error(f"Runtime error during simulation: {e}", exc_info=True)
        sys.exit(1)

    # 5. Save Final Artifacts
    output_file = os.path.join(
        args.output, 
        f"conversation_{int(time.time())}.json"
    )
    engine.memory.save_to_disk(output_file, config['conversation']['topic'])
    logger.info(f"Simulation finished successfully. Log saved to {output_file}")

if __name__ == "__main__":
    import time # Needed for timestamping inside main
    main()

```

### Sample `simulation_config.yaml`

To test the application immediately, save this file in the same directory.

```yaml
conversation:
  topic: "Is remote work actually productive?"
  max_turns: 15
  language: "English"

moderator:
  name: "Alex"
  model: "gpt-4o"
  system_prompt: "You are a neutral, organized moderator. Keep the discussion focused."

participants:
  - name: "Sarah"
    role: "Remote First Advocate"
    model: "gpt-3.5-turbo"
    personality:
      traits: "Passionate about work-life balance, defensive regarding productivity metrics."
      aggressiveness: 0.7 
      verbosity: 0.6
      
  - name: "Marcus"
    role: "Traditional CEO"
    model: "gpt-3.5-turbo"
    personality:
      traits: "Believes in office culture, skeptical of unmonitored work, values face-to-face."
      aggressiveness: 0.4
      verbosity: 0.8

```

### How to Run

1. **Install Dependencies:**
```bash
pip install langchain langchain-openai pyyaml tiktoken pydantic

```


2. **Set API Key:**
```bash
export OPENAI_API_KEY="sk-..."

```


3. **Execute:**
```bash
python main.py --config simulation_config.yaml --output ./logs

```

----
## Web Interface

This is the implementation of the FastAPI server. It uses **Server-Sent Events (SSE)** to stream the conversation line-by-line to the client as it happens.

This approach is superior to a standard REST response because LLM generation takes time; the user will see the conversation unfold in real-time rather than waiting 30+ seconds for the full log.

### `api/server.py`

```python
import sys
import os
import json
import logging
import asyncio
from typing import Dict, Any, AsyncGenerator
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Ensure we can import core modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.engine import SimulationEngine, ConversationState

# --- Configuration ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api")

app = FastAPI(title="Conversation Simulation API")

# Enable CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Data Models ---
# These mirror the structure of your YAML config
class SimulationConfig(BaseModel):
    conversation: Dict[str, Any]
    moderator: Dict[str, Any]
    participants: list[Dict[str, Any]]

# --- Streaming Logic ---

async def event_generator(config_data: Dict[str, Any]) -> AsyncGenerator[str, None]:
    """
    Generator that runs the simulation step-by-step and yields SSE events.
    """
    try:
        # 1. Initialize Engine
        # We wrap the synchronous engine initialization
        engine = SimulationEngine(config_data)
        
        yield f"event: start\ndata: {json.dumps({'message': 'Simulation Initialized'})}\n\n"

        # 2. Run Loop
        while engine.state != ConversationState.FINISHED:
            # Run the blocking step() in a thread to keep the server responsive
            # This is crucial because LLM calls are slow and synchronous
            step_data = await asyncio.to_thread(engine.step)
            
            if step_data:
                # Format as Server-Sent Event
                payload = json.dumps(step_data)
                yield f"event: message\ndata: {payload}\n\n"
            
            # Small delay to ensure the stream flushes and frontend can render
            await asyncio.sleep(0.1)

        # 3. Finish
        final_log = engine.memory.save_to_disk("temp_log.json", engine.topic)
        yield f"event: end\ndata: {json.dumps({'message': 'Simulation Complete'})}\n\n"

    except Exception as e:
        logger.error(f"Simulation Error: {e}")
        error_payload = json.dumps({"error": str(e)})
        yield f"event: error\ndata: {error_payload}\n\n"

# --- Endpoints ---

@app.get("/")
async def root():
    return {"status": "online", "endpoints": ["POST /simulate"]}

@app.post("/simulate")
async def start_simulation(config: SimulationConfig):
    """
    Starts a simulation based on the provided JSON config.
    Returns a text/event-stream response.
    """
    logger.info(f"Received simulation request for topic: {config.conversation.get('topic')}")
    
    # Convert Pydantic model back to dict for the Engine
    config_dict = config.dict()
    
    return StreamingResponse(
        event_generator(config_dict),
        media_type="text/event-stream"
    )

if __name__ == "__main__":
    import uvicorn
    # Run with: python api/server.py
    uvicorn.run(app, host="0.0.0.0", port=8000)

```

### How to use the API

**1. Install Dependencies**

```bash
pip install fastapi uvicorn sse-starlette

```

**2. Start the Server**

```bash
python api/server.py

```

**3. Test with cURL (Terminal)**
Since this is a streaming endpoint, you will see output appear chunk by chunk.

```bash
curl -X POST "http://localhost:8000/simulate" \
     -H "Content-Type: application/json" \
     -d '{
           "conversation": {
             "topic": "The future of AI coding",
             "max_turns": 10
           },
           "moderator": {
             "name": "System",
             "model": "gpt-3.5-turbo",
             "system_prompt": "Neutral moderator."
           },
           "participants": [
             {
               "name": "Dev",
               "role": "Engineer",
               "model": "gpt-3.5-turbo",
               "personality": {"traits": "Optimistic", "aggressiveness": 0.5, "verbosity": 0.5}
             },
             {
               "name": "Sec",
               "role": "Security",
               "model": "gpt-3.5-turbo",
               "personality": {"traits": "Paranoid", "aggressiveness": 0.8, "verbosity": 0.5}
             }
           ]
         }'

```

### Complete System Summary

You now have a fully specified, modular architecture:

1. **`core/memory.py`**: Handles context window limits using summarization.
2. **`core/orchestrator.py`**: Decides *who* speaks next using a bidding system.
3. **`core/engine.py`**: The state machine driving the conversation flow (Intro -> Chaos -> End).
4. **`agents/langchain_agent.py`**: Wraps the LLM to generate character-specific text.
5. **`api/server.py`**: Exposes the system to the web via streaming.

### Next Step for You (Immediate Action)

To make this run locally right now, organize your files exactly like this:

```text
/project_root
   main.py
   simulation_config.yaml
   /api
      server.py
      __init__.py
   /core
      engine.py
      memory.py
      orchestrator.py
      __init__.py
   /agents
      langchain_agent.py
      __init__.py

```




### `index.html`

Here is a complete, single-file HTML frontend that connects to your FastAPI server. It uses the **Fetch API** to handle the streaming POST request and visualizes the conversation as a chat interface.

Save this file in your root directory or a `static` folder.

```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Conversation Simulator</title>
    <style>
        :root {
            --bg-color: #f4f4f9;
            --chat-bg: #ffffff;
            --primary: #6200ea;
            --mod-color: #eeeeee;
            --user-a-color: #e3f2fd;
            --user-b-color: #e8f5e9;
            --interruption-border: 2px solid #ff5252;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background-color: var(--bg-color);
            margin: 0;
            display: flex;
            height: 100vh;
        }

        /* Sidebar Configuration */
        #config-panel {
            width: 300px;
            background: #fff;
            padding: 20px;
            box-shadow: 2px 0 5px rgba(0,0,0,0.1);
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 15px;
        }

        h2 { margin-top: 0; color: #333; }
        label { font-weight: bold; font-size: 0.9em; color: #555; }
        input, textarea, select {
            width: 100%;
            padding: 8px;
            border: 1px solid #ddd;
            border-radius: 4px;
            box-sizing: border-box;
        }
        
        button {
            background-color: var(--primary);
            color: white;
            border: none;
            padding: 12px;
            border-radius: 4px;
            cursor: pointer;
            font-weight: bold;
            transition: background 0.2s;
        }
        button:hover { background-color: #3700b3; }
        button:disabled { background-color: #ccc; cursor: not-allowed; }

        /* Chat Area */
        #chat-container {
            flex: 1;
            padding: 20px;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 15px;
            scroll-behavior: smooth;
        }

        .message {
            max-width: 70%;
            padding: 15px;
            border-radius: 12px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.1);
            animation: fadeIn 0.3s ease;
            position: relative;
        }

        @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }

        .message-header {
            font-size: 0.8em;
            margin-bottom: 5px;
            font-weight: bold;
            color: #555;
            display: flex;
            justify-content: space-between;
        }

        .role-badge {
            background: rgba(0,0,0,0.1);
            padding: 2px 6px;
            border-radius: 4px;
            font-size: 0.8em;
        }

        /* Dynamic Styles based on Speaker */
        .moderator {
            align-self: center;
            background-color: var(--mod-color);
            border-bottom: 4px solid #bbb;
            text-align: center;
            width: 80%;
        }

        .participant-0 {
            align-self: flex-start;
            background-color: var(--user-a-color);
            border-bottom-left-radius: 2px;
        }

        .participant-1 {
            align-self: flex-end;
            background-color: var(--user-b-color);
            border-bottom-right-radius: 2px;
        }

        .interruption {
            border: var(--interruption-border);
        }
        
        .interruption::after {
            content: "⚠️ INTERRUPTION";
            position: absolute;
            top: -10px;
            right: 10px;
            background: #ff5252;
            color: white;
            font-size: 0.7em;
            padding: 2px 5px;
            border-radius: 4px;
            font-weight: bold;
        }

        /* Status Bar */
        #status-bar {
            position: fixed;
            bottom: 0;
            left: 300px;
            right: 0;
            background: #333;
            color: white;
            padding: 5px 20px;
            font-size: 0.8em;
        }
    </style>
</head>
<body>

    <div id="config-panel">
        <h2>Setup Simulation</h2>
        
        <div>
            <label>Topic</label>
            <input type="text" id="topic" value="The ethics of AI art generation">
        </div>

        <div>
            <label>Turns</label>
            <input type="number" id="turns" value="10" min="5" max="50">
        </div>

        <hr>
        
        <label>Participant 1 (Aggressive)</label>
        <input type="text" id="p1-name" value="Sarah">
        <input type="text" id="p1-role" value="Traditional Artist">
        
        <label>Participant 2 (Calm)</label>
        <input type="text" id="p2-name" value="Marcus">
        <input type="text" id="p2-role" value="Tech CEO">

        <button id="start-btn" onclick="startSimulation()">Start Simulation</button>
        <button id="stop-btn" onclick="stopSimulation()" disabled style="background-color: #d32f2f;">Stop</button>
    </div>

    <div id="chat-container">
        <div class="message moderator">
            <div class="message-header"><span>System</span></div>
            Ready to start simulation. Configure settings on the left.
        </div>
    </div>

    <div id="status-bar">Status: Idle</div>

    <script>
        let controller = null; // To handle aborting the fetch request

        async function startSimulation() {
            const btn = document.getElementById('start-btn');
            const stopBtn = document.getElementById('stop-btn');
            const chat = document.getElementById('chat-container');
            const status = document.getElementById('status-bar');
            
            // Clear previous chat
            chat.innerHTML = '';
            
            btn.disabled = true;
            stopBtn.disabled = false;
            status.textContent = "Status: Connecting...";

            // Construct Configuration Payload
            const payload = {
                conversation: {
                    topic: document.getElementById('topic').value,
                    max_turns: parseInt(document.getElementById('turns').value)
                },
                moderator: {
                    name: "Alex",
                    model: "gpt-3.5-turbo",
                    system_prompt: "You are a neutral moderator."
                },
                participants: [
                    {
                        name: document.getElementById('p1-name').value,
                        role: document.getElementById('p1-role').value,
                        model: "gpt-3.5-turbo",
                        personality: { traits: "Passionate, defensive.", aggressiveness: 0.8, verbosity: 0.6 }
                    },
                    {
                        name: document.getElementById('p2-name').value,
                        role: document.getElementById('p2-role').value,
                        model: "gpt-3.5-turbo",
                        personality: { traits: "Analytical, calm.", aggressiveness: 0.2, verbosity: 0.8 }
                    }
                ]
            };

            controller = new AbortController();

            try {
                // Fetch with POST method
                const response = await fetch('http://localhost:8000/simulate', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload),
                    signal: controller.signal
                });

                const reader = response.body.getReader();
                const decoder = new TextDecoder();
                status.textContent = "Status: Simulating...";

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    const chunk = decoder.decode(value, { stream: true });
                    processChunk(chunk);
                }

            } catch (err) {
                if (err.name === 'AbortError') {
                    addMessage("System", "Simulation stopped by user.", "moderator");
                } else {
                    console.error(err);
                    addMessage("System", "Error connecting to server.", "moderator");
                }
            } finally {
                btn.disabled = false;
                stopBtn.disabled = true;
                status.textContent = "Status: Finished";
            }
        }

        function stopSimulation() {
            if (controller) {
                controller.abort();
            }
        }

        // --- Helper to Parse SSE Format ---
        // SSE sends data like: "data: {...json...}\n\n"
        function processChunk(chunk) {
            const lines = chunk.split('\n\n');
            lines.forEach(line => {
                if (line.startsWith('data: ')) {
                    const jsonStr = line.replace('data: ', '').trim();
                    if (jsonStr) {
                        try {
                            const data = JSON.parse(jsonStr);
                            if (data.speaker) {
                                addMessage(data.speaker, data.text, determineClass(data));
                            }
                        } catch (e) {
                            console.warn("Failed to parse JSON", e);
                        }
                    }
                }
            });
        }

        function determineClass(data) {
            // Map speaker names to CSS classes
            const p1Name = document.getElementById('p1-name').value;
            const p2Name = document.getElementById('p2-name').value;

            let cssClass = "";
            if (data.speaker === "Alex" || data.speaker === "System") cssClass = "moderator";
            else if (data.speaker === p1Name) cssClass = "participant-0";
            else cssClass = "participant-1";

            if (data.is_interruption) cssClass += " interruption";
            
            return cssClass;
        }

        function addMessage(sender, text, cssClass) {
            const chat = document.getElementById('chat-container');
            
            const div = document.createElement('div');
            div.className = `message ${cssClass}`;
            
            div.innerHTML = `
                <div class="message-header">
                    ${sender}
                    ${cssClass.includes('interruption') ? '<span class="role-badge">Interruption</span>' : ''}
                </div>
                ${text}
            `;
            
            chat.appendChild(div);
            // Auto scroll to bottom
            chat.scrollTop = chat.scrollHeight;
        }
    </script>
</body>
</html>

```

### Instructions

1. Make sure your FastAPI server is running:
```bash
python api/server.py

```


*(Ensure it is running on port 8000, or update the `fetch` URL in the HTML).*
2. Open `index.html` in your browser.
* You don't need a web server for the HTML file itself; you can double-click it (file:// protocol).
* However, if you run into CORS issues (though I enabled `CORSMiddleware` in the Python server), it is better to serve it via a simple server like:
```bash
python -m http.server 5500

```


Then go to `http://localhost:5500`.


3. **Click "Start Simulation"**:
* The browser will send the JSON payload to Python.
* Python initiates the Agents.
* You will see the conversation appear message by message in the chat window.
* **Interruptions** will be highlighted with a red border.



