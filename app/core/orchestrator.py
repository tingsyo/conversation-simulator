from enum import Enum
from typing import List, Dict, Optional
from pydantic import BaseModel
import random
import json
# For helper agent
from google import genai

# --- Data Models ---

class ConversationState(Enum):
    """Tracks the macro-state of the simulation."""
    INITIALIZING = "init"
    MODERATOR_INTRO = "intro"
    MODERATOR_INTERVENTION = "intervention"  # Moderator interrupts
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
    def __init__(self, llm_client, model_name: str = "gemini-2.5-flash"):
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
        self.helper_agent = genai.Client()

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
        director_prompt = f"""
            You are the Director of a conversation simulation.

            Tasks:
            - Analyze the transcript and participant profiles. 
            - Select the most natural next speaker.
            - Trigger an INTERRUPTION if conversation tension is high and the last message was controversial:
                - Set speaker_name as Moderator
                - Set turn_type as INTERRUPTION

            Constrains:
            - The output format must be a strictly valid JSON object following this schema:
            {{
                "speaker_name": "string",
                "rationale": "string",
                "turn_type": "string",
                "confidence_score": "float"
            }}

            Data:
        Topic Context: {context[-200:]}
        Recent History: {history}
        Candidates: {json.dumps([a.dict() for a in candidates])}
        """

        decision_config = genai.types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=NextSpeakerDecision.model_json_schema()
        )

        # C. Call LLM using gemini: genai.Client().generate_content()
        try:
            response = self.helper_agent.models.generate_content(
                model="gemini-3.1-flash-lite-preview",
                contents=director_prompt,
                config=decision_config
            )
            # Parse the response
            try:
                decision = NextSpeakerDecision.model_validate_json(response.text)
                return(decision)
            except Exception as e:
                print(f"Error in JSON.LOADS: {e}")
                return(self._simulate_llm_decision(candidates, history))
        except Exception as e:
            print(f"Error in LLM Call: {e}")
            return(self._simulate_llm_decision(candidates, history))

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