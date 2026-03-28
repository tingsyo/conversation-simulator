import time
import logging
from typing import List, Dict, Any, Optional
from enum import Enum
import sys

# Import our components (Assuming they are in the same package for this snippet)
from .memory import MemoryStore
from .orchestrator import Orchestrator, ConversationState, TurnType, AgentProfile
# from .agents.base_agent import BaseAgent
from agents.langchain_agent import LangChainAgent

# --- Logger Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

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
            max_context_tokens=8000, 
            summary_threshold=6000
        )
        
        # 2. Initialize Agents
        self.agents: Dict[str, LangChainAgent] = {}
        self.agent_profiles: List[AgentProfile] = []
        self._setup_agents()
        # Summarizer Agent: make summary and perform simple monitoring
        self.summarizer_agent = LangChainAgent(
            name='summarizer_agent',
            role='',
            system_instructions='You are a helpful assistant.',
            model_name='gemini-2.5-flash',
            language=self.config['conversation']['language'],
            verbosity=-1.0,
        )
        # Override the helper's system_prompt
        self.summarizer_agent.system_prompt = f"You are a helpful assistant. Respond in {self.config['conversation']['language']}."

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
        mod = LangChainAgent(
            name=mod_conf['name'],
            role="Moderator",
            system_instructions=mod_conf['system_prompt'],
            model_name=mod_conf.get('model', 'gemini-2.5-flash'),
            language=self.config['conversation']['language'],
            temperature=0.8,
            verbosity=1.1,
            #model=mod_conf['model']
        )
        self.agents[mod.name] = mod
        self.agent_profiles.append(AgentProfile(
            name=mod.name, 
            role=mod.role, 
            aggressiveness=0.1, 
            verbosity=1.1, 
            id=mod.name
        ))

        # Participants
        for p_conf in self.config['participants']:
            p = LangChainAgent(
                name=p_conf['name'],
                role=p_conf['role'],
                system_instructions=p_conf['personality']['traits'], # Note the arg name change
                model_name=p_conf.get('model', 'gemini-2.5-flash'),
                temperature=0.7 + (p_conf['personality'].get('aggressiveness', 0) * 0.2), # Higher aggression = Higher temp
                verbosity=p_conf['personality'].get('verbosity', 0.5),
                language=self.config['conversation']['language']
                #name=p_conf['name'],
                #role=p_conf['role'],
                #system_prompt=f"You are {p_conf['name']}, a {p_conf['role']}. Personality: {p_conf['personality']['traits']}",
                #model=p_conf['model']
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
        elif self.current_turn == self.max_turns:
            logger.debug("Simulation reached max turns. Stopping.")
            self.state = ConversationState.FINISHED
        elif self.current_turn >= self.max_turns - 1:
            logger.debug("Simulation reached max turns - 1. Starting concluding.")
            self.state = ConversationState.CONCLUDING
            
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
            instruction = f"Introduce the topic '{self.topic}'. Keep it under 250 words."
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
            summary = self.summarizer_agent.generate(text_chunk, "Summarize this")
            #summary = "[Summary of older messages]" # Mock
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