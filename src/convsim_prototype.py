import json
import random
from typing import List, Dict, Optional
from dataclasses import dataclass, field

# --- Configuration ---
# In a real app, this would be loaded from a config.yaml or .json file
CONFIG_JSON = """
{
    "topic": "Should Artificial Intelligence be regulated like nuclear weapons?",
    "max_turns": 10,
    "moderator": {
        "name": "Alex",
        "personality": "Neutral, organized, ensures the conversation stays on track but encourages debate."
    },
    "participants": [
        {
            "name": "Sarah",
            "personality": "Aggressive debater, skeptical of regulation, tech-optimist. Interrupts often."
        },
        {
            "name": "Dr. Wu",
            "personality": "Cautious, academic, speaks in long sentences, worries about safety. Very polite."
        },
        {
            "name": "Marcus",
            "personality": "Activist, emotional, focuses on human impact and job loss. Gets angry easily."
        }
    ]
}
"""

@dataclass
class Message:
    sender: str
    content: str

    def __str__(self):
        return f"{self.sender}: {self.content}"

# --- The LLM Interface (Mock) ---
def mock_llm_call(system_prompt: str, user_prompt: str) -> str:
    """
    Simulates an LLM call. In production, replace this with OpenAI/Anthropic API calls.
    """
    # Simulate Bidding Logic (returning a number)
    if "rate your desire" in system_prompt.lower():
        # Aggressive personalities bid higher randomly
        base_score = random.randint(1, 8)
        if "Aggressive" in system_prompt:
            base_score += 2
        return str(min(base_score, 10))
    
    # Simulate Dialogue Generation
    return f"[Simulated response based on: {user_prompt[:30]}...]"

# --- Agent Class ---
class Agent:
    def __init__(self, name: str, personality: str):
        self.name = name
        self.personality = personality

    def bid(self, history: List[Message]) -> int:
        """
        Ask the LLM if it wants to speak next based on history.
        """
        history_text = "\n".join([str(m) for m in history[-3:]]) # Give last 3 messages context
        
        sys_prompt = f"""
        You are {self.name}. Your personality is: {self.personality}.
        Analyze the conversation history. On a scale of 0-10, how much do you want to speak NEXT?
        - Rate 10 if you strongly disagree or want to interrupt.
        - Rate 0 if you have nothing to add.
        Return ONLY the number.
        """
        
        prompt = f"Conversation History:\n{history_text}\n\nRate your desire to speak (0-10):"
        
        try:
            response = mock_llm_call(sys_prompt, prompt)
            score = int(''.join(filter(str.isdigit, response))) # Extract number
            return score
        except:
            return 0

    def speak(self, history: List[Message], topic: str) -> str:
        """
        Generate the actual dialogue.
        """
        history_text = "\n".join([str(m) for m in history])
        
        sys_prompt = f"""
        You are {self.name}. Personality: {self.personality}.
        Topic: {topic}.
        Participate in the conversation. Keep it natural.
        """
        
        response = mock_llm_call(sys_prompt, f"History:\n{history_text}\n\nYour response:")
        return response

# --- Simulation Engine ---
class ConversationSimulation:
    def __init__(self, config_str: str):
        self.config = json.loads(config_str)
        self.history: List[Message] = []
        self.participants = [Agent(p['name'], p['personality']) for p in self.config['participants']]
        self.moderator = Agent(self.config['moderator']['name'], self.config['moderator']['personality'])

    def run(self):
        print(f"--- Starting Simulation: {self.config['topic']} ---\n")

        # 1. Moderator Intro
        intro = f"Welcome everyone. Today we are discussing: {self.config['topic']}." 
        # In real app, generate this via LLM too
        self._add_to_history(self.moderator, intro)

        # 2. Round 1: Sequential Opinions
        print("\n--- Round 1: Opening Statements ---")
        for agent in self.participants:
            # Force them to speak
            text = agent.speak(self.history, self.config['topic'])
            self._add_to_history(agent, text)

        # 3. Dynamic Conversation (The "Out of Turn" Phase)
        print("\n--- Open Floor (Dynamic Interruptions) ---")
        turns = 0
        max_turns = self.config['max_turns']

        while turns < max_turns:
            # Collect bids from everyone (including moderator!)
            all_agents = self.participants + [self.moderator]
            bids = {}
            
            print(f"\n[Turn {turns+1} Analysis]")
            for agent in all_agents:
                score = agent.bid(self.history)
                bids[agent] = score
                print(f"  > {agent.name} bids: {score}")

            # Determine winner (Highest bid speaks)
            # Tie-breaking: Random choice among max bidders
            max_bid = max(bids.values())
            candidates = [agent for agent, score in bids.items() if score == max_bid]
            winner = random.choice(candidates)

            if max_bid < 3:
                print("  > Silence... Moderator steps in.")
                winner = self.moderator

            # Winner speaks
            text = winner.speak(self.history, self.config['topic'])
            self._add_to_history(winner, text)
            
            turns += 1

    def _add_to_history(self, agent: Agent, content: str):
        msg = Message(agent.name, content)
        self.history.append(msg)
        print(f"\033[1m{agent.name}:\033[0m {content}")

# --- Execution ---
if __name__ == "__main__":
    sim = ConversationSimulation(CONFIG_JSON)
    sim.run()
