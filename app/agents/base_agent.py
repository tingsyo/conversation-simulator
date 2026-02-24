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
