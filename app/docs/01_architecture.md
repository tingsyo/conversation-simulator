# LLM Conversation Simulation

## Prompt
```text
I want to build a conversation simulation application that
generates interpersonal conversations on a specific topic 
using LLMs. Help me slarify my design the architecture and 
turn it into well-structured specifications.

1. The application takes a configuration file specifying:
    - the topic of the conversation, 
    - the desired length of the conversation, and the 
    - personality descriptions of the participants and the 
      moderator.

2. The application initialize multiple LLM-based agents 
   based on the configuration file to represent the 
   moderator and the participants.

3. The flow of the conversation:
    - The conversation starts with the moderator 
      introducing the topic to all participants, and then 
    - the participants start to take turns to express their 
      opinions based on their personality settings. 
    - After the first round of discussion, the participants 
      can speak out of turn. They can even interrupt other 
      participants based on the personality settings.
    - When the conversation reaches the specified length, 
      the moderator asks participants to conclude their 
      oppinions in a few words. Finally, the moderator 
      derives a short summary from the conversation history 
      and address a proper ending.

4. The application should hold memory of the conversation 
   history. The application should also provide utilities 
   to keep different versions of the conversation history, 
   such that the summarizedd version is under the token 
   limit of the corresponding LLM.

5. This application uses Python as the core language. It 
   can be executed in the command line with the 
   configuration file and output directory as the arguments. 
   It also provides a clean web interface using FastAPI.
```


## Architecture Design

This is a sophisticated design challenge. The complexity here lies not just in chaining LLM calls, but in the **control flow**—specifically, how to manage the transition from "turn-taking" to "chaotic interruption" while keeping the narrative coherent and within token limits.

Here is the clarified architecture and technical specifications for your Conversation Simulation Application.

### 1. High-Level Architecture

The system follows a **Event-Driven / Orchestrator Pattern**. We cannot simply loop through agents; we need a central "Director" component to decide who speaks next, especially during the "Interruption Phase."

#### Core Components

1. **Simulation Engine ( The Director):** The main loop. It tracks the current `Stage` (Intro, Round 1, Free Flow, Conclusion) and calls the Orchestrator.
2. **Orchestrator (The Decision Maker):** A lightweight LLM call or logic block that decides *who* speaks next based on the context and personality traits (e.g., "Aggressiveness" score).
3. **Agent Pool:** Wrappers around the LLM APIs representing the Moderator and Participants.
4. **Memory Manager:** Handles the storage, retrieval, and compression (summarization) of the transcript.
5. **Interface Layer:**
* **CLI:** Entry point for local execution.
* **FastAPI:** Exposes the engine state via REST/WebSockets.



---

### 2. Configuration Specification (`config.yaml`)

We need to quantify personality traits to make the "interruption" logic programmable.

```yaml
conversation:
  topic: "The ethical implications of AI in creative arts"
  max_turns: 20  # Total distinct dialogue turns before conclusion
  language: "English"

moderator:
  name: "Alex"
  model: "gpt-4o" # or equivalent
  system_prompt: "You are a neutral, structured moderator..."

participants:
  - name: "Sarah"
    role: "Digital Artist"
    model: "gpt-4o-mini"
    personality:
      traits: "Passionate, defensive about human creativity, emotional."
      aggressiveness: 0.8  # High chance to interrupt
      verbosity: 0.4       # Keeps answers short
      
  - name: "Marcus"
    role: "Tech CEO"
    model: "gpt-4o-mini"
    personality:
      traits: "Analytical, futurist, dismissive of tradition."
      aggressiveness: 0.3  # Politer, waits for turn
      verbosity: 0.9       # Likes to talk a lot

```

---

### 3. Detailed Component Logic

#### A. The Simulation Stages (State Machine)

The `SimulationEngine` moves through these states:

1. **State: INITIALIZATION**
* Load Config.
* Instantiate Agents with specific System Prompts (injecting their personality traits).


2. **State: MODERATOR_INTRO**
* Force turn: Moderator.
* Prompt: "Introduce topic {topic} to {participants}."


3. **State: ROUND_ROBIN (Structured)**
* Iterate through `participants` list index .
* Prompt: "Give your initial opening statement on the topic."


4. **State: FREE_FLOW (The "Interruption" Phase)**
* *Logic:* Instead of a fixed loop, the Engine queries the **Orchestrator**.
* The Orchestrator analyzes the last message and the "Aggressiveness" scores.
* If `Aggressiveness` > Threshold & Context matches  Trigger Interruption.
* Otherwise  Pick the most logical next speaker.


5. **State: CONCLUSION**
* Trigger: `current_turns` >= `max_turns`.
* Action: Moderator asks for closing thoughts  Participants speak once  Moderator summarizes.



#### B. The Orchestrator (Next-Speaker Prediction)

This is the "brain" of the interruption logic. It prevents the chaos of random API calls.

*Input:* Recent conversation history (last 3 turns).
*Process:*

1. Check valid candidates (who hasn't spoken recently?).
2. Calculate **Bid Score**:


3. Select Agent with the highest score.
4. **Prompt the Agent:** "You are interrupting because [Reason]. What do you say?" OR "You are replying normally. What do you say?"

#### C. Memory Management Strategy

To satisfy Requirement #4 (Token Limits), we use a **Tiered Memory System**:

1. **Buffer (Short-Term):** Holds the raw text of the last  turns (e.g., 10 turns).
2. **Summary (Long-Term):**
* When Buffer is full, the Moderator Agent (or a utility LLM) is triggered: *"Summarize the last 10 turns into 3 sentences, preserving key arguments."*
* The raw text is moved to an "Archive" file (for logs).
* The `System Context` for the agents is updated to: `[Original Persona] + [Conversation Summary] + [Current Buffer]`.



---

### 4. Technical Specifications (Python)

#### Directory Structure

```text
/app
  /agents
    base_agent.py    # Abstract class for LLM interaction
    moderator.py     # Specialized instructions for summarizing/control
  /core
    engine.py        # The main simulation loop
    memory.py        # Token counting and summarization logic
    orchestrator.py  # Logic to decide who speaks next
  /api
    server.py        # FastAPI app
  /config
    loader.py        # YAML parser and Pydantic models
main.py              # CLI entry point
simulation_config.yaml

```

#### Class Interface Design

**1. `MemoryStore**`

```python
class MemoryStore:
    def __init__(self, max_tokens=4000):
        self.history = [] # Full log
        self.summary = "" # Compressed context
        self.buffer = []  # Recent raw messages

    def add_message(self, sender: str, content: str):
        # Add to buffer
        # Check token count (using tiktoken)
        # If count > max_tokens:
        #    trigger self._summarize_oldest_logs()
        pass

    def get_context_for_llm(self):
        # Returns: System Prompt + Summary + Buffer
        pass

```

**2. `ConversationEngine` (The Loop)**

```python
class ConversationEngine:
    def run_step(self):
        # 1. Determine State (Intro, Round, Free, End)
        
        # 2. Select Next Speaker
        if state == FREE_FLOW:
            next_agent = self.orchestrator.decide_next_speaker(
                agents=self.agents, 
                history=self.memory.buffer
            )
        else:
            next_agent = self.get_next_round_robin()

        # 3. Generate Content
        response = next_agent.generate(self.memory.get_context_for_llm())
        
        # 4. Update Memory
        self.memory.add_message(next_agent.name, response)
        
        return response

```

---

### 5. Interface Specifications

#### CLI (Command Line)

* **Command:** `python main.py --config ./scenarios/ai_ethics.yaml --output ./logs/conversation_1.json`
* **Output:** Streams the text to the console with color-coding (e.g., Cyan for Moderator, Green for Participant A).

#### FastAPI (Web Interface)

Since LLM generation is slow, standard HTTP requests will time out. We should use **Server-Sent Events (SSE)** or **WebSockets**.

* **Endpoint:** `POST /simulation/start`
* Input: JSON Config.
* Output: `simulation_id`.


* **Endpoint:** `WebSocket /simulation/{simulation_id}/ws`
* Pushes updates in real-time: `{"agent": "Sarah", "text": "I disagree!", "is_interruption": true}`.


* **Endpoint:** `GET /simulation/{simulation_id}/history`
* Returns the full JSON history.



### 6. Implementation Roadmap

1. **Phase 1 (Core):** Build `Agent` and `MemoryStore`. Implement a simple loop where agents speak in strict rotation.
2. **Phase 2 (Logic):** Implement the `Orchestrator` to handle the dynamic "Free Flow" and interruption bidding.
3. **Phase 3 (Optimization):** Add the summarization triggers to `MemoryStore` to handle long contexts.
4. **Phase 4 (Web):** Wrap the engine in FastAPI with WebSockets.

