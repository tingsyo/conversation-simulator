import os
from typing import Optional
#from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

class LangChainAgent:
    def __init__(self, 
                 name: str, 
                 role: str, 
                 system_instructions: str, 
                 model_name: str = "gemini-3.1-flash-lite-preview",
                 temperature: float = 0.7,
                 verbosity: float = 0.5,
                 language: str = "English"):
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
        self.language = language
        self.model_name = model_name
        
        # 1. Initialize the LangChain Model
        # Ensure OPENAI_API_KEY is set in your environment variables
        self.chat_model = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            #temperature=1.0,  # Gemini 3.0+ defaults to 1.0
            max_tokens=None,
            timeout=None,
            max_retries=2
        )

        # 2. Build the System Persona
        # We inject specific style guidelines based on 'verbosity'
        if verbosity < 0.0:
            style_guide = ""
        elif verbosity < 0.3:
            style_guide = "Keep your responses sharp, concise, and under 2 sentences."
        elif verbosity > 0.8:
            style_guide = "You are elaborate and descriptive. Give detailed responses up to 4 sentences."
        elif verbosity > 1.0:
            style_guide = "You are elaborate and descriptive. Feel free to give long, detailed responses."
        else:
            style_guide = "Keep your responses sharp, concise, and under 3 sentences."
        
        self.system_prompt = (
            f"IDENTITY: You are {name}. In this discussion you are {role}.\n"
            f"PERSONALITY: {system_instructions}\n"
            f"STYLE: {style_guide}\n"
            "BEHAVIOR: Stay in character. Do not act like an AI assistant. "
            "React to the conversation history naturally. Use vacaburary that teenagers would use."
            f"LANGUAGE: Respond in {language}"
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
            #print(response.content)
            if self.model_name.startswith('gemini-3'):
                content = response.content[0]['text'].strip()
            else:
                content = response.content.strip()
            if content.startswith(f"{self.name}:"):
                content = content[len(self.name)+1:].strip()
                
            return content

        except Exception as e:
            # Basic Error Handling
            print(f"ERROR [Agent {self.name}]: {str(e)}")
            return "... (silence due to connection error) ..."